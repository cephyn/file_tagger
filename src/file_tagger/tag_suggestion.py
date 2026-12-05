from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QPushButton,
                            QLabel, QListWidget, QMessageBox,
                            QListWidgetItem, QProgressBar, QWidget, QApplication,
                            QTextEdit)
from PySide6.QtCore import QThread, Qt, QSize, Signal, QEvent
from PySide6.QtGui import QColor
from sqlalchemy import inspect
from sqlalchemy.orm import Session
from hashlib import sha256
import logging
import mimetypes
import os
import random
from collections.abc import Callable, Sequence
from typing import Any, Literal, Protocol
from pathlib import Path
from types import SimpleNamespace

from .domain.contracts import ModelProfile, TagDecision
from .domain.readiness import RequiredModels
from .infrastructure.app_paths import AppPaths
from .infrastructure.database import (
    create_session_factory,
    normalize_tag_key,
    upgrade_database,
)
from .models import TagSuggestionCache as LegacySuggestionCache
from .persistence.models import File, FileTag, Tag
from .search.hybrid import HybridSearch
from .tagging.cache import (
    CachedTagRecommendations,
    DatabaseTagRecommendationCache,
    TagRecommendationCache,
)
from .tagging.candidate_service import CandidateService
from .extraction.docling_adapter import (
    STANDALONE_IMAGE_SUFFIXES,
    extract_document,
)
from .domain.errors import (
    CloudCostConfirmationRequiredError,
    DirectoryScanSourceChangedError,
    DirectoryScanCancelledError,
    DirectoryScanProviderChangedError,
    UnsupportedDocumentFileError,
    GeminiUnavailableError,
    OpenRouterUnavailableError,
)
from .cost_estimator import (
    DirectoryGeminiBatchEstimate,
    estimate_directory_gemini_batch_cost,
)
from .indexing.chunker import DocumentChunk, chunk_document
from .tagging.directory_scan import (
    DirectoryScanFile,
    DirectoryScanPreflight,
    DirectoryScanResult,
    DirectoryScanSkippedFile,
)
from .adapters.ollama.gateway import OllamaGateway
from .adapters.gemini.gateway import GEMINI_EMBEDDING_MODEL
from .provider_ids import CLOUD_PROVIDERS
from .ui.cost_confirmation import CloudCostConfirmationDialog


MAX_DOCUMENT_STATE_SAMPLE_BYTES = 16 * 1024
_MISSING_RUNTIME_VALUE = object()
_CLOUD_PROVIDER_LABELS = {"gemini": "Gemini", "openrouter": "OpenRouter"}
_TRUNCATION_MARKER = "\n[truncated]"
_STRUCTURED_TEXT_SUBTYPES = frozenset(
    {"calendar", "html", "rtf", "sgml", "xml"}
)
TAG_SUGGESTION_EXTRACTION_VERSION = "tag-suggestion-state-v2"
FIRST_USE_READINESS_WAIT_SECONDS = 2.0
logger = logging.getLogger(__name__)


def _existing_tag_names(db_session: Any) -> tuple[str, ...]:
    get_bind = getattr(db_session, "get_bind", None)
    if callable(get_bind):
        bind = get_bind()
        if bind is not None and not inspect(bind).has_table(Tag.__tablename__):
            return ()
    query = getattr(db_session, "query", None)
    if not callable(query):
        return ()
    tag_query = query(Tag)
    all_tags = getattr(tag_query, "all", None)
    if not callable(all_tags):
        return ()
    return tuple(
        tag.name
        for tag in all_tags()
        if isinstance(getattr(tag, "name", None), str)
        and getattr(tag, "name", "").strip()
    )


def _resolve_existing_tag(db_session: Any, tag_name: str) -> Tag | None:
    key = normalize_tag_key(tag_name)
    if key is None:
        return None
    get_bind = getattr(db_session, "get_bind", None)
    if callable(get_bind):
        bind = get_bind()
        if bind is not None and not inspect(bind).has_table(Tag.__tablename__):
            return None
    query = getattr(db_session, "query", None)
    if not callable(query):
        return None
    tag_query = query(Tag)
    all_tags = getattr(tag_query, "all", None)
    if callable(all_tags):
        for tag in all_tags():
            if normalize_tag_key(getattr(tag, "name", None)) == key:
                return tag
    filter_by = getattr(tag_query, "filter_by", None)
    if callable(filter_by):
        exact_query = filter_by(name=tag_name)
        first = getattr(exact_query, "first", None)
        if callable(first):
            exact = first()
            if isinstance(exact, Tag):
                return exact
    return None


class TagSuggestionConfig(Protocol):
    pass


def _canonical_path(file_path: str) -> str:
    return os.path.normpath(str(Path(file_path).expanduser().resolve()))


def _read_plain_text(
    file_path: str,
    *,
    byte_limit: int | None = None,
) -> str:
    try:
        with open(file_path, "rb") as source:
            raw = source.read(byte_limit)
        return raw.decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def _modern_file_tags(file_obj: File) -> list[Tag]:
    tags: list[Tag] = []
    for item in file_obj.tags:
        tag = getattr(item, "tag", item)
        if isinstance(tag, Tag):
            tags.append(tag)
    return tags


def _document_state_and_chunks(
    file_path: str,
    *,
    build_chunks: bool = True,
) -> tuple[str, tuple[DocumentChunk, ...]]:
    mime_type, _ = mimetypes.guess_type(file_path)
    stat = os.stat(file_path)
    content = ""
    if _is_plain_text_mime(mime_type):
        content = _read_plain_text(
            file_path,
            byte_limit=MAX_DOCUMENT_STATE_SAMPLE_BYTES,
        )
        chunk_content = (
            _read_plain_text(file_path)
            if build_chunks
            else ""
        )
        pages = (
            (SimpleNamespace(number=1, markdown=chunk_content),)
            if build_chunks and chunk_content
            else ()
        )
    else:
        extracted = extract_document(file_path)
        status = getattr(extracted, "status", "complete")
        failure = getattr(extracted, "failure", None)
        if status == "failed" or failure == "unsupported":
            diagnostics = getattr(extracted, "diagnostics", ())
            reason = next(
                (
                    diagnostic.message
                    for diagnostic in diagnostics
                    if getattr(diagnostic, "message", None)
                ),
                "The file format is unsupported or could not be recognized.",
            )
            raise UnsupportedDocumentFileError(
                file_path,
                _file_type_label(file_path),
                reason,
            )
        content = getattr(extracted, "full_markdown", "")
        extracted_pages = tuple(getattr(extracted, "pages", ()) or ())
        if extracted_pages:
            pages = extracted_pages
        elif content:
            pages = (SimpleNamespace(number=1, markdown=content),)
        else:
            pages = ()
        if not build_chunks:
            pages = ()
    state = (
        f"Filename: {os.path.basename(file_path)}\n"
        f"Type: {mime_type or 'application/octet-stream'}\n"
        f"Size: {stat.st_size} bytes"
    )
    if content:
        state += f"\nContent sample:\n{content}"
    document_state = _truncate_utf8(state, MAX_DOCUMENT_STATE_SAMPLE_BYTES)
    chunks = tuple(chunk_document(pages))
    return document_state, chunks


def _document_state(file_path: str) -> str:
    document_state, _ = _document_state_and_chunks(
        file_path,
        build_chunks=False,
    )
    return document_state


def _is_plain_text_mime(mime_type: str | None) -> bool:
    if not mime_type:
        return False
    media_type, separator, subtype = mime_type.partition("/")
    return (
        bool(separator)
        and media_type == "text"
        and subtype not in _STRUCTURED_TEXT_SUBTYPES
    )


def _file_type_label(file_path: str) -> str:
    mime_type, _ = mimetypes.guess_type(file_path)
    suffix = Path(file_path).suffix.casefold()
    if mime_type:
        return f"{suffix or mime_type} ({mime_type})"
    return suffix or "unknown"


def _truncate_utf8(value: str, limit: int) -> str:
    encoded = value.encode("utf-8")
    if len(encoded) <= limit:
        return value

    marker = _TRUNCATION_MARKER.encode("utf-8")
    if limit <= len(marker):
        return marker[:limit].decode("utf-8", errors="ignore")
    prefix = encoded[: limit - len(marker)].decode("utf-8", errors="ignore").rstrip()
    return prefix + _TRUNCATION_MARKER


class TagSuggester:
    """Helper class to suggest tags for multiple files."""

    def __init__(
        self,
        config: TagSuggestionConfig,
        db_session: Session | None = None,
        *,
        candidate_service: CandidateService | None = None,
        cache: TagRecommendationCache | None = None,
        gateway: Any | None = None,
        decision_gateway: Any | None = None,
        embedding_gateway: Any | None = None,
        modern_runtime: Any | None = None,
    ):
        """
        Initialize the tag suggester with configuration.
        
        Args:
            config: Application configuration
        """
        self.config = config
        self.db_session = db_session
        self._candidate_service = candidate_service
        self._cache = cache
        self._gateway = gateway
        self._decision_gateway = decision_gateway
        self._embedding_gateway = embedding_gateway
        self.modern_runtime = modern_runtime

    def recommend_tags_for_file(
        self,
        file_path: str,
        *,
        force_refresh: bool = False,
        cost_confirmed: bool = False,
        document_state_override: str | None = None,
        file_hash_override: str | None = None,
    ) -> CachedTagRecommendations:
        """Return typed recommendations without applying any tags."""
        canonical_path = os.path.abspath(os.path.normpath(file_path))
        if file_hash_override is not None:
            if _file_hash(file_path) != file_hash_override:
                raise DirectoryScanSourceChangedError(canonical_path)
            file_hash = file_hash_override
        else:
            file_hash = _file_hash(file_path)
        document_state = (
            document_state_override
            if document_state_override is not None
            else _document_state(file_path)
        )
        if self._candidate_service is not None:
            recommend_kwargs: dict[str, Any] = {
                "file_hash": file_hash,
                "extraction_version": TAG_SUGGESTION_EXTRACTION_VERSION,
                "file_path": canonical_path,
                "force_refresh": force_refresh,
            }
            if isinstance(self._candidate_service, CandidateService):
                recommend_kwargs["existing_tags"] = _existing_tag_names(
                    self.db_session
                )
                recommend_kwargs["cost_confirmed"] = cost_confirmed
            return self._candidate_service.recommend(
                document_state,
                **recommend_kwargs,
            )

        modern_factory = getattr(
            getattr(self, "modern_runtime", None),
            "session_factory",
            None,
        )
        if modern_factory is None:
            paths = AppPaths.discover()
            paths.ensure_directories()
            upgrade_database(paths.database)
            modern_factory = create_session_factory(paths.database)
        search_session = modern_factory()
        cache_session = None
        selected_cache = self._cache
        try:
            if selected_cache is None:
                cache_session = search_session
                selected_cache = DatabaseTagRecommendationCache(cache_session)
            runtime_configuration = _runtime_readiness_configuration(
                self.modern_runtime
            )
            if self.modern_runtime is not None and runtime_configuration is None:
                snapshot = getattr(
                    self.modern_runtime,
                    "readiness_snapshot",
                    None,
                )
                if snapshot is not None:
                    raise ValueError(
                        "Modern runtime readiness snapshot is stale or "
                        "incomplete after provider/model generation changes."
                    )
                readiness_thread = getattr(
                    self.modern_runtime,
                    "_readiness_thread",
                    None,
                )
                is_alive = getattr(readiness_thread, "is_alive", None)
                readiness_is_active = (
                    callable(is_alive) and bool(is_alive())
                )
                if not readiness_is_active:
                    start_readiness = getattr(
                        self.modern_runtime,
                        "start_readiness",
                        None,
                    )
                    if callable(start_readiness):
                        start_readiness()
                wait_for_readiness = getattr(
                    self.modern_runtime,
                    "wait_for_readiness",
                    None,
                )
                if callable(wait_for_readiness):
                    wait_for_readiness(
                        timeout_seconds=FIRST_USE_READINESS_WAIT_SECONDS
                    )
                runtime_configuration = _runtime_readiness_configuration(
                    self.modern_runtime
                )
                if runtime_configuration is None:
                    raise ValueError(_runtime_selection_error(self.modern_runtime))
            if runtime_configuration is None:
                candidate_model = None
                decision_model = None
                candidate_model_digest = None
                decision_model_digest = None
                embedding_profile = _runtime_embedding_profile(
                    self.modern_runtime
                )
            else:
                (
                    candidate_model,
                    decision_model,
                    embedding_profile,
                    candidate_model_digest,
                    decision_model_digest,
                ) = runtime_configuration
            if self.modern_runtime is None:
                service = CandidateService(
                    HybridSearch(
                        search_session,
                        embedding_profile=embedding_profile,
                    ),
                    gateway=self._gateway,
                    decision_gateway=self._decision_gateway,
                    embedding_gateway=(
                        self._embedding_gateway
                        if self._embedding_gateway is not None
                        else self._gateway
                    ),
                    cache=selected_cache,
                )
            elif candidate_model is None or decision_model is None:
                raise ValueError(_runtime_selection_error(self.modern_runtime))
            else:
                runtime_candidate_gateway = getattr(
                    self.modern_runtime,
                    "candidate_gateway",
                    None,
                )
                runtime_decision_gateway = getattr(
                    self.modern_runtime,
                    "decision_gateway",
                    None,
                )
                runtime_embedding_gateway = getattr(
                    self.modern_runtime,
                    "embedding_gateway",
                    None,
                )
                selected_candidate_gateway = (
                    self._gateway
                    if self._gateway is not None
                    else runtime_candidate_gateway
                )
                selected_decision_gateway = (
                    self._decision_gateway
                    if self._decision_gateway is not None
                    else runtime_decision_gateway
                )
                selected_embedding_gateway = (
                    self._embedding_gateway
                    if self._embedding_gateway is not None
                    else runtime_embedding_gateway
                )
                exact_gemini_embedding_profile = (
                    embedding_profile is not None
                    and embedding_profile.model == GEMINI_EMBEDDING_MODEL
                )
                if exact_gemini_embedding_profile and (
                    selected_embedding_gateway is None
                    or selected_embedding_gateway is selected_candidate_gateway
                    or isinstance(selected_embedding_gateway, OllamaGateway)
                    or getattr(selected_embedding_gateway, "provider", None)
                    not in CLOUD_PROVIDERS
                ):
                    raise GeminiUnavailableError(
                        "The Gemini embedding gateway is unavailable."
                    )
                provider = _runtime_provider(self.modern_runtime)
                lmstudio_embedding_role_batch = (
                    _lmstudio_embedding_role_batch(
                        selected_embedding_gateway,
                        provider,
                    )
                )
                if provider == "gemini":
                    if (
                        selected_candidate_gateway is None
                        or isinstance(selected_candidate_gateway, OllamaGateway)
                    ):
                        raise GeminiUnavailableError(
                            "The Gemini candidate gateway is unavailable."
                        )
                    if (
                        selected_decision_gateway is None
                        or isinstance(selected_decision_gateway, OllamaGateway)
                    ):
                        raise GeminiUnavailableError(
                            "The Gemini decision gateway is unavailable."
                        )
                    if (
                        selected_embedding_gateway is None
                        or isinstance(selected_embedding_gateway, OllamaGateway)
                    ):
                        raise GeminiUnavailableError(
                            "The Gemini embedding gateway is unavailable."
                        )
                elif provider == "openrouter":
                    for role_name, role_gateway in (
                        ("candidate", selected_candidate_gateway),
                        ("decision", selected_decision_gateway),
                        ("embedding", selected_embedding_gateway),
                    ):
                        if role_gateway is None or isinstance(
                            role_gateway, OllamaGateway
                        ):
                            raise OpenRouterUnavailableError(
                                f"The OpenRouter {role_name} gateway is unavailable."
                            )
                elif selected_embedding_gateway is None:
                    selected_embedding_gateway = self._gateway
                service = CandidateService(
                    HybridSearch(
                        search_session,
                        embedding_profile=embedding_profile,
                    ),
                    gateway=selected_candidate_gateway,
                    decision_gateway=selected_decision_gateway,
                    embedding_gateway=selected_embedding_gateway,
                    cache=selected_cache,
                    candidate_model=candidate_model,
                    decision_model=decision_model,
                    candidate_model_digest=candidate_model_digest,
                    decision_model_digest=decision_model_digest,
                    lmstudio_embedding_role_batch=(
                        lmstudio_embedding_role_batch
                    ),
                )
            result = service.recommend(
                document_state,
                file_hash=file_hash,
                extraction_version=TAG_SUGGESTION_EXTRACTION_VERSION,
                file_path=canonical_path,
                force_refresh=force_refresh,
                embedding_profile=embedding_profile,
                embedding_model_digest=(
                    embedding_profile.digest
                    if embedding_profile is not None
                    else None
                ),
                cost_confirmed=cost_confirmed,
                existing_tags=_existing_tag_names(
                    self.db_session if self.db_session is not None else search_session
                ),
            )
            if cache_session is not None:
                cache_session.commit()
            return result
        except Exception:
            if cache_session is not None:
                cache_session.rollback()
            raise
        finally:
            if cache_session is not None:
                cache_session.close()
            search_session.close()

    def prepare_directory_scan(
        self,
        file_paths: Sequence[str],
        *,
        cancellation_check: Callable[[], bool] | None = None,
    ) -> DirectoryScanPreflight:
        runtime_provider = _runtime_provider(self.modern_runtime)
        provider: Literal["ollama", "gemini", "openrouter"]
        if runtime_provider == "gemini":
            provider = "gemini"
        elif runtime_provider == "openrouter":
            provider = "openrouter"
        elif runtime_provider == "ollama":
            provider = "ollama"
        else:
            provider = "ollama"
            get_provider = getattr(self.config, "get_ai_provider", None)
            if callable(get_provider):
                try:
                    configured_provider = get_provider()
                except Exception:
                    configured_provider = None
                if configured_provider == "gemini":
                    provider = "gemini"
                elif configured_provider == "openrouter":
                    provider = "openrouter"
                elif configured_provider == "ollama":
                    provider = "ollama"

        scan_files: list[DirectoryScanFile] = []
        skipped_files: list[DirectoryScanSkippedFile] = []
        chunks_by_file: dict[str, tuple[DocumentChunk, ...]] = {}
        standalone_vision_jobs = 0
        for file_path in file_paths:
            if cancellation_check is not None and cancellation_check():
                raise DirectoryScanCancelledError()
            canonical_path = _canonical_path(file_path)
            try:
                stat = os.stat(canonical_path)
                document_state, chunks = _document_state_and_chunks(canonical_path)
            except UnsupportedDocumentFileError as exc:
                skipped_files.append(
                    DirectoryScanSkippedFile(
                        path=canonical_path,
                        file_type=exc.file_type,
                        reason=exc.reason,
                    )
                )
                continue
            except (OSError, ValueError, RuntimeError, ImportError) as exc:
                skipped_files.append(
                    DirectoryScanSkippedFile(
                        path=canonical_path,
                        file_type=_file_type_label(canonical_path),
                        reason=f"Could not read or parse the file: {exc}",
                    )
                )
                continue
            scan_files.append(
                DirectoryScanFile(
                    path=canonical_path,
                    document_state=document_state,
                    file_hash=_file_hash(canonical_path),
                    size=stat.st_size,
                    modified_ns=stat.st_mtime_ns,
                )
            )
            chunks_by_file[canonical_path] = chunks
            if (
                Path(canonical_path).suffix.casefold()
                in STANDALONE_IMAGE_SUFFIXES
            ):
                standalone_vision_jobs += 1

        estimate = estimate_directory_gemini_batch_cost(
            tuple(scan_file.document_state for scan_file in scan_files),
            tuple(
                chunks_by_file[scan_file.path]
                for scan_file in scan_files
            ),
            provider,
            file_paths=tuple(scan_file.path for scan_file in scan_files),
            file_hashes=tuple(scan_file.file_hash for scan_file in scan_files),
            standalone_vision_jobs=standalone_vision_jobs,
        )
        if provider in CLOUD_PROVIDERS:
            prepare_batch = getattr(
                self.modern_runtime,
                "prepare_gemini_directory_batch",
                None,
            )
            if callable(prepare_batch):
                persisted_estimate = prepare_batch(
                    tuple(scan_file.path for scan_file in scan_files)
                )
                if isinstance(persisted_estimate, DirectoryGeminiBatchEstimate):
                    estimate = persisted_estimate
        return DirectoryScanPreflight(
            files=tuple(scan_files),
            provider=provider,
            estimate=estimate,
            chunks_by_file=chunks_by_file,
            skipped_files=tuple(skipped_files),
        )

    def recommend_preflight_tags(
        self,
        preflight: DirectoryScanPreflight,
        *,
        force_refresh: bool = False,
        cost_confirmed: bool = False,
        cancellation_check: Callable[[], bool] | None = None,
    ) -> DirectoryScanResult:
        if cancellation_check is not None and cancellation_check():
            raise DirectoryScanCancelledError()

        active_provider = _runtime_provider(self.modern_runtime)
        if active_provider is None:
            get_provider = getattr(self.config, "get_ai_provider", None)
            if callable(get_provider):
                try:
                    configured_provider = get_provider()
                except Exception:
                    configured_provider = None
                if configured_provider in ("ollama", *CLOUD_PROVIDERS):
                    active_provider = configured_provider
        if active_provider not in ("ollama", *CLOUD_PROVIDERS):
            active_provider = "ollama"
        if active_provider != preflight.provider:
            raise DirectoryScanProviderChangedError(
                preflight.provider,
                active_provider,
            )

        file_decisions: dict[str, tuple[TagDecision, ...]] = {}
        skipped_files = list(preflight.skipped_files)
        for scan_file in preflight.files:
            if cancellation_check is not None and cancellation_check():
                raise DirectoryScanCancelledError()
            try:
                stat = os.stat(scan_file.path)
            except OSError as exc:
                raise DirectoryScanSourceChangedError(scan_file.path) from exc
            if (
                stat.st_size != scan_file.size
                or stat.st_mtime_ns != scan_file.modified_ns
                or _file_hash(scan_file.path) != scan_file.file_hash
            ):
                raise DirectoryScanSourceChangedError(scan_file.path)

            try:
                recommendations = self.recommend_tags_for_file(
                    scan_file.path,
                    force_refresh=force_refresh,
                    cost_confirmed=cost_confirmed,
                    document_state_override=scan_file.document_state,
                    file_hash_override=scan_file.file_hash,
                )
            except CloudCostConfirmationRequiredError:
                if preflight.provider in CLOUD_PROVIDERS and not cost_confirmed:
                    raise CloudCostConfirmationRequiredError(preflight.estimate)
                raise
            except (
                UnsupportedDocumentFileError,
                OSError,
                ValueError,
                RuntimeError,
                ImportError,
            ) as exc:
                if isinstance(exc, UnsupportedDocumentFileError):
                    skipped_files.append(
                        DirectoryScanSkippedFile(
                            path=scan_file.path,
                            file_type=exc.file_type,
                            reason=exc.reason,
                        )
                    )
                else:
                    skipped_files.append(
                        DirectoryScanSkippedFile(
                            path=scan_file.path,
                            file_type=_file_type_label(scan_file.path),
                            reason=f"Could not read or analyze the file: {exc}",
                        )
                    )
                continue
            file_decisions[scan_file.path] = recommendations.decisions
        return DirectoryScanResult(
            file_decisions=file_decisions,
            skipped_files=tuple(skipped_files),
        )

    def suggest_tags_for_file(
        self,
        file_path: str,
        *,
        force_refresh: bool = False,
    ) -> dict[str, float]:
        """
        Get AI tag suggestions for a single file.
        
        Args:
            file_path: Path to the file to analyze
            
        Returns:
            Dictionary mapping tag names to confidence scores
        """
        try:
            result = self.recommend_tags_for_file(
                file_path,
                force_refresh=force_refresh,
            )
            return {
                decision.tag: decision.confidence
                for decision in (*result.accepted, *result.review)
            }
        except CloudCostConfirmationRequiredError as exc:
            del exc
            return {}
        except Exception as e:
            print(f"Error suggesting tags for {file_path}: {str(e)}")
            return {}


def _runtime_readiness_configuration(
    runtime: Any | None,
) -> tuple[
    str,
    str,
    ModelProfile | None,
    str | None,
    str | None,
] | None:
    if runtime is None:
        return None

    snapshot = getattr(runtime, "readiness_snapshot", _MISSING_RUNTIME_VALUE)
    if snapshot is not _MISSING_RUNTIME_VALUE and snapshot is not None:
        report = getattr(snapshot, "report", None)
        if report is None or not getattr(report, "ready", False):
            return None
        snapshot_provider = getattr(snapshot, "provider", None)
        provider = _runtime_provider(runtime)
        if (
            not isinstance(snapshot_provider, str)
            or snapshot_provider.strip().casefold() != provider
        ):
            return None
        provider_generation = getattr(runtime, "provider_generation", None)
        snapshot_provider_generation = getattr(
            snapshot,
            "provider_generation",
            None,
        )
        if (
            isinstance(provider_generation, int)
            and snapshot_provider_generation != provider_generation
        ):
            return None
        selection_generation = getattr(
            runtime,
            "lmstudio_selections_generation",
            None,
        )
        snapshot_selection_generation = getattr(
            snapshot,
            "selection_generation",
            None,
        )
        if (
            isinstance(selection_generation, int)
            and snapshot_selection_generation != selection_generation
        ):
            return None
        report_selected = getattr(report, "selected_models", None)
        if report_selected is not None and not isinstance(
            report_selected,
            RequiredModels,
        ):
            return None
        candidate_profile = report.selected_profile("generation")
        decision_profile = report.selected_profile("decision")
        embedding_profile = report.selected_profile("embedding")
        if (
            candidate_profile is None
            or decision_profile is None
            or not isinstance(candidate_profile, ModelProfile)
            or not isinstance(decision_profile, ModelProfile)
        ):
            return None
        if (
            embedding_profile is not None
            and not isinstance(embedding_profile, ModelProfile)
        ):
            return None

        runtime_selected = getattr(
            runtime,
            "selected_models",
            _MISSING_RUNTIME_VALUE,
        )
        if runtime_selected is not _MISSING_RUNTIME_VALUE:
            if runtime_selected is None:
                return None
            if not isinstance(runtime_selected, RequiredModels):
                return None
            if report_selected is None:
                return None
            if runtime_selected.as_mapping() != report_selected.as_mapping():
                return None

        runtime_required = getattr(
            runtime,
            "required_models",
            _MISSING_RUNTIME_VALUE,
        )
        if runtime_required is not _MISSING_RUNTIME_VALUE:
            if runtime_required is None:
                return None
            if not isinstance(runtime_required, RequiredModels):
                return None
            if report_selected is None:
                return None
            if runtime_required.as_mapping() != report_selected.as_mapping():
                return None

        candidate_model = getattr(
            runtime,
            "candidate_model",
            _MISSING_RUNTIME_VALUE,
        )
        if candidate_model is not _MISSING_RUNTIME_VALUE:
            if (
                not isinstance(candidate_model, str)
                or not candidate_model.strip()
                or candidate_profile.model != candidate_model
            ):
                return None

        decision_model = getattr(
            runtime,
            "decision_model",
            _MISSING_RUNTIME_VALUE,
        )
        if decision_model is not _MISSING_RUNTIME_VALUE:
            if (
                not isinstance(decision_model, str)
                or not decision_model.strip()
                or decision_profile.model != decision_model
            ):
                return None

        runtime_embedding_profile = getattr(
            runtime,
            "embedding_profile",
            _MISSING_RUNTIME_VALUE,
        )
        if runtime_embedding_profile is not _MISSING_RUNTIME_VALUE:
            if runtime_embedding_profile is None:
                if embedding_profile is not None:
                    return None
            elif (
                not isinstance(runtime_embedding_profile, ModelProfile)
                or embedding_profile is None
                or runtime_embedding_profile.model != embedding_profile.model
            ):
                return None

        if report_selected is not None:
            if report_selected.generation != candidate_profile.model:
                return None
            if report_selected.decision != decision_profile.model:
                return None
            if report_selected.embedding != (
                embedding_profile.model if embedding_profile is not None else None
            ):
                return None
        for role, snapshot_profile in (
            ("generation", candidate_profile),
            ("decision", decision_profile),
            ("embedding", embedding_profile),
        ):
            if snapshot_profile is None:
                continue
            runtime_digests = _runtime_authoritative_profile_digests(
                runtime,
                role,
                snapshot_profile.model,
            )
            if runtime_digests and any(
                digest != snapshot_profile.digest
                for digest in runtime_digests
            ):
                return None
        return (
            candidate_profile.model,
            decision_profile.model,
            embedding_profile,
            candidate_profile.digest,
            decision_profile.digest,
        )

    if snapshot is not _MISSING_RUNTIME_VALUE:
        return None
    report = getattr(runtime, "readiness", None)
    candidate_model = _runtime_selected_model(runtime, "generation")
    decision_model = _runtime_selected_model(runtime, "decision")
    if candidate_model is None or decision_model is None:
        return None
    embedding_profile = _runtime_embedding_profile(runtime)
    candidate_digest = _runtime_model_digest(runtime, "generation")
    decision_digest = _runtime_model_digest(runtime, "decision")
    for role, model, selected_digest in (
        ("generation", candidate_model, candidate_digest),
        ("decision", decision_model, decision_digest),
    ):
        authoritative_profiles = _runtime_authoritative_profile_sources(
            runtime,
            role,
        )
        if not authoritative_profiles:
            continue
        authoritative_digests = []
        for profile in authoritative_profiles:
            if (
                not isinstance(profile.digest, str)
                or not profile.digest.strip()
                or profile.model != model
            ):
                return None
            authoritative_digests.append(profile.digest.strip())
        if len(set(authoritative_digests)) != 1:
            return None
        if (
            not isinstance(selected_digest, str)
            or not selected_digest.strip()
            or selected_digest.strip() != authoritative_digests[0]
        ):
            return None
    if embedding_profile is not None:
        authoritative_profiles = _runtime_authoritative_profile_sources(
            runtime,
            "embedding",
        )
        if authoritative_profiles:
            authoritative_digests = []
            for profile in authoritative_profiles:
                if (
                    not isinstance(profile.digest, str)
                    or not profile.digest.strip()
                    or profile.model != embedding_profile.model
                ):
                    return None
                authoritative_digests.append(profile.digest.strip())
            if len(set(authoritative_digests)) != 1:
                return None
            if (
                not isinstance(embedding_profile.digest, str)
                or not embedding_profile.digest.strip()
                or embedding_profile.digest.strip() != authoritative_digests[0]
            ):
                return None
    else:
        authoritative_profiles = _runtime_authoritative_profile_sources(
            runtime,
            "embedding",
        )
        if authoritative_profiles:
            return None
    return (
        candidate_model,
        decision_model,
        embedding_profile,
        candidate_digest,
        decision_digest,
    )


def _runtime_provider(runtime: Any | None) -> str | None:
    if runtime is None:
        return None
    provider = getattr(runtime, "active_provider", None)
    if isinstance(provider, str) and provider.strip():
        return provider.strip().casefold()
    provider = getattr(runtime, "provider", None)
    if isinstance(provider, str) and provider.strip():
        return provider.strip().casefold()
    report = getattr(runtime, "readiness", None)
    report_provider = getattr(report, "provider", None)
    if isinstance(report_provider, str) and report_provider.strip():
        return report_provider.strip().casefold()
    candidate_model = getattr(runtime, "candidate_model", None)
    if candidate_model == "gemini-4-hydrogen":
        return "gemini"
    return None


def _runtime_authoritative_profile_sources(
    runtime: Any | None,
    role: str,
) -> tuple[ModelProfile, ...]:
    if runtime is None:
        return ()

    profiles: list[ModelProfile] = []

    report = getattr(runtime, "readiness", _MISSING_RUNTIME_VALUE)
    if report is not _MISSING_RUNTIME_VALUE and report is not None:
        selected_profile = getattr(report, "selected_profile", None)
        if callable(selected_profile):
            try:
                profile = selected_profile(role)
            except (TypeError, ValueError):
                profile = None
            if (
                isinstance(profile, ModelProfile)
                and profile.role == role
            ):
                profiles.append(profile)

    selected_profile = getattr(runtime, "selected_profile", None)
    if callable(selected_profile):
        try:
            profile = selected_profile(role)
        except (TypeError, ValueError):
            profile = None
        if (
            isinstance(profile, ModelProfile)
            and profile.role == role
        ):
            profiles.append(profile)

    property_names = {
        "generation": ("generation_profile", "candidate_profile"),
        "decision": ("decision_profile",),
        "embedding": ("embedding_profile",),
    }.get(role, ())
    for property_name in property_names:
        profile = getattr(runtime, property_name, _MISSING_RUNTIME_VALUE)
        if isinstance(profile, ModelProfile) and profile.role == role:
            profiles.append(profile)

    return tuple(profiles)


def _runtime_authoritative_profile_digests(
    runtime: Any | None,
    role: str,
    model: str,
) -> tuple[str, ...]:
    if runtime is None:
        return ()

    digests: list[str] = []

    report = getattr(runtime, "readiness", _MISSING_RUNTIME_VALUE)
    if report is not _MISSING_RUNTIME_VALUE:
        if report is not None:
            selected_profile = getattr(report, "selected_profile", None)
            if callable(selected_profile):
                try:
                    profile = selected_profile(role)
                except (TypeError, ValueError):
                    profile = None
                if (
                    isinstance(profile, ModelProfile)
                    and profile.model == model
                    and isinstance(profile.digest, str)
                    and profile.digest.strip()
                ):
                    digests.append(profile.digest)

    selected_profile = getattr(runtime, "selected_profile", None)
    if callable(selected_profile):
        try:
            profile = selected_profile(role)
        except (TypeError, ValueError):
            profile = None
        if (
            isinstance(profile, ModelProfile)
            and profile.model == model
            and isinstance(profile.digest, str)
            and profile.digest.strip()
        ):
            digests.append(profile.digest)

    property_names = {
        "generation": ("generation_profile", "candidate_profile"),
        "decision": ("decision_profile",),
        "embedding": ("embedding_profile",),
    }.get(role, ())
    for property_name in property_names:
        profile = getattr(runtime, property_name, _MISSING_RUNTIME_VALUE)
        if (
            isinstance(profile, ModelProfile)
            and profile.model == model
            and isinstance(profile.digest, str)
            and profile.digest.strip()
        ):
            digests.append(profile.digest)

    return tuple(dict.fromkeys(digests))


def _lmstudio_embedding_role_batch(
    gateway: Any | None,
    provider: str | None,
) -> bool:
    return (
        provider == "lmstudio"
        and getattr(gateway, "provider", None) == "lmstudio"
        and callable(getattr(gateway, "role_batch", None))
    )


def _runtime_embedding_profile(runtime: Any | None) -> ModelProfile | None:
    if runtime is None:
        return None
    runtime_profile = getattr(
        runtime,
        "embedding_profile",
        _MISSING_RUNTIME_VALUE,
    )
    if _runtime_provider(runtime) == "lmstudio":
        if (
            runtime_profile is not _MISSING_RUNTIME_VALUE
            and runtime_profile is None
        ):
            return None
        report = getattr(runtime, "readiness", None)
        if report is not None:
            profile = report.selected_profile("embedding")
            if profile is not None:
                if not isinstance(profile, ModelProfile):
                    raise ValueError("The active embedding profile is invalid.")
                if profile.dimensions not in {256, 512, 768}:
                    raise ValueError(
                        "The active embedding profile does not support modern search."
                    )
                if (
                    runtime_profile is not _MISSING_RUNTIME_VALUE
                    and runtime_profile is not None
                    and isinstance(runtime_profile, ModelProfile)
                    and runtime_profile.model != profile.model
                ):
                    return None
                return profile
        if (
            runtime_profile is not _MISSING_RUNTIME_VALUE
            and runtime_profile is not None
        ):
            if not isinstance(runtime_profile, ModelProfile):
                raise ValueError("The active embedding profile is invalid.")
            if runtime_profile.dimensions not in {256, 512, 768}:
                raise ValueError(
                    "The active embedding profile does not support modern search."
                )
            return runtime_profile
        return None
    profile = getattr(
        runtime,
        "embedding_profile",
        _MISSING_RUNTIME_VALUE,
    )
    if profile is _MISSING_RUNTIME_VALUE:
        report = getattr(runtime, "readiness", None)
        if report is not None:
            profile = report.selected_profile("embedding")
        else:
            profile = None
    if profile is None:
        return None
    if not isinstance(profile, ModelProfile):
        raise ValueError("The active embedding profile is invalid.")
    if profile.dimensions not in {256, 512, 768}:
        raise ValueError(
            "The active embedding profile does not support modern search."
        )
    return profile


def _runtime_selected_model(runtime: Any | None, role: str) -> str | None:
    if runtime is None:
        return None
    if _runtime_provider(runtime) == "lmstudio":
        report = getattr(runtime, "readiness", None)
        if report is not None:
            profile = report.selected_profile(role)
            if profile is None:
                return None
            property_name = {
                "generation": "candidate_model",
                "decision": "decision_model",
            }.get(role)
            if property_name is not None:
                selected_model = getattr(
                    runtime,
                    property_name,
                    _MISSING_RUNTIME_VALUE,
                )
                if (
                    selected_model is not _MISSING_RUNTIME_VALUE
                    and selected_model is not None
                    and isinstance(selected_model, str)
                    and selected_model.strip()
                    and profile.model != selected_model
                ):
                    return None
            return profile.model
    property_name = {
        "generation": "candidate_model",
        "decision": "decision_model",
    }.get(role)
    if property_name is not None:
        model = getattr(
            runtime,
            property_name,
            _MISSING_RUNTIME_VALUE,
        )
        if model is not _MISSING_RUNTIME_VALUE:
            if model is None:
                return None
            if not isinstance(model, str) or not model.strip():
                raise ValueError(f"The active {role} model is invalid.")
            return model
    report = getattr(runtime, "readiness", None)
    if report is None:
        return None
    profile = report.selected_profile(role)
    return profile.model if profile is not None else None


def _runtime_model_digest(runtime: Any | None, role: str) -> str | None:
    if runtime is None:
        return None
    if _runtime_provider(runtime) == "lmstudio":
        report = getattr(runtime, "readiness", None)
        if report is None:
            return None
        profile = report.selected_profile(role)
        if profile is None:
            return None
        if not isinstance(profile, ModelProfile):
            raise ValueError(f"The active {role} profile is invalid.")
        model_property_name = {
            "generation": "candidate_model",
            "decision": "decision_model",
        }.get(role)
        if model_property_name is not None:
            selected_model = getattr(
                runtime,
                model_property_name,
                _MISSING_RUNTIME_VALUE,
            )
            if (
                selected_model is not _MISSING_RUNTIME_VALUE
                and selected_model is not None
                and isinstance(selected_model, str)
                and selected_model.strip()
                and profile.model != selected_model
            ):
                return None
        return profile.digest
    model_property_name = {
        "generation": "candidate_model",
        "decision": "decision_model",
    }.get(role)
    selected_model: str | None = None
    if model_property_name is not None:
        selected_model = getattr(
            runtime,
            model_property_name,
            _MISSING_RUNTIME_VALUE,
        )
        if selected_model is _MISSING_RUNTIME_VALUE:
            selected_model = None
        elif selected_model is None:
            return None
        elif not isinstance(selected_model, str) or not selected_model.strip():
            raise ValueError(f"The active {role} model is invalid.")
    property_name = {
        "generation": "generation_profile",
        "decision": "decision_profile",
    }.get(role)
    if property_name is not None:
        profile = getattr(
            runtime,
            property_name,
            _MISSING_RUNTIME_VALUE,
        )
        if profile is not _MISSING_RUNTIME_VALUE:
            if profile is None:
                return None
            if not isinstance(profile, ModelProfile):
                raise ValueError(f"The active {role} profile is invalid.")
            if (
                selected_model is not None
                and profile.model != selected_model
            ):
                return None
            return profile.digest
    selected_profile = getattr(runtime, "selected_profile", None)
    if callable(selected_profile):
        try:
            profile = selected_profile(role)
        except (TypeError, ValueError):
            profile = None
        if profile is not None:
            if not isinstance(profile, ModelProfile):
                raise ValueError(f"The active {role} profile is invalid.")
            if (
                selected_model is not None
                and profile.model != selected_model
            ):
                return None
            return profile.digest
    report = getattr(runtime, "readiness", None)
    if report is None:
        return None
    profile = report.selected_profile(role)
    return profile.digest if profile is not None else None


def _runtime_selection_error(runtime: Any) -> str:
    provider = _runtime_provider(runtime)
    cloud_label = _CLOUD_PROVIDER_LABELS.get(provider)
    report = getattr(runtime, "readiness", None)
    if report is None:
        reason = getattr(runtime, "unavailable_reason", None)
        if isinstance(reason, str) and reason.strip():
            if cloud_label is not None:
                return f"{cloud_label} readiness is unavailable: {reason}"
            return f"Modern runtime model selection is incomplete: {reason}"
        if cloud_label is not None:
            return (
                f"{cloud_label} readiness is unavailable: "
                f"{cloud_label} readiness has not completed."
            )
        return "Modern runtime model selection is incomplete."

    if cloud_label is not None:
        cloud = getattr(report, provider, None)
        if cloud is not None and getattr(cloud, "missing_key", False):
            return (
                f"{cloud_label} readiness is unavailable: "
                f"{cloud_label} API key is not configured."
            )
        reasons = list(getattr(report, "errors", ()) or ())
        reasons.extend(getattr(report, "instructions", ()) or ())
        if cloud is not None:
            reasons.extend(getattr(cloud, "errors", ()) or ())
        for reason in reasons:
            if isinstance(reason, str) and reason.strip():
                return f"{cloud_label} readiness is unavailable: {reason}"
        return (
            f"{cloud_label} readiness is unavailable: "
            f"{cloud_label} model selection is incomplete."
        )

    reasons = list(getattr(report, "errors", ()) or ())
    reasons.extend(getattr(report, "instructions", ()) or ())
    for reason in reasons:
        if isinstance(reason, str) and reason.strip():
            return f"Modern runtime model selection is incomplete: {reason}"
    return "Modern runtime model selection is incomplete."


class _LegacyTagRecommendationCache:
    """Persistent recommendation cache for the legacy desktop database."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def lookup(
        self,
        file_hash: str,
        *,
        file_id: int | None = None,
        file_path: str | None = None,
        document_state_digest: str | None = None,
        extraction_version: str | None = None,
        candidate_model_digest: str | None = None,
        decision_model_digest: str | None = None,
        embedding_model_digest: str | None = None,
        candidate_set_digest: str | None = None,
        max_candidates: int | None = None,
        confirmation_threshold: float | None = None,
        model_digest: str | None = None,
    ) -> CachedTagRecommendations | None:
        del file_id
        query = self._session.query(LegacySuggestionCache).filter_by(
            file_hash=file_hash
        )
        if file_path is not None:
            query = query.filter_by(file_path=file_path)
        row = query.first()
        if row is None or not isinstance(row.suggestions, dict):
            return None
        try:
            stored = CachedTagRecommendations.model_validate(row.suggestions)
        except (TypeError, ValueError):
            return None
        selected_candidate = candidate_model_digest or model_digest
        selected_decision = decision_model_digest or model_digest
        expected = (
            (file_path, stored.file_path),
            (document_state_digest, stored.document_state_digest),
            (extraction_version, stored.extraction_version),
            (selected_candidate, stored.effective_candidate_model_digest),
            (selected_decision, stored.effective_decision_model_digest),
            (embedding_model_digest, stored.embedding_model_digest),
            (candidate_set_digest, stored.candidate_set_digest),
            (max_candidates, stored.max_candidates),
            (confirmation_threshold, stored.confirmation_threshold),
        )
        if any(
            requested is not None and requested != actual
            for requested, actual in expected
        ):
            return None
        return stored

    def store(self, stored: CachedTagRecommendations) -> None:
        if not stored.file_path:
            raise ValueError("Persistent legacy cache entries require a file path.")
        row = (
            self._session.query(LegacySuggestionCache)
            .filter_by(file_path=stored.file_path)
            .first()
        )
        if row is None:
            row = LegacySuggestionCache(file_path=stored.file_path)
            self._session.add(row)
        setattr(row, "file_hash", stored.file_hash)
        setattr(row, "timestamp", stored.cached_at.replace(tzinfo=None))
        setattr(
            row,
            "suggestions",
            stored.model_dump(mode="json", exclude_none=True),
        )
        setattr(row, "provider", "ollama-tag-recommendations")
        self._session.flush()


def _file_hash(file_path: str) -> str:
    digest = sha256()
    with open(file_path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
        
# Rest of the file remains unchanged
class TagExplanationDialog(QDialog):
    """Dialog to display explanations for tag suggestions."""
    def __init__(self, tag_name, confidence, explanation, parent=None):
        super().__init__(parent)
        self.tag_name = tag_name
        self.confidence = confidence
        self.explanation = explanation
        self.initUI()
        
    def initUI(self):
        self.setWindowTitle(f'Tag Explanation: {self.tag_name}')
        self.setModal(True)
        layout = QVBoxLayout(self)
        
        # Tag name and confidence
        header_layout = QHBoxLayout()
        tag_label = QLabel(f"<b>Tag:</b> {self.tag_name}")
        confidence_label = QLabel(f"<b>Confidence:</b> {self.confidence:.2f}")
        header_layout.addWidget(tag_label)
        header_layout.addWidget(confidence_label)
        layout.addLayout(header_layout)
        
        # Explanation text
        explanation_label = QLabel("<b>Explanation:</b>")
        layout.addWidget(explanation_label)
        
        explanation_text = QTextEdit()
        explanation_text.setReadOnly(True)
        explanation_text.setPlainText(self.explanation)
        explanation_text.setMinimumHeight(200)
        layout.addWidget(explanation_text)
        
        # Close button
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        layout.addWidget(close_btn, alignment=Qt.AlignRight)
        
        # Set dialog size
        self.setMinimumWidth(400)
        self.resize(500, 300)

class ConfidenceWidget(QWidget):
    # Signal emitted when widget is clicked
    clicked = Signal(str, float)
    
    def __init__(self, tag: str, confidence: float, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        
        # Tag label
        label = QLabel(tag)
        label.setMinimumWidth(100)
        layout.addWidget(label)
        
        # Progress bar for confidence
        progress = QProgressBar()
        progress.setMinimum(0)
        progress.setMaximum(100)
        progress.setValue(int(confidence * 100))
        progress.setFormat(f"{confidence:.2f}")
        progress.setTextVisible(True)
        progress.setMinimumWidth(100)
        
        # Set color based on confidence
        style = f"""
            QProgressBar {{
                text-align: center;
                border: 1px solid gray;
                border-radius: 2px;
                background: white;
            }}
            QProgressBar::chunk {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 {'red' if confidence < 0.5 else 'yellow'},
                    stop:1 {'yellow' if confidence < 0.5 else 'green'});
            }}
        """
        progress.setStyleSheet(style)
        layout.addWidget(progress)
        
        # Store the original tag name and confidence for later use
        self.tag_name = tag
        self.confidence = confidence
        self.progress_bar = progress
        
        # Only make the progress bar use hand cursor to indicate it's clickable
        self.progress_bar.setCursor(Qt.PointingHandCursor)  # type: ignore[attr-defined]
        
        # Add tooltip only to the progress bar
        self.progress_bar.setToolTip(f"Click for explanation of {tag} tag")
        
        # Install event filter on progress bar to catch clicks
        self.progress_bar.installEventFilter(self)
        
    def eventFilter(self, obj, event):
        """Filter events to capture clicks on the progress bar."""
        if obj == self.progress_bar and event.type() == QEvent.Type.MouseButtonPress and event.button() == Qt.LeftButton:
            self.clicked.emit(self.tag_name, self.confidence)
            return True
        return super().eventFilter(obj, event)
        
    def mousePressEvent(self, event):
        """Handle mouse click events but don't trigger explanation."""
        # No longer emit signal for the whole widget
        super().mousePressEvent(event)

_ACTIVE_TAG_ANALYSIS_WORKERS: set["TagAnalysisWorker"] = set()


class TagAnalysisWorker(QThread):
    """Runs tag analysis off the UI thread so the dialog stays responsive."""

    result_ready = Signal(object, bool)
    failure = Signal(object, bool)

    def __init__(
        self,
        tag_suggester: TagSuggester,
        file_path: str,
        *,
        force_refresh: bool,
        cost_confirmed: bool,
    ) -> None:
        super().__init__()
        self.tag_suggester = tag_suggester
        self.file_path = file_path
        self.force_refresh = force_refresh
        self.cost_confirmed = cost_confirmed

    def run(self) -> None:
        try:
            result = self.tag_suggester.recommend_tags_for_file(
                self.file_path,
                force_refresh=self.force_refresh,
                cost_confirmed=self.cost_confirmed,
            )
        except CloudCostConfirmationRequiredError as exc:
            self.failure.emit(exc, self.force_refresh)
            return
        except Exception as exc:
            logger.exception(
                "Tag analysis failed for file=%s force_refresh=%s",
                self.file_path,
                self.force_refresh,
            )
            self.failure.emit(exc, self.force_refresh)
            return
        self.result_ready.emit(result, self.force_refresh)


class TagSuggestionDialog(QDialog):
    def __init__(
        self,
        config: TagSuggestionConfig,
        db_session: Session,
        file_path: str,
        parent=None,
        *,
        modern_runtime: Any | None = None,
    ):
        super().__init__(parent)
        self.config = config
        self.db_session = db_session
        self.file_path = file_path
        self.using_cache = False
        self.explanation_text = ""
        self.tag_explanations: dict[str, str] = {}
        self.modern_runtime = modern_runtime
        self.tag_suggester = TagSuggester(
            config,
            db_session,
            modern_runtime=modern_runtime,
        )
        self._analysis_worker: TagAnalysisWorker | None = None
        self.initUI()
        self.analyze_file()
        
    def initUI(self):
        self.setWindowTitle('AI Tag Suggestions')
        self.setModal(True)
        layout = QVBoxLayout(self)
        
        # File info
        self.file_label = QLabel(f"Selected file: {self.file_path}")
        self.file_label.setWordWrap(True)
        layout.addWidget(self.file_label)
        
        # Progress section
        progress_layout = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimum(0)
        self.progress_bar.setMaximum(100)
        self.progress_bar.setTextVisible(True)
        
        self.status_label = QLabel("Ready")
        progress_layout.addWidget(self.status_label, stretch=1)
        progress_layout.addWidget(self.progress_bar)
        layout.addLayout(progress_layout)
        
        # Cache status
        self.cache_label = QLabel("")
        layout.addWidget(self.cache_label)
        
        # Create split views for existing and new tags
        tag_layout = QHBoxLayout()
        
        # Existing tags section
        existing_section = QVBoxLayout()
        existing_label = QLabel("Suggested Existing Tags:")
        existing_section.addWidget(existing_label)
        
        self.existing_list = QListWidget()
        self.existing_list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        existing_section.addWidget(self.existing_list)
        
        # New tags section
        new_section = QVBoxLayout()
        new_label = QLabel("Suggested New Tags:")
        new_section.addWidget(new_label)
        
        self.new_list = QListWidget()
        self.new_list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        new_section.addWidget(self.new_list)
        
        # Add sections to tag layout
        tag_layout.addLayout(existing_section)
        tag_layout.addLayout(new_section)
        layout.addLayout(tag_layout)
        
        # Info label about clicking for explanations
        info_label = QLabel("Click on any tag confidence bar for an explanation of why it was suggested")
        info_label.setStyleSheet("color: blue; font-style: italic;")
        layout.addWidget(info_label)
        
        # Buttons
        button_layout = QHBoxLayout()
        
        apply_btn = QPushButton("Apply Selected Tags")
        apply_btn.clicked.connect(self.apply_tags)
        
        retry_btn = QPushButton("Force Refresh")
        retry_btn.clicked.connect(lambda: self.analyze_file(force_refresh=True))
        
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.reject)
        
        self.apply_btn = apply_btn
        self.retry_btn = retry_btn
        button_layout.addWidget(apply_btn)
        button_layout.addWidget(retry_btn)
        button_layout.addWidget(close_btn)
        layout.addLayout(button_layout)
        
        # Set minimum dialog size
        self.setMinimumWidth(600)
        self.setMinimumHeight(400)
        
    def _add_tag_item(self, tag: str, confidence: float, list_widget: QListWidget):
        """Add a tag item with confidence widget to a list widget."""
        item = QListWidgetItem()
        item.setSizeHint(QSize(0, 40))  # Set appropriate height for the widget
        
        confidence_widget = ConfidenceWidget(tag, confidence)
        confidence_widget.clicked.connect(self.show_tag_explanation)
        
        # Store the widget reference to prevent garbage collection
        item.setData(Qt.UserRole, confidence_widget)  # type: ignore[attr-defined]
        
        list_widget.addItem(item)
        list_widget.setItemWidget(item, confidence_widget)
        
    def _update_progress(self, status: str, progress: int):
        """Update progress bar and status label."""
        self.status_label.setText(status)
        self.progress_bar.setValue(progress)
        QApplication.processEvents()  # Ensure UI updates
    
    def show_tag_explanation(self, tag_name: str, confidence: float):
        """Show explanation dialog for the selected tag."""
        # Get the general explanation
        explanation = self.tag_explanations.get(tag_name, self.explanation_text)
        
        # Show the explanation dialog
        dialog = TagExplanationDialog(tag_name, confidence, explanation, self)
        dialog.exec()
        
    @property
    def analysis_running(self) -> bool:
        return self._analysis_worker is not None

    def _set_analysis_running(self, running: bool) -> None:
        self.apply_btn.setEnabled(not running)
        self.retry_btn.setEnabled(not running)
        self.progress_bar.setRange(0, 0 if running else 100)

    def analyze_file(
        self,
        force_refresh: bool = False,
        *,
        cost_confirmed: bool = False,
    ) -> None:
        """Start tag analysis on a worker thread; results arrive via signals."""
        if self._analysis_worker is not None:
            return
        self.status_label.setText(
            "Refreshing local tag decisions" if force_refresh else "Requesting tag decisions"
        )
        worker = TagAnalysisWorker(
            self.tag_suggester,
            self.file_path,
            force_refresh=force_refresh,
            cost_confirmed=cost_confirmed,
        )
        # Keeps a running thread referenced if the dialog is closed mid-analysis.
        _ACTIVE_TAG_ANALYSIS_WORKERS.add(worker)
        worker.finished.connect(
            lambda worker=worker: _ACTIVE_TAG_ANALYSIS_WORKERS.discard(worker)
        )
        worker.result_ready.connect(self._on_analysis_result)
        worker.failure.connect(self._on_analysis_failure)
        self._analysis_worker = worker
        self._set_analysis_running(True)
        worker.start()

    def _on_analysis_result(
        self,
        result: CachedTagRecommendations,
        force_refresh: bool,
    ) -> None:
        self._analysis_worker = None
        self._set_analysis_running(False)
        try:
            self.explanation_text = (
                "Suggestions are based on typed local System One decisions. "
                "Review confidence before applying a tag."
            )
            self.existing_list.clear()
            self.new_list.clear()
            for decision in result.accepted + result.review:
                existing_tag = _resolve_existing_tag(
                    self.db_session,
                    decision.tag,
                )
                if existing_tag is not None:
                    tag_name = existing_tag.name
                    target = self.existing_list
                else:
                    tag_name = decision.tag
                    target = self.new_list if decision.is_new else self.existing_list
                self._add_tag_item(
                    tag_name,
                    decision.confidence,
                    target,
                )
                if decision.rationale:
                    self.tag_explanations[tag_name] = decision.rationale
            if result.served_from_cache:
                cache_text = "Cache hit: loaded from persistent cache"
            else:
                cache_text = "Cache miss: computed fresh" + (
                    " (force refresh)" if force_refresh else ""
                )
            self.cache_label.setText(cache_text)
            self.cache_label.setStyleSheet("color: green;")
        except Exception as exc:
            logger.exception(
                "Tag analysis failed for file=%s force_refresh=%s",
                self.file_path,
                force_refresh,
            )
            self._show_analysis_error(exc)
            return
        self._update_progress("Ready", 100)

    def _on_analysis_failure(self, exc: Exception, force_refresh: bool) -> None:
        self._analysis_worker = None
        self._set_analysis_running(False)
        if isinstance(exc, CloudCostConfirmationRequiredError):
            dialog = CloudCostConfirmationDialog(exc.estimate, self)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self.analyze_file(
                    force_refresh=force_refresh,
                    cost_confirmed=True,
                )
            else:
                self._update_progress("Cost confirmation cancelled", 0)
            return
        self._show_analysis_error(exc)

    def _show_analysis_error(self, exc: Exception) -> None:
        self._update_progress("Error", 0)
        QMessageBox.warning(self, "Error", f"Failed to analyze file: {str(exc)}")
            
    def apply_tags(self):
        """Apply the selected tags to the file."""
        try:
            # Get selected tags from both lists using the stored widgets
            selected_existing = [
                self.existing_list.itemWidget(item).tag_name
                for item in self.existing_list.selectedItems()
            ]
            selected_new = [
                self.new_list.itemWidget(item).tag_name
                for item in self.new_list.selectedItems()
            ]
            
            if not (selected_existing or selected_new):
                QMessageBox.information(self, "Info", "Please select some tags to apply")
                return
            
            # Get or create file record
            canonical_path = _canonical_path(self.file_path)
            file_obj = (
                self.db_session.query(File)
                .filter_by(canonical_path=canonical_path)
                .first()
            )
            if not file_obj:
                file_obj = File(
                    canonical_path=canonical_path,
                    indexing_state="not_indexed",
                )
                self.db_session.add(file_obj)
            
            # Add existing tags
            existing_tag_names = {tag.name for tag in _modern_file_tags(file_obj)}
            for tag_name in selected_existing:
                tag = _resolve_existing_tag(self.db_session, tag_name)
                if tag and tag.name not in existing_tag_names:
                    if hasattr(tag, "id") and getattr(tag, "id", None) is not None:
                        file_obj.tags.append(FileTag(file=file_obj, tag=tag))
                    else:
                        file_obj.tags.append(tag)
                    existing_tag_names.add(tag.name)
            
            # Create and add new tags with random colors
            for tag_name in selected_new:
                tag = _resolve_existing_tag(self.db_session, tag_name)
                if not tag:
                    # Generate random color with good saturation and brightness
                    hue = random.randint(0, 359)
                    saturation = random.randint(128, 255)  # Medium to high saturation
                    value = random.randint(180, 255)  # Medium to high brightness
                    random_color = QColor.fromHsv(hue, saturation, value).name()
                    tag = Tag(name=tag_name, color=random_color)
                    self.db_session.add(tag)
                    self.db_session.flush()
                if tag.name not in existing_tag_names:
                    if hasattr(tag, "id") and getattr(tag, "id", None) is not None:
                        file_obj.tags.append(FileTag(file=file_obj, tag=tag))
                    else:
                        file_obj.tags.append(tag)
                    existing_tag_names.add(tag.name)
            
            # Commit changes to the database
            self.db_session.commit()
            runtime = getattr(self, "modern_runtime", None)
            if runtime is not None:
                try:
                    runtime.sync_file(
                        self.file_path,
                        [
                            (tag.name, tag.color)
                            for tag in _modern_file_tags(file_obj)
                        ],
                    )
                except Exception:
                    pass
            parent = self.parent()
            if parent is not None and hasattr(parent, "_index_modern_file"):
                parent._index_modern_file(self.file_path)

            self.accept()
            
        except Exception as e:
            self.db_session.rollback()
            QMessageBox.warning(self, "Error", f"Failed to apply tags: {str(e)}")