import asyncio
from collections.abc import Awaitable, Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass, fields as dataclass_fields, replace
from decimal import Decimal
from hashlib import sha256
import inspect
import logging
from pathlib import Path
from typing import Any, TypeVar, cast
from uuid import uuid4

from ..cost_estimator import (
    CloudCostEstimate,
    DirectoryGeminiBatchEstimate,
    compute_directory_batch_source_digest,
    estimate_directory_gemini_batch_cost,
    estimate_cloud_cost,
)
from ..domain.contracts import ModelProfile
from ..domain.errors import (
    EmbeddingContextRejectedError,
    IndexTransactionError,
    ModelIncompatibleError,
    OpenRouterAccessDeniedError,
    OpenRouterInsufficientCreditsError,
    OpenRouterRateLimitError,
)
from ..extraction.docling_adapter import (
    ExtractedDocument,
    STANDALONE_IMAGE_SUFFIXES,
)
from ..persistence.models import GeminiDirectoryBatchApproval
from ..provider_ids import CLOUD_PROVIDERS, LOCAL_PROVIDERS
from .chunker import DocumentChunk, chunk_document
from .embedder import EmbeddedChunk, EmbeddingBatchResult, embed_document_chunks
from .repository import IndexingRepository, JobCheckpoint, JobState

CancellationCheck = Callable[[], bool]
T = TypeVar("T")
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GeminiDirectoryBatchEstimate(DirectoryGeminiBatchEstimate):
    batch_id: str = ""


class _IndexingCancelled(Exception):
    pass


@dataclass(frozen=True)
class IndexingResult:
    job_id: int
    status: str
    file_path: str
    revision: int | None
    total_count: int
    processed_count: int
    failed_count: int
    retry_count: int
    failure: dict[str, Any] | None = None

    @classmethod
    def from_state(cls, state: JobState) -> "IndexingResult":
        return cls(
            job_id=state.id,
            status=state.status,
            file_path=state.file_path,
            revision=state.revision,
            total_count=state.total_count,
            processed_count=state.processed_count,
            failed_count=state.failed_count,
            retry_count=state.retry_count,
            failure=state.failure,
        )


class IndexingService:
    def __init__(
        self,
        repository: IndexingRepository,
        extractor: Any,
        embedding_gateway: Any | None = None,
        embedding_profile: ModelProfile | None = None,
        *,
        embedder: Any | None = None,
        profile: ModelProfile | None = None,
        extraction_version: str = "docling-v1",
        index_version: str | None = None,
        chunker: Callable[..., Sequence[DocumentChunk]] = chunk_document,
        recover_on_startup: bool = True,
        cloud_provider: str = "ollama",
    ) -> None:
        selected_profile = embedding_profile or profile
        if selected_profile is None:
            raise ValueError("An embedding profile is required.")
        if embedding_gateway is None and embedder is None:
            raise ValueError("An embedding gateway or embedder is required.")
        if selected_profile.dimensions not in {256, 512, 768}:
            raise ValueError("The embedding profile must use 256, 512, or 768 dimensions.")
        if cloud_provider not in (*LOCAL_PROVIDERS, *CLOUD_PROVIDERS):
            raise ValueError(
                "Cloud provider must be 'ollama', 'lmstudio', 'gemini', or 'openrouter'."
            )
        self._repository = repository
        self._extractor = extractor
        self._embedding_gateway = embedding_gateway
        self._embedder = embedder
        self._profile = selected_profile
        self._cloud_provider = cloud_provider
        self._extraction_version = extraction_version
        selected_index_version = index_version or selected_profile.default_index_version
        if selected_index_version is None:
            raise ValueError("The embedding profile must have dimensions.")
        self._index_version = selected_index_version
        self._chunker = chunker
        self._prepared_gemini_batches: dict[
            str,
            GeminiDirectoryBatchApproval,
        ] = {}
        if recover_on_startup:
            self.recover_abandoned()

    @property
    def repository(self) -> IndexingRepository:
        return self._repository

    def queue(
        self,
        file_path: str | Path,
        *,
        batch_id: str | None = None,
    ) -> int:
        return self._repository.queue(file_path, batch_id=batch_id)

    def queue_many(
        self,
        file_paths: Iterable[str | Path],
        *,
        batch_id: str | None = None,
    ) -> tuple[int, ...]:
        return self._repository.queue_many(file_paths, batch_id=batch_id)

    def prepare_gemini_directory_batch(
        self,
        file_paths: Iterable[str | Path],
    ) -> GeminiDirectoryBatchEstimate:
        if self._cloud_provider not in CLOUD_PROVIDERS:
            raise ValueError("Directory batch preparation requires a cloud provider.")

        canonical_paths = tuple(
            sorted(
                {
                    str(Path(file_path).expanduser().resolve())
                    for file_path in file_paths
                }
            )
        )
        prior_approvals = (
            self._repository.list_gemini_directory_batch_approvals()
        )
        document_states: list[str] = []
        chunks_by_file: list[tuple[DocumentChunk, ...]] = []
        file_hashes: list[str] = []
        standalone_vision_jobs = 0

        for canonical_path in canonical_paths:
            extracted = self._extract(canonical_path)
            if not isinstance(extracted, ExtractedDocument):
                raise IndexTransactionError(
                    "The extractor did not return an extracted document."
                )
            if extracted.status == "failed":
                raise IndexTransactionError(
                    "Document extraction failed during batch preflight."
                )
            document_state = extracted.full_markdown
            if not document_state:
                document_state = "\n\n".join(
                    page.markdown
                    for page in extracted.pages
                    if page.markdown
                )
            chunks = tuple(
                self._chunker(extracted.pages)
            )
            _, _, file_hash = self._source_signature(canonical_path)
            document_states.append(document_state)
            chunks_by_file.append(chunks)
            file_hashes.append(file_hash)
            if (
                Path(canonical_path).suffix.casefold()
                in STANDALONE_IMAGE_SUFFIXES
            ):
                standalone_vision_jobs += 1

        batch_id = uuid4().hex
        base_estimate = estimate_directory_gemini_batch_cost(
            tuple(document_states),
            tuple(chunks_by_file),
            self._cloud_provider,
            file_paths=canonical_paths,
            file_hashes=tuple(file_hashes),
            index_identity=self._index_version,
            standalone_vision_jobs=standalone_vision_jobs,
        )
        estimate_values = {
            field.name: getattr(base_estimate, field.name)
            for field in dataclass_fields(base_estimate)
        }
        estimate = GeminiDirectoryBatchEstimate(
            batch_id=batch_id,
            **estimate_values,
        )
        approval = self._repository.create_gemini_directory_batch_approval(
            batch_id,
            provider=self._cloud_provider,
            model_digest=self._profile.digest,
            index_version=self._index_version,
            source_digest=estimate.approved_source_digest,
            file_count=estimate.file_count,
            pricing_version=estimate.pricing_version,
            estimate_usd_expected=estimate.estimated_usd_expected,
            estimate_usd_minimum=estimate.estimated_usd_minimum,
            estimate_usd_maximum=estimate.estimated_usd_maximum,
            embedding_tokens=estimate.embedding_tokens,
            candidate_input_tokens=estimate.candidate_input_tokens,
            decision_input_tokens=estimate.decision_input_tokens,
            expected_output_tokens=estimate.expected_output_tokens,
            chunk_count=estimate.chunk_count,
            vision_input_tokens=estimate.vision_input_tokens,
            vision_output_tokens=estimate.vision_output_tokens,
            approved=False,
            file_paths=canonical_paths,
        )
        self._prepared_gemini_batches[batch_id] = approval
        new_file_set = set(canonical_paths)
        for prior in prior_approvals:
            if prior.batch_id == batch_id:
                continue
            prior_file_set = {
                str(Path(path).expanduser().resolve())
                for path in prior.file_paths
            }
            if prior_file_set and prior_file_set != new_file_set:
                overlap = prior_file_set & new_file_set
                if overlap:
                    self._repository.set_gemini_directory_batch_approval(
                        prior.batch_id,
                        approved=False,
                    )
        return estimate

    def approve_gemini_directory_batch(self, batch_id: str) -> bool:
        approval = self._repository.load_gemini_directory_batch_approval(batch_id)
        if approval is None:
            approval = self._prepared_gemini_batches.get(batch_id)
        if approval is None:
            return False
        if (
            self._cloud_provider not in CLOUD_PROVIDERS
            or approval.provider != self._cloud_provider
        ):
            return False
        if approval.model_digest != self._profile.digest:
            return False
        if approval.index_version != self._index_version:
            return False
        if not approval.file_paths:
            return False
        if self._batch_has_cancelled_job(approval.file_paths):
            return False
        if not self._batch_source_digest_is_current(approval):
            return False
        if not self._batch_estimate_is_current(approval):
            return False
        updated = self._repository.set_gemini_directory_batch_approval(
            batch_id,
            approved=True,
        )
        if updated is None:
            return False
        self._prepared_gemini_batches[batch_id] = updated
        return True

    def batch_approval_is_valid(self, job_id: int) -> bool:
        if self._cloud_provider not in CLOUD_PROVIDERS:
            return False
        if self._repository.cancellation_requested(job_id):
            return False
        try:
            state = self._repository.state(job_id)
        except IndexTransactionError:
            return False
        canonical_job_path = str(Path(state.file_path).expanduser().resolve())
        approval = self._batch_approval_for_job(job_id)
        if approval is None:
            return False
        if not approval.approved or approval.provider != self._cloud_provider:
            return False
        canonical_approval_paths = {
            str(Path(path).expanduser().resolve())
            for path in approval.file_paths
        }
        if canonical_job_path not in canonical_approval_paths:
            return False
        if approval.model_digest != self._profile.digest:
            return False
        if approval.index_version != self._index_version:
            return False
        if self._batch_has_cancelled_job(approval.file_paths):
            return False
        if not self._batch_source_digest_is_current(approval):
            return False
        return self._batch_estimate_is_current(approval)

    def _batch_approval_for_job(
        self,
        job_id: int,
    ) -> GeminiDirectoryBatchApproval | None:
        try:
            state = self._repository.state(job_id)
        except IndexTransactionError:
            return None
        canonical_job_path = str(Path(state.file_path).expanduser().resolve())

        if state.batch_id:
            approval = self._repository.load_gemini_directory_batch_approval(
                state.batch_id
            )
            if approval is not None:
                canonical_approval_paths = {
                    str(Path(path).expanduser().resolve())
                    for path in approval.file_paths
                }
                if canonical_job_path in canonical_approval_paths:
                    return approval
                return None
            approval = self._prepared_gemini_batches.get(state.batch_id)
            if approval is not None:
                canonical_approval_paths = {
                    str(Path(path).expanduser().resolve())
                    for path in approval.file_paths
                }
                if canonical_job_path in canonical_approval_paths:
                    return approval
            return None
        return None

    def cloud_cost_estimate(self, job_id: int) -> CloudCostEstimate | None:
        if self._cloud_provider not in CLOUD_PROVIDERS:
            return None
        approval = self._batch_approval_for_job(job_id)
        if approval is not None:
            canonical_paths = tuple(
                sorted(
                    {
                        str(Path(path).expanduser().resolve())
                        for path in approval.file_paths
                    }
                )
            )
            document_states: list[str] = []
            chunks_by_file: list[tuple[DocumentChunk, ...]] = []
            file_hashes: list[str] = []
            standalone_vision_jobs = 0
            try:
                for canonical_path in canonical_paths:
                    extracted = self._extract(canonical_path)
                    if not isinstance(extracted, ExtractedDocument):
                        return None
                    if extracted.status == "failed":
                        return None
                    document_state = extracted.full_markdown
                    if not document_state:
                        document_state = "\n\n".join(
                            page.markdown
                            for page in extracted.pages
                            if page.markdown
                        )
                    chunks = tuple(self._chunker(extracted.pages))
                    _, _, file_hash = self._source_signature(canonical_path)
                    document_states.append(document_state)
                    chunks_by_file.append(chunks)
                    file_hashes.append(file_hash)
                    if (
                        Path(canonical_path).suffix.casefold()
                        in STANDALONE_IMAGE_SUFFIXES
                    ):
                        standalone_vision_jobs += 1
            except (
                OSError,
                IndexTransactionError,
                ValueError,
                RuntimeError,
                ImportError,
            ):
                return None
            estimate = estimate_directory_gemini_batch_cost(
                tuple(document_states),
                tuple(chunks_by_file),
                self._cloud_provider,
                file_paths=canonical_paths,
                file_hashes=tuple(file_hashes),
                index_identity=self._index_version,
                standalone_vision_jobs=standalone_vision_jobs,
            )
            estimate_values = {
                field.name: getattr(estimate, field.name)
                for field in dataclass_fields(estimate)
            }
            return GeminiDirectoryBatchEstimate(
                batch_id=approval.batch_id,
                **estimate_values,
            )
        checkpoint = self._repository.load_checkpoint(job_id)
        if checkpoint is None:
            return None
        document_state = checkpoint.extracted.full_markdown
        if not document_state:
            document_state = "\n\n".join(
                page.markdown
                for page in checkpoint.extracted.pages
                if page.markdown
            )
        if not document_state:
            return None
        include_vision = (
            Path(checkpoint.extracted.file_path).suffix.casefold()
            in STANDALONE_IMAGE_SUFFIXES
        )
        return estimate_cloud_cost(
            checkpoint.chunks,
            document_state,
            provider=self._cloud_provider,
            include_vision=include_vision,
        )

    def confirm_cloud_cost(self, job_id: int) -> bool:
        batch_approval = self._batch_approval_for_job(job_id)
        if batch_approval is not None:
            return self.approve_gemini_directory_batch(batch_approval.batch_id)
        try:
            state = self._repository.begin(job_id)
        except IndexTransactionError:
            return False
        lease_token = state.lease_token
        if lease_token is None:
            return False
        confirmed = self._repository.confirm_cloud_cost(
            job_id,
            lease_token=lease_token,
            model_digest=self._profile.digest,
            index_version=self._index_version,
        )
        if confirmed:
            source = Path(state.file_path)
            confirm_vision = getattr(
                self._extractor,
                "confirm_gemini_vision",
                None,
            )
            if (
                callable(confirm_vision)
                and source.suffix.casefold() in STANDALONE_IMAGE_SUFFIXES
            ):
                confirm_vision()
                vision_lease: str | None = None
                try:
                    vision_state = self._repository.begin(job_id)
                    vision_lease = vision_state.lease_token
                    if vision_lease is None:
                        return True
                    extracted = self._extract(str(source))
                    if not isinstance(extracted, ExtractedDocument):
                        return True
                    chunks = list(self._chunker(extracted.pages))
                    source_size, source_mtime_ns, source_hash = (
                        self._source_signature(str(source))
                    )
                    self._repository.checkpoint(
                        job_id,
                        lease_token=vision_lease,
                        processed_count=0,
                        total_count=len(chunks),
                        extracted=extracted,
                        chunks=chunks,
                        extraction_version=self._extraction_version,
                        model_digest=self._profile.digest,
                        index_version=self._index_version,
                        dimensions=self._profile.dimensions,
                        source_size=source_size,
                        source_mtime_ns=source_mtime_ns,
                        source_hash=source_hash,
                        cloud_confirmed=True,
                        confirmed_model_digest=self._profile.digest,
                        confirmed_index_version=self._index_version,
                    )
                    self._repository.pause(job_id, lease_token=vision_lease)
                except (OSError, IndexTransactionError, ValueError):
                    if vision_lease is not None:
                        try:
                            self._repository.pause(job_id, lease_token=vision_lease)
                        except IndexTransactionError:
                            pass
            return True
        try:
            self._repository.pause(job_id, lease_token=lease_token)
        except IndexTransactionError:
            pass
        return False

    def reindex(
        self,
        file_path: str | Path,
        *,
        cancellation_check: CancellationCheck | None = None,
        cancel_requested: CancellationCheck | None = None,
        job_id: int | None = None,
    ) -> IndexingResult:
        requested_job = job_id or self.queue(file_path)
        check = cancellation_check or cancel_requested
        return self.resume(requested_job, cancellation_check=check)

    def resume(
        self,
        job_id: int,
        *,
        cancellation_check: CancellationCheck | None = None,
    ) -> IndexingResult:
        try:
            state = self._repository.begin(job_id)
        except IndexTransactionError:
            current = self._repository.state(job_id)
            if current.status == "completed":
                return IndexingResult.from_state(current)
            if current.status == "running":
                if (
                    current.failure is None
                    or current.failure.get("code") != "cancel_requested"
                ):
                    return IndexingResult.from_state(current)
                self._repository.requeue_cancelled(job_id)
                state = self._repository.begin(job_id)
            else:
                raise
        lease_token = state.lease_token
        if lease_token is None:
            raise IndexTransactionError("The indexing job claim has no lease token.")

        embedded: list[EmbeddedChunk] = []
        total_count = 0
        try:
            if self._cancelled(job_id, cancellation_check):
                return IndexingResult.from_state(
                    self._pause_owned(job_id, lease_token, state)
                )

            checkpoint = self._with_lease_heartbeat(
                job_id,
                lease_token,
                lambda: self._repository.load_checkpoint(job_id),
            )
            if self._checkpoint_reusable(state, checkpoint):
                assert checkpoint is not None
                extracted = checkpoint.extracted
                chunks = list(checkpoint.chunks)
                embedded = list(checkpoint.embedded_chunks)
                total_count = checkpoint.total_count
                source_size = checkpoint.source_size
                source_mtime_ns = checkpoint.source_mtime_ns
                source_hash = checkpoint.source_hash
                first_unprocessed = checkpoint.processed_count
                batch_approval = self._batch_approval_for_job(job_id)
                if batch_approval is not None:
                    needs_confirmation = not self.batch_approval_is_valid(job_id)
                else:
                    needs_confirmation = (
                        self._cloud_provider in CLOUD_PROVIDERS
                        and not checkpoint.cloud_confirmed
                    )
            else:
                source_signature = self._with_lease_heartbeat(
                    job_id,
                    lease_token,
                    lambda: self._source_signature(state.file_path),
                )
                extracted = self._with_lease_heartbeat(
                    job_id,
                    lease_token,
                    lambda: self._extract(state.file_path),
                )
                if not isinstance(extracted, ExtractedDocument):
                    raise IndexTransactionError(
                        "The extractor did not return an extracted document."
                    )
                if extracted.status == "failed":
                    raise IndexTransactionError(
                        "Document extraction failed before indexing could continue."
                    )
                after_extraction = self._with_lease_heartbeat(
                    job_id,
                    lease_token,
                    lambda: self._source_signature(state.file_path),
                )
                if after_extraction != source_signature:
                    raise IndexTransactionError(
                        "The source file changed during document extraction."
                    )
                if extracted.file_hash != source_signature[2]:
                    raise IndexTransactionError(
                        "The extracted source hash does not match the checkpoint source."
                    )

                chunks = list(
                    self._with_lease_heartbeat(
                        job_id,
                        lease_token,
                        lambda: self._chunker(extracted.pages),
                    )
                )
                total_count = len(chunks)
                source_size, source_mtime_ns, source_hash = after_extraction
                first_unprocessed = 0
                self._repository.checkpoint(
                    job_id,
                    lease_token=lease_token,
                    processed_count=0,
                    total_count=total_count,
                    extracted=extracted,
                    chunks=chunks,
                    extraction_version=self._extraction_version,
                    model_digest=self._profile.digest,
                    index_version=self._index_version,
                    dimensions=self._profile.dimensions,
                    source_size=source_size,
                    source_mtime_ns=source_mtime_ns,
                    source_hash=source_hash,
                )
                batch_approval = self._batch_approval_for_job(job_id)
                if batch_approval is not None:
                    needs_confirmation = not self.batch_approval_is_valid(job_id)
                else:
                    needs_confirmation = self._cloud_provider in CLOUD_PROVIDERS

            if needs_confirmation:
                paused = self._repository.pause_for_cloud_confirmation(
                    job_id,
                    lease_token=lease_token,
                )
                del paused
                return IndexingResult(
                    job_id=job_id,
                    status="awaiting_confirmation",
                    file_path=state.file_path,
                    revision=state.revision,
                    total_count=total_count,
                    processed_count=0,
                    failed_count=0,
                    retry_count=state.retry_count,
                    failure={
                        "code": "cloud_cost_confirmation_required",
                        "summary": (
                            "Cloud processing is paused until the local cost "
                            "estimate is approved."
                        ),
                    },
                )

            for processed_count, chunk in enumerate(
                chunks[first_unprocessed:],
                start=first_unprocessed + 1,
            ):
                if self._cancelled(job_id, cancellation_check):
                    self._repository.checkpoint(
                        job_id,
                        lease_token=lease_token,
                        processed_count=processed_count - 1,
                        total_count=total_count,
                    )
                    return IndexingResult.from_state(
                        self._pause_owned(job_id, lease_token, state)
                    )
                batch_approval = self._batch_approval_for_job(job_id)
                if batch_approval is not None:
                    if not self.batch_approval_is_valid(job_id):
                        paused = self._repository.pause_for_cloud_confirmation(
                            job_id,
                            lease_token=lease_token,
                        )
                        del paused
                        return IndexingResult(
                            job_id=job_id,
                            status="awaiting_confirmation",
                            file_path=state.file_path,
                            revision=state.revision,
                            total_count=total_count,
                            processed_count=processed_count - 1,
                            failed_count=0,
                            retry_count=state.retry_count,
                            failure={
                                "code": "directory_batch_cost_confirmation_required",
                                "summary": (
                                    "The Gemini directory batch approval is stale "
                                    "or cancelled; no cloud calls were made."
                                ),
                            },
                        )
                result = self._with_lease_heartbeat(
                    job_id,
                    lease_token,
                    lambda: self._run_embedding((chunk,)),
                    cancellation_check=cancellation_check,
                )
                if not result.complete_source_coverage:
                    raise ModelIncompatibleError(
                        "Embedding output did not cover the complete source chunk."
                    )
                for vector in result.vectors:
                    ordinal = len(embedded)
                    embedded.append(
                        vector.model_copy(
                            update={
                                "chunk": vector.chunk.model_copy(
                                    update={"ordinal": ordinal}
                                )
                            }
                        )
                    )
                checkpoint_vectors = embedded[-len(result.vectors) :] if result.vectors else ()
                self._repository.checkpoint(
                    job_id,
                    lease_token=lease_token,
                    processed_count=processed_count,
                    total_count=total_count,
                    embedded_chunks=checkpoint_vectors,
                    source_ordinal=processed_count - 1,
                )

            if self._cancelled(job_id, cancellation_check):
                return IndexingResult.from_state(
                    self._pause_owned(job_id, lease_token, state)
                )

            dimensions = self._profile.dimensions
            assert dimensions is not None
            current_signature = self._with_lease_heartbeat(
                job_id,
                lease_token,
                lambda: self._source_signature(state.file_path),
                cancellation_check=cancellation_check,
            )
            if current_signature != (
                source_size,
                source_mtime_ns,
                source_hash,
            ):
                raise IndexTransactionError(
                    "The source file changed before the revision swap."
                )
            completed = self._repository.replace_revision(
                job_id,
                extracted,
                embedded,
                lease_token=lease_token,
                extraction_version=self._extraction_version,
                model_digest=self._profile.digest,
                index_version=self._index_version,
                dimensions=dimensions,
                source_size=source_size,
                source_mtime_ns=source_mtime_ns,
                source_hash=source_hash,
            )
            return IndexingResult.from_state(completed)
        except _IndexingCancelled:
            return IndexingResult.from_state(
                self._pause_owned(job_id, lease_token, state)
            )
        except asyncio.CancelledError:
            return IndexingResult.from_state(
                self._pause_owned(job_id, lease_token, state)
            )
        except Exception as exc:
            failure = self._safe_failure(exc)
            # The stored failure stays generic; the traceback goes only to the application log.
            logger.error(
                "Indexing job %s failed with %s (%s).",
                job_id,
                type(exc).__name__,
                failure["code"],
                exc_info=exc,
            )
            return IndexingResult.from_state(
                self._fail_owned(job_id, lease_token, failure)
            )

    def cancel(self, job_id: int) -> IndexingResult:
        return IndexingResult.from_state(
            self._repository.request_cancellation(job_id)
        )

    def state(self, job_id: int) -> IndexingResult:
        return IndexingResult.from_state(self._repository.state(job_id))

    def latest_resumable_job(self) -> IndexingResult | None:
        state = self._repository.latest_resumable_job()
        return IndexingResult.from_state(state) if state is not None else None

    def resumable_jobs(self) -> tuple[IndexingResult, ...]:
        return tuple(
            IndexingResult.from_state(state)
            for state in self._repository.resumable_jobs()
        )

    def recover_abandoned(
        self,
        *,
        claim_guard: Callable[[], bool] | None = None,
    ) -> tuple[IndexingResult, ...]:
        recovered: list[IndexingResult] = []
        for job_id in self._repository.expired_job_ids():
            if claim_guard is not None and not claim_guard():
                break
            recovered.append(
                self.resume(
                    job_id,
                    cancellation_check=(
                        (lambda: not claim_guard())
                        if claim_guard is not None
                        else None
                    ),
                )
            )
        return tuple(recovered)

    def _with_lease_heartbeat(
        self,
        job_id: int,
        lease_token: str,
        operation: Callable[[], T],
        *,
        cancellation_check: CancellationCheck | None = None,
    ) -> T:
        interval = self._repository.heartbeat_interval
        self._repository.heartbeat(job_id, lease_token=lease_token)
        with ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="indexing-operation",
        ) as executor:
            future = executor.submit(operation)
            while True:
                try:
                    result = future.result(timeout=interval)
                    break
                except TimeoutError:
                    if future.done():
                        raise
                    self._repository.heartbeat(job_id, lease_token=lease_token)
        if self._cancelled(job_id, cancellation_check):
            raise _IndexingCancelled
        self._repository.heartbeat(job_id, lease_token=lease_token)
        return result

    def _extract(self, file_path: str) -> ExtractedDocument:
        extract = getattr(self._extractor, "extract", self._extractor)
        value = extract(file_path)
        if inspect.isawaitable(value):
            value = self._run_awaitable(value)
        return cast(ExtractedDocument, value)

    def _run_embedding(
        self,
        chunks: Sequence[DocumentChunk],
    ) -> EmbeddingBatchResult:
        if self._embedder is None:
            result = embed_document_chunks(
                chunks,
                self._embedding_gateway,
                profile=self._profile,
            )
        else:
            embed = getattr(
                self._embedder,
                "embed_document_chunks",
                self._embedder,
            )
            try:
                result = embed(chunks, profile=self._profile)
            except TypeError:
                result = embed(chunks)
        if inspect.isawaitable(result):
            result = self._run_awaitable(result)
        return cast(EmbeddingBatchResult, result)

    @staticmethod
    def _run_awaitable(awaitable: Awaitable[Any]) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            async def resolve() -> Any:
                return await awaitable

            return asyncio.run(resolve())
        raise IndexTransactionError(
            "Indexing cannot synchronously run inside an active asyncio loop."
        )

    def _cancelled(
        self,
        job_id: int,
        cancellation_check: CancellationCheck | None,
    ) -> bool:
        return bool(cancellation_check and cancellation_check()) or (
            self._repository.cancellation_requested(job_id)
        )

    def _batch_has_cancelled_job(self, file_paths: Sequence[str]) -> bool:
        canonical_paths = {
            str(Path(file_path).expanduser().resolve())
            for file_path in file_paths
        }
        for state in self._repository.resumable_jobs():
            if (
                str(Path(state.file_path).expanduser().resolve()) in canonical_paths
                and self._repository.cancellation_requested(state.id)
            ):
                return True
        return False

    def _batch_source_digest_is_current(
        self,
        approval: GeminiDirectoryBatchApproval,
    ) -> bool:
        if approval.file_count != len(approval.file_paths):
            return False
        document_states: list[str] = []
        chunks_by_file: list[tuple[DocumentChunk, ...]] = []
        file_hashes: list[str] = []
        canonical_paths = tuple(
            sorted(
                {
                    str(Path(file_path).expanduser().resolve())
                    for file_path in approval.file_paths
                }
            )
        )
        if len(canonical_paths) != len(approval.file_paths):
            return False
        try:
            for canonical_path in canonical_paths:
                extracted = self._extract(canonical_path)
                if not isinstance(extracted, ExtractedDocument):
                    return False
                if extracted.status == "failed":
                    return False
                document_state = extracted.full_markdown
                if not document_state:
                    document_state = "\n\n".join(
                        page.markdown
                        for page in extracted.pages
                        if page.markdown
                    )
                chunks = tuple(self._chunker(extracted.pages))
                _, _, file_hash = self._source_signature(canonical_path)
                document_states.append(document_state)
                chunks_by_file.append(chunks)
                file_hashes.append(file_hash)
        except (
            OSError,
            IndexTransactionError,
            ValueError,
            RuntimeError,
            ImportError,
        ):
            return False

        current_digest = compute_directory_batch_source_digest(
            tuple(document_states),
            tuple(chunks_by_file),
            self._cloud_provider,
            file_paths=canonical_paths,
            file_hashes=tuple(file_hashes),
            index_identity=self._index_version,
        )
        return current_digest == approval.source_digest

    def _batch_estimate_is_current(
        self,
        approval: GeminiDirectoryBatchApproval,
    ) -> bool:
        if approval.file_count != len(approval.file_paths):
            return False
        document_states: list[str] = []
        chunks_by_file: list[tuple[DocumentChunk, ...]] = []
        file_hashes: list[str] = []
        standalone_vision_jobs = 0
        canonical_paths = tuple(
            sorted(
                {
                    str(Path(file_path).expanduser().resolve())
                    for file_path in approval.file_paths
                }
            )
        )
        if len(canonical_paths) != len(approval.file_paths):
            return False
        try:
            for canonical_path in canonical_paths:
                extracted = self._extract(canonical_path)
                if not isinstance(extracted, ExtractedDocument):
                    return False
                if extracted.status == "failed":
                    return False
                document_state = extracted.full_markdown
                if not document_state:
                    document_state = "\n\n".join(
                        page.markdown
                        for page in extracted.pages
                        if page.markdown
                    )
                chunks = tuple(self._chunker(extracted.pages))
                _, _, file_hash = self._source_signature(canonical_path)
                document_states.append(document_state)
                chunks_by_file.append(chunks)
                file_hashes.append(file_hash)
                if (
                    Path(canonical_path).suffix.casefold()
                    in STANDALONE_IMAGE_SUFFIXES
                ):
                    standalone_vision_jobs += 1
        except (
            OSError,
            IndexTransactionError,
            ValueError,
            RuntimeError,
            ImportError,
        ):
            return False

        estimate = estimate_directory_gemini_batch_cost(
            tuple(document_states),
            tuple(chunks_by_file),
            self._cloud_provider,
            file_paths=canonical_paths,
            file_hashes=tuple(file_hashes),
            index_identity=self._index_version,
            standalone_vision_jobs=standalone_vision_jobs,
        )
        return (
            approval.pricing_version == estimate.pricing_version
            and approval.file_count == estimate.file_count
            and approval.embedding_tokens == estimate.embedding_tokens
            and approval.candidate_input_tokens
            == estimate.candidate_input_tokens
            and approval.decision_input_tokens
            == estimate.decision_input_tokens
            and approval.expected_output_tokens
            == estimate.expected_output_tokens
            and approval.chunk_count == estimate.chunk_count
            and approval.vision_input_tokens == estimate.vision_input_tokens
            and approval.vision_output_tokens == estimate.vision_output_tokens
            and abs(
                approval.estimate_usd_expected
                - estimate.estimated_usd_expected
            ) <= Decimal("0.000001")
            and abs(
                approval.estimate_usd_minimum
                - estimate.estimated_usd_minimum
            ) <= Decimal("0.000001")
            and abs(
                approval.estimate_usd_maximum
                - estimate.estimated_usd_maximum
            ) <= Decimal("0.000001")
        )

    def _pause_owned(
        self,
        job_id: int,
        lease_token: str,
        fallback: JobState,
    ) -> JobState:
        try:
            return self._repository.pause(job_id, lease_token=lease_token)
        except IndexTransactionError:
            try:
                return self._repository.state(job_id)
            except IndexTransactionError:
                return replace(
                    fallback,
                    lease_token=None,
                    lease_expires_at=None,
                    status="queued",
                    failure=None,
                )

    def _fail_owned(
        self,
        job_id: int,
        lease_token: str,
        failure: dict[str, str],
    ) -> JobState:
        try:
            return self._repository.fail(
                job_id,
                failure,
                lease_token=lease_token,
            )
        except IndexTransactionError:
            return self._repository.state(job_id)

    def _checkpoint_reusable(
        self,
        state: JobState,
        checkpoint: JobCheckpoint | None,
    ) -> bool:
        if checkpoint is None:
            return False
        dimensions = self._profile.dimensions
        if (
            checkpoint.extraction_version != self._extraction_version
            or checkpoint.model_digest != self._profile.digest
            or checkpoint.index_version != self._index_version
            or checkpoint.dimensions != dimensions
            or checkpoint.processed_count != state.processed_count
            or checkpoint.total_count != state.total_count
            or checkpoint.total_count != len(checkpoint.chunks)
        ):
            return False
        source_hash = checkpoint.source_hash
        try:
            source = Path(checkpoint.extracted.file_path).expanduser().resolve()
            current_signature = self._source_signature(str(source))
        except (OSError, IndexTransactionError):
            return False
        return (
            str(source) == state.file_path
            and current_signature
            == (checkpoint.source_size, checkpoint.source_mtime_ns, source_hash)
        )

    @staticmethod
    def _source_signature(file_path: str) -> tuple[int, int, str]:
        source = Path(file_path)
        before = source.stat()
        digest = sha256()
        with source.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        after = source.stat()
        signature = (after.st_size, after.st_mtime_ns)
        if signature != (before.st_size, before.st_mtime_ns):
            raise IndexTransactionError("The source file changed while being read.")
        return *signature, digest.hexdigest()

    @staticmethod
    def _safe_failure(exc: Exception) -> dict[str, str]:
        if isinstance(exc, EmbeddingContextRejectedError):
            return {
                "code": "embedding_context_rejected",
                "summary": "A chunk could not fit the embedding model context.",
            }
        if isinstance(exc, ModelIncompatibleError):
            return {
                "code": "model_incompatible",
                "summary": "The embedding model returned unusable index data.",
            }
        if isinstance(exc, IndexTransactionError):
            return {
                "code": "index_transaction_failed",
                "summary": "The file index transaction could not be completed.",
            }
        if isinstance(exc, OpenRouterInsufficientCreditsError):
            return {
                "code": "provider_credits_exhausted",
                "summary": "OpenRouter reports insufficient credits. Add credits, then resume indexing.",
            }
        if isinstance(exc, OpenRouterAccessDeniedError):
            return {
                "code": "provider_access_denied",
                "summary": (
                    "OpenRouter denied access, often because a spend limit was reached. "
                    "Check the key, then resume indexing."
                ),
            }
        if isinstance(exc, OpenRouterRateLimitError):
            return {
                "code": "provider_rate_limited",
                "summary": "OpenRouter rate limit was reached. Wait a few minutes, then resume indexing.",
            }
        return {
            "code": "indexing_failed",
            "summary": "Indexing failed before the file revision could be replaced.",
        }
