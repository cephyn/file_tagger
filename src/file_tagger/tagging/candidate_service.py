import asyncio
from collections.abc import Coroutine, Mapping, Sequence
import hashlib
import inspect
import json
import re
from typing import Any, Protocol, TypeVar
import unicodedata

from pydantic import AliasChoices, ConfigDict, Field, TypeAdapter

from ..cost_estimator import estimate_cloud_cost
from ..adapters.gemini.gateway import (
    GEMINI_DECISION_MODEL,
    GEMINI_EMBEDDING_MODEL,
    GEMINI_GENERATION_MODEL,
)
from ..adapters.ollama.gateway import ModelRole, OllamaGateway
from ..domain.contracts import DomainRecord, ModelProfile, TagDecision
from ..domain.errors import (
    EmbeddingContextRejectedError,
    GenerationContextRejectedError,
    GeminiUnavailableError,
    CloudCostConfirmationRequiredError,
)
from ..provider_ids import CLOUD_PROVIDERS
from .cache import CachedTagRecommendations, TagRecommendationCache
from .decision_service import (
    DEFAULT_DECISION_MODEL,
    MAX_SYSTEM_ONE_QUESTIONS,
    decide_tags_async,
)


decide_tags = decide_tags_async


DEFAULT_CANDIDATE_MODEL = "inkling-2-mini"
DEFAULT_MAX_TAG_CANDIDATES = 24
DEFAULT_SEMANTIC_RESULT_LIMIT = 12
DEFAULT_GENERATION_CANDIDATE_QUOTA = 12
DEFAULT_CONFIRMATION_THRESHOLD = 0.7

T = TypeVar("T")


class CandidateSearch(Protocol):
    def search(
        self,
        query: str,
        query_embedding: Sequence[float] | None = None,
        *,
        limit: int = 10,
        model_digest: str | None = None,
        index_version: str | None = None,
        embedding_profile: ModelProfile | None = None,
    ) -> Sequence[object]: ...


class CandidateGateway(Protocol):
    async def model_profile(self, role: ModelRole, model: str) -> ModelProfile: ...

    async def chat(
        self,
        model: str,
        *,
        messages: Sequence[Mapping[str, Any]],
        schema: Mapping[str, Any] | None = None,
        keep_alive: float | str | None = "5m",
    ) -> str: ...

    async def system_one(
        self,
        model: str,
        *,
        state: Any,
        questions: Mapping[str, Any],
        keep_alive: float | str | None = "5m",
    ) -> Any: ...


class CandidateEnvelope(DomainRecord):
    model_config = ConfigDict(extra="forbid", frozen=True)
    candidates: tuple[str, ...] = Field(
        max_length=MAX_SYSTEM_ONE_QUESTIONS,
        validation_alias=AliasChoices("candidates", "tags"),
    )


_CANDIDATE_ENVELOPE = TypeAdapter(CandidateEnvelope)


def recommend_tags(
    document_state: str,
    *,
    file_hash: str,
    extraction_version: str,
    search: CandidateSearch,
    candidate_model: str = DEFAULT_CANDIDATE_MODEL,
    decision_model: str = DEFAULT_DECISION_MODEL,
    candidate_model_digest: str | None = None,
    decision_model_digest: str | None = None,
    cache: TagRecommendationCache | None = None,
    gateway: CandidateGateway | None = None,
    decision_gateway: Any | None = None,
    embedding_gateway: Any | None = None,
    max_candidates: int = DEFAULT_MAX_TAG_CANDIDATES,
    semantic_limit: int = DEFAULT_SEMANTIC_RESULT_LIMIT,
    confirmation_threshold: float = DEFAULT_CONFIRMATION_THRESHOLD,
    query_embedding: Sequence[float] | None = None,
    embedding_model_digest: str | None = None,
    embedding_index_version: str | None = None,
    embedding_profile: ModelProfile | None = None,
    file_id: int | None = None,
    file_path: str | None = None,
    force_refresh: bool = False,
    existing_tags: Sequence[str] = (),
    cost_confirmed: bool = False,
    lmstudio_embedding_role_batch: bool = False,
) -> CachedTagRecommendations:
    return _run_sync(
        recommend_tags_async(
            document_state,
            file_hash=file_hash,
            extraction_version=extraction_version,
            search=search,
            candidate_model=candidate_model,
            decision_model=decision_model,
            candidate_model_digest=candidate_model_digest,
            decision_model_digest=decision_model_digest,
            cache=cache,
            gateway=gateway,
            decision_gateway=decision_gateway,
            embedding_gateway=embedding_gateway,
            max_candidates=max_candidates,
            semantic_limit=semantic_limit,
            confirmation_threshold=confirmation_threshold,
            query_embedding=query_embedding,
            embedding_model_digest=embedding_model_digest,
            embedding_index_version=embedding_index_version,
            embedding_profile=embedding_profile,
            file_id=file_id,
            file_path=file_path,
            force_refresh=force_refresh,
            existing_tags=existing_tags,
            cost_confirmed=cost_confirmed,
            lmstudio_embedding_role_batch=lmstudio_embedding_role_batch,
        )
    )


async def recommend_tags_async(
    document_state: str,
    *,
    file_hash: str,
    extraction_version: str,
    search: CandidateSearch,
    candidate_model: str = DEFAULT_CANDIDATE_MODEL,
    decision_model: str = DEFAULT_DECISION_MODEL,
    candidate_model_digest: str | None = None,
    decision_model_digest: str | None = None,
    cache: TagRecommendationCache | None = None,
    gateway: CandidateGateway | None = None,
    decision_gateway: Any | None = None,
    embedding_gateway: Any | None = None,
    max_candidates: int = DEFAULT_MAX_TAG_CANDIDATES,
    semantic_limit: int = DEFAULT_SEMANTIC_RESULT_LIMIT,
    confirmation_threshold: float = DEFAULT_CONFIRMATION_THRESHOLD,
    query_embedding: Sequence[float] | None = None,
    embedding_model_digest: str | None = None,
    embedding_index_version: str | None = None,
    embedding_profile: ModelProfile | None = None,
    file_id: int | None = None,
    file_path: str | None = None,
    force_refresh: bool = False,
    existing_tags: Sequence[str] = (),
    cost_confirmed: bool = False,
    lmstudio_embedding_role_batch: bool = False,
) -> CachedTagRecommendations:
    _validate_request(
        document_state=document_state,
        file_hash=file_hash,
        extraction_version=extraction_version,
        candidate_model=candidate_model,
        decision_model=decision_model,
        max_candidates=max_candidates,
        semantic_limit=semantic_limit,
        confirmation_threshold=confirmation_threshold,
    )
    if (
        candidate_model.strip() == GEMINI_GENERATION_MODEL
        and (gateway is None or isinstance(gateway, OllamaGateway))
    ):
        raise GeminiUnavailableError(
            "The Gemini candidate gateway is unavailable."
        )
    if (
        decision_model.strip() == GEMINI_DECISION_MODEL
        and (
            decision_gateway is None
            or isinstance(decision_gateway, OllamaGateway)
        )
    ):
        raise GeminiUnavailableError(
            "The Gemini decision gateway is unavailable."
        )
    exact_gemini_embedding_profile = (
        embedding_profile is not None
        and embedding_profile.model == GEMINI_EMBEDDING_MODEL
    )
    if exact_gemini_embedding_profile and (
        embedding_gateway is None
        or embedding_gateway is gateway
        or isinstance(embedding_gateway, OllamaGateway)
        or getattr(embedding_gateway, "provider", None) not in CLOUD_PROVIDERS
    ):
        raise GeminiUnavailableError(
            "The Gemini embedding gateway is unavailable."
        )
    owns_gateway = gateway is None
    selected_gateway: CandidateGateway = gateway or OllamaGateway()
    selected_decision_gateway = decision_gateway or selected_gateway
    selected_embedding_gateway = embedding_gateway or selected_gateway
    document_state_digest = hashlib.sha256(document_state.encode("utf-8")).hexdigest()
    try:
        cloud_tag_provider = _cloud_tag_analysis_provider(
            candidate_model=candidate_model,
            decision_model=decision_model,
            candidate_gateway=selected_gateway,
            decision_gateway=selected_decision_gateway,
        )
        lmstudio_generation_role_batch = (
            candidate_model.strip() != GEMINI_GENERATION_MODEL
            and getattr(selected_gateway, "provider", None) == "lmstudio"
            and callable(getattr(selected_gateway, "role_batch", None))
        )
        lmstudio_decision_role_batch = (
            decision_model.strip() != GEMINI_DECISION_MODEL
            and getattr(selected_decision_gateway, "provider", None) == "lmstudio"
            and callable(getattr(selected_decision_gateway, "role_batch", None))
        )
        resolved_candidate_digest = await _model_digest(
            selected_gateway,
            role="generation",
            model=candidate_model,
            digest=candidate_model_digest,
        )
        resolved_decision_digest = await _model_digest(
            selected_decision_gateway,
            role="decision",
            model=decision_model,
            digest=decision_model_digest,
        )
        lmstudio_embedding_batch = (
            lmstudio_embedding_role_batch
            or (
                getattr(selected_embedding_gateway, "provider", None)
                == "lmstudio"
                and callable(
                    getattr(selected_embedding_gateway, "role_batch", None)
                )
            )
        )
        resolved_query_embedding = query_embedding
        if cloud_tag_provider is not None:
            preflight_existing = _semantic_existing_tags(
                search,
                document_state,
                limit=semantic_limit,
                query_embedding=None,
                embedding_model_digest=embedding_model_digest,
                embedding_index_version=embedding_index_version,
                embedding_profile=embedding_profile,
            )
            preflight_limit = min(max_candidates, semantic_limit)
            bounded_preflight_existing = preflight_existing[:preflight_limit]
            preflight_candidate_set_digest = _candidate_set_digest(existing_tags)
            preflight_existing_spelling = _existing_tag_spelling(
                (*existing_tags, *bounded_preflight_existing)
            )
            if cache is not None and not force_refresh:
                cached = cache.lookup(
                    file_hash,
                    file_id=file_id,
                    file_path=file_path,
                    document_state_digest=document_state_digest,
                    extraction_version=extraction_version,
                    candidate_model_digest=resolved_candidate_digest,
                    decision_model_digest=resolved_decision_digest,
                    candidate_set_digest=preflight_candidate_set_digest,
                    embedding_model_digest=(
                        embedding_profile.digest
                        if embedding_profile is not None
                        else None
                    ),
                    max_candidates=max_candidates,
                    confirmation_threshold=confirmation_threshold,
                )
                if cached is not None:
                    refreshed = _refresh_cached_spelling(
                        cached,
                        bounded_preflight_existing,
                        preflight_existing_spelling,
                    )
                    if refreshed != cached:
                        cache.store(refreshed)
                    return refreshed.model_copy(update={"served_from_cache": True})

            if not cost_confirmed:
                estimate = estimate_cloud_cost(
                    (),
                    document_state,
                    provider=cloud_tag_provider,
                )
                raise CloudCostConfirmationRequiredError(estimate)

        if (
            resolved_query_embedding is None
            and embedding_profile is not None
        ):
            resolved_query_embedding = await _embed_document_query(
                selected_embedding_gateway,
                document_state,
                embedding_profile,
                lmstudio_role_batch=lmstudio_embedding_batch,
            )
        existing = _semantic_existing_tags(
            search,
            document_state,
            limit=semantic_limit,
            query_embedding=resolved_query_embedding,
            embedding_model_digest=embedding_model_digest,
            embedding_index_version=embedding_index_version,
            embedding_profile=embedding_profile,
        )
        existing_limit = min(max_candidates, semantic_limit)
        bounded_existing = existing[:existing_limit]
        candidate_set_digest = _candidate_set_digest(existing_tags)
        existing_spelling = _existing_tag_spelling(
            (*existing_tags, *bounded_existing)
        )
        if cache is not None and not force_refresh:
            cached = cache.lookup(
                file_hash,
                file_id=file_id,
                file_path=file_path,
                document_state_digest=document_state_digest,
                extraction_version=extraction_version,
                candidate_model_digest=resolved_candidate_digest,
                decision_model_digest=resolved_decision_digest,
                candidate_set_digest=candidate_set_digest,
                embedding_model_digest=(
                    embedding_profile.digest
                    if embedding_profile is not None
                    else None
                ),
                max_candidates=max_candidates,
                confirmation_threshold=confirmation_threshold,
            )
            if cached is not None:
                refreshed = _refresh_cached_spelling(
                    cached,
                    bounded_existing,
                    existing_spelling,
                )
                if refreshed != cached:
                    cache.store(refreshed)
                return refreshed.model_copy(update={"served_from_cache": True})

        if not lmstudio_generation_role_batch:
            resolved_candidate_digest = await _model_digest(
                selected_gateway,
                role="generation",
                model=candidate_model,
                digest=candidate_model_digest,
            )
        if not lmstudio_decision_role_batch:
            resolved_decision_digest = await _model_digest(
                selected_decision_gateway,
                role="decision",
                model=decision_model,
                digest=decision_model_digest,
            )

        remaining_candidate_slots = max(0, max_candidates - len(bounded_existing))
        available_for_generation = min(
            DEFAULT_GENERATION_CANDIDATE_QUOTA,
            remaining_candidate_slots,
        )
        generated: tuple[str, ...] = ()
        if available_for_generation > 0:
            lmstudio_generation_batch = (
                candidate_model.strip() != GEMINI_GENERATION_MODEL
                and getattr(selected_gateway, "provider", None) == "lmstudio"
                and callable(getattr(selected_gateway, "role_batch", None))
            )
            if lmstudio_generation_batch:
                role_batch = getattr(selected_gateway, "role_batch")
                async with role_batch(candidate_model):
                    generated = await _generate_candidates(
                        selected_gateway,
                        document_state=document_state,
                        model=candidate_model,
                        limit=available_for_generation,
                        existing=bounded_existing,
                        catalog=existing_tags,
                    )
            else:
                generated = await _generate_candidates(
                    selected_gateway,
                    document_state=document_state,
                    model=candidate_model,
                    limit=available_for_generation,
                    existing=bounded_existing,
                    catalog=existing_tags,
                )

        candidates, generated_keys = _merge_candidates(
            bounded_existing,
            generated,
            max_candidates=max_candidates,
            existing_spelling=existing_spelling,
        )
        decisions: tuple[TagDecision, ...] = ()
        decision_failed = False
        lmstudio_decision_batch = (
            candidates
            and decision_model.strip() != GEMINI_DECISION_MODEL
            and getattr(selected_decision_gateway, "provider", None) == "lmstudio"
            and callable(getattr(selected_decision_gateway, "role_batch", None))
        )
        if lmstudio_decision_batch:
            role_batch = getattr(selected_decision_gateway, "role_batch")
            async with role_batch(decision_model):
                decision_result = await decide_tags_async(
                    document_state,
                    candidates,
                    decision_model,
                    gateway=selected_decision_gateway,
                    lmstudio_role_batch=False,
                )
            decisions = tuple(
                _typed_decision(
                    decision,
                    is_new=_tag_key(decision.tag) in generated_keys,
                    confirmation_threshold=confirmation_threshold,
                )
                for decision in decision_result.decisions
            )
        elif candidates:
            decision_result = decide_tags(
                document_state,
                candidates,
                decision_model,
                gateway=selected_decision_gateway,
            )
            decided = (
                await decision_result
                if inspect.isawaitable(decision_result)
                else decision_result
            )
            decision_failed = decided.failed
            decisions = tuple(
                _typed_decision(
                    decision,
                    is_new=_tag_key(decision.tag) in generated_keys,
                    confirmation_threshold=confirmation_threshold,
                )
                for decision in decided.decisions
            )

        stored = CachedTagRecommendations(
            file_id=file_id,
            file_path=file_path,
            file_hash=file_hash,
            document_state_digest=document_state_digest,
            extraction_version=extraction_version,
            candidate_model_digest=resolved_candidate_digest,
            decision_model_digest=resolved_decision_digest,
            embedding_model_digest=(
                embedding_profile.digest
                if embedding_profile is not None
                else None
            ),
            candidate_set_digest=candidate_set_digest,
            max_candidates=max_candidates,
            confirmation_threshold=confirmation_threshold,
            decisions=decisions,
        )
        if cache is not None and not decision_failed:
            # A failed decision is a transient review; caching it would replay it.
            cache.store(stored)
        return stored
    finally:
        if owns_gateway:
            await _close_gateway(selected_gateway)


class CandidateService:
    def __init__(
        self,
        search: CandidateSearch,
        *,
        gateway: CandidateGateway | None = None,
        decision_gateway: Any | None = None,
        embedding_gateway: Any | None = None,
        cache: TagRecommendationCache | None = None,
        candidate_model: str = DEFAULT_CANDIDATE_MODEL,
        decision_model: str = DEFAULT_DECISION_MODEL,
        candidate_model_digest: str | None = None,
        decision_model_digest: str | None = None,
        max_candidates: int = DEFAULT_MAX_TAG_CANDIDATES,
        semantic_limit: int = DEFAULT_SEMANTIC_RESULT_LIMIT,
        confirmation_threshold: float = DEFAULT_CONFIRMATION_THRESHOLD,
        existing_tags: Sequence[str] = (),
        lmstudio_embedding_role_batch: bool = False,
    ) -> None:
        self._search = search
        self._gateway = gateway
        self._decision_gateway = decision_gateway
        self._embedding_gateway = embedding_gateway
        self._cache = cache
        self._candidate_model = candidate_model
        self._decision_model = decision_model
        self._candidate_model_digest = candidate_model_digest
        self._decision_model_digest = decision_model_digest
        self._max_candidates = max_candidates
        self._semantic_limit = semantic_limit
        self._confirmation_threshold = confirmation_threshold
        self._existing_tags = tuple(existing_tags)
        self._lmstudio_embedding_role_batch = lmstudio_embedding_role_batch

    def recommend(
        self,
        document_state: str,
        *,
        file_hash: str,
        extraction_version: str,
        **kwargs: Any,
    ) -> CachedTagRecommendations:
        defaults: dict[str, Any] = {
            "search": self._search,
            "gateway": self._gateway,
            "decision_gateway": self._decision_gateway,
            "embedding_gateway": self._embedding_gateway,
            "cache": self._cache,
            "candidate_model": self._candidate_model,
            "decision_model": self._decision_model,
            "candidate_model_digest": self._candidate_model_digest,
            "decision_model_digest": self._decision_model_digest,
            "max_candidates": self._max_candidates,
            "semantic_limit": self._semantic_limit,
            "confirmation_threshold": self._confirmation_threshold,
            "existing_tags": self._existing_tags,
            "lmstudio_embedding_role_batch": self._lmstudio_embedding_role_batch,
        }
        defaults.update(kwargs)
        return recommend_tags(
            document_state,
            file_hash=file_hash,
            extraction_version=extraction_version,
            **defaults,
        )

    def recommend_async(
        self,
        document_state: str,
        *,
        file_hash: str,
        extraction_version: str,
        **kwargs: Any,
    ) -> Coroutine[Any, Any, CachedTagRecommendations]:
        defaults: dict[str, Any] = {
            "search": self._search,
            "gateway": self._gateway,
            "decision_gateway": self._decision_gateway,
            "embedding_gateway": self._embedding_gateway,
            "cache": self._cache,
            "candidate_model": self._candidate_model,
            "decision_model": self._decision_model,
            "candidate_model_digest": self._candidate_model_digest,
            "decision_model_digest": self._decision_model_digest,
            "max_candidates": self._max_candidates,
            "semantic_limit": self._semantic_limit,
            "confirmation_threshold": self._confirmation_threshold,
            "existing_tags": self._existing_tags,
            "lmstudio_embedding_role_batch": self._lmstudio_embedding_role_batch,
        }
        defaults.update(kwargs)
        return recommend_tags_async(
            document_state,
            file_hash=file_hash,
            extraction_version=extraction_version,
            **defaults,
        )


def _cloud_tag_analysis_provider(
    *,
    candidate_model: str,
    decision_model: str,
    candidate_gateway: Any,
    decision_gateway: Any,
) -> str | None:
    if (
        candidate_model.strip() == GEMINI_GENERATION_MODEL
        or decision_model.strip() == GEMINI_DECISION_MODEL
    ):
        return "gemini"
    for gateway in (candidate_gateway, decision_gateway):
        provider = getattr(gateway, "provider", None)
        if provider in CLOUD_PROVIDERS:
            return provider
    return None


async def _model_digest(
    gateway: Any,
    *,
    role: ModelRole,
    model: str,
    digest: str | None,
) -> str:
    provider = getattr(gateway, "provider", None)
    lmstudio_profile = (
        isinstance(provider, str) and provider.strip().casefold() == "lmstudio"
    )
    if digest is not None and digest.strip() and not lmstudio_profile:
        return digest.strip()
    profile_method = getattr(gateway, "model_profile", None)
    if profile_method is None:
        if lmstudio_profile and digest is not None and digest.strip():
            return digest.strip()
        raise ValueError(
            f"A {role} model digest is required when the gateway cannot provide one."
        )
    profile = await profile_method(role, model)
    if not isinstance(profile, ModelProfile):
        try:
            profile = ModelProfile.model_validate(profile)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"The {role} model profile is invalid.") from exc
    if profile.role != role:
        raise ValueError(
            f"The fresh {role} profile does not match the selected role."
        )
    if profile.model != model:
        raise ValueError(
            f"The fresh {role} profile does not match selected model {model!r}."
        )
    if lmstudio_profile and (
        digest is not None
        and digest.strip()
        and profile.digest != digest.strip()
    ):
        return profile.digest
    return profile.digest


async def _embed_document_query(
    gateway: CandidateGateway,
    document_state: str,
    profile: ModelProfile,
    *,
    lmstudio_role_batch: bool = False,
) -> tuple[float, ...]:
    if profile.role != "embedding" or profile.dimensions is None:
        raise ValueError("Semantic tag search requires an embedding model profile.")
    embed = getattr(gateway, "embed", None)
    if not callable(embed):
        raise ValueError("The configured gateway cannot embed tag search queries.")

    if lmstudio_role_batch:
        role_batch = getattr(gateway, "role_batch", None)
        if callable(role_batch):
            async with role_batch(profile.model):
                await embed(
                    profile.model,
                    "File Tagger LM Studio embedding readiness probe.",
                    dimensions=profile.dimensions,
                )
                return await _embed_document_state_text(
                    embed,
                    document_state,
                    profile,
                )

    return await _embed_document_state_text(
        embed,
        document_state,
        profile,
    )


def _is_unicode_safe_boundary(text: str, offset: int) -> bool:
    if offset <= 0 or offset >= len(text):
        return False

    left = text[offset - 1]
    right = text[offset]
    if left == "\u200d" or right == "\u200d":
        return False
    if unicodedata.category(right) in {"Mn", "Mc", "Me", "Cf"}:
        return False
    if unicodedata.category(left) in {"Mn", "Mc", "Me", "Cf"}:
        return False

    def is_regional_indicator(character: str) -> bool:
        return "\U0001f1e6" <= character <= "\U0001f1ff"

    if is_regional_indicator(left) and is_regional_indicator(right):
        return False
    return True


def _nearest_unicode_safe_boundary(text: str, midpoint: int) -> int | None:
    for distance in range(1, len(text)):
        left = midpoint - distance
        right = midpoint + distance
        if 0 < left < len(text) and _is_unicode_safe_boundary(text, left):
            return left
        if 0 < right < len(text) and _is_unicode_safe_boundary(text, right):
            return right
    return None


def _split_document_state_text(text: str) -> tuple[str, str] | None:
    if len(text) <= 1:
        return None

    midpoint = len(text) // 2
    patterns = (
        (r"\n\s*\n", "start"),
        (r"\n(?=#{1,6}[ \t]+)", "start"),
        (r"(?<=[.!?])\s+", "end"),
        (r"\n", "start"),
        (r"[ \t]+", "start"),
    )
    offset: int | None = None
    for pattern, offset_kind in patterns:
        candidates = [
            (match.start() if offset_kind == "start" else match.end())
            for match in re.finditer(pattern, text)
            if 0
            < (match.start() if offset_kind == "start" else match.end())
            < len(text)
        ]
        safe_candidates = [
            candidate
            for candidate in candidates
            if _is_unicode_safe_boundary(text, candidate)
        ]
        if safe_candidates:
            offset = min(
                safe_candidates,
                key=lambda candidate: abs(candidate - midpoint),
            )
            break

    if offset is None:
        offset = _nearest_unicode_safe_boundary(text, midpoint)
        if offset is None:
            return None
    if offset <= 0 or offset >= len(text):
        return None
    return text[:offset], text[offset:]


async def _embed_document_state_text(
    embed: Any,
    text: str,
    profile: ModelProfile,
) -> tuple[float, ...]:
    try:
        result = embed(
            profile.model,
            text,
            dimensions=profile.dimensions,
            truncate=False,
        )
        if inspect.isawaitable(result):
            result = await result
    except EmbeddingContextRejectedError as exc:
        split = _split_document_state_text(text)
        if split is None:
            raise EmbeddingContextRejectedError(
                "Document-state embedding text is unsplittable after context rejection."
            ) from exc
        left_text, right_text = split
        left_embedding = await _embed_document_state_text(
            embed,
            left_text,
            profile,
        )
        right_embedding = await _embed_document_state_text(
            embed,
            right_text,
            profile,
        )
        return tuple(
            (left + right) / 2.0
            for left, right in zip(left_embedding, right_embedding)
        )

    if not isinstance(result, Sequence) or len(result) != 1:
        raise ValueError("The embedding gateway returned an invalid query vector.")
    vector = result[0]
    if not isinstance(vector, Sequence) or isinstance(vector, (str, bytes)):
        raise ValueError("The embedding gateway returned an invalid query vector.")
    embedding = tuple(float(value) for value in vector)
    if len(embedding) != profile.dimensions:
        raise ValueError("The query embedding dimension does not match its profile.")
    return embedding


def _semantic_existing_tags(
    search: CandidateSearch,
    document_state: str,
    *,
    limit: int,
    query_embedding: Sequence[float] | None,
    embedding_model_digest: str | None,
    embedding_index_version: str | None,
    embedding_profile: ModelProfile | None,
) -> tuple[str, ...]:
    kwargs: dict[str, Any] = {"limit": limit}
    if embedding_model_digest is not None:
        kwargs["model_digest"] = embedding_model_digest
    if embedding_index_version is not None:
        kwargs["index_version"] = embedding_index_version
    if embedding_profile is not None:
        kwargs["embedding_profile"] = embedding_profile
    results = search.search(document_state, query_embedding, **kwargs)
    tags: list[str] = []
    seen: set[str] = set()
    for result in results:
        raw_tags = (
            result.get("tags", ())
            if isinstance(result, Mapping)
            else getattr(result, "tags", ())
        )
        if isinstance(raw_tags, str):
            raw_tags = (raw_tags,)
        if not isinstance(raw_tags, Sequence):
            continue
        for raw_tag in raw_tags:
            normalized = _display_tag(raw_tag)
            if normalized is None:
                continue
            key = _tag_key(normalized)
            if key in seen:
                continue
            seen.add(key)
            tags.append(normalized)
            if len(tags) >= limit:
                return tuple(tags)
    return tuple(tags)


def _candidate_set_digest(tags: Sequence[str]) -> str:
    normalized = sorted(
        {
            _tag_key(tag)
            for tag in tags
            if isinstance(tag, str) and _tag_key(tag)
        }
    )
    canonical = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _refresh_cached_spelling(
    cached: CachedTagRecommendations,
    existing: Sequence[str],
    existing_spelling: Mapping[str, str] | None = None,
) -> CachedTagRecommendations:
    current_spelling = (
        dict(existing_spelling)
        if existing_spelling is not None
        else {_tag_key(tag): tag for tag in existing}
    )
    for tag in existing:
        current_spelling.setdefault(_tag_key(tag), tag)
    changed = False
    decisions: list[TagDecision] = []
    for decision in cached.decisions:
        current = current_spelling.get(_tag_key(decision.tag))
        if current is not None:
            updates: dict[str, object] = {}
            if decision.tag != current:
                updates["tag"] = current
            if decision.is_new:
                updates["is_new"] = False
            if updates:
                decision = decision.model_copy(update=updates)
                changed = True
        decisions.append(decision)
    if not changed:
        return cached
    return cached.model_copy(update={"decisions": tuple(decisions)})


async def _generate_candidates(
    gateway: CandidateGateway,
    *,
    document_state: str,
    model: str,
    limit: int,
    existing: Sequence[str],
    catalog: Sequence[str] = (),
) -> tuple[str, ...]:
    if limit < 1:
        return ()
    schema = CandidateEnvelope.model_json_schema()
    catalog_names: list[str] = []
    catalog_seen: set[str] = set()
    for value in (*catalog, *existing):
        normalized = _display_tag(value)
        if normalized is None:
            continue
        key = _tag_key(normalized)
        if key in catalog_seen:
            continue
        catalog_seen.add(key)
        catalog_names.append(normalized)
    catalog_text = ", ".join(catalog_names) if catalog_names else "none"
    semantic_seen: set[str] = set()
    for value in existing:
        normalized = _display_tag(value)
        if normalized is not None:
            semantic_seen.add(_tag_key(normalized))
    try:
        raw = await gateway.chat(
            model,
            messages=(
                {
                    "role": "system",
                    "content": (
                        "Generate concise, reusable file tags. Return JSON only. "
                        "Prefer relevant existing catalog tags and generate only useful "
                        "new tags. Do not invent facts unsupported by the document."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Generate no more than {limit} tag candidates for this document "
                        f"state. Existing tag catalog: {catalog_text}.\n\n{document_state}"
                    ),
                },
            ),
            schema=schema,
        )
    except GenerationContextRejectedError as exc:
        split = _split_document_state_text(document_state)
        if split is None:
            raise GenerationContextRejectedError(
                "Document-state candidate-generation text is unsplittable "
                "after context rejection."
            ) from exc
        left_state, right_state = split
        left = await _generate_candidates(
            gateway,
            document_state=left_state,
            model=model,
            limit=limit,
            existing=existing,
            catalog=catalog,
        )
        right = await _generate_candidates(
            gateway,
            document_state=right_state,
            model=model,
            limit=limit,
            existing=existing,
            catalog=catalog,
        )
        merged: list[str] = []
        seen = set(semantic_seen)
        for candidate in (*left, *right):
            normalized = _display_tag(candidate)
            if normalized is None:
                continue
            key = _tag_key(normalized)
            if key in seen:
                continue
            seen.add(key)
            merged.append(normalized)
            if len(merged) >= limit:
                break
        return tuple(merged)
    try:
        envelope = _CANDIDATE_ENVELOPE.validate_json(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("Tag candidate generation returned invalid structured data.") from exc
    generated: list[str] = []
    seen = set(semantic_seen)
    for candidate in envelope.candidates:
        normalized = _display_tag(candidate)
        if normalized is None:
            continue
        key = _tag_key(normalized)
        if key in seen:
            continue
        seen.add(key)
        generated.append(normalized)
        if len(generated) >= limit:
            break
    return tuple(generated)


def _merge_candidates(
    existing: Sequence[str],
    generated: Sequence[str],
    *,
    max_candidates: int,
    existing_spelling: Mapping[str, str] | None = None,
) -> tuple[tuple[str, ...], frozenset[str]]:
    selected: list[str] = []
    keys: set[str] = set()
    generated_keys: set[str] = set()
    spelling = dict(existing_spelling or {})
    for value in existing:
        spelling.setdefault(_tag_key(value), _display_tag(value) or value)
    for source, values in (("existing", existing), ("generated", generated)):
        for value in values:
            normalized = _display_tag(value)
            if normalized is None:
                continue
            key = _tag_key(normalized)
            is_generated = source == "generated" and key not in spelling
            normalized = spelling.get(key, normalized)
            if key in keys:
                continue
            keys.add(key)
            selected.append(normalized)
            if is_generated:
                generated_keys.add(key)
            if len(selected) >= max_candidates:
                return tuple(selected), frozenset(generated_keys)
    return tuple(selected), frozenset(generated_keys)


def _typed_decision(
    decision: TagDecision,
    *,
    is_new: bool,
    confirmation_threshold: float,
) -> TagDecision:
    outcome = decision.decision
    if decision.confidence < confirmation_threshold:
        outcome = "review"
    return TagDecision(
        tag=decision.tag,
        decision=outcome,
        confidence=decision.confidence,
        rationale=decision.rationale,
        is_new=is_new,
    )


def _display_tag(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = " ".join(value.split())
    if not normalized or len(normalized) > 255:
        return None
    return normalized


def _tag_key(value: str) -> str:
    collapsed = " ".join(value.split())
    return unicodedata.normalize("NFKC", collapsed).strip().casefold()


def _existing_tag_spelling(values: Sequence[str]) -> dict[str, str]:
    spelling: dict[str, str] = {}
    for value in values:
        normalized = _display_tag(value)
        if normalized is not None:
            spelling.setdefault(_tag_key(normalized), normalized)
    return spelling


def _validate_request(
    *,
    document_state: str,
    file_hash: str,
    extraction_version: str,
    candidate_model: str,
    decision_model: str,
    max_candidates: int,
    semantic_limit: int,
    confirmation_threshold: float,
) -> None:
    for value, label in (
        (document_state, "Document state"),
        (file_hash, "File hash"),
        (extraction_version, "Extraction version"),
        (candidate_model, "Candidate model"),
        (decision_model, "Decision model"),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} must be a nonempty string.")
    if max_candidates < 1 or max_candidates > MAX_SYSTEM_ONE_QUESTIONS:
        raise ValueError(
            f"max_candidates must be between 1 and {MAX_SYSTEM_ONE_QUESTIONS}."
        )
    if semantic_limit < 1:
        raise ValueError("semantic_limit must be positive.")
    if not 0.0 <= confirmation_threshold <= 1.0:
        raise ValueError("confirmation_threshold must be between 0 and 1.")


async def _close_gateway(gateway: CandidateGateway) -> None:
    close = getattr(gateway, "close", None)
    if close is None:
        return
    result = close()
    if hasattr(result, "__await__"):
        await result


def _run_sync(coroutine: Coroutine[Any, Any, T]) -> T:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coroutine).result()
