from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import asyncio
import hashlib
import json
from pathlib import Path
import struct
from threading import Barrier
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from sqlalchemy import event, inspect, select, text

from file_tagger.adapters.openrouter.gateway import (
    OPENROUTER_DECISION_MODEL,
    OPENROUTER_EMBEDDING_MODEL,
    OPENROUTER_GENERATION_MODEL,
)
from file_tagger.domain.contracts import GeminiReadiness, ModelProfile, TagDecision
from file_tagger.domain.errors import (
    EmbeddingContextRejectedError,
    GenerationContextRejectedError,
    GeminiUnavailableError,
    CloudCostConfirmationRequiredError,
)
from file_tagger.ollama.readiness import ReadinessReport, RequiredModels
from file_tagger.infrastructure.database import create_session_factory, upgrade_database
from file_tagger.infrastructure.app_paths import AppPaths
from file_tagger.persistence.models import (
    Chunk,
    Document,
    File,
    FileTag,
    ModelProfileRecord,
    Page,
    Tag,
)
from file_tagger.tagging.cache import (
    CachedTagRecommendations,
    DatabaseTagRecommendationCache,
    InMemoryTagRecommendationCache,
)
from file_tagger.tagging.candidate_service import (
    _candidate_set_digest,
    _embed_document_query,
    _generate_candidates,
    _model_digest,
    _split_document_state_text,
    recommend_tags,
    recommend_tags_async,
)
from file_tagger.modern_context import ReadinessSnapshot


class FakeSearch:
    def __init__(self, tags: Sequence[str]) -> None:
        self.tags = tuple(tags)
        self.calls: list[dict[str, Any]] = []

    def search(
        self,
        query: str,
        query_embedding: Sequence[float] | None = None,
        **kwargs: Any,
    ) -> tuple[SimpleNamespace, ...]:
        self.calls.append(
            {
                "query": query,
                "query_embedding": query_embedding,
                **kwargs,
            }
        )
        return (SimpleNamespace(tags=self.tags),)


class FakeGateway:
    def __init__(self, generated: Sequence[str]) -> None:
        self.generated = tuple(generated)
        self.chat_calls: list[dict[str, Any]] = []
        self.decision_calls: list[dict[str, Any]] = []

    async def model_profile(self, role: str, model: str) -> ModelProfile:
        return ModelProfile(
            role=role,  # type: ignore[arg-type]
            model=model,
            digest=f"{role}-digest",
            context_length=32_768,
            capabilities=("completion",) if role == "generation" else ("systemone",),
        )

    async def chat(
        self,
        model: str,
        *,
        messages: Sequence[Mapping[str, Any]],
        schema: Mapping[str, Any] | None = None,
        keep_alive: float | str | None = "5m",
    ) -> str:
        self.chat_calls.append(
            {
                "model": model,
                "messages": messages,
                "schema": schema,
                "keep_alive": keep_alive,
            }
        )
        return json.dumps({"candidates": list(self.generated)})

    async def system_one(
        self,
        model: str,
        *,
        state: Any,
        questions: Mapping[str, Any],
        keep_alive: float | str | None = "5m",
    ) -> SimpleNamespace:
        self.decision_calls.append(
            {
                "model": model,
                "state": state,
                "questions": questions,
                "keep_alive": keep_alive,
            }
        )
        answers = {}
        for index, name in enumerate(questions):
            confidence = 0.9 if index == 0 else 0.55
            answers[name] = {
                "type": "choice",
                "choice": "accept",
                "probabilities": {
                    "accept": confidence,
                    "review": (1.0 - confidence) / 2.0,
                    "reject": (1.0 - confidence) / 2.0,
                },
                "confidence": confidence,
            }
        return SimpleNamespace(answers=answers)


def test_gemini_candidate_and_decision_models_use_injected_gateways() -> None:
    candidate_gateway = FakeGateway(["flooded ruin"])

    class DecisionOnlyGateway:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def model_profile(self, role: str, model: str) -> ModelProfile:
            return ModelProfile(
                role="decision",
                model=model,
                digest="gemini-decision-digest",
                context_length=32_768,
                capabilities=("systemone",),
            )

        async def system_one(
            self,
            model: str,
            *,
            state: Any,
            questions: Mapping[str, Any],
        ) -> SimpleNamespace:
            self.calls.append(
                {"model": model, "state": state, "questions": questions}
            )
            answer = {
                "type": "choice",
                "choice": "accept",
                "probabilities": {"accept": 0.9, "review": 0.05, "reject": 0.05},
                "confidence": 0.9,
            }
            return SimpleNamespace(
                answers={name: answer for name in questions}
            )

    selected_decision_gateway = DecisionOnlyGateway()
    result = recommend_tags(
        "A flooded ruin",
        file_hash="gemini-content",
        extraction_version="docling-v1",
        search=FakeSearch([]),
        candidate_model="gemini-4-hydrogen",
        decision_model="gemini-decision-1",
        gateway=candidate_gateway,
        decision_gateway=selected_decision_gateway,
        semantic_limit=12,
        cost_confirmed=True,
    )

    assert [call["model"] for call in candidate_gateway.chat_calls] == [
        "gemini-4-hydrogen"
    ]
    assert [call["model"] for call in selected_decision_gateway.calls] == [
        "gemini-decision-1"
    ]
    assert {item.tag for item in result.decisions} == {"flooded ruin"}


def test_exact_gemini_candidate_model_without_gateway_raises_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import file_tagger.tagging.candidate_service as candidate_service

    def unexpected_ollama_gateway() -> None:
        raise AssertionError("OllamaGateway must not be constructed")

    monkeypatch.setattr(
        candidate_service,
        "OllamaGateway",
        unexpected_ollama_gateway,
    )

    with pytest.raises(GeminiUnavailableError):
        recommend_tags(
            "A flooded ruin",
            file_hash="gemini-no-candidate-gateway",
            extraction_version="docling-v1",
            search=FakeSearch([]),
            candidate_model="gemini-4-hydrogen",
            decision_model="gemini-decision-1",
        )


def test_exact_gemini_embedding_model_without_embedding_gateway_raises_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import file_tagger.tagging.candidate_service as candidate_service

    def unexpected_ollama_gateway() -> None:
        raise AssertionError("OllamaGateway must not be constructed")

    monkeypatch.setattr(
        candidate_service,
        "OllamaGateway",
        unexpected_ollama_gateway,
    )
    profile = ModelProfile(
        role="embedding",
        model="gemini-embedding-2",
        digest="gemini-embedding-digest",
        context_length=32_768,
        dimensions=768,
        capabilities=("embedding",),
    )

    with pytest.raises(GeminiUnavailableError):
        recommend_tags(
            "A flooded ruin",
            file_hash="gemini-no-embedding-gateway",
            extraction_version="docling-v1",
            search=FakeSearch([]),
            candidate_model="inkling-2-mini",
            decision_model="nimble:9b",
            embedding_profile=profile,
        )


def test_exact_gemini_embedding_profile_rejects_generation_gateway_reuse() -> None:
    profile = ModelProfile(
        role="embedding",
        model="gemini-embedding-2",
        digest="gemini-embedding-digest",
        context_length=32_768,
        dimensions=768,
        capabilities=("embedding",),
    )
    generation_gateway = FakeGateway(["flooded ruin"])

    with pytest.raises(
        GeminiUnavailableError,
        match="The Gemini embedding gateway is unavailable.",
    ):
        recommend_tags(
            "A flooded ruin",
            file_hash="gemini-reused-embedding-gateway",
            extraction_version="docling-v1",
            search=FakeSearch([]),
            candidate_model="inkling-2-mini",
            decision_model="nimble:9b",
            gateway=generation_gateway,
            embedding_gateway=generation_gateway,
            embedding_profile=profile,
            query_embedding=(0.0,),
        )


def test_exact_gemini_embedding_profile_rejects_gateway_without_gemini_provider() -> None:
    profile = ModelProfile(
        role="embedding",
        model="gemini-embedding-2",
        digest="gemini-embedding-digest",
        context_length=32_768,
        dimensions=768,
        capabilities=("embedding",),
    )

    class DuckTypedEmbeddingGateway:
        async def embed(
            self,
            model: str,
            text: str | Sequence[str],
            **kwargs: Any,
        ) -> tuple[tuple[float, ...], ...]:
            return ((0.0,),)

    with pytest.raises(
        GeminiUnavailableError,
        match="The Gemini embedding gateway is unavailable.",
    ):
        recommend_tags(
            "A flooded ruin",
            file_hash="gemini-unmarked-embedding-gateway",
            extraction_version="docling-v1",
            search=FakeSearch([]),
            candidate_model="inkling-2-mini",
            decision_model="nimble:9b",
            gateway=FakeGateway(["flooded ruin"]),
            embedding_gateway=DuckTypedEmbeddingGateway(),
            embedding_profile=profile,
            query_embedding=(0.0,),
        )


def test_exact_gemini_embedding_profile_accepts_distinct_gemini_gateway() -> None:
    profile = ModelProfile(
        role="embedding",
        model="gemini-embedding-2",
        digest="gemini-embedding-digest",
        context_length=32_768,
        dimensions=768,
        capabilities=("embedding",),
    )

    class GeminiEmbeddingGateway:
        provider = "gemini"

        async def embed(
            self,
            model: str,
            text: str | Sequence[str],
            **kwargs: Any,
        ) -> tuple[tuple[float, ...], ...]:
            return ((0.0,),)

    result = recommend_tags(
        "A flooded ruin",
        file_hash="gemini-distinct-embedding-gateway",
        extraction_version="docling-v1",
        search=FakeSearch([]),
        candidate_model="inkling-2-mini",
        decision_model="nimble:9b",
        gateway=FakeGateway(["flooded ruin"]),
        embedding_gateway=GeminiEmbeddingGateway(),
        embedding_profile=profile,
        query_embedding=(0.0,),
    )

    assert result is not None


def test_openrouter_embedding_gateway_is_accepted() -> None:
    profile = ModelProfile(
        role="embedding",
        model="gemini-embedding-2",
        digest="gemini-embedding-digest",
        context_length=32_768,
        dimensions=768,
        capabilities=("embedding",),
    )

    class OpenRouterEmbeddingGateway:
        provider = "openrouter"

        async def embed(
            self,
            model: str,
            text: str | Sequence[str],
            **kwargs: Any,
        ) -> tuple[tuple[float, ...], ...]:
            return ((0.0,),)

    result = recommend_tags(
        "A flooded ruin",
        file_hash="openrouter-distinct-embedding-gateway",
        extraction_version="docling-v1",
        search=FakeSearch([]),
        candidate_model="inkling-2-mini",
        decision_model="nimble:9b",
        gateway=FakeGateway(["flooded ruin"]),
        embedding_gateway=OpenRouterEmbeddingGateway(),
        embedding_profile=profile,
        query_embedding=(0.0,),
    )

    assert result is not None


def test_tag_query_embedding_splits_context_rejections() -> None:
    document_state = "left paragraph\n\nright paragraph"
    profile = ModelProfile(
        role="embedding",
        model="embeddinggemma-2:270m",
        digest="embedding-digest",
        context_length=128,
        dimensions=2,
    )

    class RejectingEmbeddingGateway(FakeGateway):
        def __init__(self) -> None:
            super().__init__([])
            self.embedding_calls: list[dict[str, Any]] = []

        async def embed(
            self,
            model: str,
            text: str | Sequence[str],
            *,
            dimensions: int | None = None,
            truncate: bool = False,
            keep_alive: float | str | None = "5m",
        ) -> tuple[tuple[float, ...], ...]:
            assert isinstance(text, str)
            self.embedding_calls.append(
                {
                    "model": model,
                    "text": text,
                    "dimensions": dimensions,
                    "truncate": truncate,
                    "keep_alive": keep_alive,
                }
            )
            if len(text) > 12:
                raise EmbeddingContextRejectedError(
                    "Embedding input exceeded the model context without truncation."
                )
            if "left" in text:
                return ((1.0, 0.0),)
            if "right" in text:
                return ((0.0, 1.0),)
            return ((0.5, 0.5),)

    gateway = RejectingEmbeddingGateway()
    search = FakeSearch(["existing"])

    recommend_tags(
        document_state,
        file_hash="same-content",
        extraction_version="docling-v1",
        search=search,
        gateway=gateway,
        candidate_model_digest="candidate-digest",
        decision_model_digest="decision-digest",
        embedding_profile=profile,
        max_candidates=4,
    )

    query_embedding = search.calls[0]["query_embedding"]
    assert abs(query_embedding[0] - 0.5) < 0.1
    assert abs(query_embedding[1] - 0.5) < 0.1
    assert gateway.embedding_calls[0]["text"] == document_state
    paragraph_split = _split_document_state_text(document_state)
    assert paragraph_split is not None
    assert paragraph_split[0] + paragraph_split[1] == document_state
    assert len(gateway.embedding_calls) >= 3
    assert all(call["truncate"] is False for call in gateway.embedding_calls)
    assert all(
        call["dimensions"] == 2
        and (call["text"] in document_state or call["text"] == document_state)
        for call in gateway.embedding_calls
    )


def test_tag_query_split_preserves_exact_document_state() -> None:
    document_state = "left paragraph\n\nright paragraph"

    split = _split_document_state_text(document_state)

    assert split == ("left paragraph", "\n\nright paragraph")


def test_tag_query_split_keeps_heading_marker_with_heading() -> None:
    document_state = "Intro\n# Heading\nBody"

    split = _split_document_state_text(document_state)

    assert split == ("Intro", "\n# Heading\nBody")


def test_tag_query_split_does_not_break_unicode_grapheme() -> None:
    split = _split_document_state_text("A👩‍💻B")

    assert split == ("A", "👩‍💻B")


def test_tag_query_embedding_rejects_unsplittable_text() -> None:
    profile = ModelProfile(
        role="embedding",
        model="embeddinggemma-2:270m",
        digest="embedding-digest",
        context_length=128,
        dimensions=2,
    )

    class UnsplittableEmbeddingGateway:
        async def embed(
            self,
            model: str,
            text: str | Sequence[str],
            *,
            dimensions: int | None = None,
            truncate: bool = False,
            keep_alive: float | str | None = "5m",
        ) -> tuple[tuple[float, ...], ...]:
            del model, text, dimensions, truncate, keep_alive
            raise EmbeddingContextRejectedError(
                "Embedding input exceeded the model context without truncation."
            )

    with pytest.raises(EmbeddingContextRejectedError, match="unsplittable"):
        asyncio.run(
            _embed_document_query(
                UnsplittableEmbeddingGateway(),
                "x",
                profile,
            )
        )


def test_candidate_chat_splits_context_rejections() -> None:
    document_state = "left paragraph\n\nright paragraph"

    class ContextSplittingGateway:
        def __init__(self) -> None:
            self.chat_calls: list[dict[str, Any]] = []

        async def chat(
            self,
            model: str,
            *,
            messages: Sequence[Mapping[str, Any]],
            schema: Mapping[str, Any] | None = None,
            keep_alive: float | str | None = "5m",
        ) -> str:
            del model, schema, keep_alive
            self.chat_calls.append({"messages": messages})
            content = str(messages[1]["content"])
            if content.endswith(document_state):
                raise GenerationContextRejectedError("generation context rejected")
            if "left" in content:
                candidates = ("left-tag", "shared", "existing")
            elif "right" in content:
                candidates = ("right-tag", "shared", "existing")
            else:
                candidates = ("shared",)
            return json.dumps({"candidates": candidates})

    gateway = ContextSplittingGateway()

    result = asyncio.run(
        _generate_candidates(
            gateway,
            document_state=document_state,
            model="inkling-2-mini",
            limit=4,
            existing=("existing",),
        )
    )

    assert len(gateway.chat_calls) >= 3
    assert document_state in str(gateway.chat_calls[0]["messages"][1]["content"])
    for call in gateway.chat_calls[1:]:
        content = str(call["messages"][1]["content"])
        assert document_state not in content
    assert len(result) <= 4
    assert len(set(result)) == len(result)
    assert sum(candidate == "shared" for candidate in result) == 1
    assert "existing" not in result


def test_candidate_chat_filters_semantic_duplicates_but_keeps_catalog_matches() -> None:
    class CatalogAwareGateway:
        async def chat(
            self,
            model: str,
            *,
            messages: Sequence[Mapping[str, Any]],
            schema: Mapping[str, Any] | None = None,
            keep_alive: float | str | None = "5m",
        ) -> str:
            del model, messages, schema, keep_alive
            return json.dumps(
                {"candidates": ["SHADOWDARK", "Adventure", "new tag"]}
            )

    result = asyncio.run(
        _generate_candidates(
            CatalogAwareGateway(),
            document_state="A fantasy adventure.",
            model="inkling-2-mini",
            limit=4,
            existing=("SHADOWDARK",),
            catalog=("Adventure",),
        )
    )

    assert "SHADOWDARK" not in result
    assert "Adventure" in result
    assert "new tag" in result


def test_candidate_chat_rejects_unsplittable_text() -> None:
    class UnsplittableCandidateGateway:
        async def chat(
            self,
            model: str,
            *,
            messages: Sequence[Mapping[str, Any]],
            schema: Mapping[str, Any] | None = None,
            keep_alive: float | str | None = "5m",
        ) -> str:
            del model, messages, schema, keep_alive
            raise GenerationContextRejectedError("generation context rejected")

    with pytest.raises(GenerationContextRejectedError, match="unsplittable"):
        asyncio.run(
            _generate_candidates(
                UnsplittableCandidateGateway(),
                document_state="x",
                model="inkling-2-mini",
                limit=4,
                existing=(),
            )
        )


def test_model_digest_change_invalidates_cached_tags() -> None:
    cache = InMemoryTagRecommendationCache()
    stored = CachedTagRecommendations(
        file_hash="abc123",
        extraction_version="docling-v1",
        candidate_model_digest="old",
        decision_model_digest="old",
        decisions=(
            TagDecision(tag="research", decision="accept", confidence=0.9),
        ),
    )

    cache.store(stored)

    assert cache.lookup(stored.file_hash, model_digest="old") == stored
    assert cache.lookup(stored.file_hash, model_digest="new") is None


def test_recommendations_prefer_existing_tags_and_require_low_confidence_review() -> None:
    search = FakeSearch(["Research", "reference"])
    gateway = FakeGateway(["research", "New", " new ", "invoice"])
    cache = InMemoryTagRecommendationCache()

    result = recommend_tags(
        "A new research report with reference material.",
        file_hash="abc123",
        extraction_version="docling-v1",
        search=search,
        gateway=gateway,
        cache=cache,
        candidate_model="inkling-2-mini",
        decision_model="nimble:9b",
        max_candidates=4,
        confirmation_threshold=0.7,
    )

    assert [item.tag for item in result.decisions] == [
        "Research",
        "reference",
        "New",
        "invoice",
    ]
    assert result.decisions[0].decision == "accept"
    assert result.decisions[0].is_new is False
    assert result.decisions[1].decision == "review"
    assert result.decisions[2].decision == "review"
    assert result.decisions[2].is_new is True
    assert result.requires_confirmation == ("reference", "New", "invoice")
    assert len(gateway.decision_calls[0]["questions"]) == 4
    assert search.calls[0]["query"] == "A new research report with reference material."
    assert "Research" in gateway.chat_calls[0]["messages"][1]["content"]
    assert "reference" in gateway.chat_calls[0]["messages"][1]["content"]


def test_generation_quota_caps_at_twelve_with_large_candidate_envelope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import file_tagger.tagging.candidate_service as candidate_service

    existing = tuple(f"existing-{index:02d}" for index in range(12))
    captured_limits: list[int] = []

    async def capture_generate_candidates(
        gateway: Any,
        **kwargs: Any,
    ) -> tuple[str, ...]:
        captured_limits.append(kwargs["limit"])
        return ()

    monkeypatch.setattr(
        candidate_service,
        "_generate_candidates",
        capture_generate_candidates,
    )

    gateway = FakeGateway([])
    recommend_tags(
        "A document with a large existing semantic catalog.",
        file_hash="large-catalog-quota",
        extraction_version="docling-v1",
        search=FakeSearch(existing),
        gateway=gateway,
        candidate_model="inkling-2-mini",
        decision_model="nimble:9b",
        max_candidates=24,
        semantic_limit=12,
    )

    assert captured_limits == [12]


def test_generation_quota_accounts_for_bounded_semantic_existing_tags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import file_tagger.tagging.candidate_service as candidate_service

    captured_limits: list[int] = []

    async def capture_generate_candidates(
        gateway: Any,
        **kwargs: Any,
    ) -> tuple[str, ...]:
        captured_limits.append(kwargs["limit"])
        return ()

    monkeypatch.setattr(
        candidate_service,
        "_generate_candidates",
        capture_generate_candidates,
    )

    gateway = FakeGateway([])
    recommend_tags(
        "A document with semantic existing tags.",
        file_hash="bounded-existing-quota",
        extraction_version="docling-v1",
        search=FakeSearch(["existing-a", "existing-b"]),
        gateway=gateway,
        candidate_model="inkling-2-mini",
        decision_model="nimble:9b",
        max_candidates=4,
        semantic_limit=12,
    )

    assert captured_limits == [2]


def test_recommendations_use_existing_tag_spelling_case_insensitively() -> None:
    search = FakeSearch(["SHADOWDARK"])
    gateway = FakeGateway(["shadowdark", "new tag"])
    cache = InMemoryTagRecommendationCache()

    result = recommend_tags(
        "A fantasy adventure.",
        file_hash="case-insensitive-existing",
        extraction_version="docling-v1",
        search=search,
        gateway=gateway,
        cache=cache,
        existing_tags=("Adventure", "Shadowdark"),
        max_candidates=4,
        confirmation_threshold=0.7,
    )

    assert [item.tag for item in result.decisions] == ["Shadowdark", "new tag"]
    assert result.decisions[0].decision == "accept"
    assert result.decisions[0].is_new is False
    assert result.decisions[1].decision == "review"
    assert result.decisions[1].is_new is True


def test_generation_prompt_contains_the_full_existing_tag_catalog() -> None:
    search = FakeSearch([])
    gateway = FakeGateway(["Adventure", "new tag"])
    cache = InMemoryTagRecommendationCache()

    recommend_tags(
        "A fantasy adventure.",
        file_hash="catalog-prompt",
        extraction_version="docling-v1",
        search=search,
        gateway=gateway,
        cache=cache,
        existing_tags=("Adventure", "Shadowdark", "Treasure Table"),
        max_candidates=4,
        confirmation_threshold=0.7,
    )

    prompt = gateway.chat_calls[0]["messages"][1]["content"]
    assert "Adventure" in prompt
    assert "Shadowdark" in prompt
    assert "Treasure Table" in prompt


def test_recommendations_are_cache_hits_without_repeating_model_requests() -> None:
    search = FakeSearch(["Research"])
    gateway = FakeGateway(["invoice"])
    cache = InMemoryTagRecommendationCache()
    kwargs = {
        "file_hash": "abc123",
        "extraction_version": "docling-v1",
        "search": search,
        "gateway": gateway,
        "cache": cache,
        "candidate_model_digest": "generation-old",
        "decision_model_digest": "decision-old",
    }

    first = recommend_tags("research report", **kwargs)
    second = recommend_tags("research report", **kwargs)

    assert first.served_from_cache is False
    assert second.served_from_cache is True
    assert second == first.model_copy(update={"served_from_cache": True})
    assert len(gateway.chat_calls) == 1
    assert len(gateway.decision_calls) == 1
    assert len(search.calls) == 2


def test_force_refresh_bypasses_cache_and_replaces_persistent_result() -> None:
    search = FakeSearch(["Research"])
    gateway = FakeGateway(["invoice"])
    cache = InMemoryTagRecommendationCache()
    kwargs = {
        "file_hash": "abc123",
        "file_path": r"C:\docs\report.md",
        "extraction_version": "docling-v1",
        "search": search,
        "gateway": gateway,
        "cache": cache,
        "candidate_model_digest": "generation-old",
        "decision_model_digest": "decision-old",
    }

    first = recommend_tags("research report", **kwargs)
    second = recommend_tags("research report", force_refresh=True, **kwargs)

    assert len(gateway.chat_calls) == 2
    assert len(gateway.decision_calls) == 2
    assert second.cached_at >= first.cached_at
    assert cache.lookup(
        "abc123",
        file_path=r"C:\docs\report.md",
        extraction_version="docling-v1",
        candidate_model_digest="generation-old",
        decision_model_digest="decision-old",
        document_state_digest=second.document_state_digest,
    ) == second


def test_cache_does_not_cross_target_file_boundaries_with_duplicate_content() -> None:
    search = FakeSearch(["Research"])
    gateway = FakeGateway(["invoice"])
    cache = InMemoryTagRecommendationCache()

    first = recommend_tags(
        "Filename: first.md\nreport",
        file_hash="same-content",
        file_path=r"C:\docs\first.md",
        extraction_version="docling-v1",
        search=search,
        gateway=gateway,
        cache=cache,
        candidate_model_digest="generation-old",
        decision_model_digest="decision-old",
    )
    second = recommend_tags(
        "Filename: second.md\nreport",
        file_hash="same-content",
        file_path=r"C:\docs\second.md",
        extraction_version="docling-v1",
        search=search,
        gateway=gateway,
        cache=cache,
        candidate_model_digest="generation-old",
        decision_model_digest="decision-old",
    )

    assert first.file_path == r"C:\docs\first.md"
    assert second.file_path == r"C:\docs\second.md"
    assert first.document_state_digest != second.document_state_digest
    assert len(gateway.chat_calls) == 2
    assert len(gateway.decision_calls) == 2


def test_existing_tag_catalog_change_invalidates_cache() -> None:
    search = FakeSearch([])
    gateway = FakeGateway(["invoice"])
    cache = InMemoryTagRecommendationCache()
    kwargs = {
        "file_hash": "catalog-cache",
        "extraction_version": "docling-v1",
        "search": search,
        "gateway": gateway,
        "cache": cache,
    }

    recommend_tags(
        "a fantasy adventure",
        existing_tags=("Adventure",),
        **kwargs,
    )
    recommend_tags(
        "a fantasy adventure",
        existing_tags=("Shadowdark",),
        **kwargs,
    )

    assert len(gateway.chat_calls) == 2
    assert len(gateway.decision_calls) == 2


def test_candidate_set_digest_collapses_internal_whitespace() -> None:
    assert _candidate_set_digest(("Shadow   Dark",)) == _candidate_set_digest(("Shadow Dark",))


def test_candidate_digest_preserves_bounded_order_and_refreshes_exact_spelling() -> None:
    search = FakeSearch(["Research", "invoice", "ignored"])
    gateway = FakeGateway([])
    cache = InMemoryTagRecommendationCache()
    kwargs = {
        "file_hash": "abc123",
        "extraction_version": "docling-v1",
        "search": search,
        "gateway": gateway,
        "cache": cache,
        "candidate_model_digest": "generation-v1",
        "decision_model_digest": "decision-v1",
        "max_candidates": 2,
    }

    first = recommend_tags("research invoice", **kwargs)
    search.tags = ("research", " INVOICE ", "ignored-change")
    same_catalog = recommend_tags("research invoice", **kwargs)
    search.tags = ("invoice", "Research", "ignored")
    reordered_catalog = recommend_tags("research invoice", **kwargs)

    assert [item.tag for item in first.decisions] == ["Research", "invoice"]
    assert [item.tag for item in same_catalog.decisions] == ["research", "INVOICE"]
    assert same_catalog.candidate_set_digest == first.candidate_set_digest
    assert reordered_catalog.candidate_set_digest == first.candidate_set_digest
    assert len(search.calls) == 3
    assert len(gateway.chat_calls) == 0
    assert len(gateway.decision_calls) == 1


def test_exact_extraction_and_model_identities_are_part_of_cache_key() -> None:
    cache = InMemoryTagRecommendationCache()
    stored = CachedTagRecommendations(
        file_hash="abc123",
        extraction_version="docling-v1",
        candidate_model_digest="candidate-v1",
        decision_model_digest="decision-v1",
        candidate_set_digest="catalog-v1",
        max_candidates=4,
        confirmation_threshold=0.7,
        decisions=(),
    )
    cache.store(stored)

    assert (
        cache.lookup(
            stored.file_hash,
            extraction_version="docling-v1",
            candidate_model_digest="candidate-v1",
            decision_model_digest="decision-v1",
            candidate_set_digest="catalog-v1",
            max_candidates=4,
            confirmation_threshold=0.7,
        )
        == stored
    )
    assert (
        cache.lookup(
            stored.file_hash,
            extraction_version="docling-v2",
            candidate_model_digest="candidate-v1",
            decision_model_digest="decision-v1",
            candidate_set_digest="catalog-v1",
            max_candidates=4,
            confirmation_threshold=0.7,
        )
        is None
    )
    assert (
        cache.lookup(
            stored.file_hash,
            extraction_version="docling-v1",
            candidate_model_digest="candidate-v2",
            decision_model_digest="decision-v1",
            candidate_set_digest="catalog-v1",
        )
        is None
    )
    assert (
        cache.lookup(
            stored.file_hash,
            extraction_version="docling-v1",
            candidate_model_digest="candidate-v1",
            decision_model_digest="decision-v1",
            candidate_set_digest="catalog-v2",
            max_candidates=4,
            confirmation_threshold=0.7,
        )
        is None
    )
    assert (
        cache.lookup(
            stored.file_hash,
            extraction_version="docling-v1",
            candidate_model_digest="candidate-v1",
            decision_model_digest="decision-v1",
            candidate_set_digest="catalog-v1",
            max_candidates=3,
            confirmation_threshold=0.7,
        )
        is None
    )
    assert (
        cache.lookup(
            stored.file_hash,
            extraction_version="docling-v1",
            candidate_model_digest="candidate-v1",
            decision_model_digest="decision-v1",
            candidate_set_digest="catalog-v1",
            max_candidates=4,
            confirmation_threshold=0.6,
        )
        is None
    )


def test_tag_suggestion_cache_identity_version_is_v2() -> None:
    from file_tagger.tag_suggestion import TAG_SUGGESTION_EXTRACTION_VERSION

    assert TAG_SUGGESTION_EXTRACTION_VERSION == "tag-suggestion-state-v2"


def test_database_cache_round_trips_typed_recommendations(tmp_path: Path) -> None:
    database_path = tmp_path / "tag-cache.sqlite3"
    upgrade_database(database_path)
    session_factory = create_session_factory(database_path)
    with session_factory.begin() as session:
        file = File(
            canonical_path=r"C:\docs\report.md",
            content_hash="abc123",
            size_bytes=10,
            mtime_ns=1,
            mime_type="text/markdown",
        )
        session.add(file)
        session.flush()
        DatabaseTagRecommendationCache(session).store(
            CachedTagRecommendations(
                file_id=file.id,
                file_path=file.canonical_path,
                file_hash="abc123",
                extraction_version="docling-v1",
                candidate_model_digest="candidate-v1",
                decision_model_digest="decision-v1",
                candidate_set_digest="catalog-v1",
                max_candidates=4,
                confirmation_threshold=0.7,
                decisions=(
                    TagDecision(
                        tag="research",
                        decision="review",
                        confidence=0.55,
                        is_new=True,
                    ),
                ),
            )
        )

    with session_factory() as session:
        cached = DatabaseTagRecommendationCache(session).lookup(
            "abc123",
            extraction_version="docling-v1",
            candidate_model_digest="candidate-v1",
            decision_model_digest="decision-v1",
            candidate_set_digest="catalog-v1",
            max_candidates=4,
            confirmation_threshold=0.7,
        )
        columns = {column["name"] for column in inspect(session.get_bind()).get_columns(
            "tag_suggestion_cache"
        )}

    assert cached is not None
    assert cached.decisions == (
        TagDecision(
            tag="research",
            decision="review",
            confidence=0.55,
            is_new=True,
        ),
    )
    assert {
        "extraction_version",
        "candidate_model_digest",
        "decision_model_digest",
        "candidate_set_digest",
        "max_candidates",
        "confirmation_threshold",
        "document_state_digest",
    } <= columns


def test_database_cache_creates_identity_for_unindexed_file(tmp_path: Path) -> None:
    database_path = tmp_path / "unindexed-tag-cache.sqlite3"
    upgrade_database(database_path)
    session_factory = create_session_factory(database_path)
    canonical_path = str((tmp_path / "new-document.pdf").resolve())

    with session_factory.begin() as session:
        DatabaseTagRecommendationCache(session).store(
            CachedTagRecommendations(
                file_path=canonical_path,
                file_hash="new-document-hash",
                document_state_digest="document-state-v1",
                extraction_version="docling-v1",
                candidate_model_digest="candidate-v1",
                decision_model_digest="decision-v1",
                candidate_set_digest="catalog-v1",
                max_candidates=4,
                confirmation_threshold=0.7,
                decisions=(),
            )
        )

    with session_factory() as session:
        file = session.scalar(
            select(File).where(File.canonical_path == canonical_path)
        )
        cached = DatabaseTagRecommendationCache(session).lookup(
            "new-document-hash",
            file_path=canonical_path,
            document_state_digest="document-state-v1",
            extraction_version="docling-v1",
        )

    assert file is not None
    assert file.content_hash == "new-document-hash"
    assert file.indexing_state == "not_indexed"
    assert cached is not None
    assert cached.file_id == file.id


def test_database_cache_lookup_is_scoped_to_the_target_file(tmp_path: Path) -> None:
    database_path = tmp_path / "duplicate-tag-cache.sqlite3"
    upgrade_database(database_path)
    session_factory = create_session_factory(database_path)
    with session_factory.begin() as session:
        files = [
            File(
                canonical_path=path,
                content_hash="same-content",
                size_bytes=10,
                mtime_ns=index,
                mime_type="text/markdown",
            )
            for index, path in enumerate(
                (r"C:\docs\first.md", r"C:\docs\second.md"),
                start=1,
            )
        ]
        session.add_all(files)
        session.flush()
        for file in files:
            DatabaseTagRecommendationCache(session).store(
                CachedTagRecommendations(
                    file_id=file.id,
                    file_path=file.canonical_path,
                    file_hash="same-content",
                    document_state_digest=f"state-{file.id}",
                    extraction_version="docling-v1",
                    candidate_model_digest="candidate-v1",
                    decision_model_digest="decision-v1",
                    candidate_set_digest="catalog-v1",
                    max_candidates=4,
                    confirmation_threshold=0.7,
                    decisions=(),
                )
            )

    with session_factory() as session:
        first = DatabaseTagRecommendationCache(session).lookup(
            "same-content",
            file_path=r"C:\docs\first.md",
            document_state_digest="state-1",
            extraction_version="docling-v1",
        )
        second = DatabaseTagRecommendationCache(session).lookup(
            "same-content",
            file_path=r"C:\docs\second.md",
            document_state_digest="state-2",
            extraction_version="docling-v1",
        )
        wrong = DatabaseTagRecommendationCache(session).lookup(
            "same-content",
            file_path=r"C:\docs\second.md",
            document_state_digest="state-1",
            extraction_version="docling-v1",
        )

    assert first is not None and first.file_path == r"C:\docs\first.md"
    assert second is not None and second.file_path == r"C:\docs\second.md"
    assert wrong is None


def test_database_cache_store_is_safe_across_separate_sessions(tmp_path: Path) -> None:
    database_path = tmp_path / "concurrent-tag-cache.sqlite3"
    upgrade_database(database_path)
    session_factory = create_session_factory(database_path)
    with session_factory.begin() as session:
        file = File(
            canonical_path=r"C:\docs\concurrent.md",
            content_hash="concurrent-hash",
            size_bytes=10,
            mtime_ns=1,
            mime_type="text/markdown",
        )
        session.add(file)
        session.flush()
        file_id = file.id

    insert_barrier = Barrier(2)
    engine = session_factory.kw["bind"]

    def synchronize_cache_inserts(
        connection: Any,
        cursor: Any,
        statement: str,
        parameters: Any,
        context: Any,
        executemany: bool,
    ) -> None:
        del connection, cursor, parameters, context, executemany
        if "insert into tag_suggestion_cache" in statement.lower():
            insert_barrier.wait(timeout=5)

    event.listen(engine, "before_cursor_execute", synchronize_cache_inserts)

    def store(tag: str) -> None:
        with session_factory.begin() as session:
            DatabaseTagRecommendationCache(session).store(
                CachedTagRecommendations(
                    file_id=file_id,
                    file_path=r"C:\docs\concurrent.md",
                    file_hash="concurrent-hash",
                    extraction_version="docling-v1",
                    candidate_model_digest="candidate-v1",
                    decision_model_digest="decision-v1",
                    candidate_set_digest="catalog-v1",
                    max_candidates=4,
                    confirmation_threshold=0.7,
                    decisions=(
                        TagDecision(
                            tag=tag,
                            decision="accept",
                            confidence=0.9,
                        ),
                    ),
                )
            )

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(store, tag) for tag in ("first", "second")]
            for future in futures:
                future.result(timeout=10)
    finally:
        event.remove(engine, "before_cursor_execute", synchronize_cache_inserts)

    with session_factory() as session:
        cached = DatabaseTagRecommendationCache(session).lookup(
            "concurrent-hash",
            extraction_version="docling-v1",
            candidate_model_digest="candidate-v1",
            decision_model_digest="decision-v1",
            candidate_set_digest="catalog-v1",
            max_candidates=4,
            confirmation_threshold=0.7,
        )

    assert cached is not None
    assert cached.decisions[0].tag in {"first", "second"}


def test_generation_is_bounded_before_decision() -> None:
    gateway = FakeGateway([f"tag-{index}" for index in range(10)])

    result = recommend_tags(
        "report",
        file_hash="bounded",
        extraction_version="v1",
        search=FakeSearch(["existing"]),
        gateway=gateway,
        max_candidates=3,
    )

    assert [item.tag for item in result.decisions] == [
        "existing",
        "tag-0",
        "tag-1",
    ]


def test_low_confidence_rejection_still_requires_confirmation() -> None:
    class RejectingGateway(FakeGateway):
        async def system_one(
            self,
            model: str,
            *,
            state: Any,
            questions: Mapping[str, Any],
            keep_alive: float | str | None = "5m",
        ) -> SimpleNamespace:
            result = await super().system_one(
                model,
                state=state,
                questions=questions,
                keep_alive=keep_alive,
            )
            for answer in result.answers.values():
                answer["choice"] = "reject"
                answer["confidence"] = 0.55
                answer["probabilities"] = {
                    "accept": 0.225,
                    "review": 0.225,
                    "reject": 0.55,
                }
            return result

    result = recommend_tags(
        "report",
        file_hash="review",
        extraction_version="v1",
        search=FakeSearch([]),
        gateway=RejectingGateway(["possibly-relevant"]),
        candidate_model_digest="candidate",
        decision_model_digest="decision",
        confirmation_threshold=0.7,
    )

    assert result.decisions[0].decision == "review"
    assert result.requires_confirmation == ("possibly-relevant",)


def _seed_production_chunk(
    session: Any,
    *,
    path: Path,
    stable_id: str,
    text_value: str,
    vector: tuple[float, ...],
    tags: Sequence[str],
    model_digest: str,
    index_version: str,
) -> None:
    file = File(
        canonical_path=str(path.resolve()),
        mime_type="text/markdown",
        indexing_state="indexed",
    )
    session.add(file)
    session.flush()
    document = Document(
        file_id=file.id,
        revision=1,
        file_hash=f"hash-{stable_id}",
        extraction_version="test",
        parser="test",
        page_count=1,
        extraction_status="complete",
        diagnostics=[],
    )
    session.add(document)
    session.flush()
    page = Page(
        document_id=document.id,
        page_number=1,
        ordinal=0,
        text=text_value,
        markdown=text_value,
        headings=[],
        quality="good",
    )
    session.add(page)
    session.flush()
    chunk = Chunk(
        stable_id=stable_id,
        document_id=document.id,
        page_id=page.id,
        ordinal=0,
        text=text_value,
        content_hash=f"content-{stable_id}",
        model_digest=model_digest,
        index_version=index_version,
    )
    session.add(chunk)
    session.flush()
    session.execute(
        text(
            "INSERT INTO chunk_embeddings_256 "
            "(chunk_id, embedding) VALUES (:chunk_id, :embedding)"
        ),
        {
            "chunk_id": chunk.id,
            "embedding": struct.pack("<256f", *vector),
        },
    )
    for tag_name in tags:
        tag = Tag(name=tag_name)
        session.add(tag)
        session.flush()
        session.add(FileTag(file_id=file.id, tag_id=tag.id))


def test_production_tag_suggester_uses_semantic_hybrid_search_and_new_quota(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger.tag_suggestion import TagSuggester

    data_dir = tmp_path / "app-data"
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(data_dir))
    paths = AppPaths.discover()
    upgrade_database(paths.database)
    profile = ModelProfile(
        role="embedding",
        model="embeddinggemma-2:270m",
        digest="sha256:embedding",
        context_length=32_768,
        dimensions=256,
        capabilities=("embedding",),
    )
    assert profile.default_index_version is not None
    relevant_vector = (1.0, 0.0, *((0.0,) * 254))
    irrelevant_vector = (0.0, 1.0, *((0.0,) * 254))
    factory = create_session_factory(paths.database)
    with factory.begin() as session:
        session.add(
            ModelProfileRecord(
                role=profile.role,
                model=profile.model,
                digest=profile.digest,
                dimensions=profile.dimensions,
                context_length=profile.context_length,
                index_version=profile.default_index_version,
                capabilities=list(profile.capabilities),
                benchmark_data={},
            )
        )
        _seed_production_chunk(
            session,
            path=tmp_path / "semantic-map.md",
            stable_id="semantic-map",
            text_value="A catalog of subterranean cartography.",
            vector=relevant_vector,
            tags=tuple(f"existing-{index:02d}" for index in range(26)),
            model_digest=profile.digest,
            index_version=profile.default_index_version,
        )
        _seed_production_chunk(
            session,
            path=tmp_path / "unrelated-ledger.md",
            stable_id="unrelated-ledger",
            text_value="Quarterly invoices and account balances.",
            vector=irrelevant_vector,
            tags=("invoice-only",),
            model_digest=profile.digest,
            index_version=profile.default_index_version,
        )

    source = tmp_path / "friendly-woodland-animal.txt"
    source.write_text("friendly woodland animal habitat", encoding="utf-8")

    class EmbeddingGateway(FakeGateway):
        def __init__(self) -> None:
            super().__init__([f"new-{index:02d}" for index in range(12)])
            self.embedding_calls: list[dict[str, Any]] = []

        async def embed(
            self,
            model: str,
            text: str | Sequence[str],
            *,
            dimensions: int | None = None,
            truncate: bool = False,
            keep_alive: float | str | None = "5m",
        ) -> tuple[tuple[float, ...], ...]:
            self.embedding_calls.append(
                {
                    "model": model,
                    "text": text,
                    "dimensions": dimensions,
                    "truncate": truncate,
                    "keep_alive": keep_alive,
                }
            )
            return (relevant_vector,)

    gateway = EmbeddingGateway()
    result = TagSuggester(
        SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
        gateway=gateway,
        cache=InMemoryTagRecommendationCache(),
        modern_runtime=SimpleNamespace(
            session_factory=factory,
            embedding_profile=profile,
            candidate_model="inkling-2-mini",
            decision_model="nimble:9b",
        ),
    ).recommend_tags_for_file(str(source))

    assert len(result.decisions) == 24
    assert sum(not item.is_new for item in result.decisions) == 12
    assert sum(item.is_new for item in result.decisions) == 12
    assert "invoice-only" not in {item.tag for item in result.decisions}
    assert {item.tag for item in result.decisions if item.is_new} == {
        f"new-{index:02d}" for index in range(12)
    }
    assert len(gateway.embedding_calls) == 1
    assert "friendly woodland animal habitat" in str(gateway.embedding_calls[0]["text"])


def test_production_tag_suggester_uses_runtime_selected_embedding_profile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger.tag_suggestion import TagSuggester

    data_dir = tmp_path / "app-data"
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(data_dir))
    paths = AppPaths.discover()
    upgrade_database(paths.database)
    profile_a = ModelProfile(
        role="embedding",
        model="embedding-a",
        digest="sha256:embedding-a",
        context_length=32_768,
        dimensions=256,
        capabilities=("embedding",),
    )
    profile_b = ModelProfile(
        role="embedding",
        model="embedding-b",
        digest="sha256:embedding-b",
        context_length=32_768,
        dimensions=512,
        capabilities=("embedding",),
    )
    decision_profile = ModelProfile(
        role="decision",
        model="decision-a",
        digest="sha256:decision-a",
        context_length=32_768,
        capabilities=("systemone",),
    )
    generation_profile = ModelProfile(
        role="generation",
        model="candidate-a",
        digest="sha256:candidate-a",
        context_length=32_768,
        capabilities=("completion",),
    )
    factory = create_session_factory(paths.database)
    with factory.begin() as session:
        for profile in (profile_a, profile_b):
            session.add(
                ModelProfileRecord(
                    role=profile.role,
                    model=profile.model,
                    digest=profile.digest,
                    dimensions=profile.dimensions,
                    context_length=profile.context_length,
                    index_version=profile.default_index_version,
                    capabilities=list(profile.capabilities),
                    benchmark_data={},
                )
            )

    source = tmp_path / "selected-profile.txt"
    source.write_text("selected profile", encoding="utf-8")

    class EmbeddingGateway(FakeGateway):
        def __init__(self) -> None:
            super().__init__(["generated"])
            self.embedding_calls: list[str] = []

        async def embed(
            self,
            model: str,
            text: str | Sequence[str],
            *,
            dimensions: int | None = None,
            truncate: bool = False,
            keep_alive: float | str | None = "5m",
        ) -> tuple[tuple[float, ...], ...]:
            del text, truncate, keep_alive
            self.embedding_calls.append(model)
            assert dimensions == profile_a.dimensions
            return (tuple(0.0 for _ in range(profile_a.dimensions or 0)),)

    runtime = SimpleNamespace(
        session_factory=factory,
        readiness=ReadinessReport(
            ready=True,
            profiles=(
                profile_a,
                profile_b,
                decision_profile,
                generation_profile,
            ),
            selected_models=RequiredModels(
                embedding=profile_a.model,
                decision="decision-a",
                generation="candidate-a",
            ),
        ),
    )
    gateway = EmbeddingGateway()

    TagSuggester(
        SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
        gateway=gateway,
        cache=InMemoryTagRecommendationCache(),
        modern_runtime=runtime,
    ).recommend_tags_for_file(str(source))

    assert gateway.embedding_calls == ["embedding-a"]
    assert [call["model"] for call in gateway.chat_calls] == ["candidate-a"]
    assert [call["model"] for call in gateway.decision_calls] == ["decision-a"]


def test_production_tag_suggester_cache_hit_does_not_wait_during_active_readiness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger.tag_suggestion import TagSuggester

    data_dir = tmp_path / "app-data"
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(data_dir))
    paths = AppPaths.discover()
    upgrade_database(paths.database)
    factory = create_session_factory(paths.database)
    source = tmp_path / "cached-during-readiness.txt"
    source.write_text("cached document", encoding="utf-8")
    file_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    document_state = (
        "Filename: cached-during-readiness.txt\n"
        "Type: text/plain\n"
        "Size: 15 bytes\n"
        "Content sample:\n"
        "cached document"
    )
    generation_profile = ModelProfile(
        role="generation",
        model="candidate-a",
        digest="sha256:candidate-a",
        context_length=32_768,
        capabilities=("completion",),
    )
    decision_profile = ModelProfile(
        role="decision",
        model="decision-a",
        digest="sha256:decision-a",
        context_length=32_768,
        capabilities=("systemone",),
    )
    report = ReadinessReport(
        ready=True,
        provider="lmstudio",
        profiles=(generation_profile, decision_profile),
        selected_models=RequiredModels(
            embedding=None,
            decision="decision-a",
            generation="candidate-a",
        ),
    )
    snapshot = ReadinessSnapshot(
        report=report,
        provider="lmstudio",
        provider_generation=7,
        selection_generation=11,
    )

    class ActiveThread:
        def is_alive(self) -> bool:
            return True

    class CacheRuntime:
        session_factory = factory
        readiness_snapshot = snapshot
        readiness = report
        candidate_model = "candidate-a"
        decision_model = "decision-a"
        embedding_profile = None
        active_provider = "lmstudio"
        provider_generation = 7
        lmstudio_selections_generation = 11
        _readiness_thread = ActiveThread()

        def __init__(self) -> None:
            self.wait_for_readiness_calls: list[float] = []

        def wait_for_readiness(self, timeout_seconds: float) -> ReadinessReport:
            self.wait_for_readiness_calls.append(timeout_seconds)
            return report

    runtime = CacheRuntime()
    cache = InMemoryTagRecommendationCache()
    cache.store(
        CachedTagRecommendations(
            file_path=str(source.absolute()),
            file_hash=file_hash,
            document_state_digest=hashlib.sha256(
                document_state.encode("utf-8")
            ).hexdigest(),
            extraction_version="tag-suggestion-state-v2",
            candidate_model_digest=generation_profile.digest,
            decision_model_digest=decision_profile.digest,
            candidate_set_digest=_candidate_set_digest(()),
            max_candidates=24,
            confirmation_threshold=0.7,
            decisions=(TagDecision(tag="cached", decision="accept", confidence=0.95),),
        )
    )
    gateway = FakeGateway(["must-not-infer"])
    assert cache.lookup(
        file_hash,
        file_path=str(source.absolute()),
        document_state_digest=hashlib.sha256(
            document_state.encode("utf-8")
        ).hexdigest(),
        extraction_version="tag-suggestion-state-v2",
        candidate_model_digest=generation_profile.digest,
        decision_model_digest=decision_profile.digest,
        candidate_set_digest=_candidate_set_digest(()),
        max_candidates=24,
        confirmation_threshold=0.7,
    ) is not None

    result = TagSuggester(
        SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
        gateway=gateway,
        cache=cache,
        modern_runtime=runtime,
    ).recommend_tags_for_file(str(source))

    assert [decision.tag for decision in result.decisions] == ["cached"]
    assert runtime.wait_for_readiness_calls == []
    assert gateway.chat_calls == []
    assert gateway.decision_calls == []


def test_production_tag_suggester_cache_miss_waits_once_with_bounded_timeout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger.tag_suggestion import (
        FIRST_USE_READINESS_WAIT_SECONDS,
        TagSuggester,
    )

    data_dir = tmp_path / "app-data"
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(data_dir))
    paths = AppPaths.discover()
    upgrade_database(paths.database)
    factory = create_session_factory(paths.database)
    source = tmp_path / "still-preparing.txt"
    source.write_text("still preparing", encoding="utf-8")

    class PreparingRuntime:
        session_factory = factory
        readiness_snapshot = None
        readiness = None
        candidate_model = None
        decision_model = None
        embedding_profile = None
        unavailable_reason = "Model readiness is still preparing."

        def __init__(self) -> None:
            self.wait_for_readiness_calls: list[float] = []
            self.start_calls = 0

        def start_readiness(self) -> None:
            self.start_calls += 1

        def wait_for_readiness(self, timeout_seconds: float) -> None:
            self.wait_for_readiness_calls.append(timeout_seconds)

    runtime = PreparingRuntime()

    with pytest.raises(
        ValueError,
        match="still preparing|preparing/incomplete",
    ):
        TagSuggester(
            SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
            gateway=FakeGateway(["must-not-infer"]),
            cache=InMemoryTagRecommendationCache(),
            modern_runtime=runtime,
        ).recommend_tags_for_file(str(source))

    assert runtime.start_calls == 1
    assert runtime.wait_for_readiness_calls == [FIRST_USE_READINESS_WAIT_SECONDS]
    assert 0 < FIRST_USE_READINESS_WAIT_SECONDS <= 5.0


def test_production_tag_suggester_rejects_stale_snapshot_generation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger.tag_suggestion import TagSuggester

    data_dir = tmp_path / "app-data"
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(data_dir))
    paths = AppPaths.discover()
    upgrade_database(paths.database)
    factory = create_session_factory(paths.database)
    source = tmp_path / "stale-generation.txt"
    source.write_text("stale generation", encoding="utf-8")
    old_report = ReadinessReport(
        ready=True,
        provider="lmstudio",
        profiles=(),
        selected_models=RequiredModels(
            decision="old-decision",
            generation="old-candidate",
        ),
    )
    stale_snapshot = ReadinessSnapshot(
        report=old_report,
        provider="lmstudio",
        provider_generation=1,
        selection_generation=2,
    )

    class ChangedRuntime:
        session_factory = factory
        readiness_snapshot = stale_snapshot
        readiness = old_report
        candidate_model = "old-candidate"
        decision_model = "old-decision"
        embedding_profile = None
        active_provider = "lmstudio"
        provider_generation = 9
        lmstudio_selections_generation = 10

        def __init__(self) -> None:
            self.wait_for_readiness_calls: list[float] = []

        def start_readiness(self) -> None:
            raise AssertionError("stale snapshot must not be reused")

        def wait_for_readiness(self, timeout_seconds: float) -> ReadinessReport:
            self.wait_for_readiness_calls.append(timeout_seconds)
            return old_report

    runtime = ChangedRuntime()

    with pytest.raises(
        ValueError,
        match="incomplete|preparing|generation",
    ):
        TagSuggester(
            SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
            gateway=FakeGateway(["must-not-infer"]),
            cache=InMemoryTagRecommendationCache(),
            modern_runtime=runtime,
        ).recommend_tags_for_file(str(source))

    assert runtime.wait_for_readiness_calls == []


def test_production_tag_suggester_rejects_forged_snapshot_model_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger.tag_suggestion import TagSuggester

    data_dir = tmp_path / "app-data"
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(data_dir))
    paths = AppPaths.discover()
    upgrade_database(paths.database)
    factory = create_session_factory(paths.database)
    source = tmp_path / "stale-model-identity.txt"
    source.write_text("stale model identity", encoding="utf-8")

    old_generation_profile = ModelProfile(
        role="generation",
        model="old-candidate",
        digest="sha256:old-candidate",
        context_length=32_768,
        capabilities=("completion",),
    )
    old_decision_profile = ModelProfile(
        role="decision",
        model="old-decision",
        digest="sha256:old-decision",
        context_length=32_768,
        capabilities=("systemone",),
    )
    old_report = ReadinessReport(
        ready=True,
        provider="lmstudio",
        profiles=(old_generation_profile, old_decision_profile),
        selected_models=RequiredModels(
            embedding=None,
            decision="old-decision",
            generation="old-candidate",
        ),
    )
    stale_snapshot = ReadinessSnapshot(
        report=old_report,
        provider="lmstudio",
        provider_generation=7,
        selection_generation=11,
    )

    class ForgedSnapshotRuntime:
        session_factory = factory
        readiness_snapshot = stale_snapshot
        readiness = old_report
        candidate_model = "new-candidate"
        decision_model = "new-decision"
        embedding_profile = None
        active_provider = "lmstudio"
        provider_generation = 7
        lmstudio_selections_generation = 11
        selected_models = RequiredModels(
            embedding=None,
            decision="new-decision",
            generation="new-candidate",
        )

        def start_readiness(self) -> None:
            raise AssertionError("stale snapshot identity must not be reused")

        def wait_for_readiness(self, timeout_seconds: float) -> ReadinessReport:
            del timeout_seconds
            raise AssertionError("stale snapshot identity must not wait or refresh")

    runtime = ForgedSnapshotRuntime()
    gateway = FakeGateway(["must-not-infer"])
    cache = InMemoryTagRecommendationCache()

    with pytest.raises(
        ValueError,
        match="stale|incomplete|identity",
    ):
        TagSuggester(
            SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
            gateway=gateway,
            cache=cache,
            modern_runtime=runtime,
        ).recommend_tags_for_file(str(source))

    assert gateway.chat_calls == []
    assert gateway.decision_calls == []


def test_production_tag_suggester_rejects_snapshot_profile_digest_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger.tag_suggestion import TagSuggester

    data_dir = tmp_path / "app-data"
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(data_dir))
    paths = AppPaths.discover()
    upgrade_database(paths.database)
    factory = create_session_factory(paths.database)
    source = tmp_path / "stale-profile-digests.txt"
    source.write_text("stale profile digests", encoding="utf-8")

    old_generation_profile = ModelProfile(
        role="generation",
        model="candidate-a",
        digest="sha256:old-candidate",
        context_length=32_768,
        capabilities=("completion",),
    )
    old_decision_profile = ModelProfile(
        role="decision",
        model="decision-a",
        digest="sha256:old-decision",
        context_length=32_768,
        capabilities=("systemone",),
    )
    old_embedding_profile = ModelProfile(
        role="embedding",
        model="embedding-a",
        digest="sha256:old-embedding",
        context_length=32_768,
        dimensions=256,
        capabilities=("embedding",),
    )
    old_report = ReadinessReport(
        ready=True,
        provider="lmstudio",
        profiles=(
            old_generation_profile,
            old_decision_profile,
            old_embedding_profile,
        ),
        selected_models=RequiredModels(
            embedding="embedding-a",
            decision="decision-a",
            generation="candidate-a",
        ),
    )
    stale_snapshot = ReadinessSnapshot(
        report=old_report,
        provider="lmstudio",
        provider_generation=7,
        selection_generation=11,
    )

    current_generation_profile = old_generation_profile.model_copy(
        update={"digest": "sha256:new-candidate"}
    )
    current_decision_profile = old_decision_profile.model_copy(
        update={"digest": "sha256:new-decision"}
    )
    current_embedding_profile = old_embedding_profile.model_copy(
        update={"digest": "sha256:new-embedding"}
    )
    current_report = ReadinessReport(
        ready=True,
        provider="lmstudio",
        profiles=(
            current_generation_profile,
            current_decision_profile,
            current_embedding_profile,
        ),
        selected_models=RequiredModels(
            embedding="embedding-a",
            decision="decision-a",
            generation="candidate-a",
        ),
    )

    class ChangedDigestRuntime:
        session_factory = factory
        readiness_snapshot = stale_snapshot
        readiness = current_report
        candidate_model = "candidate-a"
        decision_model = "decision-a"
        embedding_profile = current_embedding_profile
        active_provider = "lmstudio"
        provider_generation = 7
        lmstudio_selections_generation = 11

        def start_readiness(self) -> None:
            raise AssertionError("stale snapshot digests must not start refresh")

        def wait_for_readiness(self, timeout_seconds: float) -> ReadinessReport:
            del timeout_seconds
            raise AssertionError("stale snapshot digests must not wait or refresh")

    class CacheLookupMustNotRun(InMemoryTagRecommendationCache):
        def lookup(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("stale snapshot digest must be rejected before cache lookup")

    runtime = ChangedDigestRuntime()
    gateway = FakeGateway(["must-not-infer"])

    with pytest.raises(
        ValueError,
        match="stale|incomplete|digest",
    ):
        TagSuggester(
            SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
            gateway=gateway,
            cache=CacheLookupMustNotRun(),
            modern_runtime=runtime,
        ).recommend_tags_for_file(str(source))

    assert gateway.chat_calls == []
    assert gateway.decision_calls == []


def test_production_tag_suggester_rejects_snapshot_when_selected_profile_digest_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger.tag_suggestion import TagSuggester

    data_dir = tmp_path / "app-data"
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(data_dir))
    paths = AppPaths.discover()
    upgrade_database(paths.database)
    factory = create_session_factory(paths.database)
    source = tmp_path / "selected-profile-digest.txt"
    source.write_text("selected profile digest", encoding="utf-8")

    old_generation_profile = ModelProfile(
        role="generation",
        model="candidate-a",
        digest="sha256:old-candidate",
        context_length=32_768,
        capabilities=("completion",),
    )
    old_decision_profile = ModelProfile(
        role="decision",
        model="decision-a",
        digest="sha256:old-decision",
        context_length=32_768,
        capabilities=("systemone",),
    )
    old_report = ReadinessReport(
        ready=True,
        provider="lmstudio",
        profiles=(old_generation_profile, old_decision_profile),
        selected_models=RequiredModels(
            embedding=None,
            decision="decision-a",
            generation="candidate-a",
        ),
    )
    stale_snapshot = ReadinessSnapshot(
        report=old_report,
        provider="lmstudio",
        provider_generation=7,
        selection_generation=11,
    )

    new_generation_profile = old_generation_profile.model_copy(
        update={"digest": "sha256:new-candidate"}
    )
    new_decision_profile = old_decision_profile.model_copy(
        update={"digest": "sha256:new-decision"}
    )

    class ChangedSelectedProfileRuntime:
        session_factory = factory
        readiness_snapshot = stale_snapshot
        readiness = old_report
        candidate_model = "candidate-a"
        decision_model = "decision-a"
        embedding_profile = None
        active_provider = "lmstudio"
        provider_generation = 7
        lmstudio_selections_generation = 11

        def selected_profile(self, role: str) -> ModelProfile | None:
            if role == "generation":
                return new_generation_profile
            if role == "decision":
                return new_decision_profile
            return None

        def start_readiness(self) -> None:
            raise AssertionError("stale selected-profile digests must not start refresh")

        def wait_for_readiness(self, timeout_seconds: float) -> ReadinessReport:
            del timeout_seconds
            raise AssertionError("stale selected-profile digests must not wait or refresh")

    class CacheLookupMustNotRun(InMemoryTagRecommendationCache):
        def lookup(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError(
                "stale selected-profile digest must be rejected before cache lookup"
            )

    runtime = ChangedSelectedProfileRuntime()
    gateway = FakeGateway(["must-not-infer"])

    with pytest.raises(
        ValueError,
        match="stale|incomplete|digest",
    ):
        TagSuggester(
            SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
            gateway=gateway,
            cache=CacheLookupMustNotRun(),
            modern_runtime=runtime,
        ).recommend_tags_for_file(str(source))

    assert gateway.chat_calls == []
    assert gateway.decision_calls == []


def test_production_tag_suggester_ready_snapshot_does_not_wait(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger.tag_suggestion import TagSuggester

    data_dir = tmp_path / "app-data"
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(data_dir))
    paths = AppPaths.discover()
    upgrade_database(paths.database)
    factory = create_session_factory(paths.database)
    source = tmp_path / "already-ready.txt"
    source.write_text("already ready", encoding="utf-8")
    generation_profile = ModelProfile(
        role="generation",
        model="candidate-ready",
        digest="sha256:candidate-ready",
        context_length=32_768,
        capabilities=("completion",),
    )
    decision_profile = ModelProfile(
        role="decision",
        model="decision-ready",
        digest="sha256:decision-ready",
        context_length=32_768,
        capabilities=("systemone",),
    )
    report = ReadinessReport(
        ready=True,
        provider="lmstudio",
        profiles=(generation_profile, decision_profile),
        selected_models=RequiredModels(
            embedding=None,
            decision="decision-ready",
            generation="candidate-ready",
        ),
    )
    snapshot = ReadinessSnapshot(
        report=report,
        provider="lmstudio",
        provider_generation=3,
        selection_generation=5,
    )

    class ReadyRuntime:
        session_factory = factory
        readiness_snapshot = snapshot
        readiness = report
        candidate_model = "candidate-ready"
        decision_model = "decision-ready"
        embedding_profile = None
        active_provider = "lmstudio"
        provider_generation = 3
        lmstudio_selections_generation = 5

        def __init__(self) -> None:
            self.wait_for_readiness_calls: list[float] = []

        def wait_for_readiness(self, timeout_seconds: float) -> ReadinessReport:
            self.wait_for_readiness_calls.append(timeout_seconds)
            return report

    runtime = ReadyRuntime()
    gateway = FakeGateway(["inferred-ready"])

    result = TagSuggester(
        SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
        gateway=gateway,
        cache=InMemoryTagRecommendationCache(),
        modern_runtime=runtime,
    ).recommend_tags_for_file(str(source))

    assert result.decisions
    assert runtime.wait_for_readiness_calls == []


def test_production_tag_suggester_retries_runtime_readiness_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger.tag_suggestion import (
        FIRST_USE_READINESS_WAIT_SECONDS,
        TagSuggester,
    )

    data_dir = tmp_path / "app-data"
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(data_dir))
    paths = AppPaths.discover()
    upgrade_database(paths.database)
    factory = create_session_factory(paths.database)
    source = tmp_path / "late-readiness.txt"
    source.write_text("late readiness", encoding="utf-8")

    decision_profile = ModelProfile(
        role="decision",
        model="decision-a",
        digest="sha256:decision-a",
        context_length=32_768,
        capabilities=("systemone",),
    )
    generation_profile = ModelProfile(
        role="generation",
        model="candidate-a",
        digest="sha256:candidate-a",
        context_length=32_768,
        capabilities=("completion",),
    )

    class LateRuntime:
        session_factory = factory
        readiness = None
        embedding_profile = None
        candidate_model = None
        decision_model = None
        unavailable_reason = "modern indexing has not been initialized."

        def __init__(self) -> None:
            self.start_calls = 0
            self.wait_timeouts: list[float] = []

        def wait_for_readiness(self, timeout_seconds: float) -> None:
            self.wait_timeouts.append(timeout_seconds)

        def start_readiness(self) -> None:
            self.start_calls += 1
            self.candidate_model = generation_profile.model
            self.decision_model = decision_profile.model
            self.readiness = ReadinessReport(
                ready=True,
                profiles=(decision_profile, generation_profile),
                selected_models=RequiredModels(
                    embedding=None,
                    decision=decision_profile.model,
                    generation=generation_profile.model,
                ),
            )
            self.unavailable_reason = ""

    runtime = LateRuntime()
    gateway = FakeGateway(["generated"])

    result = TagSuggester(
        SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
        gateway=gateway,
        cache=InMemoryTagRecommendationCache(),
        modern_runtime=runtime,
    ).recommend_tags_for_file(str(source))

    assert runtime.start_calls == 1
    assert runtime.wait_timeouts == [FIRST_USE_READINESS_WAIT_SECONDS]
    assert result.decisions


def test_production_tag_suggester_does_not_restart_active_readiness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger.tag_suggestion import TagSuggester

    data_dir = tmp_path / "app-data"
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(data_dir))
    paths = AppPaths.discover()
    upgrade_database(paths.database)
    factory = create_session_factory(paths.database)
    source = tmp_path / "slow-readiness.txt"
    source.write_text("slow readiness", encoding="utf-8")

    class ActiveThread:
        def is_alive(self) -> bool:
            return True

    class SlowRuntime:
        session_factory = factory
        readiness = None
        unavailable_reason = "local model readiness is still being checked."
        candidate_model = None
        decision_model = None
        embedding_profile = None
        _readiness_thread = ActiveThread()

        def __init__(self) -> None:
            self.wait_timeouts: list[float] = []
            self.start_calls = 0

        def wait_for_readiness(self, timeout_seconds: float) -> None:
            self.wait_timeouts.append(timeout_seconds)

        def start_readiness(self) -> None:
            self.start_calls += 1

    runtime = SlowRuntime()

    with pytest.raises(
        ValueError,
        match="local model readiness is still being checked",
    ):
        TagSuggester(
            SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
            gateway=FakeGateway(["generated"]),
            cache=InMemoryTagRecommendationCache(),
            modern_runtime=runtime,
        ).recommend_tags_for_file(str(source))

    from file_tagger.tag_suggestion import FIRST_USE_READINESS_WAIT_SECONDS
    assert runtime.wait_timeouts == [FIRST_USE_READINESS_WAIT_SECONDS]
    assert runtime.start_calls == 0


def test_production_tag_suggester_rejects_incomplete_runtime_selection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger.tag_suggestion import TagSuggester

    data_dir = tmp_path / "app-data"
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(data_dir))
    paths = AppPaths.discover()
    upgrade_database(paths.database)
    factory = create_session_factory(paths.database)
    source = tmp_path / "incomplete-selection.txt"
    source.write_text("incomplete selection", encoding="utf-8")
    runtime = SimpleNamespace(
        session_factory=factory,
        readiness=ReadinessReport(
            ready=False,
            selected_models=RequiredModels(
                embedding="embedding-a",
                decision="decision-a",
                generation="candidate-a",
            ),
        ),
    )

    with pytest.raises(
        ValueError,
        match="Modern runtime model selection is incomplete",
    ):
        TagSuggester(
            SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
            gateway=FakeGateway(["generated"]),
            cache=InMemoryTagRecommendationCache(),
            modern_runtime=runtime,
        ).recommend_tags_for_file(str(source))


def test_production_tag_suggester_reports_gemini_readiness_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger.tag_suggestion import TagSuggester

    data_dir = tmp_path / "app-data"
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(data_dir))
    paths = AppPaths.discover()
    upgrade_database(paths.database)
    factory = create_session_factory(paths.database)
    source = tmp_path / "gemini-readiness.txt"
    source.write_text("gemini readiness", encoding="utf-8")
    runtime = SimpleNamespace(
        active_provider="gemini",
        session_factory=factory,
        candidate_model=None,
        decision_model=None,
        embedding_profile=None,
        readiness=ReadinessReport(
            ready=False,
            provider="gemini",
            blocked_model_roles=("embedding", "decision", "generation"),
            errors=("Gemini authentication failed.",),
            gemini=GeminiReadiness(
                available=False,
                key_configured=True,
                api_key_configured=True,
                missing_key=False,
                errors=("Gemini authentication failed.",),
            ),
        ),
    )

    with pytest.raises(
        ValueError,
        match="Gemini authentication failed",
    ):
        TagSuggester(
            SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
            cache=InMemoryTagRecommendationCache(),
            modern_runtime=runtime,
        ).recommend_tags_for_file(str(source))


def test_production_tag_suggester_reports_gemini_readiness_in_progress(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger.tag_suggestion import TagSuggester

    data_dir = tmp_path / "app-data"
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(data_dir))
    paths = AppPaths.discover()
    upgrade_database(paths.database)
    factory = create_session_factory(paths.database)
    source = tmp_path / "gemini-initializing.txt"
    source.write_text("gemini initializing", encoding="utf-8")
    runtime = SimpleNamespace(
        active_provider="gemini",
        session_factory=factory,
        candidate_model=None,
        decision_model=None,
        embedding_profile=None,
        readiness=None,
        unavailable_reason="Gemini readiness is still being checked.",
    )

    with pytest.raises(
        ValueError,
        match="Gemini readiness is still being checked",
    ):
        TagSuggester(
            SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
            cache=InMemoryTagRecommendationCache(),
            modern_runtime=runtime,
        ).recommend_tags_for_file(str(source))


def test_tag_suggester_prefers_modern_gemini_gateways(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger import tag_suggestion
    from file_tagger.tag_suggestion import TagSuggester

    factory = create_session_factory(tmp_path / "gemini-routing.sqlite")
    source = tmp_path / "gemini-routing.txt"
    source.write_text("gemini routing", encoding="utf-8")

    profile = ModelProfile(
        role="embedding",
        model="gemini-embedding-2",
        digest="gemini-embedding-digest",
        context_length=32_768,
        dimensions=768,
        capabilities=("embedding",),
    )
    candidate_gateway = object()
    decision_gateway = object()
    embedding_gateway = SimpleNamespace(provider="gemini")
    captured: dict[str, Any] = {}

    class CapturingCandidateService:
        def __init__(self, search: Any, **kwargs: Any) -> None:
            captured.update(kwargs)

        def recommend(self, *args: Any, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(decisions=())

    monkeypatch.setattr(tag_suggestion, "CandidateService", CapturingCandidateService)

    runtime = SimpleNamespace(
        session_factory=factory,
        embedding_profile=profile,
        candidate_model="gemini-4-hydrogen",
        decision_model="gemini-decision-1",
        candidate_gateway=candidate_gateway,
        decision_gateway=decision_gateway,
        embedding_gateway=embedding_gateway,
    )

    TagSuggester(
        SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
        cache=InMemoryTagRecommendationCache(),
        modern_runtime=runtime,
    ).recommend_tags_for_file(str(source))

    assert captured["gateway"] is candidate_gateway
    assert captured["decision_gateway"] is decision_gateway
    assert captured["embedding_gateway"] is embedding_gateway


def test_tag_suggester_runtime_exact_gemini_uses_runtime_embedding_gateway(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger import tag_suggestion
    from file_tagger.tag_suggestion import TagSuggester

    factory = create_session_factory(tmp_path / "runtime-gemini-embedding.sqlite")
    source = tmp_path / "runtime-gemini-embedding.txt"
    source.write_text("runtime gemini embedding", encoding="utf-8")
    profile = ModelProfile(
        role="embedding",
        model="gemini-embedding-2",
        digest="gemini-embedding-digest",
        context_length=32_768,
        dimensions=768,
        capabilities=("embedding",),
    )

    class GeminiGateway:
        provider = "gemini"

    candidate_gateway = GeminiGateway()
    decision_gateway = GeminiGateway()
    embedding_gateway = GeminiGateway()
    captured: dict[str, Any] = {}

    class CapturingCandidateService:
        def __init__(self, search: Any, **kwargs: Any) -> None:
            captured.update(kwargs)

        def recommend(self, *args: Any, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(decisions=())

    monkeypatch.setattr(tag_suggestion, "CandidateService", CapturingCandidateService)
    runtime = SimpleNamespace(
        active_provider="gemini",
        session_factory=factory,
        embedding_profile=profile,
        candidate_model="gemini-4-hydrogen",
        decision_model="gemini-decision-1",
        candidate_gateway=candidate_gateway,
        decision_gateway=decision_gateway,
        embedding_gateway=embedding_gateway,
    )

    TagSuggester(
        SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
        cache=InMemoryTagRecommendationCache(),
        modern_runtime=runtime,
    ).recommend_tags_for_file(str(source))

    assert captured["gateway"] is candidate_gateway
    assert captured["embedding_gateway"] is embedding_gateway


def test_tag_suggester_runtime_exact_gemini_rejects_candidate_gateway_reuse(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger import tag_suggestion
    from file_tagger.tag_suggestion import TagSuggester

    factory = create_session_factory(tmp_path / "runtime-gemini-reuse.sqlite")
    source = tmp_path / "runtime-gemini-reuse.txt"
    source.write_text("runtime gemini reuse", encoding="utf-8")
    profile = ModelProfile(
        role="embedding",
        model="gemini-embedding-2",
        digest="gemini-embedding-digest",
        context_length=32_768,
        dimensions=768,
        capabilities=("embedding",),
    )

    class GeminiGateway:
        provider = "gemini"

    candidate_gateway = GeminiGateway()

    class CapturingCandidateService:
        def __init__(self, search: Any, **kwargs: Any) -> None:
            raise AssertionError("CandidateService must not be constructed")

    monkeypatch.setattr(tag_suggestion, "CandidateService", CapturingCandidateService)
    runtime = SimpleNamespace(
        active_provider="gemini",
        session_factory=factory,
        embedding_profile=profile,
        candidate_model="gemini-4-hydrogen",
        decision_model="gemini-decision-1",
        candidate_gateway=candidate_gateway,
        decision_gateway=GeminiGateway(),
        embedding_gateway=candidate_gateway,
    )

    with pytest.raises(
        GeminiUnavailableError,
        match="The Gemini embedding gateway is unavailable.",
    ):
        TagSuggester(
            SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
            cache=InMemoryTagRecommendationCache(),
            modern_runtime=runtime,
        ).recommend_tags_for_file(str(source))


def test_tag_suggester_runtime_exact_gemini_rejects_unmarked_embedding_gateway(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger import tag_suggestion
    from file_tagger.tag_suggestion import TagSuggester

    factory = create_session_factory(tmp_path / "runtime-gemini-unmarked.sqlite")
    source = tmp_path / "runtime-gemini-unmarked.txt"
    source.write_text("runtime gemini unmarked", encoding="utf-8")
    profile = ModelProfile(
        role="embedding",
        model="gemini-embedding-2",
        digest="gemini-embedding-digest",
        context_length=32_768,
        dimensions=768,
        capabilities=("embedding",),
    )

    class GeminiGateway:
        provider = "gemini"

    class DuckTypedEmbeddingGateway:
        pass

    class CapturingCandidateService:
        def __init__(self, search: Any, **kwargs: Any) -> None:
            raise AssertionError("CandidateService must not be constructed")

    monkeypatch.setattr(tag_suggestion, "CandidateService", CapturingCandidateService)
    runtime = SimpleNamespace(
        active_provider="gemini",
        session_factory=factory,
        embedding_profile=profile,
        candidate_model="gemini-4-hydrogen",
        decision_model="gemini-decision-1",
        candidate_gateway=GeminiGateway(),
        decision_gateway=GeminiGateway(),
        embedding_gateway=DuckTypedEmbeddingGateway(),
    )

    with pytest.raises(
        GeminiUnavailableError,
        match="The Gemini embedding gateway is unavailable.",
    ):
        TagSuggester(
            SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
            cache=InMemoryTagRecommendationCache(),
            modern_runtime=runtime,
        ).recommend_tags_for_file(str(source))


def test_tag_suggester_preserves_explicit_gateways_over_modern_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger import tag_suggestion
    from file_tagger.tag_suggestion import TagSuggester

    factory = create_session_factory(tmp_path / "explicit-routing.sqlite")
    source = tmp_path / "explicit-routing.txt"
    source.write_text("explicit routing", encoding="utf-8")
    profile = ModelProfile(
        role="embedding",
        model="gemini-embedding-2",
        digest="gemini-embedding-digest",
        context_length=32_768,
        dimensions=768,
        capabilities=("embedding",),
    )
    explicit_candidate = object()
    explicit_decision = object()
    runtime_embedding = SimpleNamespace(provider="gemini")
    captured: dict[str, Any] = {}

    class CapturingCandidateService:
        def __init__(self, search: Any, **kwargs: Any) -> None:
            captured.update(kwargs)

        def recommend(self, *args: Any, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(decisions=())

    monkeypatch.setattr(tag_suggestion, "CandidateService", CapturingCandidateService)
    runtime = SimpleNamespace(
        session_factory=factory,
        embedding_profile=profile,
        candidate_model="gemini-4-hydrogen",
        decision_model="gemini-decision-1",
        candidate_gateway=object(),
        decision_gateway=object(),
        embedding_gateway=runtime_embedding,
    )

    TagSuggester(
        SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
        gateway=explicit_candidate,
        decision_gateway=explicit_decision,
        cache=InMemoryTagRecommendationCache(),
        modern_runtime=runtime,
    ).recommend_tags_for_file(str(source))

    assert captured["gateway"] is explicit_candidate
    assert captured["decision_gateway"] is explicit_decision
    assert captured["embedding_gateway"] is runtime_embedding


def test_tag_suggester_explicit_embedding_gateway_overrides_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger import tag_suggestion
    from file_tagger.tag_suggestion import TagSuggester

    factory = create_session_factory(tmp_path / "explicit-embedding-routing.sqlite")
    source = tmp_path / "explicit-embedding-routing.txt"
    source.write_text("explicit embedding routing", encoding="utf-8")
    profile = ModelProfile(
        role="embedding",
        model="gemini-embedding-2",
        digest="gemini-embedding-digest",
        context_length=32_768,
        dimensions=768,
        capabilities=("embedding",),
    )
    explicit_embedding = SimpleNamespace(provider="gemini")
    runtime_embedding = SimpleNamespace(provider="gemini")
    captured: dict[str, Any] = {}

    class CapturingCandidateService:
        def __init__(self, search: Any, **kwargs: Any) -> None:
            captured.update(kwargs)

        def recommend(self, *args: Any, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(decisions=())

    monkeypatch.setattr(tag_suggestion, "CandidateService", CapturingCandidateService)
    runtime = SimpleNamespace(
        session_factory=factory,
        embedding_profile=profile,
        candidate_model="gemini-4-hydrogen",
        decision_model="gemini-decision-1",
        candidate_gateway=object(),
        decision_gateway=object(),
        embedding_gateway=runtime_embedding,
    )

    TagSuggester(
        SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
        embedding_gateway=explicit_embedding,
        cache=InMemoryTagRecommendationCache(),
        modern_runtime=runtime,
    ).recommend_tags_for_file(str(source))

    assert captured["embedding_gateway"] is explicit_embedding


def test_runtime_helpers_do_not_fall_back_to_stale_readiness_report() -> None:
    from file_tagger.tag_suggestion import (
        _runtime_embedding_profile,
        _runtime_selected_model,
    )

    profile = ModelProfile(
        role="embedding",
        model="embedding-a",
        digest="sha256:embedding-a",
        context_length=32_768,
        dimensions=256,
        capabilities=("embedding",),
    )
    runtime = SimpleNamespace(
        embedding_profile=None,
        candidate_model=None,
        decision_model=None,
        readiness=ReadinessReport(
            ready=True,
            profiles=(profile,),
            selected_models=RequiredModels(
                embedding=profile.model,
                decision="decision-a",
                generation="candidate-a",
            ),
        ),
    )

    assert _runtime_embedding_profile(runtime) is None
    assert _runtime_selected_model(runtime, "generation") is None
    assert _runtime_selected_model(runtime, "decision") is None


def test_snapshotless_runtime_rejects_mixed_explicit_profile_sources() -> None:
    from file_tagger.tag_suggestion import _runtime_readiness_configuration

    explicit_profile = ModelProfile(
        role="generation",
        model="candidate-a",
        digest="sha256:explicit-old",
        context_length=32_768,
        capabilities=("completion",),
    )
    selected_profile = ModelProfile(
        role="generation",
        model="candidate-a",
        digest="sha256:selected-new",
        context_length=32_768,
        capabilities=("completion",),
    )
    runtime = SimpleNamespace(
        active_provider="lmstudio",
        candidate_model="candidate-a",
        decision_model="decision-a",
        generation_profile=explicit_profile,
        decision_profile=None,
        selected_profile=lambda role: (
            selected_profile if role == "generation" else None
        ),
    )

    assert _runtime_readiness_configuration(runtime) is None


def test_snapshotless_runtime_rejects_conflicting_embedding_profile_sources() -> None:
    from file_tagger.tag_suggestion import _runtime_readiness_configuration

    readiness_profile = ModelProfile(
        role="embedding",
        model="embedding-a",
        digest="sha256:readiness-embedding",
        context_length=32_768,
        dimensions=256,
        capabilities=("embedding",),
    )
    selected_profile = ModelProfile(
        role="embedding",
        model="embedding-a",
        digest="sha256:selected-embedding",
        context_length=32_768,
        dimensions=256,
        capabilities=("embedding",),
    )
    generation_profile = ModelProfile(
        role="generation",
        model="candidate-a",
        digest="sha256:candidate-a",
        context_length=32_768,
        capabilities=("completion",),
    )
    decision_profile = ModelProfile(
        role="decision",
        model="decision-a",
        digest="sha256:decision-a",
        context_length=32_768,
        capabilities=("systemone",),
    )
    runtime = SimpleNamespace(
        active_provider="lmstudio",
        candidate_model="candidate-a",
        decision_model="decision-a",
        generation_profile=generation_profile,
        decision_profile=decision_profile,
        embedding_profile=selected_profile,
        readiness=ReadinessReport(
            ready=True,
            provider="lmstudio",
            profiles=(readiness_profile, generation_profile, decision_profile),
            selected_models=RequiredModels(
                embedding="embedding-a",
                decision="decision-a",
                generation="candidate-a",
            ),
        ),
        selected_profile=lambda role: {
            "generation": generation_profile,
            "decision": decision_profile,
            "embedding": selected_profile,
        }.get(role),
    )

    assert _runtime_readiness_configuration(runtime) is None


def test_runtime_model_digest_prefers_current_readiness_profile() -> None:
    from file_tagger.tag_suggestion import _runtime_model_digest

    stale_profile = ModelProfile(
        role="generation",
        model="candidate-a",
        digest="sha256:stale-candidate",
        context_length=32_768,
        capabilities=("completion",),
    )
    current_profile = ModelProfile(
        role="generation",
        model="candidate-a",
        digest="sha256:current-candidate",
        context_length=32_768,
        capabilities=("completion",),
    )
    runtime = SimpleNamespace(
        candidate_model="candidate-a",
        generation_profile=stale_profile,
        decision_model=None,
        decision_profile=None,
        readiness=ReadinessReport(
            ready=True,
            provider="lmstudio",
            profiles=(current_profile,),
            selected_models=RequiredModels(generation="candidate-a"),
        ),
    )

    assert (
        _runtime_model_digest(runtime, "generation")
        == "sha256:current-candidate"
    )


def test_lmstudio_model_digest_rejects_profile_for_different_model() -> None:
    class MismatchedLMStudioGateway:
        provider = "lmstudio"

        async def model_profile(self, role: str, model: str) -> ModelProfile:
            return ModelProfile(
                role=role,
                model="different-model",
                digest="sha256:fresh-but-mismatched",
                context_length=32_768,
                capabilities=("completion",),
            )

    with pytest.raises(ValueError, match="does not match"):
        asyncio.run(
            _model_digest(
                MismatchedLMStudioGateway(),
                role="generation",
                model="selected-model",
                digest="sha256:stale-selected",
            )
        )


def test_runtime_profiles_pass_candidate_and_decision_digests_to_candidate_service(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger import tag_suggestion
    from file_tagger.tag_suggestion import TagSuggester

    factory = create_session_factory(tmp_path / "runtime-profile-digests.sqlite")
    source = tmp_path / "runtime-profile-digests.txt"
    source.write_text("runtime profile digests", encoding="utf-8")
    captured: dict[str, Any] = {}

    class CapturingCandidateService:
        def __init__(self, search: Any, **kwargs: Any) -> None:
            captured.update(kwargs)

        def recommend(self, *args: Any, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(decisions=())

    monkeypatch.setattr(
        tag_suggestion,
        "CandidateService",
        CapturingCandidateService,
    )
    generation_profile = ModelProfile(
        role="generation",
        model="candidate-a",
        digest="sha256:candidate-a",
        context_length=32_768,
        capabilities=("completion",),
    )
    decision_profile = ModelProfile(
        role="decision",
        model="decision-a",
        digest="sha256:decision-a",
        context_length=32_768,
        capabilities=("systemone",),
    )
    runtime = SimpleNamespace(
        session_factory=factory,
        selected_profile=lambda role: (
            generation_profile if role == "generation" else decision_profile
        ),
        candidate_model="candidate-a",
        decision_model="decision-a",
        candidate_gateway=object(),
        decision_gateway=object(),
        embedding_gateway=None,
    )

    TagSuggester(
        SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
        cache=InMemoryTagRecommendationCache(),
        modern_runtime=runtime,
    ).recommend_tags_for_file(str(source))

    assert captured["candidate_model_digest"] == "sha256:candidate-a"
    assert captured["decision_model_digest"] == "sha256:decision-a"


def test_production_tag_suggester_uses_query_aware_fts_without_embedding_profile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from file_tagger.tag_suggestion import TagSuggester

    data_dir = tmp_path / "app-data"
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(data_dir))
    paths = AppPaths.discover()
    upgrade_database(paths.database)
    model_digest = "sha256:index-only"
    index_version = f"embeddinggemma-2:270m@{model_digest}:256"
    relevant_vector = (1.0, 0.0, *((0.0,) * 254))
    factory = create_session_factory(paths.database)
    with factory.begin() as session:
        _seed_production_chunk(
            session,
            path=tmp_path / "cathedral-budget.md",
            stable_id="cathedral-budget",
            text_value="Cathedral restoration project budget and masonry.",
            vector=relevant_vector,
            tags=tuple(f"architecture-{index:02d}" for index in range(26)),
            model_digest=model_digest,
            index_version=index_version,
        )
        _seed_production_chunk(
            session,
            path=tmp_path / "garden-notes.md",
            stable_id="garden-notes",
            text_value="Seasonal planting notes and compost.",
            vector=relevant_vector,
            tags=("gardening-only",),
            model_digest=model_digest,
            index_version=index_version,
        )

    source = tmp_path / "cathedral-budget.txt"
    source.write_text("Cathedral restoration budget", encoding="utf-8")
    gateway = FakeGateway([f"new-{index:02d}" for index in range(12)])

    result = TagSuggester(
        SimpleNamespace(get_pdf_extractor=lambda: "accurate"),
        gateway=gateway,
        cache=InMemoryTagRecommendationCache(),
    ).recommend_tags_for_file(str(source))

    selected = {item.tag for item in result.decisions}
    assert len(selected) == 24
    assert "gardening-only" not in selected
    assert sum(not item.is_new for item in result.decisions) == 12
    assert sum(item.is_new for item in result.decisions) == 12


def test_gemini_tag_analysis_requires_confirmation_after_embedding_before_chat() -> None:
    class CountingEmbeddingGateway:
        provider = "gemini"

        def __init__(self) -> None:
            self.embed_calls = 0

        async def model_profile(self, role: str, model: str) -> ModelProfile:
            return ModelProfile(
                role="embedding",
                model=model,
                digest="embedding-digest",
                context_length=2_048,
                dimensions=768,
                capabilities=("embedding",),
            )

        async def embed(
            self,
            model: str,
            text: str,
            **kwargs: Any,
        ) -> tuple[tuple[float, ...], ...]:
            del model, text, kwargs
            self.embed_calls += 1
            return (tuple(0.0 for _ in range(768)),)

    candidate_gateway = FakeGateway(["research"])
    candidate_gateway.provider = "gemini"
    embedding_gateway = CountingEmbeddingGateway()
    profile = ModelProfile(
        role="embedding",
        model="gemini-embedding-2",
        digest="sha256:gemini",
        context_length=2_048,
        dimensions=768,
    )

    with pytest.raises(CloudCostConfirmationRequiredError) as exc_info:
        asyncio.run(
            recommend_tags_async(
                "document state",
                file_hash="preflight-file",
                extraction_version="tag-v1",
                search=FakeSearch([]),
                candidate_model="gemini-4-hydrogen",
                decision_model="gemini-decision-1",
                gateway=candidate_gateway,
                decision_gateway=candidate_gateway,
                embedding_gateway=embedding_gateway,
                embedding_profile=profile,
                cost_confirmed=False,
            )
        )

    assert exc_info.value.estimate.provider == "gemini"
    assert embedding_gateway.embed_calls == 0
    assert candidate_gateway.chat_calls == []
    assert candidate_gateway.decision_calls == []


def test_openrouter_single_file_tag_analysis_requires_confirmation() -> None:
    class CountingEmbeddingGateway:
        provider = "openrouter"

        def __init__(self) -> None:
            self.embed_calls = 0

        async def model_profile(self, role: str, model: str) -> ModelProfile:
            return ModelProfile(
                role="embedding",
                model=model,
                digest="embedding-digest",
                context_length=32_768,
                dimensions=768,
                capabilities=("embedding",),
            )

        async def embed(
            self,
            model: str,
            text: str,
            **kwargs: Any,
        ) -> tuple[tuple[float, ...], ...]:
            del model, text, kwargs
            self.embed_calls += 1
            return (tuple(0.0 for _ in range(768)),)

    candidate_gateway = FakeGateway(["research"])
    candidate_gateway.provider = "openrouter"
    embedding_gateway = CountingEmbeddingGateway()
    profile = ModelProfile(
        role="embedding",
        model=OPENROUTER_EMBEDDING_MODEL,
        digest="sha256:openrouter",
        context_length=32_768,
        dimensions=768,
    )

    with pytest.raises(CloudCostConfirmationRequiredError) as exc_info:
        asyncio.run(
            recommend_tags_async(
                "document state",
                file_hash="openrouter-single-file",
                extraction_version="tag-v1",
                search=FakeSearch([]),
                candidate_model=OPENROUTER_GENERATION_MODEL,
                decision_model=OPENROUTER_DECISION_MODEL,
                gateway=candidate_gateway,
                decision_gateway=candidate_gateway,
                embedding_gateway=embedding_gateway,
                embedding_profile=profile,
                cost_confirmed=False,
            )
        )

    assert exc_info.value.estimate.provider == "openrouter"
    assert exc_info.value.estimate.estimated_usd_expected == 0
    assert embedding_gateway.embed_calls == 0
    assert candidate_gateway.chat_calls == []
    assert candidate_gateway.decision_calls == []


def test_gemini_cached_tag_result_does_not_require_a_new_cloud_preflight() -> None:
    cached = CachedTagRecommendations(
        file_hash="cached-file",
        document_state_digest="cached-document",
        extraction_version="tag-v1",
        candidate_model_digest="generation-digest",
        decision_model_digest="decision-digest",
        candidate_set_digest="cached-candidates",
        max_candidates=24,
        confirmation_threshold=0.7,
        decisions=(
            TagDecision(
                tag="cached",
                decision="accept",
                confidence=0.9,
            ),
        ),
    )

    class CachedLookup:
        def __init__(self) -> None:
            self.lookup_calls = 0

        def lookup(self, *args: Any, **kwargs: Any) -> CachedTagRecommendations:
            del args
            self.lookup_calls += 1
            assert kwargs["candidate_set_digest"] == _candidate_set_digest(())
            return cached

    class CountingEmbeddingGateway:
        provider = "gemini"

        def __init__(self) -> None:
            self.embed_calls = 0

        async def model_profile(self, role: str, model: str) -> ModelProfile:
            return ModelProfile(
                role="embedding",
                model=model,
                digest="embedding-digest",
                context_length=2_048,
                dimensions=768,
            )

        async def embed(
            self,
            model: str,
            text: str,
            **kwargs: Any,
        ) -> tuple[tuple[float, ...], ...]:
            del model, text, kwargs
            self.embed_calls += 1
            return (tuple(0.0 for _ in range(768)),)

    candidate_gateway = FakeGateway(["unused"])
    candidate_gateway.provider = "gemini"
    embedding_gateway = CountingEmbeddingGateway()
    cache = CachedLookup()
    profile = ModelProfile(
        role="embedding",
        model="gemini-embedding-2",
        digest="sha256:gemini",
        context_length=2_048,
        dimensions=768,
    )

    result = asyncio.run(
        recommend_tags_async(
            "document state",
            file_hash="cached-file",
            extraction_version="tag-v1",
            search=FakeSearch([]),
            candidate_model="gemini-4-hydrogen",
            decision_model="gemini-decision-1",
            cache=cache,
            gateway=candidate_gateway,
            decision_gateway=candidate_gateway,
            embedding_gateway=embedding_gateway,
            embedding_profile=profile,
            cost_confirmed=False,
        )
    )

    assert result.decisions == cached.decisions
    assert cache.lookup_calls == 1
    assert embedding_gateway.embed_calls == 0
    assert candidate_gateway.chat_calls == []
    assert candidate_gateway.decision_calls == []


def test_gemini_catalog_digest_matches_preflight_and_post_embedding_paths() -> None:
    class VaryingSearch:
        def __init__(self) -> None:
            self.calls: list[Any] = []

        def search(
            self,
            query: str,
            query_embedding: Sequence[float] | None = None,
            **kwargs: Any,
        ) -> tuple[SimpleNamespace, ...]:
            del query, kwargs
            self.calls.append(query_embedding)
            if query_embedding is None:
                return (SimpleNamespace(tags=("preflight semantic",)),)
            return (SimpleNamespace(tags=("post embedding semantic",)),)

    class RecordingCache:
        def __init__(self) -> None:
            self.digests: list[str] = []

        def lookup(self, *args: Any, **kwargs: Any) -> None:
            del args
            digest = kwargs["candidate_set_digest"]
            self.digests.append(digest)
            return None

        def store(self, cached: CachedTagRecommendations) -> None:
            del cached

    class CountingEmbeddingGateway:
        provider = "gemini"

        def __init__(self) -> None:
            self.embed_calls = 0

        async def model_profile(self, role: str, model: str) -> ModelProfile:
            return ModelProfile(
                role="embedding",
                model=model,
                digest="embedding-digest",
                context_length=2_048,
                dimensions=768,
            )

        async def embed(
            self,
            model: str,
            text: str,
            **kwargs: Any,
        ) -> tuple[tuple[float, ...], ...]:
            del model, text, kwargs
            self.embed_calls += 1
            return (tuple(0.0 for _ in range(768)),)

    search = VaryingSearch()
    cache = RecordingCache()
    candidate_gateway = FakeGateway(["new candidate"])
    candidate_gateway.provider = "gemini"
    embedding_gateway = CountingEmbeddingGateway()
    profile = ModelProfile(
        role="embedding",
        model="gemini-embedding-2",
        digest="sha256:gemini",
        context_length=2_048,
        dimensions=768,
    )
    existing_tags = ("Catalog One", "Catalog Two")
    catalog_digest = _candidate_set_digest(existing_tags)

    asyncio.run(
        recommend_tags_async(
            "document state",
            file_hash="catalog-digest-paths",
            extraction_version="tag-v1",
            search=search,
            candidate_model="gemini-4-hydrogen",
            decision_model="gemini-decision-1",
            cache=cache,
            gateway=candidate_gateway,
            decision_gateway=candidate_gateway,
            embedding_gateway=embedding_gateway,
            embedding_profile=profile,
            existing_tags=existing_tags,
            cost_confirmed=True,
        )
    )

    assert cache.digests == [catalog_digest, catalog_digest]
    assert embedding_gateway.embed_calls == 1


def test_lmstudio_embedding_role_batch_covers_readiness_and_document_embedding() -> None:
    class LMStudioEmbeddingGateway:
        provider = "lmstudio"

        def __init__(self) -> None:
            self.embed_texts: list[str] = []
            self.batch_events: list[tuple[str, str]] = []

        @asynccontextmanager
        async def role_batch(self, model: str):
            self.batch_events.append(("enter", model))
            yield SimpleNamespace(key=model)
            self.batch_events.append(("exit", model))

        async def embed(
            self,
            model: str,
            text: str,
            *,
            dimensions: int | None = None,
            truncate: bool | None = None,
        ) -> tuple[tuple[float, ...], ...]:
            del model, dimensions, truncate
            self.embed_texts.append(text)
            return (tuple(0.1 for _ in range(768)),)

    profile = ModelProfile(
        role="embedding",
        model="embedding-key",
        digest="sha256:embedding",
        context_length=32_768,
        dimensions=768,
        capabilities=("embedding",),
    )
    embedding_gateway = LMStudioEmbeddingGateway()
    candidate_gateway = FakeGateway(["research"])

    result = asyncio.run(
        recommend_tags_async(
            "document state",
            file_hash="lmstudio-batch-miss",
            extraction_version="tag-v1",
            search=FakeSearch([]),
            candidate_model="candidate-key",
            decision_model="decision-key",
            candidate_model_digest="candidate-digest",
            decision_model_digest="decision-digest",
            cache=InMemoryTagRecommendationCache(),
            gateway=candidate_gateway,
            decision_gateway=candidate_gateway,
            embedding_gateway=embedding_gateway,
            embedding_profile=profile,
            embedding_model_digest=profile.digest,
        )
    )

    assert result.decisions
    assert embedding_gateway.batch_events == [
        ("enter", "embedding-key"),
        ("exit", "embedding-key"),
    ]
    assert embedding_gateway.embed_texts == [
        "File Tagger LM Studio embedding readiness probe.",
        "document state",
    ]


def test_runtime_lmstudio_embedding_wrapper_uses_one_role_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from file_tagger.adapters.lmstudio import gateway as lmstudio_gateway_module
    from file_tagger.modern_context import _FreshLMStudioEmbeddingGateway

    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path == "/api/v1/models":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "key": "embedding-key",
                            "display_name": "Test Embedding",
                            "type": "embedding",
                            "size_bytes": 20_000,
                            "max_context_length": 8_192,
                            "quantization": "F16",
                            "capabilities": ["embedding"],
                            "dimensions": 768,
                            "loaded_instances": [],
                        }
                    ]
                },
            )
        if request.url.path == "/api/v1/models/load":
            return httpx.Response(
                200,
                json={"status": "loaded", "instance_id": "embedding-instance"},
            )
        if request.url.path == "/v1/embeddings":
            payload = json.loads(request.content)
            input_value = payload["input"]
            count = 1 if isinstance(input_value, str) else len(input_value)
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": index, "embedding": [0.1] * 768}
                        for index in range(count)
                    ]
                },
            )
        if request.url.path == "/api/v1/models/unload":
            return httpx.Response(
                200,
                json={
                    "status": "unloaded",
                    "instance_id": "embedding-instance",
                },
            )
        pytest.fail(f"unexpected request: {request.method} {request.url.path}")

    real_async_client = httpx.AsyncClient
    created_clients: list[httpx.AsyncClient] = []

    def mock_async_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        del args, kwargs
        client = real_async_client(
            transport=httpx.MockTransport(handler),
            follow_redirects=False,
        )
        created_clients.append(client)
        return client

    monkeypatch.setattr(
        lmstudio_gateway_module.httpx,
        "AsyncClient",
        mock_async_client,
    )

    profile = ModelProfile(
        role="embedding",
        model="embedding-key",
        digest="sha256:embedding",
        context_length=32_768,
        dimensions=768,
        capabilities=("embedding",),
    )
    embedding_gateway = _FreshLMStudioEmbeddingGateway(
        "http://127.0.0.1:1234",
        None,
    )

    results = [
        asyncio.run(
            recommend_tags_async(
                "document state",
                file_hash=f"runtime-lmstudio-batch-{index}",
                extraction_version="tag-v1",
                search=FakeSearch([]),
                candidate_model="candidate-key",
                decision_model="decision-key",
                candidate_model_digest="candidate-digest",
                decision_model_digest="decision-digest",
                cache=InMemoryTagRecommendationCache(),
                gateway=FakeGateway(["research"]),
                decision_gateway=FakeGateway(["research"]),
                embedding_gateway=embedding_gateway,
                embedding_profile=profile,
                embedding_model_digest=profile.digest,
                lmstudio_embedding_role_batch=True,
            )
        )
        for index in range(3)
    ]

    assert all(result.decisions for result in results)
    assert getattr(embedding_gateway, "provider", None) == "lmstudio"
    assert requests.count(("POST", "/api/v1/models/load")) == 3
    assert requests.count(("POST", "/v1/embeddings")) == 6
    assert requests.count(("POST", "/api/v1/models/unload")) == 3
    assert len(created_clients) == 3
    assert all(client.is_closed for client in created_clients)
    assert embedding_gateway._gateways == {}


def test_runtime_lmstudio_embedding_wrapper_closes_after_last_concurrent_role_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import file_tagger.modern_context as modern_context

    class FakeLMStudioGateway:
        provider = "lmstudio"

        def __init__(
            self,
            base_url: str,
            *,
            api_token: str | None = None,
        ) -> None:
            del base_url, api_token
            self.closed = False
            self.close_calls = 0
            self.embed_calls = 0

        @asynccontextmanager
        async def role_batch(self, model: str, **kwargs: Any):
            del kwargs
            yield SimpleNamespace(key=model)

        async def embed(
            self,
            model: str,
            text: str,
            **kwargs: Any,
        ) -> tuple[tuple[float, ...], ...]:
            del model, text, kwargs
            if self.closed:
                raise RuntimeError("gateway closed while a role batch remained")
            self.embed_calls += 1
            return (tuple(0.1 for _ in range(768)),)

        async def close(self) -> None:
            self.close_calls += 1
            self.closed = True

    created: list[FakeLMStudioGateway] = []

    def gateway_factory(
        base_url: str,
        *,
        api_token: str | None = None,
    ) -> FakeLMStudioGateway:
        gateway = FakeLMStudioGateway(base_url, api_token=api_token)
        created.append(gateway)
        return gateway

    monkeypatch.setattr(modern_context, "LMStudioGateway", gateway_factory)

    async def exercise() -> None:
        wrapper = modern_context._FreshLMStudioEmbeddingGateway(
            "http://127.0.0.1:1234",
            None,
        )
        first_entered = asyncio.Event()
        second_entered = asyncio.Event()
        first_exited = asyncio.Event()

        async def first_batch() -> None:
            async with wrapper.role_batch("embedding-key"):
                first_entered.set()
                await second_entered.wait()
            first_exited.set()

        async def second_batch() -> None:
            await first_entered.wait()
            async with wrapper.role_batch("embedding-key"):
                second_entered.set()
                await first_exited.wait()
                await wrapper.embed("embedding-key", "second batch")

        await asyncio.gather(first_batch(), second_batch())

    asyncio.run(exercise())

    assert len(created) == 1
    gateway = created[0]
    assert gateway.embed_calls == 1
    assert gateway.close_calls == 1
    assert gateway.closed


def test_lmstudio_embedding_role_batch_runs_before_cache_hit() -> None:
    class LMStudioEmbeddingGateway:
        provider = "lmstudio"

        def __init__(self) -> None:
            self.embed_calls = 0
            self.batch_calls = 0

        @asynccontextmanager
        async def role_batch(self, model: str):
            del model
            self.batch_calls += 1
            yield SimpleNamespace(key="embedding-key")

        async def embed(
            self,
            model: str,
            text: str,
            *,
            dimensions: int | None = None,
            truncate: bool | None = None,
        ) -> tuple[tuple[float, ...], ...]:
            del model, text, dimensions, truncate
            self.embed_calls += 1
            return (tuple(0.1 for _ in range(768)),)

    profile = ModelProfile(
        role="embedding",
        model="embedding-key",
        digest="sha256:embedding",
        context_length=32_768,
        dimensions=768,
        capabilities=("embedding",),
    )
    embedding_gateway = LMStudioEmbeddingGateway()
    candidate_gateway = FakeGateway(["unused"])
    cache = InMemoryTagRecommendationCache()
    cached = CachedTagRecommendations(
        file_hash="lmstudio-cache-hit",
        document_state_digest=hashlib.sha256(
            b"document state"
        ).hexdigest(),
        extraction_version="tag-v1",
        candidate_model_digest="candidate-digest",
        decision_model_digest="decision-digest",
        embedding_model_digest="sha256:embedding",
        candidate_set_digest=_candidate_set_digest(()),
        max_candidates=24,
        confirmation_threshold=0.7,
        decisions=(
            TagDecision(
                tag="cached",
                decision="accept",
                confidence=0.9,
            ),
        ),
    )
    cache.store(cached)
    search = FakeSearch([])

    result = asyncio.run(
        recommend_tags_async(
            "document state",
            file_hash="lmstudio-cache-hit",
            extraction_version="tag-v1",
            search=search,
            candidate_model="candidate-key",
            decision_model="decision-key",
            candidate_model_digest="candidate-digest",
            decision_model_digest="decision-digest",
            cache=cache,
            gateway=candidate_gateway,
            decision_gateway=candidate_gateway,
            embedding_gateway=embedding_gateway,
            embedding_profile=profile,
            embedding_model_digest=profile.digest,
        )
    )

    assert result.decisions == cached.decisions
    assert len(search.calls) == 1
    assert embedding_gateway.batch_calls == 1
    assert embedding_gateway.embed_calls == 2
    assert candidate_gateway.chat_calls == []
    assert candidate_gateway.decision_calls == []


def test_lmstudio_generation_profile_digest_is_resolved_outside_role_batch() -> None:
    events: list[tuple[str, str]] = []

    class LMStudioGenerationGateway:
        provider = "lmstudio"

        def __init__(self) -> None:
            self.chat_calls = 0

        @asynccontextmanager
        async def role_batch(self, model: str):
            events.append(("generation_enter", model))
            yield SimpleNamespace(key=model)
            events.append(("generation_exit", model))

        async def model_profile(self, role: str, model: str) -> ModelProfile:
            events.append(("profile", f"{role}:{model}"))
            return ModelProfile(
                role="generation",
                model=model,
                digest="candidate-digest",
                context_length=32_768,
                capabilities=("completion",),
            )

        async def chat(
            self,
            model: str,
            *,
            messages: Sequence[Mapping[str, Any]],
            schema: Mapping[str, Any] | None = None,
            keep_alive: float | str | None = "5m",
        ) -> str:
            del messages, schema, keep_alive
            self.chat_calls += 1
            events.append(("chat", model))
            return json.dumps({"candidates": ["research"]})

    class LMStudioDecisionGateway:
        provider = "lmstudio"

        async def model_profile(self, role: str, model: str) -> ModelProfile:
            events.append(("profile", f"{role}:{model}"))
            return ModelProfile(
                role="decision",
                model=model,
                digest="decision-digest",
                context_length=32_768,
                capabilities=("systemone",),
            )

        async def system_one(
            self,
            model: str,
            *,
            state: Any,
            questions: Mapping[str, Any],
        ) -> SimpleNamespace:
            del state
            events.append(("decision", model))
            answer = {
                "type": "choice",
                "choice": "accept",
                "probabilities": {"accept": 0.9, "review": 0.05, "reject": 0.05},
                "confidence": 0.9,
            }
            return SimpleNamespace(
                answers={name: answer for name in questions},
            )

    candidate_gateway = LMStudioGenerationGateway()
    decision_gateway = LMStudioDecisionGateway()

    result = asyncio.run(
        recommend_tags_async(
            "document state",
            file_hash="lmstudio-generation-batch",
            extraction_version="tag-v1",
            search=FakeSearch([]),
            candidate_model="candidate-key",
            decision_model="decision-key",
            candidate_model_digest=None,
            decision_model_digest="decision-digest",
            cache=InMemoryTagRecommendationCache(),
            gateway=candidate_gateway,
            decision_gateway=decision_gateway,
        )
    )

    assert result.decisions
    assert events[0] == ("profile", "generation:candidate-key")
    assert events.index(("profile", "generation:candidate-key")) < events.index(
        ("generation_enter", "candidate-key")
    )
    assert candidate_gateway.chat_calls == 1
    assert events.index(("generation_exit", "candidate-key")) < events.index(
        ("decision", "decision-key")
    )


def test_lmstudio_generation_context_split_calls_remain_in_one_batch() -> None:
    events: list[str] = []
    document_state = "left paragraph\n\nright paragraph"

    class SplittingLMStudioGateway:
        provider = "lmstudio"

        def __init__(self) -> None:
            self.chat_calls = 0

        @asynccontextmanager
        async def role_batch(self, model: str):
            events.append(f"enter:{model}")
            yield SimpleNamespace(key=model)
            events.append(f"exit:{model}")

        async def model_profile(self, role: str, model: str) -> ModelProfile:
            return ModelProfile(
                role=role,
                model=model,
                digest=f"{role}-digest",
                context_length=32_768,
                capabilities=("completion",),
            )

        async def chat(
            self,
            model: str,
            *,
            messages: Sequence[Mapping[str, Any]],
            schema: Mapping[str, Any] | None = None,
            keep_alive: float | str | None = "5m",
        ) -> str:
            del model, schema, keep_alive
            self.chat_calls += 1
            events.append(f"chat:{self.chat_calls}")
            content = str(messages[1]["content"])
            if content.endswith(document_state):
                raise GenerationContextRejectedError(
                    "generation context rejected"
                )
            if "left" in content:
                return json.dumps({"candidates": ["left-tag"]})
            if "right" in content:
                return json.dumps({"candidates": ["right-tag"]})
            return json.dumps({"candidates": []})

        async def system_one(
            self,
            model: str,
            *,
            state: Any,
            questions: Mapping[str, Any],
        ) -> SimpleNamespace:
            del model, state
            events.append("decision")
            answer = {
                "type": "choice",
                "choice": "accept",
                "probabilities": {"accept": 0.9, "review": 0.05, "reject": 0.05},
                "confidence": 0.9,
            }
            return SimpleNamespace(
                answers={name: answer for name in questions},
            )

    gateway = SplittingLMStudioGateway()

    result = asyncio.run(
        recommend_tags_async(
            document_state,
            file_hash="lmstudio-generation-context-split",
            extraction_version="tag-v1",
            search=FakeSearch([]),
            candidate_model="candidate-key",
            decision_model="decision-key",
            cache=InMemoryTagRecommendationCache(),
            gateway=gateway,
            decision_gateway=gateway,
        )
    )

    assert result.decisions
    assert gateway.chat_calls == 3
    assert events.count("enter:candidate-key") == 1
    assert events.count("exit:candidate-key") == 1
    assert events.index("exit:candidate-key") < events.index("decision")


@pytest.mark.parametrize("preloaded", [False, True])
def test_lmstudio_suggestion_lifecycle_loads_each_owned_role_once(
    preloaded: bool,
) -> None:
    active_models: set[str] = set()
    lifecycle: list[tuple[str, str]] = []

    class LifecycleLMStudioGateway:
        provider = "lmstudio"

        def __init__(self) -> None:
            self.embed_calls = 0
            self.chat_calls = 0
            self.decision_calls = 0

        @asynccontextmanager
        async def role_batch(self, model: str):
            assert not active_models
            lifecycle.append(("load", model))
            if preloaded:
                lifecycle.append(("preloaded", model))
            active_models.add(model)
            try:
                yield SimpleNamespace(key=model)
            finally:
                if not preloaded:
                    active_models.remove(model)
                    lifecycle.append(("unload", model))
                else:
                    active_models.remove(model)
                lifecycle.append(("exit", model))

        async def model_profile(self, role: str, model: str) -> ModelProfile:
            dimensions = 768 if role == "embedding" else None
            capabilities = (
                ("embedding",)
                if role == "embedding"
                else ("completion",)
                if role == "generation"
                else ("systemone",)
            )
            return ModelProfile(
                role=role,
                model=model,
                digest=f"{role}-digest",
                context_length=32_768,
                dimensions=dimensions,
                capabilities=capabilities,
            )

        async def embed(
            self,
            model: str,
            text: str | Sequence[str],
            *,
            dimensions: int | None = None,
            truncate: bool = False,
        ) -> tuple[tuple[float, ...], ...]:
            del model, text, truncate
            assert not active_models or "embedding-key" in active_models
            self.embed_calls += 1
            vector = tuple([0.1] * (dimensions or 768))
            return (vector,)

        async def chat(
            self,
            model: str,
            *,
            messages: Sequence[Mapping[str, Any]],
            schema: Mapping[str, Any] | None = None,
            keep_alive: float | str | None = "5m",
        ) -> str:
            del model, messages, schema, keep_alive
            assert active_models == {"candidate-key"}
            self.chat_calls += 1
            return json.dumps({"candidates": ["new tag"]})

        async def system_one(
            self,
            model: str,
            *,
            state: Any,
            questions: Mapping[str, Any],
        ) -> SimpleNamespace:
            del model, state
            assert active_models == {"decision-key"}
            self.decision_calls += 1
            answer = {
                "type": "choice",
                "choice": "accept",
                "probabilities": {"accept": 0.9, "review": 0.05, "reject": 0.05},
                "confidence": 0.9,
            }
            return SimpleNamespace(
                answers={name: answer for name in questions},
            )

    gateway = LifecycleLMStudioGateway()
    embedding_profile = ModelProfile(
        role="embedding",
        model="embedding-key",
        digest="embedding-digest",
        context_length=32_768,
        dimensions=768,
        capabilities=("embedding",),
    )

    result = asyncio.run(
        recommend_tags_async(
            "single file lifecycle document",
            file_hash="lmstudio-end-to-end-lifecycle",
            extraction_version="tag-v1",
            search=FakeSearch([]),
            candidate_model="candidate-key",
            decision_model="decision-key",
            candidate_model_digest="generation-digest",
            decision_model_digest="decision-digest",
            cache=InMemoryTagRecommendationCache(),
            gateway=gateway,
            decision_gateway=gateway,
            embedding_gateway=gateway,
            embedding_profile=embedding_profile,
            embedding_model_digest=embedding_profile.digest,
            lmstudio_embedding_role_batch=True,
        )
    )

    assert result.decisions
    assert gateway.embed_calls == 2
    assert gateway.chat_calls == 1
    assert gateway.decision_calls == 1
    assert lifecycle.count(("load", "embedding-key")) == 1
    assert lifecycle.count(("load", "candidate-key")) == 1
    assert lifecycle.count(("load", "decision-key")) == 1
    if preloaded:
        assert not any(operation == "unload" for operation, _ in lifecycle)
    else:
        assert lifecycle.count(("unload", "embedding-key")) == 1
        assert lifecycle.count(("unload", "candidate-key")) == 1
        assert lifecycle.count(("unload", "decision-key")) == 1
    assert lifecycle.index(("exit", "embedding-key")) < lifecycle.index(
        ("load", "candidate-key")
    )
    assert lifecycle.index(("exit", "candidate-key")) < lifecycle.index(
        ("load", "decision-key")
    )


def test_lmstudio_decision_batch_starts_after_generation_batch() -> None:
    events: list[str] = []

    class RoleBatchedLMStudioGateway:
        provider = "lmstudio"

        def __init__(self) -> None:
            self.chat_calls = 0

        @asynccontextmanager
        async def role_batch(self, model: str):
            events.append(f"enter:{model}")
            yield SimpleNamespace(key=model)
            events.append(f"exit:{model}")

        async def model_profile(self, role: str, model: str) -> ModelProfile:
            return ModelProfile(
                role=role,
                model=model,
                digest=f"{role}-digest",
                context_length=32_768,
                capabilities=("completion",) if role == "generation" else ("systemone",),
            )

        async def chat(
            self,
            model: str,
            *,
            messages: Sequence[Mapping[str, Any]],
            schema: Mapping[str, Any] | None = None,
            keep_alive: float | str | None = "5m",
        ) -> str:
            del model, messages, schema, keep_alive
            self.chat_calls += 1
            return json.dumps({"candidates": ["generated tag"]})

        async def system_one(
            self,
            model: str,
            *,
            state: Any,
            questions: Mapping[str, Any],
        ) -> SimpleNamespace:
            del model, state
            events.append("decision")
            answer = {
                "type": "choice",
                "choice": "accept",
                "probabilities": {"accept": 0.9, "review": 0.05, "reject": 0.05},
                "confidence": 0.9,
            }
            return SimpleNamespace(
                answers={name: answer for name in questions},
            )

    gateway = RoleBatchedLMStudioGateway()
    result = asyncio.run(
        recommend_tags_async(
            "model batching document",
            file_hash="lmstudio-decision-batch-order",
            extraction_version="tag-v1",
            search=FakeSearch([]),
            candidate_model="candidate-key",
            decision_model="decision-key",
            cache=InMemoryTagRecommendationCache(),
            gateway=gateway,
            decision_gateway=gateway,
        )
    )

    assert result.decisions
    assert gateway.chat_calls == 1
    assert events.count("enter:candidate-key") == 1
    assert events.count("enter:decision-key") == 1
    assert events.index("exit:candidate-key") < events.index("enter:decision-key")
    assert events.index("decision") < events.index("exit:decision-key")


def test_lmstudio_generation_role_batch_is_skipped_for_cache_hit() -> None:
    class LMStudioCacheGateway:
        provider = "lmstudio"

        def __init__(self) -> None:
            self.batch_calls = 0
            self.chat_calls = 0
            self.decision_calls = 0

        @asynccontextmanager
        async def role_batch(self, model: str):
            del model
            self.batch_calls += 1
            yield SimpleNamespace(key="candidate-key")

        async def model_profile(self, role: str, model: str) -> ModelProfile:
            return ModelProfile(
                role=role,
                model=model,
                digest=(
                    "candidate-digest"
                    if role == "generation"
                    else "decision-digest"
                ),
                context_length=32_768,
                capabilities=("completion",),
            )

        async def chat(
            self,
            model: str,
            *,
            messages: Sequence[Mapping[str, Any]],
            schema: Mapping[str, Any] | None = None,
            keep_alive: float | str | None = "5m",
        ) -> str:
            del model, messages, schema, keep_alive
            self.chat_calls += 1
            return json.dumps({"candidates": []})

        async def system_one(
            self,
            model: str,
            *,
            state: Any,
            questions: Mapping[str, Any],
        ) -> SimpleNamespace:
            del model, state, questions
            self.decision_calls += 1
            return SimpleNamespace(answers={})

    gateway = LMStudioCacheGateway()
    cache = InMemoryTagRecommendationCache()
    document_digest = hashlib.sha256(b"document state").hexdigest()
    cached = CachedTagRecommendations(
        file_hash="lmstudio-generation-cache-hit",
        document_state_digest=document_digest,
        extraction_version="tag-v1",
        candidate_model_digest="candidate-digest",
        decision_model_digest="decision-digest",
        candidate_set_digest=_candidate_set_digest(()),
        max_candidates=24,
        confirmation_threshold=0.7,
        decisions=(
            TagDecision(
                tag="cached",
                decision="accept",
                confidence=0.9,
            ),
        ),
    )
    cache.store(cached)

    result = asyncio.run(
        recommend_tags_async(
            "document state",
            file_hash="lmstudio-generation-cache-hit",
            extraction_version="tag-v1",
            search=FakeSearch([]),
            candidate_model="candidate-key",
            decision_model="decision-key",
            candidate_model_digest=None,
            decision_model_digest="decision-digest",
            cache=cache,
            gateway=gateway,
            decision_gateway=gateway,
        )
    )

    assert result.decisions == cached.decisions
    assert gateway.batch_calls == 0
    assert gateway.chat_calls == 0
    assert gateway.decision_calls == 0


def test_lmstudio_omitted_decision_digest_resolves_before_cache_lookup() -> None:
    class LMStudioCacheGateway:
        provider = "lmstudio"

        def __init__(self) -> None:
            self.profile_calls: list[tuple[str, str]] = []
            self.batch_calls = 0
            self.chat_calls = 0
            self.decision_calls = 0

        @asynccontextmanager
        async def role_batch(self, model: str):
            del model
            self.batch_calls += 1
            yield SimpleNamespace(key="lmstudio-key")

        async def model_profile(self, role: str, model: str) -> ModelProfile:
            self.profile_calls.append((role, model))
            return ModelProfile(
                role=role,
                model=model,
                digest=(
                    "candidate-digest"
                    if role == "generation"
                    else "decision-digest"
                ),
                context_length=32_768,
                capabilities=("completion",),
            )

        async def chat(
            self,
            model: str,
            *,
            messages: Sequence[Mapping[str, Any]],
            schema: Mapping[str, Any] | None = None,
            keep_alive: float | str | None = "5m",
        ) -> str:
            del model, messages, schema, keep_alive
            self.chat_calls += 1
            return json.dumps({"candidates": []})

        async def system_one(
            self,
            model: str,
            *,
            state: Any,
            questions: Mapping[str, Any],
        ) -> SimpleNamespace:
            del model, state, questions
            self.decision_calls += 1
            return SimpleNamespace(answers={})

    gateway = LMStudioCacheGateway()
    cache = InMemoryTagRecommendationCache()
    document_digest = hashlib.sha256(b"document state").hexdigest()
    cached = CachedTagRecommendations(
        file_hash="lmstudio-omitted-decision-digest",
        document_state_digest=document_digest,
        extraction_version="tag-v1",
        candidate_model_digest="candidate-digest",
        decision_model_digest="decision-digest",
        candidate_set_digest=_candidate_set_digest(()),
        max_candidates=24,
        confirmation_threshold=0.7,
        decisions=(
            TagDecision(
                tag="cached",
                decision="accept",
                confidence=0.9,
            ),
        ),
    )
    cache.store(cached)

    result = asyncio.run(
        recommend_tags_async(
            "document state",
            file_hash="lmstudio-omitted-decision-digest",
            extraction_version="tag-v1",
            search=FakeSearch([]),
            candidate_model="candidate-key",
            decision_model="decision-key",
            candidate_model_digest=None,
            decision_model_digest=None,
            cache=cache,
            gateway=gateway,
            decision_gateway=gateway,
        )
    )

    assert result.decisions == cached.decisions
    assert gateway.profile_calls == [
        ("generation", "candidate-key"),
        ("decision", "decision-key"),
    ]
    assert gateway.batch_calls == 0
    assert gateway.chat_calls == 0
    assert gateway.decision_calls == 0


def test_lmstudio_mismatched_decision_digest_does_not_reuse_cache() -> None:
    class MismatchedLMStudioGateway:
        provider = "lmstudio"

        def __init__(self) -> None:
            self.profile_calls: list[tuple[str, str]] = []
            self.batch_calls = 0
            self.chat_calls = 0
            self.decision_calls = 0

        @asynccontextmanager
        async def role_batch(self, model: str):
            del model
            self.batch_calls += 1
            yield SimpleNamespace(key="lmstudio-key")

        async def model_profile(self, role: str, model: str) -> ModelProfile:
            self.profile_calls.append((role, model))
            return ModelProfile(
                role=role,
                model=model,
                digest=(
                    "candidate-digest"
                    if role == "generation"
                    else "current-decision-digest"
                ),
                context_length=32_768,
                capabilities=("completion",),
            )

        async def chat(
            self,
            model: str,
            *,
            messages: Sequence[Mapping[str, Any]],
            schema: Mapping[str, Any] | None = None,
            keep_alive: float | str | None = "5m",
        ) -> str:
            del model, messages, schema, keep_alive
            self.chat_calls += 1
            return json.dumps({"candidates": ["research"]})

        async def system_one(
            self,
            model: str,
            *,
            state: Any,
            questions: Mapping[str, Any],
        ) -> SimpleNamespace:
            del model, state
            self.decision_calls += 1
            answer = {
                "type": "choice",
                "choice": "accept",
                "probabilities": {"accept": 0.9, "review": 0.05, "reject": 0.05},
                "confidence": 0.9,
            }
            return SimpleNamespace(
                answers={name: answer for name in questions},
            )

    gateway = MismatchedLMStudioGateway()
    cache = InMemoryTagRecommendationCache()
    document_digest = hashlib.sha256(b"document state").hexdigest()
    cache.store(
        CachedTagRecommendations(
            file_hash="lmstudio-mismatched-decision-digest",
            document_state_digest=document_digest,
            extraction_version="tag-v1",
            candidate_model_digest="candidate-digest",
            decision_model_digest="stale-decision-digest",
            candidate_set_digest=_candidate_set_digest(()),
            max_candidates=24,
            confirmation_threshold=0.7,
            decisions=(
                TagDecision(
                    tag="cached",
                    decision="accept",
                    confidence=0.9,
                ),
            ),
        )
    )

    result = asyncio.run(
        recommend_tags_async(
            "document state",
            file_hash="lmstudio-mismatched-decision-digest",
            extraction_version="tag-v1",
            search=FakeSearch([]),
            candidate_model="candidate-key",
            decision_model="decision-key",
            candidate_model_digest=None,
            decision_model_digest="stale-decision-digest",
            cache=cache,
            gateway=gateway,
            decision_gateway=gateway,
        )
    )

    assert "research" in {item.tag for item in result.decisions}
    assert gateway.profile_calls == [
        ("generation", "candidate-key"),
        ("decision", "decision-key"),
    ]
    assert gateway.chat_calls == 1
    assert gateway.decision_calls == 1


def test_lmstudio_unknown_decision_digest_does_not_reuse_cache() -> None:
    class UnknownLMStudioGateway:
        provider = "lmstudio"

        def __init__(self) -> None:
            self.batch_calls = 0

        @asynccontextmanager
        async def role_batch(self, model: str):
            del model
            self.batch_calls += 1
            yield SimpleNamespace(key="lmstudio-key")

    gateway = UnknownLMStudioGateway()
    cache = InMemoryTagRecommendationCache()
    cache.store(
        CachedTagRecommendations(
            file_hash="lmstudio-unknown-decision-digest",
            document_state_digest=hashlib.sha256(b"document state").hexdigest(),
            extraction_version="tag-v1",
            candidate_model_digest="candidate-digest",
            decision_model_digest="stale-decision-digest",
            candidate_set_digest=_candidate_set_digest(()),
            max_candidates=24,
            confirmation_threshold=0.7,
            decisions=(
                TagDecision(
                    tag="cached",
                    decision="accept",
                    confidence=0.9,
                ),
            ),
        )
    )

    with pytest.raises(ValueError, match="A decision model digest is required"):
        asyncio.run(
            recommend_tags_async(
                "document state",
                file_hash="lmstudio-unknown-decision-digest",
                extraction_version="tag-v1",
                search=FakeSearch([]),
                candidate_model="candidate-key",
                decision_model="decision-key",
                candidate_model_digest="candidate-digest",
                decision_model_digest=None,
                cache=cache,
                gateway=UnknownLMStudioGateway(),
                decision_gateway=gateway,
            )
        )

    assert gateway.batch_calls == 0


def test_lmstudio_cache_identity_changes_when_generation_profile_digest_changes() -> None:
    class ModelSpecificLMStudioGateway:
        provider = "lmstudio"

        def __init__(self) -> None:
            self.profile_calls: list[tuple[str, str]] = []
            self.batch_calls = 0
            self.chat_calls = 0
            self.decision_calls = 0

        @asynccontextmanager
        async def role_batch(self, model: str):
            del model
            self.batch_calls += 1
            yield SimpleNamespace(key="candidate-b")

        async def model_profile(self, role: str, model: str) -> ModelProfile:
            self.profile_calls.append((role, model))
            return ModelProfile(
                role=role,
                model=model,
                digest=f"candidate-digest:{model}",
                context_length=32_768,
                capabilities=("completion",),
            )

        async def chat(
            self,
            model: str,
            *,
            messages: Sequence[Mapping[str, Any]],
            schema: Mapping[str, Any] | None = None,
            keep_alive: float | str | None = "5m",
        ) -> str:
            del model, messages, schema, keep_alive
            self.chat_calls += 1
            return json.dumps({"candidates": ["research"]})

        async def system_one(
            self,
            model: str,
            *,
            state: Any,
            questions: Mapping[str, Any],
        ) -> SimpleNamespace:
            del model, state
            self.decision_calls += 1
            answer = {
                "type": "choice",
                "choice": "accept",
                "probabilities": {"accept": 0.9, "review": 0.05, "reject": 0.05},
                "confidence": 0.9,
            }
            return SimpleNamespace(
                answers={name: answer for name in questions},
            )

    gateway = ModelSpecificLMStudioGateway()
    cache = InMemoryTagRecommendationCache()
    document_digest = hashlib.sha256(b"document state").hexdigest()
    candidate_set_digest = _candidate_set_digest(())
    cache.store(
        CachedTagRecommendations(
            file_hash="lmstudio-model-specific-cache",
            document_state_digest=document_digest,
            extraction_version="tag-v1",
            candidate_model_digest="candidate-digest:candidate-a",
            decision_model_digest="decision-digest",
            candidate_set_digest=candidate_set_digest,
            max_candidates=24,
            confirmation_threshold=0.7,
            decisions=(
                TagDecision(
                    tag="cached",
                    decision="accept",
                    confidence=0.9,
                ),
            ),
        )
    )

    result = asyncio.run(
        recommend_tags_async(
            "document state",
            file_hash="lmstudio-model-specific-cache",
            extraction_version="tag-v1",
            search=FakeSearch([]),
            candidate_model="candidate-b",
            decision_model="decision-key",
            candidate_model_digest=None,
            decision_model_digest="decision-digest",
            cache=cache,
            gateway=gateway,
            decision_gateway=gateway,
        )
    )

    assert "research" in {item.tag for item in result.decisions}
    assert gateway.profile_calls[0] == ("generation", "candidate-b")
    assert gateway.chat_calls == 1
