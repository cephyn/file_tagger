import asyncio
import math
import threading
import time

import pytest

from file_tagger.adapters.lmstudio.models import LMStudioModel
from file_tagger.domain.contracts import ModelProfile
from file_tagger.domain.errors import LMStudioUnavailableError
from file_tagger.lmstudio.benchmarks import ReadinessReuseCache
from file_tagger.lmstudio.readiness import LMStudioReadinessService


CATALOG = (
    LMStudioModel(
        key="llm-b",
        display_name="LLM B",
        type="llm",
        size_bytes=20_000,
        max_context_length=32_768,
        quantization="Q4",
        capabilities=("completion",),
        loaded_instances=[{"id": "llm-b-instance"}],
    ),
    LMStudioModel(
        key="llm-a",
        display_name="LLM A",
        type="llm",
        size_bytes=10_000,
        max_context_length=16_384,
        quantization="Q4",
        capabilities=("completion",),
        loaded_instances=[{"id": "llm-a-instance"}],
    ),
    LMStudioModel(
        key="embedding-b",
        display_name="Embedding B",
        type="embedding",
        size_bytes=30_000,
        max_context_length=8_192,
        quantization="F16",
        capabilities=("embedding",),
        loaded_instances=[{"id": "embedding-b-instance"}],
        dimensions=768,
    ),
    LMStudioModel(
        key="embedding-a",
        display_name="Embedding A",
        type="embedding",
        size_bytes=25_000,
        max_context_length=4_096,
        quantization="F16",
        capabilities=("embedding",),
        loaded_instances=[],
        dimensions=512,
    ),
    LMStudioModel(
        key="decision-b",
        display_name="Decision B",
        type="decision",
        size_bytes=40_000,
        max_context_length=128_000,
        quantization="Q8",
        capabilities=("systemone",),
        loaded_instances=[{"id": "decision-b-instance"}],
    ),
    LMStudioModel(
        key="decision-a",
        display_name="Decision A",
        type="decision",
        size_bytes=35_000,
        max_context_length=64_000,
        quantization="Q8",
        capabilities=("systemone",),
        loaded_instances=[],
    ),
)


class FakeGateway:
    base_url = "http://127.0.0.1:1234"

    def __init__(
        self,
        *,
        unavailable: bool = False,
        catalog: tuple[LMStudioModel, ...] = CATALOG,
        embedding_dimensions: int | None = 768,
        embedding_vector: tuple[float, ...] | None = None,
        embedding_dimensions_by_model: dict[str, int | None] | None = None,
    ) -> None:
        self.unavailable = unavailable
        self.catalog = catalog
        self.embedding_dimensions = embedding_dimensions
        self.embedding_vector = embedding_vector
        self.embedding_dimensions_by_model = embedding_dimensions_by_model or {}
        self.embed_calls: list[tuple[str, int | None]] = []
        self.load_calls: list[str] = []
        self.chat_calls: list[str] = []
        self.system_one_calls: list[str] = []

    async def list_models(self):
        if self.unavailable:
            raise LMStudioUnavailableError("LM Studio is unavailable.")
        return self.catalog

    async def load_model(self, model: str, **kwargs):
        del kwargs
        self.load_calls.append(model)
        return {"status": "loaded"}

    async def model_profile(self, role: str, model: str):
        catalog = next((item for item in self.catalog if item.key == model), None)
        if catalog is None:
            raise AssertionError("model_profile received an unknown key")
        dimensions = (
            self.embedding_dimensions
            if role == "embedding"
            else None
        )
        return ModelProfile(
            role=role,
            model=model,
            digest=f"sha256:{role}:{model}",
            context_length=catalog.max_context_length or 8192,
            dimensions=dimensions,
            capabilities=catalog.capabilities,
        )

    async def embed(
        self,
        model: str,
        text: str,
        *,
        dimensions: int | None = None,
        truncate: bool = False,
    ):
        del text, truncate
        self.embed_calls.append((model, dimensions))
        if model in self.embedding_dimensions_by_model:
            model_dimensions = self.embedding_dimensions_by_model[model]
            if model_dimensions is None:
                return ((0.1,),)
            return (tuple([0.1] * model_dimensions),)
        if self.embedding_vector is not None:
            return (self.embedding_vector,)
        if self.embedding_dimensions is None:
            return ((0.1, 0.2, 0.3),)
        return (tuple([0.1] * self.embedding_dimensions),)

    async def chat(self, model: str, **kwargs):
        del kwargs
        self.chat_calls.append(model)
        return '{"ready":true}'

    async def system_one(self, model: str, **kwargs):
        del kwargs
        self.system_one_calls.append(model)
        return {"answers": {}}


def test_catalog_isolated_by_role_and_saved_selection_is_preserved() -> None:
    gateway = FakeGateway()
    report = asyncio.run(
        LMStudioReadinessService(gateway).check(
            {
                "generation": "llm-b",
                "decision": "decision-b",
                "embedding": "embedding-b",
            }
        )
    )

    assert report.ready is True
    assert report.blocked_model_roles == ()
    assert report.blocked_roles == ()
    assert report.provider == "lmstudio"
    assert report.selected_models is not None
    assert report.selected_models.as_mapping() == {
        "embedding": "embedding-b",
        "decision": "decision-b",
        "generation": "llm-b",
    }
    assert {
        choice.role
        for choice in report.available_models
    } == {"embedding", "decision", "generation"}
    assert gateway.embed_calls == [("embedding-b", 768)]


def test_missing_saved_selection_is_not_replaced_by_a_catalog_choice() -> None:
    gateway = FakeGateway()
    report = asyncio.run(
        LMStudioReadinessService(gateway).check(
            {
                "generation": "missing-llm",
                "decision": "decision-b",
                "embedding": "embedding-b",
            }
        )
    )

    assert report.ready is False
    assert "rag" in report.blocked_roles
    assert "search" in report.blocked_roles
    assert report.lm_studio is not None
    assert "missing-llm" in report.lm_studio.missing_models
    assert any("missing-llm" in instruction for instruction in report.instructions)


def test_saved_model_reclassified_to_another_role_uses_compatible_fallback() -> None:
    catalog = (
        next(item for item in CATALOG if item.key == "llm-a"),
        next(item for item in CATALOG if item.key == "embedding-a"),
        LMStudioModel(
            key="perplexity-ai/pplx-decider-flash-v1.2",
            display_name="pplx-decider-flash-v1.2",
            type="decision",
            max_context_length=262144,
            capabilities=("systemone",),
            loaded_instances=[],
        ),
    )
    report = asyncio.run(
        LMStudioReadinessService(FakeGateway(catalog=catalog)).check(
            {
                "generation": "perplexity-ai/pplx-decider-flash-v1.2",
                "decision": None,
                "embedding": "embedding-a",
            }
        )
    )

    assert report.ready is True
    assert report.selected_models is not None
    assert report.selected_models.as_mapping() == {
        "generation": "llm-a",
        "decision": "perplexity-ai/pplx-decider-flash-v1.2",
        "embedding": "embedding-a",
    }


def test_no_saved_selection_uses_first_sorted_compatible_model() -> None:
    gateway = FakeGateway()
    report = asyncio.run(
        LMStudioReadinessService(gateway).check(
            {"generation": None, "decision": None, "embedding": None}
        )
    )

    assert report.ready is True
    assert report.selected_models is not None
    assert report.selected_models.as_mapping()["generation"] == "llm-a"
    assert report.selected_models.as_mapping()["decision"] == "decision-a"
    assert report.selected_models.as_mapping()["embedding"] == "embedding-a"


def test_server_unavailability_blocks_every_role() -> None:
    report = asyncio.run(
        LMStudioReadinessService(FakeGateway(unavailable=True)).check(
            {"generation": None, "decision": None, "embedding": None}
        )
    )

    assert report.ready is False
    assert set(report.blocked_model_roles) == {
        "generation",
        "decision",
        "embedding",
    }
    assert set(report.blocked_roles) == {"rag", "tagging", "indexing", "search"}
    assert report.lm_studio is not None
    assert report.lm_studio.available is False


def test_unloaded_models_are_never_loaded_by_readiness() -> None:
    unloaded_catalog = tuple(
        item.model_copy(update={"loaded_instances": []})
        if item.key in {"llm-a", "decision-a", "embedding-a"}
        else item
        for item in CATALOG
    )
    gateway = FakeGateway(catalog=unloaded_catalog)
    report = asyncio.run(
        LMStudioReadinessService(gateway).check(
            {
                "generation": "llm-a",
                "decision": "decision-a",
                "embedding": "embedding-a",
            }
        )
    )

    assert gateway.load_calls == []
    assert report.ready is True
    assert report.selected_models is not None
    assert report.selected_models.as_mapping() == {
        "generation": "llm-a",
        "decision": "decision-a",
        "embedding": "embedding-a",
    }


@pytest.mark.parametrize("dimensions", [256, 512, 768])
def test_unknown_embedding_dimensions_are_probed_and_stored(dimensions: int) -> None:
    catalog = tuple(
        model.model_copy(update={"dimensions": None})
        if model.key == "embedding-a"
        else model
        for model in CATALOG
    )
    gateway = FakeGateway(
        catalog=catalog,
        embedding_dimensions=dimensions,
    )

    report = asyncio.run(
        LMStudioReadinessService(gateway).check(
            {
                "generation": "llm-a",
                "decision": "decision-a",
                "embedding": "embedding-a",
            }
        )
    )

    assert gateway.load_calls == []
    assert gateway.embed_calls == [("embedding-a", dimensions)]
    embedding_profile = report.selected_profile("embedding")
    assert embedding_profile is not None
    assert embedding_profile.dimensions == dimensions


def test_unloaded_decision_model_is_benchmarked_and_can_be_ready() -> None:
    gateway = FakeGateway()
    report = asyncio.run(
        LMStudioReadinessService(gateway).check(
            {
                "generation": "llm-a",
                "decision": "decision-a",
                "embedding": "embedding-a",
            }
        )
    )

    assert report.ready is True
    assert "tagging" not in report.blocked_roles
    assert any(
        choice.model == "decision-a" and choice.loaded is False
        for choice in report.available_models
    )


@pytest.mark.parametrize("dimensions", [1024])
def test_catalog_readiness_does_not_probe_embedding_dimensions(dimensions: int) -> None:
    gateway = FakeGateway(embedding_dimensions=dimensions)
    report = asyncio.run(
        LMStudioReadinessService(gateway).check(
            {
                "generation": "llm-a",
                "decision": "decision-b",
                "embedding": "embedding-a",
            }
        )
    )

    assert report.ready is False
    assert set(report.blocked_model_roles) == {"embedding"}
    assert set(report.blocked_roles) == {"indexing", "search"}
    assert gateway.embed_calls == [
        ("embedding-a", 1024),
        ("embedding-b", 1024),
    ]


def test_saved_embedding_choice_is_preserved_without_runtime_fallback() -> None:
    gateway = FakeGateway()
    report = asyncio.run(
        LMStudioReadinessService(gateway).check(
            {
                "generation": "llm-a",
                "decision": "decision-b",
                "embedding": "embedding-a",
            }
        )
    )

    assert report.ready is True
    assert report.selected_models is not None
    assert report.selected_models.embedding == "embedding-a"
    assert gateway.embed_calls == [("embedding-a", 768)]


def test_successful_embedding_fallback_discards_prior_embedding_failures() -> None:
    gateway = FakeGateway(
        embedding_dimensions=768,
        embedding_dimensions_by_model={
            "embedding-a": 1024,
            "embedding-b": 768,
        },
    )
    report = asyncio.run(
        LMStudioReadinessService(gateway).check(
            {
                "generation": "llm-a",
                "decision": "decision-b",
                "embedding": "embedding-a",
            }
        )
    )

    assert report.ready is True
    assert report.selected_models is not None
    assert report.selected_models.embedding == "embedding-b"
    assert report.errors == ()
    assert report.instructions == ()


def test_malformed_embedding_vectors_are_not_probed_at_catalog_readiness() -> None:
    gateway = FakeGateway(
        embedding_dimensions=768,
        embedding_vector=(math.inf,),
    )
    report = asyncio.run(
        LMStudioReadinessService(gateway).check(
            {
                "generation": "llm-a",
                "decision": "decision-b",
                "embedding": "embedding-a",
            }
        )
    )

    assert report.ready is False
    assert set(report.blocked_model_roles) == {"embedding"}
    assert set(report.blocked_roles) == {"indexing", "search"}
    assert gateway.embed_calls == [
        ("embedding-a", 768),
        ("embedding-b", 768),
    ]


def test_embedding_profile_digest_changes_with_identity_and_dimensions() -> None:
    first = asyncio.run(
        LMStudioReadinessService(FakeGateway()).check(
            {
                "generation": "llm-a",
                "decision": "decision-b",
                "embedding": "embedding-a",
            }
        )
    )
    changed = asyncio.run(
        LMStudioReadinessService(
            FakeGateway(
                catalog=tuple(
                    model.model_copy(
                        update={
                            "quantization": (
                                "F32"
                                if model.key == "embedding-a"
                                else model.quantization
                            ),
                            "dimensions": (
                                256
                                if model.key == "embedding-a"
                                else model.dimensions
                            ),
                        }
                    )
                    if model.key == "embedding-a"
                    else model
                    for model in CATALOG
                ),
                embedding_dimensions=256,
            )
        ).check(
            {
                "generation": "llm-a",
                "decision": "decision-b",
                "embedding": "embedding-a",
            }
        )
    )

    first_profile = first.selected_profile("embedding")
    changed_profile = changed.selected_profile("embedding")
    assert first_profile is not None
    assert changed_profile is not None
    assert first_profile.digest != changed_profile.digest


def test_successful_embedding_probe_is_reused_within_generation() -> None:
    gateway = FakeGateway()
    cache = ReadinessReuseCache(ttl_seconds=60)
    profile = asyncio.run(
        LMStudioReadinessService(
            gateway,
            reuse_cache=cache,
            provider_generation=7,
            selections_generation=3,
        ).check(
            {
                "generation": "llm-a",
                "decision": "decision-b",
                "embedding": "embedding-a",
            }
        )
    ).selected_profile("embedding")

    assert profile is not None
    assert gateway.embed_calls == [("embedding-a", 768)]

    gateway.embed_calls.clear()
    reused = asyncio.run(
        LMStudioReadinessService(
            gateway,
            reuse_cache=cache,
            provider_generation=7,
            selections_generation=3,
        ).check(
            {
                "generation": "llm-a",
                "decision": "decision-b",
                "embedding": "embedding-a",
            }
        )
    )

    assert reused.ready is True
    assert gateway.embed_calls == []


def test_generation_and_decision_benchmarks_are_reused_within_generation() -> None:
    gateway = FakeGateway()
    cache = ReadinessReuseCache(ttl_seconds=60)

    first = asyncio.run(
        LMStudioReadinessService(
            gateway,
            reuse_cache=cache,
            provider_generation=11,
            selections_generation=5,
        ).check(
            {
                "generation": "llm-a",
                "decision": "decision-b",
                "embedding": "embedding-a",
            }
        )
    )
    gateway.chat_calls.clear()
    gateway.system_one_calls.clear()

    second = asyncio.run(
        LMStudioReadinessService(
            gateway,
            reuse_cache=cache,
            provider_generation=11,
            selections_generation=5,
        ).check(
            {
                "generation": "llm-a",
                "decision": "decision-b",
                "embedding": "embedding-a",
            }
        )
    )

    assert first.ready is True
    assert second.ready is True
    assert gateway.chat_calls == []
    assert gateway.system_one_calls == []


def test_failed_probe_is_not_reused_but_successful_generation_is() -> None:
    cache = ReadinessReuseCache(ttl_seconds=60)
    cache.publish(
        role="generation",
        model="llm-a",
        digest="sha256:generation",
        success=True,
        elapsed_ms=12,
        provider_generation=7,
        selections_generation=3,
    )
    cache.publish(
        role="decision",
        model="decision-a",
        digest="sha256:decision",
        success=False,
        provider_generation=7,
        selections_generation=3,
    )

    generation = cache.lookup(
        "generation",
        model="llm-a",
        digest="sha256:generation",
        provider_generation=7,
        selections_generation=3,
    )
    failed = cache.lookup(
        "decision",
        model="decision-a",
        digest="sha256:decision",
        provider_generation=7,
        selections_generation=3,
    )

    assert generation is not None
    assert generation.success is True
    assert failed is None


def test_readiness_reuse_is_bounded_and_invalidated_by_generation_changes() -> None:
    now = [100.0]
    cache = ReadinessReuseCache(
        ttl_seconds=10,
        max_entries=2,
        clock=lambda: now[0],
    )
    cache.publish(
        role="embedding",
        model="embedding-a",
        digest="sha256:a",
        success=True,
        provider_generation=1,
        selections_generation=1,
    )
    cache.publish(
        role="generation",
        model="llm-a",
        digest="sha256:g",
        success=True,
        provider_generation=1,
        selections_generation=1,
    )
    cache.publish(
        role="decision",
        model="decision-a",
        digest="sha256:d",
        success=True,
        provider_generation=1,
        selections_generation=1,
    )

    assert len(cache) == 2
    assert cache.lookup(
        "embedding",
        model="embedding-a",
        digest="sha256:a",
        provider_generation=1,
        selections_generation=1,
    ) is None

    cache.invalidate(selections_generation=2)
    assert len(cache) == 0

    now[0] = 111.0
    cache.publish(
        role="generation",
        model="llm-a",
        digest="sha256:g",
        success=True,
        provider_generation=2,
        selections_generation=2,
    )
    now[0] = 122.0
    assert cache.lookup(
        "generation",
        model="llm-a",
        digest="sha256:g",
        provider_generation=2,
        selections_generation=2,
    ) is None


def test_readiness_reuse_cache_is_thread_safe_and_bounded() -> None:
    cache = ReadinessReuseCache(
        ttl_seconds=60,
        max_entries=3,
        clock=lambda: 100.0,
    )
    errors: list[BaseException] = []

    cache.publish(
        role="generation",
        model="llm-a",
        digest="sha256:first",
        success=True,
        provider_generation=1,
        selections_generation=1,
    )
    cache.publish(
        role="decision",
        model="decision-a",
        digest="sha256:second",
        success=True,
        provider_generation=1,
        selections_generation=1,
    )
    first = next(iter(cache._records.values()))
    assert first is not None

    class MutatingTimestamp:
        def __rsub__(self, other: float) -> float:
            del other
            cache.publish(
                role="embedding",
                model="embedding-a",
                digest="sha256:mutating",
                success=True,
                provider_generation=1,
                selections_generation=1,
            )
            return 0.0

    object.__setattr__(first, "recorded_at", MutatingTimestamp())
    cache._purge_expired()

    barrier = threading.Barrier(12)

    def publish_worker() -> None:
        try:
            barrier.wait(timeout=2)
            for index in range(3000):
                cache.publish(
                    role="generation",
                    model=f"llm-{index % 8}",
                    digest=f"sha256:{index % 12}",
                    success=True,
                    provider_generation=index % 3,
                    selections_generation=index % 2,
                )
                time.sleep(0)
        except BaseException as exc:
            errors.append(exc)

    def lookup_worker() -> None:
        try:
            barrier.wait(timeout=2)
            for index in range(3000):
                cache.lookup(
                    "generation",
                    model=f"llm-{index % 8}",
                    digest=f"sha256:{index % 12}",
                    provider_generation=index % 3,
                    selections_generation=index % 2,
                )
                time.sleep(0)
        except BaseException as exc:
            errors.append(exc)

    def lookup_by_model_worker() -> None:
        try:
            barrier.wait(timeout=2)
            for index in range(3000):
                cache.lookup_by_model(
                    "generation",
                    model=f"llm-{index % 8}",
                    provider_generation=index % 3,
                    selections_generation=index % 2,
                )
                time.sleep(0)
        except BaseException as exc:
            errors.append(exc)

    def discard_worker() -> None:
        try:
            barrier.wait(timeout=2)
            for index in range(3000):
                cache.discard(
                    "generation",
                    model=f"llm-{index % 8}",
                    digest=f"sha256:{index % 12}",
                    provider_generation=index % 3,
                    selections_generation=index % 2,
                )
                time.sleep(0)
        except BaseException as exc:
            errors.append(exc)

    def invalidate_worker() -> None:
        try:
            barrier.wait(timeout=2)
            for index in range(3000):
                if index % 2:
                    cache.invalidate(provider_generation=index % 3)
                else:
                    cache.invalidate(
                        selections_generation=index % 2,
                    )
                time.sleep(0)
        except BaseException as exc:
            errors.append(exc)

    def purge_worker() -> None:
        try:
            barrier.wait(timeout=2)
            for _ in range(3000):
                len(cache)
                time.sleep(0)
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=publish_worker),
        threading.Thread(target=publish_worker),
        threading.Thread(target=lookup_worker),
        threading.Thread(target=lookup_worker),
        threading.Thread(target=lookup_by_model_worker),
        threading.Thread(target=lookup_by_model_worker),
        threading.Thread(target=discard_worker),
        threading.Thread(target=discard_worker),
        threading.Thread(target=invalidate_worker),
        threading.Thread(target=invalidate_worker),
        threading.Thread(target=purge_worker),
        threading.Thread(target=purge_worker),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert all(not thread.is_alive() for thread in threads)
    assert errors == []
    assert len(cache) <= 3
