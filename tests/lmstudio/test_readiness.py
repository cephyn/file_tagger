import asyncio
import math

import pytest

from file_tagger.adapters.lmstudio.models import LMStudioModel
from file_tagger.domain.contracts import ModelProfile
from file_tagger.domain.errors import LMStudioUnavailableError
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
    ) -> None:
        self.unavailable = unavailable
        self.catalog = catalog
        self.embedding_dimensions = embedding_dimensions
        self.embedding_vector = embedding_vector
        self.embed_calls: list[tuple[str, int | None]] = []

    async def list_models(self):
        if self.unavailable:
            raise LMStudioUnavailableError("LM Studio is unavailable.")
        return self.catalog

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
        if self.embedding_vector is not None:
            return (self.embedding_vector,)
        if self.embedding_dimensions is None:
            return ((0.1, 0.2, 0.3),)
        return (tuple([0.1] * self.embedding_dimensions),)

    async def chat(self, model: str, **kwargs):
        del model, kwargs
        return '{"ready":true}'

    async def system_one(self, model: str, **kwargs):
        del model, kwargs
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


def test_no_saved_selection_uses_first_sorted_compatible_model() -> None:
    gateway = FakeGateway()
    report = asyncio.run(
        LMStudioReadinessService(gateway).check(
            {"generation": None, "decision": None, "embedding": None}
        )
    )

    assert "tagging" in report.blocked_roles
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


def test_unloaded_decision_model_is_selectable_but_blocks_tagging() -> None:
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

    assert report.ready is False
    assert "tagging" in report.blocked_roles
    assert any("load" in instruction.lower() for instruction in report.instructions)
    assert any(
        choice.model == "decision-a" and choice.loaded is False
        for choice in report.available_models
    )


@pytest.mark.parametrize("dimensions", [1024])
def test_unsupported_embedding_dimensions_block_indexing(dimensions: int) -> None:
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
    assert "indexing" in report.blocked_roles
    assert "search" in report.blocked_roles


def test_malformed_embedding_vectors_fail_readiness() -> None:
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
    assert "indexing" in report.blocked_roles
    assert any("vector" in error.lower() for error in report.errors)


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
