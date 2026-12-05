import asyncio

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from file_tagger.adapters.openrouter.gateway import (
    OPENROUTER_DECISION_MODEL,
    OPENROUTER_EMBEDDING_MODEL,
    OPENROUTER_GENERATION_MODEL,
    OPENROUTER_PROFILE_VERSION,
    _profile_digest,
)
from file_tagger.domain.contracts import ModelProfile, OpenRouterReadiness
from file_tagger.domain.errors import (
    OpenRouterAuthenticationError,
    OpenRouterModelNotFoundError,
    OpenRouterUnavailableError,
)
from file_tagger.domain.readiness import RequiredModels
from file_tagger.openrouter.readiness import OpenRouterReadinessService
from file_tagger.persistence.models import Base, ModelProfileRecord

SELECTED = RequiredModels(
    embedding=OPENROUTER_EMBEDDING_MODEL,
    decision=OPENROUTER_DECISION_MODEL,
    generation=OPENROUTER_GENERATION_MODEL,
)


class FakeOpenRouterGateway:
    def __init__(
        self,
        *,
        dimensions: int = 768,
        probe_error: BaseException | None = None,
        profile_errors: dict[str, BaseException] | None = None,
        readiness_error: BaseException | None = None,
    ) -> None:
        self.dimensions = dimensions
        self.probe_error = probe_error
        self.profile_errors = profile_errors or {}
        self.readiness_error = readiness_error

    async def readiness(self) -> OpenRouterReadiness:
        if self.readiness_error is not None:
            raise self.readiness_error
        return OpenRouterReadiness(
            available=True,
            key_configured=True,
            api_key_configured=True,
            base_url="https://openrouter.ai",
        )

    async def model_profile(self, role, model):
        if role in self.profile_errors:
            raise self.profile_errors[role]
        return ModelProfile(
            role=role,
            model=model,
            digest=_profile_digest("openrouter", model, OPENROUTER_PROFILE_VERSION),
            context_length=2048,
            capabilities=(role,),
        )

    async def probe_embedding_dimension(self) -> int:
        if self.probe_error is not None:
            raise self.probe_error
        return self.dimensions


def test_missing_key_blocks_every_role_without_exposing_key() -> None:
    report = asyncio.run(OpenRouterReadinessService(FakeOpenRouterGateway(), None).check(SELECTED))

    assert report.provider == "openrouter"
    assert report.ready is False
    assert report.blocked_roles == ("indexing", "rag", "search", "tagging")
    assert report.blocked_model_roles == ("decision", "embedding", "generation")
    assert "settings" in " ".join(report.instructions).lower()
    assert report.openrouter is not None
    assert report.openrouter.missing_key is True
    assert report.openrouter.ready is False
    assert "test-key" not in report.model_dump_json()


def test_rejected_key_blocks_every_role_and_publishes_no_profiles() -> None:
    gateway = FakeOpenRouterGateway(
        readiness_error=OpenRouterAuthenticationError("OpenRouter rejected the API key (HTTP 401)."),
    )

    report = asyncio.run(OpenRouterReadinessService(gateway, "test-key").check(SELECTED))

    assert report.ready is False
    assert report.blocked_model_roles == ("decision", "embedding", "generation")
    assert report.profiles == ()
    assert report.selected_profile("decision") is None
    assert report.selected_profile("generation") is None
    assert "test-key" not in report.model_dump_json()


def test_embedding_probe_failure_blocks_only_embedding_role() -> None:
    gateway = FakeOpenRouterGateway(
        probe_error=OpenRouterUnavailableError("probe boom"),
    )

    report = asyncio.run(OpenRouterReadinessService(gateway, "test-key").check(SELECTED))

    assert report.ready is False
    assert report.blocked_model_roles == ("embedding",)
    assert report.blocked_roles == ("indexing", "search")
    assert "probe boom" in " ".join(report.errors)
    assert {profile.role for profile in report.profiles} == {"decision", "generation"}


def test_decision_endpoint_404_blocks_only_decision_role() -> None:
    gateway = FakeOpenRouterGateway(
        profile_errors={
            "decision": OpenRouterModelNotFoundError(
                "OpenRouter model or endpoint was not found (HTTP 404)."
            ),
        },
    )

    report = asyncio.run(OpenRouterReadinessService(gateway, "test-key").check(SELECTED))

    assert report.ready is False
    assert report.blocked_model_roles == ("decision",)
    assert report.blocked_roles == ("rag", "tagging")
    assert "404" in " ".join(report.errors)
    assert {profile.role for profile in report.profiles} == {"embedding", "generation"}


def test_ready_report_publishes_three_role_profiles() -> None:
    report = asyncio.run(
        OpenRouterReadinessService(FakeOpenRouterGateway(dimensions=768), "test-key").check(
            SELECTED
        )
    )

    assert report.ready is True
    assert report.openrouter is not None
    assert report.openrouter.ready is True
    assert {(profile.role, profile.model) for profile in report.profiles} == {
        ("embedding", OPENROUTER_EMBEDDING_MODEL),
        ("decision", OPENROUTER_DECISION_MODEL),
        ("generation", OPENROUTER_GENERATION_MODEL),
    }
    for profile in report.profiles:
        assert profile.digest == _profile_digest(
            "openrouter", profile.model, OPENROUTER_PROFILE_VERSION
        )
    selected_embedding = report.selected_profile("embedding")
    assert selected_embedding is not None
    assert selected_embedding.dimensions == 768


def test_successful_embedding_probe_pins_768_dimensions() -> None:
    report = asyncio.run(
        OpenRouterReadinessService(FakeOpenRouterGateway(dimensions=768), "test-key").check(
            SELECTED
        )
    )

    assert report.ready is True
    assert report.blocked_model_roles == ()
    assert report.errors == ()
    selected_embedding = report.selected_profile("embedding")
    assert selected_embedding is not None
    assert selected_embedding.dimensions == 768


def test_embedding_length_mismatch_blocks_embedding_role() -> None:
    gateway = FakeOpenRouterGateway(
        probe_error=OpenRouterUnavailableError(
            "OpenRouter embedding length does not match requested dimension 768."
        ),
    )

    report = asyncio.run(OpenRouterReadinessService(gateway, "test-key").check(SELECTED))

    assert report.ready is False
    assert report.blocked_model_roles == ("embedding",)
    assert report.selected_profile("embedding") is None
    assert "requested dimension 768" in " ".join(report.errors)


@pytest.mark.parametrize("dimensions", [512, 1024])
def test_probed_embedding_dimension_other_than_768_blocks_embedding_role(dimensions: int) -> None:
    report = asyncio.run(
        OpenRouterReadinessService(FakeOpenRouterGateway(dimensions=dimensions), "test-key").check(
            SELECTED
        )
    )

    assert report.ready is False
    assert report.blocked_model_roles == ("embedding",)
    assert report.selected_profile("embedding") is None
    assert "embedding dimension must be 768" in " ".join(report.errors)


def test_embedding_probe_dimension_is_persisted_to_profile_records() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    with Session(engine) as session:
        asyncio.run(
            OpenRouterReadinessService(
                FakeOpenRouterGateway(dimensions=768),
                "test-key",
                session=session,
            ).check(SELECTED)
        )
        record = session.scalar(
            select(ModelProfileRecord).where(ModelProfileRecord.role == "embedding")
        )

    assert record is not None
    assert record.model == OPENROUTER_EMBEDDING_MODEL
    assert record.dimensions == 768
