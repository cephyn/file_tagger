from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .contracts import (
    GeminiReadiness,
    LMStudioReadiness,
    LocalModelChoice,
    ModelProfile,
    OllamaReadiness,
    OpenRouterReadiness,
)


ROLE_FEATURES = {
    "embedding": ("indexing", "search"),
    "decision": ("tagging", "rag"),
    "generation": ("rag", "search"),
}
SUPPORTED_EMBEDDING_DIMENSIONS = frozenset({256, 512, 768})


class RequiredModels(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    embedding: str | None = Field(default=None, min_length=1)
    decision: str | None = Field(default=None, min_length=1)
    generation: str | None = Field(default=None, min_length=1)

    def as_mapping(self) -> dict[str, str | None]:
        return {
            "embedding": self.embedding,
            "decision": self.decision,
            "generation": self.generation,
        }


class ReadinessReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ready: bool
    provider: Literal["ollama", "lmstudio", "gemini", "openrouter"] = "lmstudio"
    blocked_roles: tuple[str, ...] = ()
    blocked_model_roles: tuple[str, ...] = ()
    instructions: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    profiles: tuple[ModelProfile, ...] = ()
    benchmarks: tuple[object, ...] = ()
    available_models: tuple[LocalModelChoice, ...] = ()
    ollama: OllamaReadiness | None = None
    lm_studio: LMStudioReadiness | None = None
    gemini: GeminiReadiness | None = None
    openrouter: OpenRouterReadiness | None = None
    hardware: object | None = None
    recommendation: object | None = None
    selected_models: RequiredModels | None = None

    def selected_profile(self, role: str) -> ModelProfile | None:
        if self.selected_models is None:
            return None
        if role in self.blocked_model_roles:
            return None
        selected_model = self.selected_models.as_mapping().get(role)
        if selected_model is None:
            return None
        selected = next(
            (
                profile
                for profile in self.profiles
                if profile.role == role and profile.model == selected_model
            ),
            None,
        )
        if (
            role == "embedding"
            and selected is not None
            and self.provider != "openrouter"
            and selected.dimensions not in SUPPORTED_EMBEDDING_DIMENSIONS
        ):
            return None
        return selected
