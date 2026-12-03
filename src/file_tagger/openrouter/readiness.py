from typing import Any

from sqlalchemy.orm import Session

from ..adapters.openrouter.gateway import (
    OPENROUTER_BASE_URL,
    OPENROUTER_DECISION_MODEL,
    OPENROUTER_EMBEDDING_MODEL,
    OPENROUTER_GENERATION_MODEL,
    OpenRouterGateway,
)
from ..domain.contracts import ModelProfile, OpenRouterReadiness
from ..domain.readiness import ReadinessReport, RequiredModels
from ..gemini.readiness import GeminiReadinessService, _blocked_features

_ALL_ROLES = ("decision", "embedding", "generation")
_CHECK_INSTRUCTION = "Check OpenRouter availability and API-key permissions."


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


class OpenRouterReadinessService:
    # Profile persistence is provider-neutral, so reuse Gemini's implementation.
    _persist_profiles = GeminiReadinessService._persist_profiles

    def __init__(
        self,
        gateway: Any | None,
        api_key: str | None,
        *,
        session: Session | None = None,
    ) -> None:
        self.api_key = api_key.strip() if isinstance(api_key, str) else None
        self.api_key = self.api_key or None
        self.gateway = gateway
        self.session = session
        self._construction_error: BaseException | None = None
        if self.gateway is None and self.api_key is not None:
            try:
                self.gateway = OpenRouterGateway(self.api_key)
            except Exception as exc:
                self._construction_error = exc

    async def check(
        self,
        required: RequiredModels,
        *args: Any,
        **kwargs: Any,
    ) -> ReadinessReport:
        del required, args, kwargs
        exact = RequiredModels(
            embedding=OPENROUTER_EMBEDDING_MODEL,
            decision=OPENROUTER_DECISION_MODEL,
            generation=OPENROUTER_GENERATION_MODEL,
        )

        if self.api_key is None:
            errors = ("OpenRouter API key is not configured.",)
            return self._blocked_report(
                openrouter=OpenRouterReadiness(
                    available=False,
                    missing_key=True,
                    base_url=OPENROUTER_BASE_URL,
                    errors=errors,
                ),
                errors=errors,
                instructions=("Enter an OpenRouter API key in settings before using OpenRouter.",),
                selected_models=exact,
            )

        if self._construction_error is not None:
            errors = ("OpenRouter readiness is unavailable.",)
            return self._blocked_report(
                openrouter=OpenRouterReadiness(
                    available=False,
                    key_configured=True,
                    api_key_configured=True,
                    base_url=OPENROUTER_BASE_URL,
                    errors=errors,
                ),
                errors=errors,
                instructions=(_CHECK_INSTRUCTION,),
                selected_models=exact,
            )

        blocked_model_roles: set[str] = set()
        errors: list[str] = []
        instructions: list[str] = []
        profiles: list[ModelProfile] = []

        try:
            gateway_report = await self.gateway.readiness()
        except Exception as exc:
            blocked_model_roles.update(_ALL_ROLES)
            errors.append(f"OpenRouter readiness failed: {self._error_text(exc)}")
            instructions.append(_CHECK_INSTRUCTION)
        else:
            if not gateway_report.available:
                errors.append("OpenRouter readiness is unavailable.")
                blocked_model_roles.update(_ALL_ROLES)
            for gateway_error in gateway_report.errors:
                if isinstance(gateway_error, str) and gateway_error.strip():
                    errors.append(gateway_error)
                    blocked_model_roles.update(_ALL_ROLES)
            for role, model in exact.as_mapping().items():
                if model in gateway_report.incompatible_models:
                    blocked_model_roles.add(role)
                    errors.append(f"OpenRouter model {model} is incompatible with the {role} role.")

        for role, model in exact.as_mapping().items():
            if role in blocked_model_roles:
                continue
            try:
                profile = await self.gateway.model_profile(role, model)
                if role == "embedding":
                    dimensions = await self.gateway.probe_embedding_dimension()
                    profile = profile.model_copy(update={"dimensions": dimensions})
            except Exception as exc:
                blocked_model_roles.add(role)
                errors.append(f"OpenRouter {role} readiness failed: {self._error_text(exc)}")
                continue

            if profile.role != role or profile.model != model:
                blocked_model_roles.add(role)
                errors.append(f"OpenRouter {role} readiness returned an incompatible profile.")
                continue
            if role == "embedding" and not _is_positive_int(profile.dimensions):
                blocked_model_roles.add(role)
                errors.append("OpenRouter embedding dimension is not a positive integer.")
                continue
            profiles.append(profile)

        openrouter_available = not blocked_model_roles and not errors
        openrouter = OpenRouterReadiness(
            available=openrouter_available,
            key_configured=True,
            api_key_configured=True,
            missing_key=False,
            base_url=OPENROUTER_BASE_URL,
            incompatible_models=tuple(
                model for role, model in exact.as_mapping().items() if role in blocked_model_roles
            ),
            errors=tuple(dict.fromkeys(errors)),
        )

        if not openrouter_available and not instructions:
            instructions.append(_CHECK_INSTRUCTION)

        if self.session is not None:
            self._persist_profiles(profiles)

        return ReadinessReport(
            ready=openrouter_available,
            provider="openrouter",
            blocked_roles=_blocked_features(blocked_model_roles),
            blocked_model_roles=tuple(sorted(blocked_model_roles)),
            instructions=tuple(dict.fromkeys(instructions)),
            errors=tuple(dict.fromkeys(errors)),
            profiles=tuple(profiles),
            openrouter=openrouter,
            selected_models=exact,
        )

    def _blocked_report(
        self,
        *,
        openrouter: OpenRouterReadiness,
        errors: tuple[str, ...],
        instructions: tuple[str, ...],
        selected_models: RequiredModels,
    ) -> ReadinessReport:
        return ReadinessReport(
            ready=False,
            provider="openrouter",
            blocked_roles=_blocked_features(set(_ALL_ROLES)),
            blocked_model_roles=_ALL_ROLES,
            instructions=instructions,
            errors=errors,
            openrouter=openrouter,
            selected_models=selected_models,
        )

    def _error_text(self, exc: BaseException) -> str:
        text = str(exc).strip()
        if self.api_key:
            text = text.replace(self.api_key, "[redacted]")
        return text or "unexpected error"
