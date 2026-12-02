from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from file_tagger.domain.readiness import ReadinessReport
    from file_tagger.modern_context import ReadinessState


@dataclass(frozen=True, slots=True)
class AiReadinessLight:
    color: str
    text: str
    tooltip: str


_UNAVAILABLE_TEXT = "AI: unavailable"
_DEFAULT_TOOLTIPS = {
    "checking": "A readiness check is in progress.",
    "ready": "Models are ready.",
    "no_models": "No AI models are configured.",
    "not_ready": "AI models are not ready.",
    "error": "The readiness check failed.",
}


def _not_ready_reason(report: ReadinessReport | None) -> str | None:
    if report is None:
        return None
    if report.lm_studio is not None and not report.lm_studio.available:
        return "LM Studio is not available."
    if report.blocked_roles:
        return f"Blocked roles: {', '.join(report.blocked_roles)}."
    if report.errors:
        return report.errors[0]
    return None


def light_for_state(state: ReadinessState) -> AiReadinessLight:
    reason = state.reason
    if reason is None and state.status == "not_ready":
        reason = _not_ready_reason(state.report)
    tooltip = reason or _DEFAULT_TOOLTIPS.get(state.status, "AI readiness is unknown.")
    if state.status == "checking":
        return AiReadinessLight("yellow", "AI: checking…", tooltip)
    if state.status == "ready":
        return AiReadinessLight("green", "AI Ready", tooltip)
    if state.status == "no_models":
        return AiReadinessLight("red", "AI: no models configured", tooltip)
    text = f"{_UNAVAILABLE_TEXT} — {reason}" if reason else _UNAVAILABLE_TEXT
    return AiReadinessLight("red", text, tooltip)
