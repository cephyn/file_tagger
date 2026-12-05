"""Drop retrieved evidence that a decision model judges does not answer the query."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
from typing import Any

from ..adapters.gemini.gateway import GEMINI_DECISION_MODEL
from ..domain.errors import (
    GeminiUnavailableError,
    LMStudioUnavailableError,
    OllamaUnavailableError,
)
from ..search.results import SearchResult
from ..tagging.decision_service import DecisionGateway, parse_score_answer

logger = logging.getLogger(__name__)

DEFAULT_RELEVANCE_TOP_K = 12
# Files are kept when their best judged chunk scores at least "partial" (2 of 3).
RELEVANCE_KEEP_FRACTION = 2.0 / 3.0
_QUESTION_NAME = "relevance"
_UNAVAILABLE_ERRORS = (
    OllamaUnavailableError,
    LMStudioUnavailableError,
    GeminiUnavailableError,
)


async def filter_relevant_evidence_async(
    gateway: DecisionGateway,
    model: str,
    *,
    query: str,
    evidence: Sequence[SearchResult],
    top_k: int = DEFAULT_RELEVANCE_TOP_K,
) -> list[SearchResult]:
    """Score the first ``top_k`` results and drop files whose best chunk is a "no".

    Results beyond ``top_k``, results whose answers could not be parsed, and
    every result after the model becomes unavailable are kept unjudged.
    """
    candidates = list(evidence[:top_k])
    if not candidates:
        return list(evidence)

    if model.strip() != GEMINI_DECISION_MODEL and _supports_role_batch(gateway):
        async with gateway.role_batch(model.strip()):  # type: ignore[attr-defined]
            scores = await _score_candidates(gateway, model.strip(), query, candidates)
    else:
        scores = await _score_candidates(gateway, model.strip(), query, candidates)
    return _keep_relevant(evidence, scores)


def _supports_role_batch(gateway: DecisionGateway) -> bool:
    return getattr(gateway, "provider", None) == "lmstudio" and callable(
        getattr(gateway, "role_batch", None)
    )


async def _score_candidates(
    gateway: DecisionGateway,
    model: str,
    query: str,
    candidates: Sequence[SearchResult],
) -> dict[int, float]:
    scores: dict[int, float] = {}
    for index, result in enumerate(candidates):
        try:
            scores[index] = await _score_one(gateway, model, query, result)
        except _UNAVAILABLE_ERRORS as exc:
            logger.warning("Relevance filter stopped; decision model unavailable: %s", exc)
            break
        except ValueError as exc:
            logger.warning(
                "Relevance filter kept %s after a malformed decision answer: %s",
                result.chunk_id,
                exc,
            )
    return scores


async def _score_one(
    gateway: DecisionGateway,
    model: str,
    query: str,
    result: SearchResult,
) -> float:
    response = await gateway.system_one(
        model,
        state=_chunk_text(result),
        questions={_QUESTION_NAME: _score_question(query)},
    )
    answers: Any = (
        response.get("answers", response) if isinstance(response, Mapping) else None
    )
    if not isinstance(answers, Mapping) or _QUESTION_NAME not in answers:
        raise ValueError("System One response is missing the relevance answer.")
    parsed = parse_score_answer(answers[_QUESTION_NAME])
    return parsed.score / parsed.maximum


def _keep_relevant(
    evidence: Sequence[SearchResult],
    scores: Mapping[int, float],
) -> list[SearchResult]:
    best_by_path: dict[str, float] = {}
    for index, value in scores.items():
        path = evidence[index].path
        best_by_path[path] = max(best_by_path.get(path, value), value)

    kept: list[SearchResult] = []
    for index, result in enumerate(evidence):
        if index not in scores or best_by_path[result.path] >= RELEVANCE_KEEP_FRACTION:
            kept.append(result)
    return kept


def _chunk_text(result: SearchResult) -> str:
    return "\n\n".join(section.text for section in result.matched_sections)


def _score_question(query: str) -> dict[str, Any]:
    return {
        "type": "score",
        "instructions": (
            f"Rate how well this document excerpt answers the query {query!r}."
        ),
        "legend": {
            "0": "The excerpt is unrelated to the query.",
            "1": "The excerpt mentions the topic but does not answer the query.",
            "2": "The excerpt partially answers the query.",
            "3": "The excerpt directly answers the query.",
        },
    }
