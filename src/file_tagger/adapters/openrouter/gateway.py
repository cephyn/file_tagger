from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Literal
import asyncio
import hashlib
import json
import logging
import math

import httpx

from ...domain.contracts import ModelProfile, OpenRouterReadiness
from ...domain.errors import (
    EmbeddingContextRejectedError,
    ModelIncompatibleError,
    OpenRouterAccessDeniedError,
    OpenRouterAuthenticationError,
    OpenRouterBadRequestError,
    OpenRouterDecisionError,
    OpenRouterInsufficientCreditsError,
    OpenRouterModelNotFoundError,
    OpenRouterProviderUnavailableError,
    OpenRouterRateLimitError,
    OpenRouterUnavailableError,
)

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai"
OPENROUTER_GENERATION_MODEL = "openrouter/free"
OPENROUTER_DECISION_MODEL = "perplexity/pplx-decider-v1.3"
OPENROUTER_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-8b"
# The model's native size is not published. Request a size the local vector tables support.
OPENROUTER_EMBEDDING_DIMENSION = 768
OPENROUTER_PROFILE_VERSION = "v1"
# Conservative placeholders: OpenRouter does not publish these windows, and openrouter/free
# routes each request to a model with an unknown window.
OPENROUTER_GENERATION_CONTEXT_LENGTH = 32_768
OPENROUTER_DECISION_CONTEXT_LENGTH = 32_768
OPENROUTER_EMBEDDING_CONTEXT_LENGTH = 2_048
DEFAULT_REQUEST_TIMEOUT_SECONDS = 60.0
ModelRole = Literal["embedding", "decision", "generation"]

_MAX_ATTEMPTS = 3
_RETRY_STATUSES = frozenset({429, 502})
_MAX_RETRY_DELAY_SECONDS = 10.0
_CHOICE_NAMES = frozenset({"accept", "reject", "review"})
# Mirrors the Gemini embedding context markers, matched against parsed JSON error messages only.
_EMBEDDING_CONTEXT_MARKERS = (
    "413",
    "request entity too large",
    "payload too large",
    "content too large",
    "context length",
    "context window",
    "maximum context",
    "too many tokens",
    "token limit",
    "input is too long",
    "input too long",
    "prompt is too long",
    "prompt too long",
)
_EMBEDDING_CONTEXT_MESSAGE = "OpenRouter rejected the embedding input for context limits."
_STATUS_ERRORS: dict[int, tuple[type[Exception], str]] = {
    400: (OpenRouterBadRequestError, "OpenRouter rejected the request (HTTP 400)."),
    401: (OpenRouterAuthenticationError, "OpenRouter rejected the API key (HTTP 401)."),
    402: (
        OpenRouterInsufficientCreditsError,
        "OpenRouter reports insufficient credits (HTTP 402).",
    ),
    403: (OpenRouterAccessDeniedError, "OpenRouter denied access (HTTP 403)."),
    404: (
        OpenRouterModelNotFoundError,
        "OpenRouter model or endpoint was not found (HTTP 404).",
    ),
}


def _profile_digest(provider: str, model: str, profile: str) -> str:
    return hashlib.sha256(f"{provider}|{model}|{profile}".encode("utf-8")).hexdigest()


def _retry_after_seconds(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return _http_date_seconds(value)
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return seconds


def _http_date_seconds(value: str) -> float | None:
    try:
        retry_at = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=UTC)
    return max(0.0, (retry_at - datetime.now(UTC)).total_seconds())


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    retry_after = _retry_after_seconds(response)
    delay = retry_after if retry_after is not None else float(2**attempt)
    return min(delay, _MAX_RETRY_DELAY_SECONDS)


def _error_message(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return ""
    error = payload.get("error") if isinstance(payload, Mapping) else None
    if isinstance(error, str):
        return error
    message = error.get("message") if isinstance(error, Mapping) else None
    return message if isinstance(message, str) else ""


def _is_embedding_context_rejection(response: httpx.Response) -> bool:
    if response.status_code == 413:
        return True
    if response.status_code != 400:
        return False
    message = _error_message(response).casefold()
    return any(marker in message for marker in _EMBEDDING_CONTEXT_MARKERS)


def _status_error(response: httpx.Response, *, embedding: bool = False) -> Exception:
    status = response.status_code
    if embedding and _is_embedding_context_rejection(response):
        return EmbeddingContextRejectedError(_EMBEDDING_CONTEXT_MESSAGE)
    if status == 429:
        retry_after = _retry_after_seconds(response)
        return OpenRouterRateLimitError(
            "OpenRouter rate limit was exceeded (HTTP 429).",
            retry_after=None if retry_after is None else min(retry_after, _MAX_RETRY_DELAY_SECONDS),
        )
    if status == 502:
        return OpenRouterProviderUnavailableError("OpenRouter provider is unavailable (HTTP 502).")
    if status in _STATUS_ERRORS:
        error_type, message = _STATUS_ERRORS[status]
        return error_type(message)
    return OpenRouterUnavailableError(f"OpenRouter request failed (HTTP {status}).")


def _json_object(response: httpx.Response) -> Mapping[str, Any]:
    try:
        payload = response.json()
    except ValueError:
        raise OpenRouterUnavailableError("OpenRouter returned a malformed response.") from None
    if not isinstance(payload, Mapping):
        raise OpenRouterUnavailableError("OpenRouter returned a malformed response.")
    return payload


def _chat_content(payload: Mapping[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        raise OpenRouterDecisionError("OpenRouter returned no completion choices.")
    message = choices[0].get("message")
    content = message.get("content") if isinstance(message, Mapping) else None
    if not isinstance(content, str):
        raise OpenRouterDecisionError("OpenRouter returned no text content.")
    return content


def _require_json_text(text: str) -> None:
    try:
        json.loads(text)
    except ValueError:
        raise OpenRouterDecisionError("OpenRouter structured output was not valid JSON.") from None


def _stream_fragment(data: str) -> str:
    try:
        payload = json.loads(data)
    except ValueError:
        raise OpenRouterUnavailableError("OpenRouter stream returned malformed data.") from None
    if not isinstance(payload, Mapping):
        return ""
    if "error" in payload:
        raise OpenRouterUnavailableError("OpenRouter stream reported an error.")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        return ""
    delta = choices[0].get("delta")
    content = delta.get("content") if isinstance(delta, Mapping) else None
    return content if isinstance(content, str) else ""


def _embedding_vectors(
    payload: Mapping[str, Any],
    expected_count: int,
) -> tuple[tuple[float, ...], ...]:
    data = payload.get("data")
    if not isinstance(data, list) or len(data) != expected_count:
        raise OpenRouterUnavailableError(
            "OpenRouter embedding response has the wrong vector count."
        )
    by_index: dict[int, tuple[float, ...]] = {}
    for item in data:
        if not isinstance(item, Mapping):
            raise OpenRouterUnavailableError("OpenRouter embedding response is malformed.")
        index = item.get("index")
        embedding = item.get("embedding")
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < expected_count
            or index in by_index
        ):
            raise OpenRouterUnavailableError("OpenRouter embedding response has an invalid index.")
        if not isinstance(embedding, list) or not embedding:
            raise OpenRouterUnavailableError("OpenRouter embedding response is malformed.")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in embedding
        ):
            raise OpenRouterUnavailableError("OpenRouter embedding values must be finite numbers.")
        by_index[index] = tuple(float(value) for value in embedding)
    return tuple(by_index[index] for index in range(expected_count))


def _probability(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OpenRouterDecisionError(f"OpenRouter decision {label} must be numeric.")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise OpenRouterDecisionError(f"OpenRouter decision {label} must be a valid probability.")
    return number


def _choice_probabilities(value: Any) -> dict[str, float]:
    if not isinstance(value, Mapping) or set(value) != _CHOICE_NAMES:
        raise OpenRouterDecisionError(
            "OpenRouter choice probabilities must contain exactly accept, reject, and review."
        )
    checked = {
        name: _probability(value[name], "choice probability") for name in sorted(_CHOICE_NAMES)
    }
    if not math.isclose(math.fsum(checked.values()), 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise OpenRouterDecisionError("OpenRouter choice probabilities must sum to one.")
    return checked


def _parse_decision_answers(
    raw_answers: Mapping[str, Any],
    questions: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    # Maps the Decisions answer shape onto the Gemini system_one contract consumed by
    # tagging.decision_service. The alpha response shape is assumed to mirror Gemini's.
    if set(raw_answers) != set(questions):
        raise OpenRouterDecisionError(
            "OpenRouter decision response must contain exactly the requested question IDs."
        )
    normalized: dict[str, dict[str, Any]] = {}
    for question_id in questions:
        answer = raw_answers[question_id]
        if not isinstance(answer, Mapping):
            raise OpenRouterDecisionError("OpenRouter decision answers must be mappings.")
        if answer.get("type") == "refusal" or "refusal" in answer:
            raise OpenRouterDecisionError("OpenRouter refused to answer a decision question.")
        if answer.get("type") != "choice":
            raise OpenRouterDecisionError("OpenRouter decision answers must use choice type.")
        choice = answer.get("choice")
        if not isinstance(choice, str) or choice not in _CHOICE_NAMES:
            raise OpenRouterDecisionError(
                "OpenRouter decision response contains an unknown choice."
            )
        probabilities = _choice_probabilities(answer.get("probabilities"))
        confidence = _probability(answer.get("confidence"), "confidence")
        if not math.isclose(confidence, probabilities[choice], rel_tol=0.0, abs_tol=1e-6):
            raise OpenRouterDecisionError(
                "OpenRouter decision confidence must match the selected probability."
            )
        normalized[question_id] = {
            "type": "choice",
            "choice": choice,
            "probabilities": probabilities,
            "confidence": confidence,
        }
    return normalized


class OpenRouterGateway:
    provider = "openrouter"

    def __init__(
        self,
        api_key: str,
        *,
        client: httpx.AsyncClient | None = None,
        app_title: str = "file_tagger",
        app_url: str | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise OpenRouterAuthenticationError("OpenRouter API key is missing.")
        self._api_key = api_key.strip()
        self._owns_client = client is None
        if client is None:
            client = httpx.AsyncClient(
                base_url=OPENROUTER_BASE_URL,
                timeout=DEFAULT_REQUEST_TIMEOUT_SECONDS,
            )
        self._client = client
        self._sleep = sleep
        self._headers = {
            "Authorization": f"Bearer {self._api_key}",
            "X-OpenRouter-Title": app_title,
        }
        if app_url:
            self._headers["HTTP-Referer"] = app_url

    async def _request_json(
        self,
        method: str,
        path: str,
        body: Mapping[str, Any] | None = None,
        *,
        embedding: bool = False,
    ) -> Mapping[str, Any]:
        attempt = 1
        while True:
            try:
                response = await self._client.request(
                    method, path, json=body, headers=self._headers
                )
            except httpx.HTTPError:
                raise OpenRouterUnavailableError(
                    "OpenRouter request failed before a response was received."
                ) from None
            if response.is_success:
                return _json_object(response)
            if response.status_code in _RETRY_STATUSES and attempt < _MAX_ATTEMPTS:
                await self._sleep(_retry_delay(response, attempt))
                attempt += 1
                continue
            raise _status_error(response, embedding=embedding)

    async def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        structured: bool = False,
    ) -> str:
        body: dict[str, Any] = {"model": OPENROUTER_GENERATION_MODEL, "messages": list(messages)}
        if structured:
            body["response_format"] = {"type": "json_object"}
        payload = await self._request_json("POST", "/api/v1/chat/completions", body)
        logger.debug("OpenRouter routed chat request to model %s.", payload.get("model"))
        content = _chat_content(payload)
        if structured:
            _require_json_text(content)
        return content

    async def chat_stream(self, messages: Sequence[Mapping[str, Any]]) -> AsyncIterator[str]:
        body = {
            "model": OPENROUTER_GENERATION_MODEL,
            "messages": list(messages),
            "stream": True,
        }
        attempt = 1
        while True:
            # Retries happen only before the first body line is read, so no output is repeated.
            try:
                async with self._client.stream(
                    "POST",
                    "/api/v1/chat/completions",
                    json=body,
                    headers=self._headers,
                ) as response:
                    if response.is_success:
                        async for line in response.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            data = line[len("data:") :].strip()
                            if data == "[DONE]":
                                return
                            fragment = _stream_fragment(data)
                            if fragment:
                                yield fragment
                        return
                    await response.aread()
                    if response.status_code not in _RETRY_STATUSES or attempt >= _MAX_ATTEMPTS:
                        raise _status_error(response)
                    retry_delay = _retry_delay(response, attempt)
            except httpx.HTTPError:
                raise OpenRouterUnavailableError(
                    "OpenRouter request failed before a response was received."
                ) from None
            await self._sleep(retry_delay)
            attempt += 1

    async def embed(
        self,
        model: str,
        text: str | Sequence[str],
        *,
        dimensions: int | None = None,
        truncate: Literal[False] = False,
    ) -> tuple[tuple[float, ...], ...]:
        if truncate is not False:
            raise EmbeddingContextRejectedError(
                "OpenRouter embeddings must not request input truncation."
            )
        if model != OPENROUTER_EMBEDDING_MODEL:
            raise ModelIncompatibleError(
                f"OpenRouter embedding operations require {OPENROUTER_EMBEDDING_MODEL}."
            )
        inputs = [text] if isinstance(text, str) else list(text)
        if not inputs:
            return ()
        body: dict[str, Any] = {"model": model, "input": inputs}
        if dimensions is not None:
            body["dimensions"] = dimensions
        payload = await self._request_json("POST", "/api/v1/embeddings", body, embedding=True)
        vectors = _embedding_vectors(payload, expected_count=len(inputs))
        if dimensions is not None and any(len(vector) != dimensions for vector in vectors):
            raise OpenRouterUnavailableError(
                f"OpenRouter embedding length does not match requested dimension {dimensions}."
            )
        return vectors

    async def probe_embedding_dimension(self) -> int:
        await self.embed(
            OPENROUTER_EMBEDDING_MODEL,
            "dimension probe",
            dimensions=OPENROUTER_EMBEDDING_DIMENSION,
        )
        return OPENROUTER_EMBEDDING_DIMENSION

    async def system_one(
        self,
        model: str,
        *,
        state: Any,
        questions: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        if model != OPENROUTER_DECISION_MODEL:
            raise ModelIncompatibleError(
                "OpenRouter decision operations require perplexity/pplx-decider-v1.3."
            )
        shared_input = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        body = {"model": model, "state": shared_input, "questions": dict(questions)}
        payload = await self._request_json("POST", "/api/alpha/decisions", body)
        raw_answers = payload.get("answers")
        if not isinstance(raw_answers, Mapping):
            raise OpenRouterDecisionError(
                "OpenRouter decision response is missing the answers mapping."
            )
        return {"answers": _parse_decision_answers(raw_answers, questions)}

    async def readiness(self) -> OpenRouterReadiness:
        # Validates the key with an authenticated call; auth failures raise through _status_error.
        await self._request_json("GET", "/api/v1/key")
        return OpenRouterReadiness(
            available=True,
            key_configured=True,
            api_key_configured=True,
            base_url=OPENROUTER_BASE_URL,
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def model_profile(self, role: ModelRole, model: str) -> ModelProfile:
        if role not in ("embedding", "decision", "generation"):
            raise ModelIncompatibleError("Unknown OpenRouter model role.")

        expected = {
            "embedding": OPENROUTER_EMBEDDING_MODEL,
            "decision": OPENROUTER_DECISION_MODEL,
            "generation": OPENROUTER_GENERATION_MODEL,
        }[role]
        if model != expected:
            raise ModelIncompatibleError(
                f"The OpenRouter {role} role does not support model {model!r}."
            )

        digest = _profile_digest("openrouter", model, OPENROUTER_PROFILE_VERSION)
        if role == "embedding":
            # Dimensions are probed and pinned at runtime, so they are not part of the profile.
            return ModelProfile(
                role="embedding",
                model=model,
                digest=digest,
                context_length=OPENROUTER_EMBEDDING_CONTEXT_LENGTH,
                capabilities=("embedding",),
            )
        if role == "decision":
            return ModelProfile(
                role="decision",
                model=model,
                digest=digest,
                context_length=OPENROUTER_DECISION_CONTEXT_LENGTH,
                capabilities=("decision", "choice", "structured-output"),
            )
        return ModelProfile(
            role="generation",
            model=model,
            digest=digest,
            context_length=OPENROUTER_GENERATION_CONTEXT_LENGTH,
            capabilities=("completion", "streaming", "structured-output"),
        )
