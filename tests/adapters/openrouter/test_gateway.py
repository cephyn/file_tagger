import asyncio
import hashlib
import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest

from file_tagger.adapters.openrouter import gateway as gateway_module
from file_tagger.adapters.openrouter.gateway import (
    OPENROUTER_BASE_URL,
    OPENROUTER_DECISION_MODEL,
    OPENROUTER_EMBEDDING_MODEL,
    OPENROUTER_GENERATION_MODEL,
    OpenRouterGateway,
    _profile_digest,
)
from file_tagger.domain.errors import (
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

API_KEY = "test-key"
MESSAGES = [{"role": "user", "content": "Describe the file."}]
QUESTIONS = {
    "candidate_000": {
        "type": "choice",
        "instructions": "Apply the candidate tag?",
        "criteria": {
            "accept": "Clearly relevant.",
            "reject": "Not relevant.",
            "review": "Needs human review.",
        },
    }
}
ACCEPT_ANSWER = {
    "type": "choice",
    "choice": "accept",
    "probabilities": {"accept": 0.8, "reject": 0.1, "review": 0.1},
    "confidence": 0.8,
}


def _gateway(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    sleeps: list[float] | None = None,
) -> OpenRouterGateway:
    async def fake_sleep(seconds: float) -> None:
        if sleeps is not None:
            sleeps.append(seconds)

    client = httpx.AsyncClient(
        base_url=OPENROUTER_BASE_URL,
        transport=httpx.MockTransport(handler),
    )
    return OpenRouterGateway(API_KEY, client=client, sleep=fake_sleep)


def _scripted(
    responses: list[httpx.Response],
) -> tuple[Callable[[httpx.Request], httpx.Response], list[httpx.Request]]:
    requests: list[httpx.Request] = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return queue.pop(0)

    return handler, requests


def _chat_response(content: str = "hi", model: str = "some/routed-model") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": model,
            "choices": [{"message": {"role": "assistant", "content": content}}],
        },
    )


def _decision_response(answers: dict[str, object]) -> httpx.Response:
    return httpx.Response(200, json={"answers": answers})


def _decide(gateway: OpenRouterGateway, **overrides: object) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "state": {"title": "Guide"},
        "questions": QUESTIONS,
    }
    kwargs.update(overrides)
    model = kwargs.pop("model", OPENROUTER_DECISION_MODEL)
    return asyncio.run(gateway.system_one(model, **kwargs))


def test_exact_model_names_are_stable() -> None:
    assert OPENROUTER_GENERATION_MODEL == "openrouter/free"
    assert OPENROUTER_DECISION_MODEL == "perplexity/pplx-decider-v1.3"
    assert OPENROUTER_EMBEDDING_MODEL == "nvidia/nemotron-3.5-embed-8b"
    assert OpenRouterGateway(API_KEY).provider == "openrouter"


def test_profile_digest_is_sha256_of_provider_model_and_profile() -> None:
    expected = hashlib.sha256(
        f"openrouter|{OPENROUTER_GENERATION_MODEL}|v1".encode("utf-8")
    ).hexdigest()

    assert _profile_digest("openrouter", OPENROUTER_GENERATION_MODEL, "v1") == expected


@pytest.mark.parametrize(
    ("role", "model"),
    [
        ("embedding", OPENROUTER_EMBEDDING_MODEL),
        ("decision", OPENROUTER_DECISION_MODEL),
        ("generation", OPENROUTER_GENERATION_MODEL),
    ],
)
def test_model_profile_reports_model_and_digest_for_each_role(role: str, model: str) -> None:
    profile = asyncio.run(OpenRouterGateway(API_KEY).model_profile(role, model))

    assert profile.role == role
    assert profile.model == model
    assert profile.digest == _profile_digest("openrouter", model, "v1")


def test_model_profile_rejects_model_outside_role() -> None:
    with pytest.raises(ModelIncompatibleError):
        asyncio.run(
            OpenRouterGateway(API_KEY).model_profile("decision", OPENROUTER_GENERATION_MODEL)
        )


@pytest.mark.parametrize("api_key", ["", "   "])
def test_missing_key_is_rejected(api_key: str) -> None:
    with pytest.raises(OpenRouterAuthenticationError) as caught:
        OpenRouterGateway(api_key)

    assert "OpenRouter API key is missing." == str(caught.value)


def test_429_retries_then_succeeds_honoring_retry_after() -> None:
    handler, requests = _scripted(
        [httpx.Response(429, headers={"Retry-After": "2"}), _chat_response("hi")]
    )
    sleeps: list[float] = []

    content = asyncio.run(_gateway(handler, sleeps=sleeps).chat(MESSAGES))

    assert content == "hi"
    assert len(requests) == 2
    assert sleeps == [2.0]


@pytest.mark.parametrize(
    "retry_after",
    ["Wed, 21 Oct 2015 07:28:00 GMT", "Wed, 21 Oct 2015 07:28:00 -0000"],
)
def test_retry_after_http_date_in_past_sleeps_zero(retry_after: str) -> None:
    handler, requests = _scripted(
        [httpx.Response(429, headers={"Retry-After": retry_after}), _chat_response("hi")]
    )
    sleeps: list[float] = []

    asyncio.run(_gateway(handler, sleeps=sleeps).chat(MESSAGES))

    assert len(requests) == 2
    assert sleeps == [0.0]


def test_retry_after_http_date_in_future_sleeps_until_that_time() -> None:
    retry_at = datetime.now(UTC) + timedelta(seconds=5)
    handler, _ = _scripted(
        [
            httpx.Response(429, headers={"Retry-After": format_datetime(retry_at, usegmt=True)}),
            _chat_response("hi"),
        ]
    )
    sleeps: list[float] = []

    asyncio.run(_gateway(handler, sleeps=sleeps).chat(MESSAGES))

    # HTTP dates have whole-second precision, so the sleep is slightly under five seconds.
    assert len(sleeps) == 1
    assert 3.0 <= sleeps[0] <= 5.0


def test_unparseable_retry_after_falls_back_to_backoff() -> None:
    handler, _ = _scripted(
        [httpx.Response(429, headers={"Retry-After": "soon-ish"}), _chat_response("hi")]
    )
    sleeps: list[float] = []

    asyncio.run(_gateway(handler, sleeps=sleeps).chat(MESSAGES))

    assert sleeps == [2.0]


def test_502_retries_with_backoff_then_raises_provider_unavailable() -> None:
    requests: list[httpx.Request] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(502)

    with pytest.raises(OpenRouterProviderUnavailableError):
        asyncio.run(_gateway(handler, sleeps=sleeps).chat(MESSAGES))

    assert len(requests) == 3
    assert sleeps == [2.0, 4.0]


def test_429_after_retries_raises_rate_limit_with_retry_after() -> None:
    requests: list[httpx.Request] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(429, headers={"Retry-After": "5"})

    with pytest.raises(OpenRouterRateLimitError) as caught:
        asyncio.run(_gateway(handler, sleeps=sleeps).chat(MESSAGES))

    assert len(requests) == 3
    assert sleeps == [5.0, 5.0]
    assert caught.value.retry_after == 5.0


def test_other_server_errors_are_not_retried() -> None:
    handler, requests = _scripted([httpx.Response(503)])

    with pytest.raises(OpenRouterUnavailableError) as caught:
        asyncio.run(_gateway(handler).chat(MESSAGES))

    assert len(requests) == 1
    assert not isinstance(caught.value, OpenRouterProviderUnavailableError)


@pytest.mark.parametrize(
    ("code", "error_type"),
    [
        (400, OpenRouterBadRequestError),
        (401, OpenRouterAuthenticationError),
        (402, OpenRouterInsufficientCreditsError),
        (403, OpenRouterAccessDeniedError),
        (404, OpenRouterModelNotFoundError),
    ],
)
def test_http_status_errors_are_mapped_without_echoing_body(
    code: int,
    error_type: type[Exception],
) -> None:
    handler, requests = _scripted(
        [httpx.Response(code, json={"error": {"message": f"rejected {API_KEY}"}})]
    )

    with pytest.raises(error_type) as caught:
        asyncio.run(_gateway(handler).chat(MESSAGES))

    assert len(requests) == 1
    assert API_KEY not in str(caught.value)


def test_retries_never_leave_openrouter_host() -> None:
    handler, requests = _scripted([httpx.Response(502), httpx.Response(429), _chat_response("hi")])

    asyncio.run(_gateway(handler, sleeps=[]).chat(MESSAGES))

    assert {request.url.host for request in requests} == {"openrouter.ai"}


def test_transport_failures_are_sanitized() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"connection failed for {API_KEY}")

    with pytest.raises(OpenRouterUnavailableError) as caught:
        asyncio.run(_gateway(handler).chat(MESSAGES))

    assert API_KEY not in str(caught.value)
    assert caught.value.__cause__ is None


class _RecordingHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def test_chat_sends_bearer_and_model_and_reads_content(monkeypatch: pytest.MonkeyPatch) -> None:
    handler, requests = _scripted([_chat_response("hi", model="some/routed-model")])
    # Swap in an unregistered logger: other suites can leave the module's registered logger
    # stale, so name-based level changes (caplog.set_level) do not reach it.
    recorder = _RecordingHandler()
    test_logger = logging.Logger("tests.openrouter.gateway", logging.DEBUG)
    test_logger.addHandler(recorder)
    test_logger.propagate = False
    monkeypatch.setattr(gateway_module, "logger", test_logger)

    content = asyncio.run(_gateway(handler).chat(MESSAGES))

    request = requests[0]
    body = json.loads(request.content)
    assert request.url.path == "/api/v1/chat/completions"
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert body["model"] == OPENROUTER_GENERATION_MODEL
    assert body["messages"] == MESSAGES
    assert "response_format" not in body
    assert content == "hi"
    routed = [record for record in recorder.records if "some/routed-model" in record.getMessage()]
    assert routed
    assert all(record.levelno == logging.DEBUG for record in routed)


def test_structured_chat_requests_json_object_response_format() -> None:
    handler, requests = _scripted([_chat_response('{"intents": []}')])

    content = asyncio.run(_gateway(handler).chat(MESSAGES, structured=True))

    assert json.loads(requests[0].content)["response_format"] == {"type": "json_object"}
    assert content == '{"intents": []}'


def test_structured_chat_rejects_non_json_content() -> None:
    handler, _ = _scripted([_chat_response("not json")])

    with pytest.raises(OpenRouterDecisionError):
        asyncio.run(_gateway(handler).chat(MESSAGES, structured=True))


def test_empty_choices_are_rejected() -> None:
    handler, _ = _scripted([httpx.Response(200, json={"model": "x", "choices": []})])

    with pytest.raises(OpenRouterDecisionError):
        asyncio.run(_gateway(handler).chat(MESSAGES))


def test_chat_stream_yields_content_deltas_until_done() -> None:
    body = (
        'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
        ": OPENROUTER PROCESSING\n\n"
        'data: {"choices":[{"delta":{"content":"b"}}]}\n\n'
        "data: [DONE]\n\n"
        'data: {"choices":[{"delta":{"content":"ignored"}}]}\n\n'
    )
    handler, requests = _scripted([httpx.Response(200, content=body.encode("utf-8"))])
    gateway = _gateway(handler)

    async def collect() -> list[str]:
        return [fragment async for fragment in gateway.chat_stream(MESSAGES)]

    assert asyncio.run(collect()) == ["a", "b"]
    assert json.loads(requests[0].content)["stream"] is True


def test_chat_stream_retries_429_before_content_then_yields() -> None:
    stream_body = b'data: {"choices":[{"delta":{"content":"a"}}]}\n\ndata: [DONE]\n\n'
    handler, requests = _scripted([httpx.Response(429), httpx.Response(200, content=stream_body)])
    sleeps: list[float] = []
    gateway = _gateway(handler, sleeps=sleeps)

    async def collect() -> list[str]:
        return [fragment async for fragment in gateway.chat_stream(MESSAGES)]

    assert asyncio.run(collect()) == ["a"]
    assert len(requests) == 2
    assert sleeps == [2.0]


def test_chat_stream_502_on_every_attempt_raises_after_three_attempts() -> None:
    requests: list[httpx.Request] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(502)

    gateway = _gateway(handler, sleeps=sleeps)

    async def collect() -> list[str]:
        return [fragment async for fragment in gateway.chat_stream(MESSAGES)]

    with pytest.raises(OpenRouterProviderUnavailableError):
        asyncio.run(collect())

    assert len(requests) == 3
    assert sleeps == [2.0, 4.0]


def test_embed_returns_vectors_in_input_order() -> None:
    handler, requests = _scripted(
        [
            httpx.Response(
                200,
                json={
                    "data": [
                        {"index": 1, "embedding": [0.3, 0.4]},
                        {"index": 0, "embedding": [0.1, 0.2]},
                    ]
                },
            )
        ]
    )

    vectors = asyncio.run(_gateway(handler).embed(["first", "second"]))

    assert vectors == ((0.1, 0.2), (0.3, 0.4))
    assert requests[0].url.path == "/api/v1/embeddings"
    assert json.loads(requests[0].content) == {
        "model": OPENROUTER_EMBEDDING_MODEL,
        "input": ["first", "second"],
    }


def test_embed_sends_pinned_dimensions() -> None:
    handler, requests = _scripted(
        [httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]})]
    )

    asyncio.run(_gateway(handler).embed(["a"], pinned_dimensions=2))

    assert json.loads(requests[0].content)["dimensions"] == 2


def test_probe_embedding_dimension_returns_vector_length() -> None:
    handler, requests = _scripted(
        [httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.0] * 1024}]})]
    )

    dimension = asyncio.run(_gateway(handler).probe_embedding_dimension())

    assert dimension == 1024
    assert json.loads(requests[0].content)["input"] == ["dimension probe"]


def test_embed_rejects_dimension_mismatch_with_pinned_size() -> None:
    handler, _ = _scripted(
        [httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]})]
    )

    with pytest.raises(OpenRouterUnavailableError) as caught:
        asyncio.run(_gateway(handler).embed(["a"], pinned_dimensions=3))

    assert str(caught.value)
    assert API_KEY not in str(caught.value)


def test_system_one_uses_decisions_endpoint_with_question_contract() -> None:
    handler, requests = _scripted([_decision_response({"candidate_000": ACCEPT_ANSWER})])

    _decide(_gateway(handler), state="A flooded ruin")

    request = requests[0]
    body = json.loads(request.content)
    assert request.url.path == "/api/alpha/decisions"
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert body["model"] == OPENROUTER_DECISION_MODEL
    assert body["state"] == "A flooded ruin"
    assert body["questions"] == QUESTIONS


def test_system_one_serializes_structured_state() -> None:
    handler, requests = _scripted([_decision_response({"candidate_000": ACCEPT_ANSWER})])

    _decide(_gateway(handler), state={"title": "Guide"})

    assert json.loads(requests[0].content)["state"] == '{"title": "Guide"}'


def test_system_one_maps_choice_answers_for_decision_parser() -> None:
    handler, _ = _scripted([_decision_response({"candidate_000": ACCEPT_ANSWER})])

    answer = _decide(_gateway(handler))

    assert answer == {
        "answers": {
            "candidate_000": {
                "type": "choice",
                "choice": "accept",
                "probabilities": {"accept": 0.8, "reject": 0.1, "review": 0.1},
                "confidence": 0.8,
            }
        }
    }


def test_system_one_rejects_wrong_decision_model() -> None:
    handler, requests = _scripted([])

    with pytest.raises(ModelIncompatibleError):
        _decide(_gateway(handler), model="other/model")

    assert requests == []


def test_system_one_fails_closed_on_missing_answer() -> None:
    handler, _ = _scripted([_decision_response({})])

    with pytest.raises(OpenRouterDecisionError):
        _decide(_gateway(handler))


def test_system_one_fails_closed_on_refusal() -> None:
    handler, _ = _scripted(
        [_decision_response({"candidate_000": {"type": "refusal", "refusal": "no"}})]
    )

    with pytest.raises(OpenRouterDecisionError, match="refused"):
        _decide(_gateway(handler))


def test_system_one_rejects_unknown_choice() -> None:
    handler, _ = _scripted(
        [_decision_response({"candidate_000": {**ACCEPT_ANSWER, "choice": "maybe"}})]
    )

    with pytest.raises(OpenRouterDecisionError):
        _decide(_gateway(handler))


def test_system_one_rejects_unknown_and_extra_answer_ids() -> None:
    handler, _ = _scripted(
        [_decision_response({"candidate_000": ACCEPT_ANSWER, "candidate_999": ACCEPT_ANSWER})]
    )

    with pytest.raises(OpenRouterDecisionError):
        _decide(_gateway(handler))


@pytest.mark.parametrize(
    "answer",
    [
        {**ACCEPT_ANSWER, "confidence": 0.5},
        {**ACCEPT_ANSWER, "probabilities": {"accept": 0.5, "reject": 0.1, "review": 0.1}},
    ],
)
def test_system_one_rejects_inconsistent_probabilities(answer: dict[str, object]) -> None:
    handler, _ = _scripted([_decision_response({"candidate_000": answer})])

    with pytest.raises(OpenRouterDecisionError):
        _decide(_gateway(handler))


def test_readiness_checks_key_presence_without_network() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("readiness must not call the network")

    readiness = asyncio.run(_gateway(handler).readiness())

    assert readiness.ready
    assert readiness.key_configured
    assert readiness.base_url == OPENROUTER_BASE_URL


def test_close_closes_only_the_owned_client() -> None:
    injected = httpx.AsyncClient(
        base_url=OPENROUTER_BASE_URL,
        transport=httpx.MockTransport(lambda request: httpx.Response(200)),
    )
    injected_gateway = OpenRouterGateway(API_KEY, client=injected)
    owned_gateway = OpenRouterGateway(API_KEY)

    asyncio.run(injected_gateway.close())
    asyncio.run(owned_gateway.close())

    assert not injected.is_closed
    assert owned_gateway._client.is_closed
    asyncio.run(injected.aclose())
