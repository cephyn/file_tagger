import asyncio
import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest

from file_tagger.adapters.openrouter.gateway import (
    OPENROUTER_BASE_URL,
    OPENROUTER_DECISION_MODEL,
    OPENROUTER_EMBEDDING_MODEL,
    OPENROUTER_GENERATION_MODEL,
    OpenRouterGateway,
    _profile_digest,
)
from file_tagger.domain.errors import (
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


def test_profile_digest_is_deterministic_and_differs_by_model() -> None:
    first = _profile_digest("openrouter", OPENROUTER_GENERATION_MODEL, "v1")

    assert first == _profile_digest("openrouter", OPENROUTER_GENERATION_MODEL, "v1")
    assert first != _profile_digest("openrouter", OPENROUTER_DECISION_MODEL, "v1")


@pytest.mark.parametrize(
    ("role", "model"),
    [
        ("embedding", OPENROUTER_EMBEDDING_MODEL),
        ("decision", OPENROUTER_DECISION_MODEL),
        ("generation", OPENROUTER_GENERATION_MODEL),
    ],
)
def test_model_profile_reports_role_and_model_for_each_role(role: str, model: str) -> None:
    profile = asyncio.run(OpenRouterGateway(API_KEY).model_profile(role, model))

    assert profile.role == role
    assert profile.model == model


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


def test_retry_after_http_date_in_past_sleeps_zero() -> None:
    handler, requests = _scripted(
        [
            httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}),
            _chat_response("hi"),
        ]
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


def test_429_retry_after_stored_value_is_capped_like_sleeps() -> None:
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "3600"})

    with pytest.raises(OpenRouterRateLimitError) as caught:
        asyncio.run(_gateway(handler, sleeps=sleeps).chat(MESSAGES))

    assert sleeps == [10.0, 10.0]
    assert caught.value.retry_after == 10.0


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


def test_chat_sends_bearer_and_model_and_reads_content(caplog: pytest.LogCaptureFixture) -> None:
    handler, requests = _scripted([_chat_response("hi", model="some/routed-model")])
    caplog.set_level(logging.DEBUG, logger="file_tagger.adapters.openrouter.gateway")

    content = asyncio.run(_gateway(handler).chat(MESSAGES))

    request = requests[0]
    body = json.loads(request.content)
    assert request.url.path == "/api/v1/chat/completions"
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert body["model"] == OPENROUTER_GENERATION_MODEL
    assert body["messages"] == MESSAGES
    assert "response_format" not in body
    assert content == "hi"
    routed = [record for record in caplog.records if "some/routed-model" in record.getMessage()]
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


def test_chat_malformed_json_on_success_is_unavailable() -> None:
    handler, _ = _scripted([httpx.Response(200, content=b"<html>gateway page</html>")])

    with pytest.raises(OpenRouterUnavailableError, match="malformed response"):
        asyncio.run(_gateway(handler).chat(MESSAGES))


def test_chat_non_object_json_on_success_is_unavailable() -> None:
    handler, _ = _scripted([httpx.Response(200, json=["not", "an", "object"])])

    with pytest.raises(OpenRouterUnavailableError, match="malformed response"):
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


@pytest.mark.parametrize(
    ("code", "error_type"),
    [
        (402, OpenRouterInsufficientCreditsError),
        (403, OpenRouterAccessDeniedError),
        (404, OpenRouterModelNotFoundError),
    ],
)
def test_chat_stream_maps_status_errors_without_retry(
    code: int,
    error_type: type[Exception],
) -> None:
    handler, requests = _scripted(
        [httpx.Response(code, json={"error": {"message": f"rejected {API_KEY}"}})]
    )
    gateway = _gateway(handler)

    async def collect() -> list[str]:
        return [fragment async for fragment in gateway.chat_stream(MESSAGES)]

    with pytest.raises(error_type) as caught:
        asyncio.run(collect())

    assert len(requests) == 1
    assert API_KEY not in str(caught.value)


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

    vectors = asyncio.run(_gateway(handler).embed(OPENROUTER_EMBEDDING_MODEL, ["first", "second"]))

    assert vectors == ((0.1, 0.2), (0.3, 0.4))
    assert requests[0].url.path == "/api/v1/embeddings"
    assert json.loads(requests[0].content) == {
        "model": OPENROUTER_EMBEDDING_MODEL,
        "input": ["first", "second"],
    }


def test_embed_accepts_indexer_call_shape_and_returns_tuple_of_tuples() -> None:
    handler, requests = _scripted(
        [httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.0] * 1024}]})]
    )

    vectors = asyncio.run(
        _gateway(handler).embed(
            OPENROUTER_EMBEDDING_MODEL,
            "text",
            dimensions=1024,
            truncate=False,
        )
    )

    assert isinstance(vectors, tuple)
    assert len(vectors) == 1
    assert isinstance(vectors[0], tuple)
    assert len(vectors[0]) == 1024
    body = json.loads(requests[0].content)
    assert body["input"] == ["text"]
    assert body["dimensions"] == 1024


def test_embed_empty_input_returns_empty_without_network_call() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("empty embed input must not call the network")

    assert asyncio.run(_gateway(handler).embed(OPENROUTER_EMBEDDING_MODEL, [])) == ()


def test_embed_rejects_truncation_without_network_call() -> None:
    handler, requests = _scripted([])

    with pytest.raises(EmbeddingContextRejectedError, match="must not request input truncation"):
        asyncio.run(_gateway(handler).embed(OPENROUTER_EMBEDDING_MODEL, "text", truncate=True))

    assert requests == []


def test_embed_rejects_model_outside_embedding_role() -> None:
    handler, requests = _scripted([])

    with pytest.raises(ModelIncompatibleError):
        asyncio.run(_gateway(handler).embed(OPENROUTER_GENERATION_MODEL, "text"))

    assert requests == []


def test_embed_sends_requested_dimensions() -> None:
    handler, requests = _scripted(
        [httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]})]
    )

    asyncio.run(_gateway(handler).embed(OPENROUTER_EMBEDDING_MODEL, "a", dimensions=2))

    assert json.loads(requests[0].content)["dimensions"] == 2


def test_probe_embedding_dimension_requests_and_returns_768() -> None:
    handler, requests = _scripted(
        [httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.0] * 768}]})]
    )

    dimension = asyncio.run(_gateway(handler).probe_embedding_dimension())

    assert dimension == 768
    body = json.loads(requests[0].content)
    assert body == {
        "model": OPENROUTER_EMBEDDING_MODEL,
        "input": ["dimension probe"],
        "dimensions": 768,
    }


def test_probe_embedding_dimension_rejects_vector_length_other_than_768() -> None:
    handler, _ = _scripted(
        [httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.0] * 1024}]})]
    )

    with pytest.raises(OpenRouterUnavailableError, match="requested dimension 768"):
        asyncio.run(_gateway(handler).probe_embedding_dimension())


def test_embed_rejects_dimension_mismatch_with_sanitized_message() -> None:
    handler, _ = _scripted(
        [httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]})]
    )

    with pytest.raises(OpenRouterUnavailableError) as caught:
        asyncio.run(
            _gateway(handler).embed(OPENROUTER_EMBEDDING_MODEL, "a", dimensions=3, truncate=False)
        )

    assert str(caught.value) == (
        "OpenRouter embedding length does not match requested dimension 3."
    )
    assert API_KEY not in str(caught.value)


def test_embed_maps_http_413_to_context_rejection_without_retry() -> None:
    handler, requests = _scripted([httpx.Response(413, text="raw body echoed by gateway")])

    with pytest.raises(EmbeddingContextRejectedError) as caught:
        asyncio.run(_gateway(handler).embed(OPENROUTER_EMBEDDING_MODEL, "text", truncate=False))

    assert str(caught.value) == "OpenRouter rejected the embedding input for context limits."
    assert len(requests) == 1


@pytest.mark.parametrize(
    "message",
    [
        "This model's maximum context length is 2048 tokens.",
        "Input is too long for this embedding model.",
        "Request has too many tokens.",
    ],
)
def test_embed_maps_400_input_too_long_to_context_rejection(message: str) -> None:
    handler, requests = _scripted([httpx.Response(400, json={"error": {"message": message}})])

    with pytest.raises(EmbeddingContextRejectedError):
        asyncio.run(_gateway(handler).embed(OPENROUTER_EMBEDDING_MODEL, "text", truncate=False))

    assert len(requests) == 1


def test_embed_plain_400_stays_bad_request_without_echoing_message() -> None:
    handler, _ = _scripted(
        [httpx.Response(400, json={"error": {"message": f"bad dimensions for {API_KEY}"}})]
    )

    with pytest.raises(OpenRouterBadRequestError) as caught:
        asyncio.run(_gateway(handler).embed(OPENROUTER_EMBEDDING_MODEL, "text", truncate=False))

    assert API_KEY not in str(caught.value)


def test_embed_400_with_non_json_body_is_not_treated_as_context_rejection() -> None:
    handler, _ = _scripted([httpx.Response(400, text="maximum context length exceeded")])

    with pytest.raises(OpenRouterBadRequestError):
        asyncio.run(_gateway(handler).embed(OPENROUTER_EMBEDDING_MODEL, "text", truncate=False))


def test_chat_400_input_too_long_stays_bad_request() -> None:
    handler, _ = _scripted([httpx.Response(400, json={"error": {"message": "Input is too long."}})])

    with pytest.raises(OpenRouterBadRequestError):
        asyncio.run(_gateway(handler).chat(MESSAGES))


def test_chat_413_is_generic_unavailable_not_context_rejection() -> None:
    handler, _ = _scripted([httpx.Response(413)])

    with pytest.raises(OpenRouterUnavailableError) as caught:
        asyncio.run(_gateway(handler).chat(MESSAGES))

    assert not isinstance(caught.value, EmbeddingContextRejectedError)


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


def test_system_one_rejects_probabilities_that_do_not_sum_to_one() -> None:
    answer = {**ACCEPT_ANSWER, "probabilities": {"accept": 0.5, "reject": 0.1, "review": 0.1}}
    handler, _ = _scripted([_decision_response({"candidate_000": answer})])

    with pytest.raises(OpenRouterDecisionError, match="sum to one"):
        _decide(_gateway(handler))


def test_system_one_keeps_returned_confidence_independent_of_probabilities() -> None:
    # Live perplexity/pplx-decider-v1.3:free answers report confidence separately from the
    # selected choice's probability, so the two must not be cross-checked.
    answer = {
        "type": "choice",
        "choice": "reject",
        "probabilities": {"accept": 0.07, "review": 0.33, "reject": 0.6},
        "confidence": 0.4,
    }
    handler, _ = _scripted([_decision_response({"candidate_000": answer})])

    parsed = _decide(_gateway(handler))

    assert parsed["answers"]["candidate_000"]["choice"] == "reject"
    assert parsed["answers"]["candidate_000"]["confidence"] == 0.4


def test_readiness_validates_key_with_authenticated_call() -> None:
    handler, requests = _scripted([httpx.Response(200, json={"data": {"label": "test"}})])

    readiness = asyncio.run(_gateway(handler).readiness())

    assert readiness.available
    assert readiness.key_configured
    assert readiness.base_url == OPENROUTER_BASE_URL
    assert len(requests) == 1
    assert requests[0].method == "GET"
    assert requests[0].url.path == "/api/v1/key"
    assert requests[0].headers["Authorization"] == f"Bearer {API_KEY}"


def test_readiness_raises_on_rejected_key() -> None:
    handler, _ = _scripted([httpx.Response(401, json={"error": {"message": "bad key"}})])

    with pytest.raises(OpenRouterAuthenticationError):
        asyncio.run(_gateway(handler).readiness())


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
