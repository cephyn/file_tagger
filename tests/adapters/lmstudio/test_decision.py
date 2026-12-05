import asyncio
import json
import logging

import httpx
import pytest

from file_tagger.adapters.lmstudio.gateway import LMStudioGateway
from file_tagger.domain.errors import (
    LMStudioAuthenticationError,
    LMStudioTimeoutError,
    LMStudioUnavailableError,
    ModelMissingError,
    StructuredOutputError,
)


def _loaded_decision_catalog() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "models": [
                {
                    "key": "decision-key",
                    "display_name": "Decision",
                    "type": "decision",
                    "max_context_length": 8192,
                    "loaded_instances": [{"id": "decision-instance"}],
                }
            ]
        },
    )


def test_system_one_posts_exact_native_request() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/models":
            return _loaded_decision_catalog()
        payload = json.loads(request.content)
        seen.update(payload)
        assert request.method == "POST"
        assert request.url.path == "/v1/systemone"
        assert set(payload) == {"model", "state", "questions"}
        assert not {
            "messages",
            "temperature",
            "max_tokens",
            "stream",
            "response_format",
        }.intersection(payload)
        return httpx.Response(
            200,
            json={
                "answers": {
                    "candidate_000": {
                        "type": "noul",
                        "noul": 0.8,
                    },
                    "candidate_001": {
                        "type": "choice",
                        "choice": "accept",
                        "probabilities": {
                            "accept": 0.7,
                            "reject": 0.2,
                            "review": 0.1,
                        },
                        "confidence": 0.7,
                    },
                    "candidate_002": {
                        "type": "score",
                        "score": 1.0,
                        "legend": {"0": "low", "1": "high"},
                        "probabilities": {"0": 0.0, "1": 1.0},
                        "confidence": 1.0,
                    },
                }
            },
        )

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    state = "document text that must not be echoed"
    questions = {
        "candidate_000": {"type": "noul"},
        "candidate_001": {"type": "choice"},
        "candidate_002": {"type": "score"},
    }

    answers = asyncio.run(
        gateway.system_one("decision-key", state=state, questions=questions)
    )

    assert seen["model"] == "decision-key"
    assert seen["state"] == state
    assert seen["questions"] == questions
    assert set(answers) == set(questions)


@pytest.mark.parametrize(
    ("status_code", "error_type"),
    [
        (401, LMStudioAuthenticationError),
        (403, LMStudioAuthenticationError),
        (404, ModelMissingError),
        (408, LMStudioTimeoutError),
        (504, LMStudioTimeoutError),
        (500, LMStudioUnavailableError),
    ],
)
def test_system_one_http_errors_are_translated(
    status_code: int,
    error_type: type[Exception],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/models":
            return _loaded_decision_catalog()
        return httpx.Response(status_code, json={"error": "secret-state"})

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    with pytest.raises(error_type) as caught:
        asyncio.run(
            gateway.system_one(
                "decision-key",
                state="private document state",
                questions={"candidate_000": {"type": "choice"}},
            )
        )

    assert "private document state" not in str(caught.value)
    assert "secret-state" not in str(caught.value)


def test_system_one_logs_safe_http_failure_diagnostics(
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/models":
            return _loaded_decision_catalog()
        return httpx.Response(
            500,
            headers={"x-request-id": "lmstudio-request-123"},
            json={
                "error": {
                    "type": "server_error",
                    "code": "decision_failed",
                    "message": "private document state",
                }
            },
        )

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    records: list[logging.LogRecord] = []

    class RecordingHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = RecordingHandler()
    gateway_logger = logging.getLogger("file_tagger.adapters.lmstudio.gateway")
    original_level = gateway_logger.level
    original_disabled = gateway_logger.disabled
    gateway_logger.disabled = False
    gateway_logger.setLevel(logging.ERROR)
    gateway_logger.addHandler(handler)
    try:
        with pytest.raises(
            LMStudioUnavailableError,
            match=r"HTTP 500",
        ):
            asyncio.run(
                gateway.system_one(
                    "decision-key",
                    state="private document state",
                    questions={"candidate_000": {"type": "choice"}},
                )
            )
    finally:
        gateway_logger.removeHandler(handler)
        gateway_logger.setLevel(original_level)
        gateway_logger.disabled = original_disabled

    diagnostic = "\n".join(record.getMessage() for record in records)
    assert "status=500" in diagnostic
    assert "request_id=lmstudio-request-123" in diagnostic
    assert "error_type=server_error" in diagnostic
    assert "error_code=decision_failed" in diagnostic
    assert "private document state" not in diagnostic


def test_system_one_timeout_malformed_json_and_missing_answers() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/models":
            return _loaded_decision_catalog()
        raise httpx.TimeoutException("slow")

    timeout_gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler))
    )
    with pytest.raises(LMStudioTimeoutError):
        asyncio.run(
            timeout_gateway.system_one(
                "decision-key",
                state="state",
                questions={"candidate_000": {"type": "noul"}},
            )
        )

    def malformed_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/models":
            return _loaded_decision_catalog()
        return httpx.Response(200, content=b"<html>")

    malformed_gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(malformed_handler))
    )
    with pytest.raises(StructuredOutputError):
        asyncio.run(
            malformed_gateway.system_one(
                "decision-key",
                state="state",
                questions={"candidate_000": {"type": "noul"}},
            )
        )

    def missing_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/models":
            return _loaded_decision_catalog()
        return httpx.Response(200, json={"not_answers": {}})

    missing_gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(missing_handler))
    )
    with pytest.raises(StructuredOutputError):
        asyncio.run(
            missing_gateway.system_one(
                "decision-key",
                state="state",
                questions={"candidate_000": {"type": "noul"}},
            )
        )
