import asyncio
import base64

import httpx
import pytest

from file_tagger.adapters.lmstudio.gateway import LMStudioGateway
from file_tagger.adapters.lmstudio.models import LMStudioModel
from file_tagger.domain.errors import (
    EmbeddingContextRejectedError,
    LMStudioAuthenticationError,
    LMStudioTimeoutError,
    LMStudioUnavailableError,
    ModelMissingError,
    StructuredOutputError,
)


CATALOG = {
    "models": [
        {
            "key": "llm-key",
            "display_name": "Test LLM",
            "type": "llm",
            "size_bytes": 10_000,
            "max_context_length": 32_768,
            "quantization": "Q4_K_M",
            "capabilities": ["completion", "vision"],
            "loaded_instances": [{"id": "instance-1"}],
        },
        {
            "key": "embedding-key",
            "display_name": "Test Embedding",
            "type": "embedding",
            "size_bytes": 20_000,
            "max_context_length": 8_192,
            "quantization": "F16",
            "capabilities": ["embedding"],
            "loaded_instances": [],
        },
        {
            "key": "decision-key",
            "display_name": "Test Decision",
            "type": "decision",
            "size_bytes": 30_000,
            "max_context_length": 128_000,
            "quantization": "Q8",
            "capabilities": ["systemone"],
            "loaded_instances": [{"id": "decision-instance"}],
        },
    ]
}


def test_loopback_origin_and_catalog_parsing() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/api/v1/models"
        return httpx.Response(200, json=CATALOG)

    gateway = LMStudioGateway(
        "http://127.0.0.1:1234",
        api_token="test-token",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=False,
        ),
    )

    models = asyncio.run(gateway.list_models())

    assert models == (
        LMStudioModel.model_validate(CATALOG["models"][0]),
        LMStudioModel.model_validate(CATALOG["models"][1]),
        LMStudioModel.model_validate(CATALOG["models"][2]),
    )
    assert models[0].key == "llm-key"
    assert models[0].loaded is True


@pytest.mark.parametrize(
    ("api_token", "expected_authorization"),
    [
        ("test-token", "Bearer test-token"),
        (None, None),
    ],
)
def test_unload_model_posts_native_unload_endpoint(
    api_token: str | None,
    expected_authorization: str | None,
) -> None:
    seen: list[httpx.Request] = []
    response_payload = {
        "instance_id": "instance-a",
        "status": "unloaded",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=response_payload)

    gateway = LMStudioGateway(
        "http://localhost:1235/v1",
        api_token=api_token,
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=False,
        ),
    )

    result = asyncio.run(gateway.unload_model("  instance-a  "))

    assert len(seen) == 1
    assert seen[0].method == "POST"
    assert seen[0].url.path == "/api/v1/models/unload"
    assert __import__("json").loads(seen[0].content) == {
        "instance_id": "instance-a"
    }
    assert seen[0].headers.get("Authorization") == expected_authorization
    assert result == response_payload


@pytest.mark.parametrize("instance_id", ["", "   "])
def test_unload_model_rejects_blank_instance_id_without_request(
    instance_id: str,
) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"instance_id": instance_id})

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    with pytest.raises(ModelMissingError):
        asyncio.run(gateway.unload_model(instance_id))

    assert seen == []


@pytest.mark.parametrize(
    "response_payload",
    [
        {},
        {"instance_id": ""},
        {"instance_id": "   "},
        {"instance_id": 123},
    ],
)
def test_unload_model_rejects_malformed_response(
    response_payload: dict[str, object],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, json=response_payload)

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    with pytest.raises(LMStudioUnavailableError):
        asyncio.run(gateway.unload_model("instance-a"))


def test_unload_model_rejects_mismatched_instance_id() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={"instance_id": "instance-b", "status": "unloaded"},
        )

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    with pytest.raises(LMStudioUnavailableError):
        asyncio.run(gateway.unload_model("instance-a"))


@pytest.mark.parametrize(
    "status_code",
    [401, 403],
)
def test_unload_model_authentication_errors_are_translated(
    status_code: int,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(status_code, json={"error": "sensitive"})

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    with pytest.raises(LMStudioAuthenticationError):
        asyncio.run(gateway.unload_model("instance-a"))


def test_unload_model_timeout_is_translated() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        raise httpx.TimeoutException("slow server")

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    with pytest.raises(LMStudioTimeoutError):
        asyncio.run(gateway.unload_model("instance-a"))


def test_unload_model_connection_error_is_translated() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    with pytest.raises(LMStudioUnavailableError):
        asyncio.run(gateway.unload_model("instance-a"))


def test_unload_model_non_2xx_response_is_translated() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(500, json={"error": "sensitive"})

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    with pytest.raises(LMStudioUnavailableError):
        asyncio.run(gateway.unload_model("instance-a"))

def test_optional_bearer_header_and_no_token_header() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=CATALOG)

    with_token = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        api_token="test-token",
    )
    without_token = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )

    asyncio.run(with_token.list_models())
    asyncio.run(without_token.list_models())

    assert seen[0].headers.get("Authorization") == "Bearer test-token"
    assert "Authorization" not in seen[1].headers


@pytest.mark.parametrize(
    ("status_code", "error_type"),
    [
        (401, LMStudioAuthenticationError),
        (403, LMStudioAuthenticationError),
        (404, LMStudioUnavailableError),
        (500, LMStudioUnavailableError),
    ],
)
def test_catalog_http_errors_are_translated(
    status_code: int,
    error_type: type[Exception],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(status_code, json={"error": "sensitive"})

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    with pytest.raises(error_type):
        asyncio.run(gateway.list_models())


def test_connection_timeout_and_malformed_json_are_translated() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        del request
        raise httpx.TimeoutException("slow server")

    timeout_gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler))
    )
    with pytest.raises(LMStudioTimeoutError):
        asyncio.run(timeout_gateway.list_models())

    def malformed_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, content=b"<html>not json</html>")

    malformed_gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(malformed_handler))
    )
    with pytest.raises(LMStudioUnavailableError):
        asyncio.run(malformed_gateway.list_models())


def test_chat_uses_model_key_schema_and_converts_image_bytes() -> None:
    seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.read())
        payload = __import__("json").loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert payload["model"] == "llm-key"
        assert payload["stream"] is False
        assert payload["response_format"]["json_schema"]["schema"]["type"] == "object"
        assert "format" not in payload
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"intents":["locate"]}'}}]},
        )

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    image = b"\x89PNG\r\n"
    schema = {"type": "object", "properties": {"intents": {"type": "array"}}}

    content = asyncio.run(
        gateway.chat(
            "llm-key",
            messages=(
                {"role": "system", "content": "Describe the image."},
                {
                    "role": "user",
                    "content": "Inspect this.",
                    "images": (image,),
                    "image_mime_type": "image/png",
                },
            ),
            schema=schema,
        )
    )

    assert content == '{"intents":["locate"]}'
    assert seen
    encoded = base64.b64encode(image).decode("ascii")
    posted = __import__("json").loads(seen[0])
    assert posted["messages"][1]["content"][1]["image_url"]["url"].endswith(
        f";base64,{encoded}"
    )


def test_chat_rejects_empty_output_and_streams_sse_chunks_in_order() -> None:
    def empty_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": ""}}]},
        )

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(empty_handler))
    )
    with pytest.raises(StructuredOutputError):
        asyncio.run(
            gateway.chat(
                "llm-key",
                messages=[{"role": "user", "content": "Return JSON"}],
            )
        )

    def stream_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            text=(
                'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
                "data: [DONE]\n\n"
            ),
        )

    stream_gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(stream_handler))
    )

    async def collect_chunks() -> list[str]:
        result: list[str] = []
        async for chunk in stream_gateway.chat_stream(
            "llm-key",
            messages=[{"role": "user", "content": "Say hello"}],
        ):
            result.append(chunk)
        return result

    chunks = asyncio.run(collect_chunks())
    assert chunks == ["Hello", " world"]


def test_embed_posts_batch_and_validates_vectors() -> None:
    seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = __import__("json").loads(request.content)
        seen.append(payload)
        assert request.url.path == "/v1/embeddings"
        assert payload["model"] == "embedding-key"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 0, "embedding": [0.1] * 768},
                    {"index": 1, "embedding": [0.2] * 768},
                ]
            },
        )

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    vectors = asyncio.run(
        gateway.embed(
            "embedding-key",
            ["first", "second"],
            dimensions=768,
        )
    )

    assert len(vectors) == 2
    assert len(vectors[0]) == 768
    assert seen[0]["input"] == ["first", "second"]

    with pytest.raises(EmbeddingContextRejectedError):
        asyncio.run(
            gateway.embed(
                "embedding-key",
                ["first"],
                truncate=True,
            )
        )


def test_model_profile_uses_exact_catalog_key_and_role() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, json=CATALOG)

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    profile = asyncio.run(gateway.model_profile("generation", "llm-key"))
    assert profile.role == "generation"
    assert profile.model == "llm-key"
    assert profile.context_length == 32_768

    with pytest.raises(ModelMissingError):
        asyncio.run(gateway.model_profile("generation", "missing-key"))
