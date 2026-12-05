import asyncio
import base64
from typing import Any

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


@pytest.fixture(autouse=True)
def _isolate_idle_residency(monkeypatch: pytest.MonkeyPatch):
    original_init = LMStudioGateway.__init__
    idle_registry_sentinel = object()

    def isolated_init(
        self: LMStudioGateway,
        *args: Any,
        idle_timeout_seconds: float = idle_registry_sentinel,
        **kwargs: Any,
    ) -> None:
        if idle_timeout_seconds is idle_registry_sentinel:
            kwargs["idle_timeout_seconds"] = 0.0
        else:
            kwargs["idle_timeout_seconds"] = idle_timeout_seconds
        original_init(self, *args, **kwargs)

    with LMStudioGateway._owned_residency_lock:
        residency = LMStudioGateway._owned_residency
        LMStudioGateway._owned_residency = None
        if residency is not None and residency.timer is not None:
            residency.timer.cancel()
            residency.timer = None
    monkeypatch.setattr(LMStudioGateway, "__init__", isolated_init)
    yield
    with LMStudioGateway._owned_residency_lock:
        residency = LMStudioGateway._owned_residency
        LMStudioGateway._owned_residency = None
        if residency is not None and residency.timer is not None:
            residency.timer.cancel()
            residency.timer = None


def test_idle_residency_reuses_same_owned_model_without_second_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="Test LLM",
        type="llm",
        loaded=False,
    )
    gateway = LMStudioGateway(idle_timeout_seconds=1.0)
    loads: list[str] = []
    unloads: list[str] = []

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del kwargs
        loads.append(model_key)
        return {"status": "loaded", "instance_id": "owned-instance"}

    async def unload_model(instance_id: str) -> dict[str, object]:
        unloads.append(instance_id)
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def exercise() -> None:
        async with gateway.model_lease("llm-key"):
            pass
        async with gateway.model_lease("llm-key") as leased:
            assert leased.loaded_instance_ids == ("owned-instance",)

    asyncio.run(exercise())

    assert loads == ["llm-key"]
    assert unloads == []
    asyncio.run(gateway.close())


@pytest.mark.parametrize("cancelled", [False, True])
def test_reused_role_batch_failure_and_cancellation_unload_owned_instance(
    monkeypatch: pytest.MonkeyPatch,
    cancelled: bool,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="Test LLM",
        type="llm",
        loaded=False,
    )
    gateway = LMStudioGateway(idle_timeout_seconds=60.0)
    loads: list[str] = []
    unloads: list[str] = []

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del kwargs
        loads.append(model_key)
        return {"status": "loaded", "instance_id": "owned-instance"}

    async def unload_model(instance_id: str) -> dict[str, object]:
        unloads.append(instance_id)
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def exercise() -> None:
        async with gateway.role_batch("llm-key"):
            pass
        async with gateway.role_batch("llm-key"):
            if cancelled:
                raise asyncio.CancelledError()
            raise RuntimeError("operation failed")

    if cancelled:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(exercise())
    else:
        with pytest.raises(RuntimeError, match="operation failed"):
            asyncio.run(exercise())

    assert loads == ["llm-key"]
    assert unloads == ["owned-instance"]
    asyncio.run(gateway.close())
    assert unloads == ["owned-instance"]


def test_cross_model_unload_failure_preserves_residency_for_close_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedding = LMStudioModel(
        key="embedding-key",
        display_name="Embedding",
        type="embedding",
        loaded=False,
    )
    llm = LMStudioModel(
        key="llm-key",
        display_name="LLM",
        type="llm",
        loaded=False,
    )
    gateway = LMStudioGateway(idle_timeout_seconds=60.0)
    unload_attempts: list[str] = []

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (embedding, llm)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del kwargs
        return {
            "status": "loaded",
            "instance_id": f"owned-{model_key}",
        }

    async def unload_model(instance_id: str) -> dict[str, object]:
        unload_attempts.append(instance_id)
        if len(unload_attempts) <= 2:
            raise LMStudioUnavailableError("unload failed")
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def exercise() -> None:
        async with gateway.role_batch("embedding-key"):
            pass

        with pytest.raises(LMStudioUnavailableError, match="unload failed"):
            async with gateway.role_batch("llm-key"):
                pytest.fail("different-model operation must not run after unload failure")

        with LMStudioGateway._owned_residency_lock:
            residency = LMStudioGateway._owned_residency
            assert residency is not None
            assert residency.instance_id == "owned-embedding-key"
            assert residency.model_key == "embedding-key"

        await gateway.close()
        with LMStudioGateway._owned_residency_lock:
            residency = LMStudioGateway._owned_residency
            assert residency is not None
            assert residency.instance_id == "owned-embedding-key"

        await gateway.close()

    asyncio.run(exercise())

    assert unload_attempts == [
        "owned-embedding-key",
        "owned-embedding-key",
        "owned-embedding-key",
    ]


def test_idle_residency_swaps_owned_model_before_loading_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedding = LMStudioModel(
        key="embedding-key",
        display_name="Embedding",
        type="embedding",
        loaded=False,
    )
    llm = LMStudioModel(
        key="llm-key",
        display_name="LLM",
        type="llm",
        loaded=False,
    )
    gateway = LMStudioGateway(idle_timeout_seconds=1.0)
    events: list[str] = []

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (embedding, llm)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del kwargs
        events.append(f"load:{model_key}")
        return {
            "status": "loaded",
            "instance_id": f"owned-{model_key}",
        }

    async def unload_model(instance_id: str) -> dict[str, object]:
        events.append(f"unload:{instance_id}")
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def exercise() -> None:
        async with gateway.role_batch("embedding-key"):
            events.append("operation:embedding")
        async with gateway.role_batch("llm-key"):
            events.append("operation:llm")

    asyncio.run(exercise())

    assert events == [
        "load:embedding-key",
        "operation:embedding",
        "unload:owned-embedding-key",
        "load:llm-key",
        "operation:llm",
    ]
    asyncio.run(gateway.close())


def test_idle_residency_expiry_unloads_matching_owned_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="Test LLM",
        type="llm",
        loaded=False,
    )
    gateway = LMStudioGateway(idle_timeout_seconds=0.03)
    unloads: list[str] = []

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del model_key, kwargs
        return {"status": "loaded", "instance_id": "owned-instance"}

    def unload_model(instance_id: str) -> dict[str, object]:
        unloads.append(instance_id)
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "_unload_model_synchronously", unload_model)

    async def exercise() -> None:
        async with gateway.model_lease("llm-key"):
            pass
        await asyncio.sleep(0.10)

    asyncio.run(exercise())

    assert unloads == ["owned-instance"]


def test_idle_residency_stale_timer_cannot_unload_reused_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="Test LLM",
        type="llm",
        loaded=False,
    )
    gateway = LMStudioGateway(idle_timeout_seconds=0.06)
    unloads: list[str] = []

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del model_key, kwargs
        return {"status": "loaded", "instance_id": "owned-instance"}

    def unload_model(instance_id: str) -> dict[str, object]:
        unloads.append(instance_id)
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "_unload_model_synchronously", unload_model)

    async def exercise() -> None:
        async with gateway.model_lease("llm-key"):
            pass
        await asyncio.sleep(0.03)
        async with gateway.model_lease("llm-key"):
            pass
        await asyncio.sleep(0.04)
        assert unloads == []
        await asyncio.sleep(0.05)

    asyncio.run(exercise())

    assert unloads == ["owned-instance"]


def test_idle_residency_never_unloads_preloaded_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="Test LLM",
        type="llm",
        loaded_instances=({"id": "preloaded-instance"},),
    )
    gateway = LMStudioGateway(idle_timeout_seconds=0.01)
    unloads: list[str] = []

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def unload_model(instance_id: str) -> dict[str, object]:
        unloads.append(instance_id)
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def exercise() -> None:
        async with gateway.model_lease("llm-key"):
            pass
        await asyncio.sleep(0.03)
        await gateway.close()

    asyncio.run(exercise())

    assert unloads == []


def test_close_flushes_owned_idle_residency_idempotently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="Test LLM",
        type="llm",
        loaded=False,
    )
    gateway = LMStudioGateway(idle_timeout_seconds=60.0)
    unloads: list[str] = []

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del model_key, kwargs
        return {"status": "loaded", "instance_id": "owned-instance"}

    async def unload_model(instance_id: str) -> dict[str, object]:
        unloads.append(instance_id)
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def exercise() -> None:
        async with gateway.model_lease("llm-key"):
            pass
        await gateway.close()
        await gateway.close()

    asyncio.run(exercise())

    assert unloads == ["owned-instance"]


def test_idle_timer_unload_uses_sync_http_boundary_without_async_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="Test LLM",
        type="llm",
        loaded=False,
    )
    gateway = LMStudioGateway(
        "http://127.0.0.1:1234",
        api_token="test-token",
        idle_timeout_seconds=0.01,
    )
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"status": "unloaded", "instance_id": "owned-instance"},
        )

    sync_clients: list[httpx.Client] = []
    original_client = httpx.Client

    def client_factory(*args: object, **kwargs: object) -> httpx.Client:
        del args
        kwargs["transport"] = httpx.MockTransport(handler)
        client = original_client(**kwargs)
        sync_clients.append(client)
        return client

    monkeypatch.setattr(httpx, "Client", client_factory)

    async def unload_model(instance_id: str) -> dict[str, object]:
        del instance_id
        raise AssertionError("timer unload must not use the async gateway client")

    monkeypatch.setattr(gateway, "unload_model", unload_model)

    residency = gateway._schedule_owned_residency(model, "owned-instance")
    residency.timer.join(timeout=1.0)

    assert len(requests) == 1
    assert requests[0].method == "POST"
    assert requests[0].url.path == "/api/v1/models/unload"
    assert requests[0].headers["authorization"] == "Bearer test-token"
    assert sync_clients


def test_close_inside_active_role_lease_defers_client_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="Test LLM",
        type="llm",
        loaded=False,
    )
    close_calls: list[str] = []

    class CloseTrackingClient:
        async def post(self, *args: object, **kwargs: object) -> httpx.Response:
            del args, kwargs
            raise AssertionError("unexpected async HTTP call")

        async def aclose(self) -> None:
            close_calls.append("async-close")

        def close(self) -> None:
            close_calls.append("sync-close")

    gateway = LMStudioGateway(
        idle_timeout_seconds=60.0,
        client=CloseTrackingClient(),
    )
    unloads: list[str] = []

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del model_key, kwargs
        return {"status": "loaded", "instance_id": "owned-instance"}

    async def unload_model(instance_id: str) -> dict[str, object]:
        unloads.append(instance_id)
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def exercise() -> None:
        async with gateway.role_batch("llm-key"):
            await gateway.close()
            assert close_calls == []

    asyncio.run(exercise())

    assert unloads == ["owned-instance"]
    assert close_calls == ["async-close"]
    assert gateway._closed is True


@pytest.mark.parametrize("lease_kind", ["role_batch", "model_lease"])
def test_close_race_rejects_new_acquisitions_before_client_close(
    monkeypatch: pytest.MonkeyPatch,
    lease_kind: str,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="Test LLM",
        type="llm",
        loaded=False,
    )
    close_calls: list[str] = []
    close_started = asyncio.Event()
    allow_close = asyncio.Event()

    class CloseTrackingClient:
        async def post(self, *args: object, **kwargs: object) -> httpx.Response:
            del args, kwargs
            raise AssertionError("unexpected async HTTP call")

        async def aclose(self) -> None:
            close_calls.append("async-close")
            close_started.set()
            await allow_close.wait()

    gateway = LMStudioGateway(
        idle_timeout_seconds=60.0,
        client=CloseTrackingClient(),
    )

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del model_key, kwargs
        return {"status": "loaded", "instance_id": "owned-instance"}

    async def unload_model(instance_id: str) -> dict[str, object]:
        del instance_id
        return {"status": "unloaded", "instance_id": "owned-instance"}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def exercise() -> None:
        async with gateway.model_lease("llm-key"):
            pass

        close_task = asyncio.create_task(gateway.close())
        await asyncio.wait_for(close_started.wait(), timeout=0.2)

        entered = False
        lease_context = getattr(gateway, lease_kind)("llm-key")
        try:
            with pytest.raises(
                LMStudioUnavailableError,
                match="closing",
            ):
                await lease_context.__aenter__()
                entered = True
                allow_close.set()
                pytest.fail("lease was acquired while close was flushing")
        finally:
            if entered:
                await lease_context.__aexit__(None, None, None)
            allow_close.set()
            await asyncio.wait_for(close_task, timeout=0.2)

    asyncio.run(exercise())

    assert close_calls == ["async-close"]
    assert gateway._closed is True


@pytest.mark.parametrize("lease_kind", ["role_batch", "model_lease"])
def test_close_race_rejects_waiting_acquisition_after_lock_release(
    monkeypatch: pytest.MonkeyPatch,
    lease_kind: str,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="Test LLM",
        type="llm",
        loaded=False,
    )
    close_calls: list[str] = []
    list_calls: list[str] = []
    load_calls: list[str] = []

    class CloseTrackingClient:
        async def post(self, *args: object, **kwargs: object) -> httpx.Response:
            del args, kwargs
            raise AssertionError("waiting acquisition used the LM Studio client")

        async def aclose(self) -> None:
            close_calls.append("async-close")

    gateway = LMStudioGateway(
        idle_timeout_seconds=60.0,
        client=CloseTrackingClient(),
    )

    async def list_models() -> tuple[LMStudioModel, ...]:
        list_calls.append("list")
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del kwargs
        load_calls.append(model_key)
        return {"status": "loaded", "instance_id": "owned-instance"}

    async def unload_model(instance_id: str) -> dict[str, object]:
        del instance_id
        return {"status": "unloaded", "instance_id": "owned-instance"}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def exercise() -> None:
        assert gateway._model_lease_lock.acquire(blocking=False)
        lease_context = getattr(gateway, lease_kind)("llm-key")
        acquisition = asyncio.create_task(lease_context.__aenter__())
        await asyncio.sleep(0)

        async def no_owned_residency_flush() -> None:
            return None

        monkeypatch.setattr(
            gateway,
            "_flush_owned_residency",
            no_owned_residency_flush,
        )
        close_task = asyncio.create_task(gateway.close())
        await asyncio.wait_for(close_task, timeout=0.2)

        gateway._model_lease_lock.release()
        entered = False
        try:
            with pytest.raises(
                LMStudioUnavailableError,
                match="closing",
            ):
                await acquisition
                entered = True
        finally:
            if entered:
                await lease_context.__aexit__(None, None, None)
            await asyncio.wait_for(close_task, timeout=0.2)

    asyncio.run(exercise())

    assert gateway._active_model_lease is None
    assert list_calls == []
    assert load_calls == []
    assert close_calls == ["async-close"]
    assert gateway._closed is True


def test_close_is_safe_across_event_loops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="Test LLM",
        type="llm",
        loaded=False,
    )
    close_calls: list[str] = []

    class CloseTrackingClient:
        async def post(self, *args: object, **kwargs: object) -> httpx.Response:
            del args, kwargs
            raise AssertionError("unexpected async HTTP call")

        async def aclose(self) -> None:
            close_calls.append("async-close")

    gateway = LMStudioGateway(
        idle_timeout_seconds=60.0,
        client=CloseTrackingClient(),
    )
    unloads: list[str] = []

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del model_key, kwargs
        return {"status": "loaded", "instance_id": "owned-instance"}

    async def unload_model(instance_id: str) -> dict[str, object]:
        unloads.append(instance_id)
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def first_loop() -> None:
        async with gateway.model_lease("llm-key"):
            pass

    asyncio.run(first_loop())
    asyncio.run(gateway.close())
    asyncio.run(gateway.close())

    assert unloads == ["owned-instance"]
    assert close_calls == ["async-close"]


def test_stale_timer_cannot_interrupt_replacement_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = LMStudioModel(
        key="llm-key",
        display_name="LLM",
        type="llm",
        loaded=False,
    )
    gateway = LMStudioGateway(
        "http://127.0.0.1:1234",
        idle_timeout_seconds=60.0,
    )
    events: list[str] = []
    sync_unload_calls: list[str] = []

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (llm,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del kwargs
        events.append(f"load:{model_key}")
        return {"status": "loaded", "instance_id": "owned-instance"}

    async def unload_model(instance_id: str) -> dict[str, object]:
        del instance_id
        raise AssertionError("timer/replacement unload must use sync HTTP boundary")

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        sync_unload_calls.append("unload")
        return httpx.Response(
            200,
            json={"status": "unloaded", "instance_id": "owned-instance"},
        )

    original_client = httpx.Client

    def client_factory(*args: object, **kwargs: object) -> httpx.Client:
        del args
        kwargs["transport"] = httpx.MockTransport(handler)
        return original_client(**kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)
    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def exercise() -> None:
        async with gateway.model_lease("llm-key"):
            pass

        with LMStudioGateway._owned_residency_lock:
            residency = LMStudioGateway._owned_residency
            assert residency is not None
            stale_args = (
                residency.token,
                residency.instance_id,
                residency.last_used,
                residency.generation,
            )

        async with gateway.model_lease("llm-key"):
            pass

        gateway._idle_residency_expired(*stale_args)
        await asyncio.sleep(0.001)

    asyncio.run(exercise())

    assert events == ["load:llm-key"]
    assert sync_unload_calls == []


@pytest.mark.parametrize("cancelled", [False, True])
def test_idle_residency_failure_and_cancellation_do_not_retain_owned_instance(
    monkeypatch: pytest.MonkeyPatch,
    cancelled: bool,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="Test LLM",
        type="llm",
        loaded=False,
    )
    gateway = LMStudioGateway(idle_timeout_seconds=60.0)
    unloads: list[str] = []

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del model_key, kwargs
        return {"status": "loaded", "instance_id": "owned-instance"}

    async def unload_model(instance_id: str) -> dict[str, object]:
        unloads.append(instance_id)
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def exercise() -> None:
        async with gateway.model_lease("llm-key"):
            if cancelled:
                raise asyncio.CancelledError()
            raise RuntimeError("operation failed")

    if cancelled:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(exercise())
    else:
        with pytest.raises(RuntimeError, match="operation failed"):
            asyncio.run(exercise())

    assert unloads == ["owned-instance"]
    asyncio.run(gateway.close())
    assert unloads == ["owned-instance"]


def test_model_normalizes_loaded_instance_ids_and_ignores_malformed_entries() -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="Test LLM",
        type="llm",
        loaded_instances=(
            {"id": " first "},
            {"instance_id": "second"},
            {"id": ""},
            {"instance_id": 123},
            None,
            "not-an-instance-object",
        ),
    )

    assert model.loaded_instance_ids == ("first", "second")
    assert LMStudioModel(
        key="llm-key",
        display_name="Test LLM",
        type="llm",
        loaded_instances={"instance_id": " direct "},
    ).loaded_instance_ids == ("direct",)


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


def test_native_catalog_normalizes_object_fields() -> None:
    payload = {
        "models": [
            {
                "type": "llm",
                "key": "google/gemma-4-e4b",
                "display_name": "Gemma 4 E4B",
                "quantization": {"name": "Q4_K_M", "bits_per_weight": 4},
                "capabilities": {
                    "vision": True,
                    "trained_for_tool_use": True,
                    "reasoning": {"effort": "high"},
                },
                "loaded_instances": [],
                "max_context_length": 131072,
            },
            {
                "type": "embedding",
                "key": "text-embedding-nomic-embed-text-v1.5",
                "display_name": "Nomic Embed",
                "quantization": {"name": "F16", "bits_per_weight": 16},
                "capabilities": ["embedding"],
                "loaded_instances": [{"id": "embedding-instance"}],
                "max_context_length": 8192,
            },
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, json=payload)

    gateway = LMStudioGateway(
        "http://localhost:1235/v1",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=False,
        ),
    )

    models = asyncio.run(gateway.list_models())

    assert tuple(model.key for model in models) == (
        "google/gemma-4-e4b",
        "text-embedding-nomic-embed-text-v1.5",
    )
    assert models[0].quantization == "Q4_K_M"
    assert "vision" in models[0].capabilities


def test_native_catalog_recognizes_decision_model_reported_as_llm() -> None:
    payload = {
        "models": [
            {
                "type": "llm",
                "key": "perplexity-ai/pplx-decider-flash-v1.2",
                "display_name": "pplx-decider-flash-v1.2",
                "capabilities": ["completion", "vision"],
                "loaded_instances": [],
                "max_context_length": 262144,
            },
            {
                "type": "llm",
                "key": "acme/decision-router",
                "display_name": "Decision Router",
                "capabilities": ["completion"],
                "loaded_instances": [],
                "max_context_length": 32768,
            },
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, json=payload)

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    models = asyncio.run(gateway.list_models())

    assert [model.type for model in models] == ["decision", "decision"]


@pytest.mark.parametrize(
    "base_url",
    [
        "http://127.0.0.1:1234",
        "http://127.0.0.1:1234/v1",
        "http://127.0.0.1:1234/v1/",
    ],
)
def test_base_url_is_saved_as_origin_without_duplicate_v1_paths(
    base_url: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/models"
        return httpx.Response(200, json=CATALOG)

    gateway = LMStudioGateway(
        base_url,
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=False,
        ),
    )

    assert gateway.base_url == "http://127.0.0.1:1234"
    models = asyncio.run(gateway.list_models())
    assert models[0].key == "llm-key"


def test_catalog_falls_back_to_openai_v1_models() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/models":
            return httpx.Response(404, json={"error": "not found"})
        assert request.url.path == "/v1/models"
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {
                        "id": "openai-compatible-model",
                        "object": "model",
                        "owned_by": "organization-owner",
                    }
                ],
            },
        )

    gateway = LMStudioGateway(
        "http://127.0.0.1:1234/v1",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=False,
        ),
    )

    models = asyncio.run(gateway.list_models())
    assert len(models) == 1
    assert models[0].key == "openai-compatible-model"
    assert models[0].type == "llm"


def test_catalog_falls_back_when_native_catalog_returns_500() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/models":
            return httpx.Response(500, json={"error": "server error"})
        assert request.url.path == "/v1/models"
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {
                        "id": "openai-compatible-model",
                        "object": "model",
                        "owned_by": "organization-owner",
                    }
                ],
            },
        )

    gateway = LMStudioGateway(
        "http://localhost:1235/v1",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=False,
        ),
    )

    models = asyncio.run(gateway.list_models())
    assert len(models) == 1
    assert models[0].key == "openai-compatible-model"


@pytest.mark.parametrize(
    ("api_token", "expected_authorization"),
    [
        ("test-token", "Bearer test-token"),
        (None, None),
    ],
)
def test_load_model_posts_native_load_endpoint(
    api_token: str | None,
    expected_authorization: str | None,
) -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = __import__("json").loads(request.content)
        seen["authorization"] = request.headers.get("Authorization")
        return httpx.Response(
            200,
            json={
                "type": "llm",
                "instance_id": "loaded-instance",
                "status": "loaded",
            },
        )

    gateway = LMStudioGateway(
        "http://localhost:1235/v1",
        api_token=api_token,
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=False,
        ),
    )

    result = asyncio.run(
        gateway.load_model(
            "google/gemma-4-e4b",
            context_length=8192,
            flash_attention=True,
        )
    )

    assert seen["path"] == "/api/v1/models/load"
    assert seen["body"] == {
        "model": "google/gemma-4-e4b",
        "context_length": 8192,
        "flash_attention": True,
    }
    assert seen["authorization"] == expected_authorization
    assert result["status"] == "loaded"
    assert result["instance_id"] == "loaded-instance"


@pytest.mark.parametrize(
    "response_payload",
    [
        {},
        {"status": "loaded"},
        {"status": "loaded", "instance_id": ""},
        {"status": "loaded", "instance_id": "   "},
        {"status": "loaded", "instance_id": 123},
    ],
)
def test_load_model_rejects_missing_or_invalid_instance_id(
    response_payload: dict[str, object],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, json=response_payload)

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    with pytest.raises(LMStudioUnavailableError):
        asyncio.run(gateway.load_model("llm-key"))


@pytest.mark.parametrize("status_code", [401, 403])
def test_load_model_authentication_errors_are_translated(status_code: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(status_code, json={"error": "sensitive"})

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    with pytest.raises(LMStudioAuthenticationError):
        asyncio.run(gateway.load_model("llm-key"))


def test_load_model_timeout_is_translated() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        raise httpx.TimeoutException("slow server")

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    with pytest.raises(LMStudioTimeoutError):
        asyncio.run(gateway.load_model("llm-key"))


def test_load_model_connection_error_is_translated() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    with pytest.raises(LMStudioUnavailableError):
        asyncio.run(gateway.load_model("llm-key"))


@pytest.mark.parametrize("status_code", [404, 500])
def test_load_model_non_2xx_response_is_translated(status_code: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(status_code, json={"error": "sensitive"})

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    with pytest.raises(LMStudioUnavailableError):
        asyncio.run(gateway.load_model("llm-key"))


def test_model_lease_preserves_existing_ownership_without_load_or_unload() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path != "/api/v1/models":
            pytest.fail(f"unexpected lifecycle request: {request.url.path}")
        return httpx.Response(200, json=CATALOG)

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    async def use_lease() -> None:
        async with gateway.model_lease("llm-key") as model:
            assert model.loaded_instance_ids == ("instance-1",)
            seen.append("operation")

    asyncio.run(use_lease())

    assert seen == ["/api/v1/models", "operation"]


def test_role_batch_loads_once_reuses_owned_instance_and_unloads_once() -> None:
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path == "/api/v1/models":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            **CATALOG["models"][1],
                            "loaded_instances": [],
                        }
                    ]
                },
            )
        if request.url.path == "/api/v1/models/load":
            return httpx.Response(
                200,
                json={"status": "loaded", "instance_id": "embedding-instance"},
            )
        if request.url.path == "/v1/embeddings":
            payload = __import__("json").loads(request.content)
            input_value = payload["input"]
            expected_count = (
                1
                if isinstance(input_value, str)
                else len(input_value)
            )
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": index, "embedding": [0.1]}
                        for index in range(expected_count)
                    ]
                },
            )
        if request.url.path == "/api/v1/models/unload":
            assert __import__("json").loads(request.content) == {
                "instance_id": "embedding-instance"
            }
            return httpx.Response(
                200,
                json={
                    "status": "unloaded",
                    "instance_id": "embedding-instance",
                },
            )
        pytest.fail(f"unexpected request: {request.method} {request.url.path}")

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    async def exercise() -> None:
        async with gateway.role_batch("embedding-key") as leased:
            assert leased.key == "embedding-key"
            await gateway.embed("embedding-key", "first")
            async with gateway.model_lease("embedding-key") as nested:
                assert nested.loaded_instance_ids == ("embedding-instance",)
                await gateway.embed("embedding-key", ["second", "third"])

    asyncio.run(exercise())

    assert requests.count(("GET", "/api/v1/models")) == 1
    assert requests.count(("POST", "/api/v1/models/load")) == 1
    assert requests.count(("POST", "/v1/embeddings")) == 2
    assert requests.count(("POST", "/api/v1/models/unload")) == 1


def test_role_batch_preserves_preloaded_model_without_unload() -> None:
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path == "/api/v1/models":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            **CATALOG["models"][1],
                            "loaded_instances": [{"id": "preloaded-instance"}],
                        }
                    ]
                },
            )
        if request.url.path == "/v1/embeddings":
            return httpx.Response(
                200,
                json={"data": [{"index": 0, "embedding": [0.1]}]},
            )
        pytest.fail(f"unexpected request: {request.method} {request.url.path}")

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    async def exercise() -> None:
        async with gateway.role_batch("embedding-key"):
            await gateway.embed("embedding-key", "first")

    asyncio.run(exercise())

    assert requests == [
        ("GET", "/api/v1/models"),
        ("POST", "/v1/embeddings"),
    ]


def test_role_batch_unloads_owned_instance_on_failure() -> None:
    requests: list[tuple[str, str]] = []
    operation_error = RuntimeError("role batch failed")

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path == "/api/v1/models":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            **CATALOG["models"][1],
                            "loaded_instances": [],
                        }
                    ]
                },
            )
        if request.url.path == "/api/v1/models/load":
            return httpx.Response(
                200,
                json={"status": "loaded", "instance_id": "owned-instance"},
            )
        if request.url.path == "/api/v1/models/unload":
            return httpx.Response(
                200,
                json={"status": "unloaded", "instance_id": "owned-instance"},
            )
        pytest.fail(f"unexpected request: {request.method} {request.url.path}")

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    async def exercise() -> None:
        async with gateway.role_batch("embedding-key"):
            raise operation_error

    with pytest.raises(RuntimeError, match="role batch failed") as captured:
        asyncio.run(exercise())

    assert captured.value is operation_error
    assert requests.count(("POST", "/api/v1/models/load")) == 1
    assert requests.count(("POST", "/api/v1/models/unload")) == 1


def test_role_batch_unloads_owned_instance_on_cancellation() -> None:
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path == "/api/v1/models":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            **CATALOG["models"][1],
                            "loaded_instances": [],
                        }
                    ]
                },
            )
        if request.url.path == "/api/v1/models/load":
            return httpx.Response(
                200,
                json={"status": "loaded", "instance_id": "owned-instance"},
            )
        if request.url.path == "/api/v1/models/unload":
            return httpx.Response(
                200,
                json={"status": "unloaded", "instance_id": "owned-instance"},
            )
        pytest.fail(f"unexpected request: {request.method} {request.url.path}")

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    async def exercise() -> None:
        async with gateway.role_batch("embedding-key"):
            raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(exercise())

    assert requests.count(("POST", "/api/v1/models/load")) == 1
    assert requests.count(("POST", "/api/v1/models/unload")) == 1


def test_role_batch_task_cancellation_unloads_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(
        key="embedding-key",
        display_name="Embedding",
        type="embedding",
        loaded=False,
    )
    gateway = LMStudioGateway()
    seen: list[str] = []

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del kwargs
        seen.append(f"load:{model_key}")
        return {"status": "loaded", "instance_id": "owned-instance"}

    async def unload_model(instance_id: str) -> dict[str, object]:
        seen.append(f"unload:{instance_id}")
        return {"status": "unloaded", "instance_id": instance_id}

    async def awaited_operation(started: asyncio.Event, blocked: asyncio.Event) -> None:
        started.set()
        await blocked.wait()

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def exercise() -> None:
        async with gateway.role_batch("embedding-key"):
            started = asyncio.Event()
            blocked = asyncio.Event()
            operation = asyncio.create_task(awaited_operation(started, blocked))
            await started.wait()
            operation.cancel()
            with pytest.raises(asyncio.CancelledError):
                await operation

    asyncio.run(asyncio.wait_for(exercise(), timeout=0.2))

    assert seen == ["load:embedding-key", "unload:owned-instance"]


def test_role_batch_does_not_reuse_from_child_after_parent_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(
        key="embedding-key",
        display_name="Embedding",
        type="embedding",
        loaded=False,
    )
    gateway = LMStudioGateway()
    seen: list[str] = []
    load_count = 0

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        nonlocal load_count
        del kwargs
        load_count += 1
        instance_id = f"owned-instance-{load_count}"
        seen.append(f"load:{model_key}:{instance_id}")
        return {"status": "loaded", "instance_id": instance_id}

    async def unload_model(instance_id: str) -> dict[str, object]:
        seen.append(f"unload:{instance_id}")
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def child_lease(release: asyncio.Event) -> None:
        await release.wait()
        async with gateway.model_lease("embedding-key") as leased:
            assert leased.loaded_instance_ids == ("owned-instance-2",)

    async def exercise() -> None:
        release_child = asyncio.Event()
        async with gateway.role_batch("embedding-key"):
            child = asyncio.create_task(child_lease(release_child))

        release_child.set()
        await child

    asyncio.run(asyncio.wait_for(exercise(), timeout=0.2))

    assert seen == [
        "load:embedding-key:owned-instance-1",
        "unload:owned-instance-1",
        "load:embedding-key:owned-instance-2",
        "unload:owned-instance-2",
    ]


@pytest.mark.parametrize(
    ("operation", "model_key", "model_type", "endpoint"),
    [
        (
            lambda gateway: gateway.chat(
                "generation-key",
                messages=({"role": "user", "content": "Generate"},),
            ),
            "generation-key",
            "llm",
            "/v1/chat/completions",
        ),
        (
            lambda gateway: gateway.system_one(
                "decision-key",
                state="state",
                questions={"candidate": {"type": "choice"}},
            ),
            "decision-key",
            "decision",
            "/v1/systemone",
        ),
        (
            lambda gateway: gateway.embed("embedding-key", "Embed this"),
            "embedding-key",
            "embedding",
            "/v1/embeddings",
        ),
    ],
)
def test_operation_lifecycle_loads_executes_and_unloads_each_role(
    operation: Any,
    model_key: str,
    model_type: str,
    endpoint: str,
) -> None:
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path == "/api/v1/models":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "key": model_key,
                            "display_name": model_key,
                            "type": model_type,
                            "max_context_length": 8192,
                            "loaded_instances": [],
                        }
                    ]
                },
            )
        if request.url.path == "/api/v1/models/load":
            expected_load_payload = {"model": model_key}
            if model_type == "decision":
                expected_load_payload["eval_batch_size"] = 8192
            assert __import__("json").loads(request.content) == expected_load_payload
            return httpx.Response(
                200,
                json={"status": "loaded", "instance_id": f"{model_key}-instance"},
            )
        if request.url.path == endpoint:
            if endpoint == "/v1/chat/completions":
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": "generated"}}]},
                )
            if endpoint == "/v1/systemone":
                return httpx.Response(
                    200,
                    json={"answers": {"candidate": {"type": "choice"}}},
                )
            return httpx.Response(200, json={"data": [{"embedding": [0.1]}]})
        if request.url.path == "/api/v1/models/unload":
            assert __import__("json").loads(request.content) == {
                "instance_id": f"{model_key}-instance"
            }
            return httpx.Response(
                200,
                json={
                    "status": "unloaded",
                    "instance_id": f"{model_key}-instance",
                },
            )
        pytest.fail(f"unexpected request: {request.method} {request.url.path}")

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    asyncio.run(operation(gateway))

    assert requests == [
        ("GET", "/api/v1/models"),
        ("POST", "/api/v1/models/load"),
        ("POST", endpoint),
        ("POST", "/api/v1/models/unload"),
    ]


def test_catalog_only_operations_do_not_load_or_unload() -> None:
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path != "/api/v1/models":
            pytest.fail(f"unexpected lifecycle request: {request.url.path}")
        return httpx.Response(200, json=CATALOG)

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    asyncio.run(gateway.list_models())
    asyncio.run(gateway.model_profile("generation", "llm-key"))

    assert requests == [
        ("GET", "/api/v1/models"),
        ("GET", "/api/v1/models"),
    ]


def test_model_lease_loads_runs_and_unloads_owned_instance() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/api/v1/models":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            **CATALOG["models"][0],
                            "loaded_instances": [],
                        }
                    ]
                },
            )
        if request.url.path == "/api/v1/models/load":
            return httpx.Response(
                200,
                json={"status": "loaded", "instance_id": " owned-instance "},
            )
        if request.url.path == "/api/v1/models/unload":
            assert __import__("json").loads(request.content) == {
                "instance_id": "owned-instance"
            }
            return httpx.Response(
                200,
                json={"status": "unloaded", "instance_id": "owned-instance"},
            )
        pytest.fail(f"unexpected request: {request.url.path}")

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    async def use_lease() -> None:
        async with gateway.model_lease("llm-key") as model:
            assert model.key == "llm-key"
            seen.append("operation")

    asyncio.run(use_lease())

    assert seen == [
        "/api/v1/models",
        "/api/v1/models/load",
        "operation",
        "/api/v1/models/unload",
    ]


def test_model_lease_unloads_owned_instance_when_operation_fails() -> None:
    seen: list[str] = []
    operation_error = RuntimeError("operation failed")

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/api/v1/models":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            **CATALOG["models"][0],
                            "loaded_instances": [],
                        }
                    ]
                },
            )
        if request.url.path == "/api/v1/models/load":
            return httpx.Response(
                200,
                json={"status": "loaded", "instance_id": "owned-instance"},
            )
        if request.url.path == "/api/v1/models/unload":
            return httpx.Response(
                200,
                json={"status": "unloaded", "instance_id": "owned-instance"},
            )
        pytest.fail(f"unexpected request: {request.url.path}")

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    async def use_lease() -> None:
        async with gateway.model_lease("llm-key"):
            raise operation_error

    with pytest.raises(RuntimeError, match="operation failed") as captured:
        asyncio.run(use_lease())

    assert captured.value is operation_error
    assert seen == [
        "/api/v1/models",
        "/api/v1/models/load",
        "/api/v1/models/unload",
    ]


@pytest.mark.parametrize(
    "load_payload",
    [
        {"status": "loaded"},
        {"status": "loaded", "instance_id": ""},
        {"status": "loaded", "instance_id": "   "},
        {"status": "loaded", "instance_id": 123},
    ],
)
def test_model_lease_rejects_missing_instance_id_before_claiming_ownership(
    load_payload: dict[str, object],
) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/api/v1/models":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            **CATALOG["models"][0],
                            "loaded_instances": [],
                        }
                    ]
                },
            )
        if request.url.path == "/api/v1/models/load":
            return httpx.Response(200, json=load_payload)
        pytest.fail(f"unexpected request: {request.url.path}")

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    async def use_lease() -> None:
        async with gateway.model_lease("llm-key"):
            pytest.fail("lease should not yield without an owned instance id")

    with pytest.raises(LMStudioUnavailableError):
        asyncio.run(use_lease())

    assert seen == ["/api/v1/models", "/api/v1/models/load"]


def test_model_lease_does_not_unload_when_loading_fails() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/api/v1/models":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            **CATALOG["models"][0],
                            "loaded_instances": [],
                        }
                    ]
                },
            )
        if request.url.path == "/api/v1/models/load":
            return httpx.Response(500, json={"error": "load failed"})
        pytest.fail(f"unexpected request: {request.url.path}")

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    async def use_lease() -> None:
        async with gateway.model_lease("llm-key"):
            pytest.fail("lease should not yield when loading fails")

    with pytest.raises(LMStudioUnavailableError):
        asyncio.run(use_lease())

    assert seen == ["/api/v1/models", "/api/v1/models/load"]


def test_model_lease_serializes_across_gateway_instances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="Test LLM",
        type="llm",
    )
    first = LMStudioGateway()
    second = LMStudioGateway()
    first_entered = asyncio.Event()
    second_entered = asyncio.Event()
    release_first = asyncio.Event()
    active_leases = 0
    max_active_leases = 0

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del model_key, kwargs
        return {"status": "loaded", "instance_id": "owned-instance"}

    async def unload_model(instance_id: str) -> dict[str, object]:
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(first, "list_models", list_models)
    monkeypatch.setattr(second, "list_models", list_models)
    monkeypatch.setattr(first, "load_model", load_model)
    monkeypatch.setattr(second, "load_model", load_model)
    monkeypatch.setattr(first, "unload_model", unload_model)
    monkeypatch.setattr(second, "unload_model", unload_model)

    async def exercise() -> None:
        nonlocal active_leases, max_active_leases

        async def run_first() -> None:
            nonlocal active_leases, max_active_leases
            async with first.model_lease("llm-key"):
                active_leases += 1
                max_active_leases = max(max_active_leases, active_leases)
                first_entered.set()
                await release_first.wait()
                active_leases -= 1

        async def run_second() -> None:
            nonlocal active_leases, max_active_leases
            await first_entered.wait()
            async with second.model_lease("llm-key"):
                active_leases += 1
                max_active_leases = max(max_active_leases, active_leases)
                second_entered.set()
                active_leases -= 1

        first_task = asyncio.create_task(run_first())
        await asyncio.wait_for(first_entered.wait(), timeout=0.2)
        second_task = asyncio.create_task(run_second())
        await asyncio.sleep(0.05)
        assert not second_entered.is_set()
        release_first.set()
        await asyncio.gather(first_task, second_task)

    asyncio.run(exercise())

    assert second_entered.is_set()
    assert max_active_leases == 1


def test_model_lease_inactive_marker_does_not_block_unrelated_active_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="LLM",
        type="llm",
    )
    gateway = LMStudioGateway()
    stale_marker_ready = asyncio.Event()
    release_stale_marker = asyncio.Event()
    independent_entered = asyncio.Event()

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del kwargs
        return {"status": "loaded", "instance_id": f"{model_key}-owned"}

    async def unload_model(instance_id: str) -> dict[str, object]:
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def child_with_inherited_marker() -> None:
        stale_marker_ready.set()
        await release_stale_marker.wait()
        async with gateway.model_lease("llm-key"):
            independent_entered.set()

    async def exercise() -> None:
        async with gateway.model_lease("llm-key"):
            child = asyncio.create_task(child_with_inherited_marker())
            await stale_marker_ready.wait()

        async with gateway.model_lease("llm-key"):
            release_stale_marker.set()
            await asyncio.sleep(0.05)
            assert independent_entered.is_set() is False

        await asyncio.wait_for(child, timeout=0.2)

    asyncio.run(exercise())
    assert independent_entered.is_set()


def test_model_lease_rejects_same_task_nesting_and_unwinds_outer_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="Test LLM",
        type="llm",
    )
    gateway = LMStudioGateway()
    seen: list[str] = []

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del kwargs
        seen.append(f"load:{model_key}")
        return {"status": "loaded", "instance_id": "owned-instance"}

    async def unload_model(instance_id: str) -> dict[str, object]:
        seen.append(f"unload:{instance_id}")
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def use_lease() -> None:
        async with gateway.model_lease("llm-key"):
            async with gateway.model_lease("llm-key"):
                pytest.fail("same-task nested lease should be rejected")

    with pytest.raises(
        RuntimeError,
        match="already owns an LM Studio model lease in this task",
    ):
        asyncio.run(asyncio.wait_for(use_lease(), timeout=0.2))

    assert seen == ["load:llm-key", "unload:owned-instance"]


def test_model_lease_rejects_child_task_nesting_and_unloads_outer_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="LLM",
        type="llm",
        max_context_length=4096,
        loaded=False,
    )
    gateway = LMStudioGateway()
    seen: list[str] = []

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del kwargs
        seen.append(f"load:{model_key}")
        return {"status": "loaded", "instance_id": "owned-instance"}

    async def unload_model(instance_id: str) -> dict[str, object]:
        seen.append(f"unload:{instance_id}")
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def child_lease() -> None:
        async with gateway.model_lease("llm-key"):
            pytest.fail("inherited nested lease should be rejected")

    async def use_lease() -> None:
        async with gateway.model_lease("llm-key"):
            child = asyncio.create_task(child_lease())
            with pytest.raises(RuntimeError, match="nested leases are not supported"):
                await child

    asyncio.run(asyncio.wait_for(use_lease(), timeout=0.2))

    assert seen == ["load:llm-key", "unload:owned-instance"]


def test_model_lease_allows_inactive_child_marker_during_later_parent_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="LLM",
        type="llm",
    )
    gateway = LMStudioGateway()
    lease_count = 0

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        nonlocal lease_count
        del kwargs
        lease_count += 1
        return {
            "status": "loaded",
            "instance_id": f"{model_key}-{lease_count}",
        }

    async def unload_model(instance_id: str) -> dict[str, object]:
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def child_lease(release: asyncio.Event) -> None:
        await release.wait()
        async with gateway.model_lease("llm-key"):
            pass

    async def exercise() -> None:
        release_child = asyncio.Event()
        async with gateway.model_lease("llm-key"):
            child = asyncio.create_task(child_lease(release_child))

        async with gateway.model_lease("llm-key"):
            release_child.set()
            await asyncio.sleep(0)
        await asyncio.wait_for(child, timeout=0.2)

    asyncio.run(exercise())

    assert lease_count == 3


def test_model_lease_rejects_fresh_task_with_active_inherited_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="LLM",
        type="llm",
    )
    gateway = LMStudioGateway()

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del kwargs
        return {"status": "loaded", "instance_id": f"{model_key}-owned"}

    async def unload_model(instance_id: str) -> dict[str, object]:
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def exercise() -> None:
        async with gateway.model_lease("llm-key"):
            fresh_task = asyncio.create_task(gateway.model_lease("llm-key").__aenter__())
            with pytest.raises(RuntimeError, match="nested leases"):
                await fresh_task

    asyncio.run(asyncio.wait_for(exercise(), timeout=0.2))


def test_model_lease_rejects_fresh_task_advancing_active_leased_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="LLM",
        type="llm",
    )
    gateway = LMStudioGateway()

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del kwargs
        return {"status": "loaded", "instance_id": f"{model_key}-owned"}

    async def unload_model(instance_id: str) -> dict[str, object]:
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def leased_stream():
        async with gateway.model_lease("llm-key"):
            yield "leased"
            async with gateway.model_lease("llm-key"):
                pytest.fail("active stream should not acquire a nested lease")

    async def exercise() -> None:
        stream = leased_stream()
        assert await asyncio.create_task(anext(stream)) == "leased"
        with pytest.raises(RuntimeError, match="nested leases"):
            await asyncio.create_task(anext(stream))

    asyncio.run(asyncio.wait_for(exercise(), timeout=0.2))


def test_model_lease_allows_inactive_grandchild_marker_during_later_parent_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(key="llm-key", display_name="LLM", type="llm")
    gateway = LMStudioGateway()

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del kwargs
        return {"status": "loaded", "instance_id": f"{model_key}-owned"}

    async def unload_model(instance_id: str) -> dict[str, object]:
        return {"status": "unloaded", "instance_id": instance_id}

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def grandchild_lease(release: asyncio.Event) -> None:
        await release.wait()
        async with gateway.model_lease("llm-key"):
            pass

    async def child_task(release: asyncio.Event) -> None:
        child = asyncio.create_task(grandchild_lease(release))
        await asyncio.sleep(0)
        await child

    async def exercise() -> None:
        release = asyncio.Event()
        async with gateway.model_lease("llm-key"):
            child = asyncio.create_task(child_task(release))

        async with gateway.model_lease("llm-key"):
            release.set()
            await asyncio.sleep(0)
        await asyncio.wait_for(child, timeout=0.2)

    asyncio.run(exercise())


def test_model_lease_propagates_unload_failure_without_primary_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="Test LLM",
        type="llm",
    )
    gateway = LMStudioGateway()

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del model_key, kwargs
        return {"status": "loaded", "instance_id": "owned-instance"}

    async def unload_model(instance_id: str) -> dict[str, object]:
        del instance_id
        raise LMStudioUnavailableError("unload failed")

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def use_lease() -> None:
        async with gateway.model_lease("llm-key"):
            pass

    with pytest.raises(LMStudioUnavailableError, match="unload failed"):
        asyncio.run(use_lease())


def test_model_lease_preserves_primary_error_when_unload_also_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LMStudioModel(
        key="llm-key",
        display_name="Test LLM",
        type="llm",
    )
    gateway = LMStudioGateway()
    operation_error = RuntimeError("operation failed")

    async def list_models() -> tuple[LMStudioModel, ...]:
        return (model,)

    async def load_model(model_key: str, **kwargs: object) -> dict[str, object]:
        del model_key, kwargs
        return {"status": "loaded", "instance_id": "owned-instance"}

    async def unload_model(instance_id: str) -> dict[str, object]:
        del instance_id
        raise LMStudioUnavailableError("unload failed")

    monkeypatch.setattr(gateway, "list_models", list_models)
    monkeypatch.setattr(gateway, "load_model", load_model)
    monkeypatch.setattr(gateway, "unload_model", unload_model)

    async def use_lease() -> None:
        async with gateway.model_lease("llm-key"):
            raise operation_error

    with pytest.raises(RuntimeError, match="operation failed") as captured:
        asyncio.run(use_lease())

    assert captured.value is operation_error
    notes = "\n".join(getattr(captured.value, "__notes__", ()))
    assert "unload failed" in notes
    assert "owned-instance" in notes
    assert "llm-key" in notes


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
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path == "/api/v1/models":
            return httpx.Response(200, json=CATALOG)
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
    assert requests == [
        ("GET", "/api/v1/models"),
        ("POST", "/v1/chat/completions"),
    ]
    encoded = base64.b64encode(image).decode("ascii")
    posted = __import__("json").loads(seen[0])
    assert posted["messages"][1]["content"][1]["image_url"]["url"].endswith(
        f";base64,{encoded}"
    )


def test_chat_rejects_empty_output_and_streams_sse_chunks_in_order() -> None:
    def empty_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/models":
            return httpx.Response(200, json=CATALOG)
        assert request.url.path == "/v1/chat/completions"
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
        if request.url.path == "/api/v1/models":
            return httpx.Response(200, json=CATALOG)
        assert request.url.path == "/v1/chat/completions"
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


class _FallbackStreamClient:
    def __init__(self, requests: list[tuple[str, str]], stream_text: str) -> None:
        self.requests = requests
        self.stream_text = stream_text

    async def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        del headers
        path = httpx.URL(url).path
        self.requests.append(("GET", path))
        assert path == "/api/v1/models"
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        **CATALOG["models"][0],
                        "loaded_instances": [],
                    }
                ]
            },
        )

    async def post(
        self,
        url: str,
        *,
        json: object,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        del json, headers
        path = httpx.URL(url).path
        self.requests.append(("POST", path))
        if path == "/api/v1/models/load":
            return httpx.Response(
                200,
                json={"status": "loaded", "instance_id": "stream-instance"},
            )
        if path == "/v1/chat/completions":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                text=self.stream_text,
            )
        if path == "/api/v1/models/unload":
            return httpx.Response(
                200,
                json={"status": "unloaded", "instance_id": "stream-instance"},
            )
        pytest.fail(f"unexpected request: {path}")


def _stream_lifecycle_gateway(
    stream_api: str,
    stream_text: str,
) -> tuple[LMStudioGateway, list[tuple[str, str]]]:
    requests: list[tuple[str, str]] = []
    if stream_api == "fallback":
        return LMStudioGateway(
            client=_FallbackStreamClient(requests, stream_text)
        ), requests

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path == "/api/v1/models":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            **CATALOG["models"][0],
                            "loaded_instances": [],
                        }
                    ]
                },
            )
        if request.url.path == "/api/v1/models/load":
            return httpx.Response(
                200,
                json={"status": "loaded", "instance_id": "stream-instance"},
            )
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                text=stream_text,
            )
        if request.url.path == "/api/v1/models/unload":
            return httpx.Response(
                200,
                json={"status": "unloaded", "instance_id": "stream-instance"},
            )
        pytest.fail(f"unexpected request: {request.url.path}")

    return LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    ), requests


_STREAM_REQUESTS = [
    ("GET", "/api/v1/models"),
    ("POST", "/api/v1/models/load"),
    ("POST", "/v1/chat/completions"),
    ("POST", "/api/v1/models/unload"),
]


@pytest.mark.parametrize("stream_api", ["native", "fallback"])
def test_chat_stream_unloads_only_after_full_consumption(stream_api: str) -> None:
    gateway, requests = _stream_lifecycle_gateway(
        stream_api,
        (
            'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
            "data: [DONE]\n\n"
        ),
    )

    async def consume() -> list[str]:
        return [
            chunk
            async for chunk in gateway.chat_stream(
                "llm-key",
                messages=[{"role": "user", "content": "Say hello"}],
            )
        ]

    assert asyncio.run(consume()) == ["Hello", " world"]
    assert requests == _STREAM_REQUESTS


@pytest.mark.parametrize("stream_api", ["native", "fallback"])
def test_chat_stream_unloads_when_consumer_closes_early(stream_api: str) -> None:
    gateway, requests = _stream_lifecycle_gateway(
        stream_api,
        (
            'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
            "data: [DONE]\n\n"
        ),
    )

    async def consume_one_then_close() -> None:
        stream = gateway.chat_stream(
            "llm-key",
            messages=[{"role": "user", "content": "Say hello"}],
        )
        assert await anext(stream) == "Hello"
        assert requests == _STREAM_REQUESTS[:-1]
        await stream.aclose()
        assert requests == _STREAM_REQUESTS

    asyncio.run(consume_one_then_close())


@pytest.mark.parametrize("stream_api", ["native", "fallback"])
def test_chat_stream_completes_when_fresh_tasks_advance_generator(
    stream_api: str,
) -> None:
    gateway, requests = _stream_lifecycle_gateway(
        stream_api,
        (
            'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
            "data: [DONE]\n\n"
        ),
    )

    async def consume_in_fresh_tasks() -> None:
        stream = gateway.chat_stream(
            "llm-key",
            messages=[{"role": "user", "content": "Say hello"}],
        )
        assert await asyncio.create_task(anext(stream)) == "Hello"
        assert await asyncio.create_task(anext(stream)) == " world"
        with pytest.raises(StopAsyncIteration):
            await asyncio.create_task(anext(stream))

    asyncio.run(consume_in_fresh_tasks())

    assert requests == _STREAM_REQUESTS


@pytest.mark.parametrize("stream_api", ["native", "fallback"])
def test_chat_stream_unloads_when_stream_parsing_fails(stream_api: str) -> None:
    gateway, requests = _stream_lifecycle_gateway(
        stream_api,
        "data: not-json\n\n",
    )

    async def consume() -> None:
        with pytest.raises(StructuredOutputError):
            async for _ in gateway.chat_stream(
                "llm-key",
                messages=[{"role": "user", "content": "Say hello"}],
            ):
                pytest.fail("malformed stream event should not yield")

    asyncio.run(consume())
    assert requests == _STREAM_REQUESTS


def test_embed_posts_batch_and_validates_vectors() -> None:
    seen: list[dict[str, object]] = []
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path == "/api/v1/models":
            return httpx.Response(200, json=CATALOG)
        if request.url.path == "/api/v1/models/load":
            assert __import__("json").loads(request.content) == {
                "model": "embedding-key"
            }
            return httpx.Response(
                200,
                json={"status": "loaded", "instance_id": "embedding-instance"},
            )
        if request.url.path == "/api/v1/models/unload":
            assert __import__("json").loads(request.content) == {
                "instance_id": "embedding-instance"
            }
            return httpx.Response(
                200,
                json={
                    "status": "unloaded",
                    "instance_id": "embedding-instance",
                },
            )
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
    assert requests == [
        ("GET", "/api/v1/models"),
        ("POST", "/api/v1/models/load"),
        ("POST", "/v1/embeddings"),
        ("POST", "/api/v1/models/unload"),
    ]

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


def test_generation_profile_reports_completion_for_llm_without_completion_flag() -> None:
    catalog = {
        "models": [
            {
                "key": "gemma-key",
                "display_name": "Gemma",
                "type": "llm",
                "max_context_length": 8_192,
                "quantization": "Q4_K_M",
                "capabilities": {"vision": False, "trained_for_tool_use": True},
                "loaded_instances": [{"id": "gemma-instance"}],
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, json=catalog)

    gateway = LMStudioGateway(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    profile = asyncio.run(gateway.model_profile("generation", "gemma-key"))
    assert "completion" in profile.capabilities
