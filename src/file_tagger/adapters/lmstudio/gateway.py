from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import json
import logging
import math
import re
import threading
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from contextvars import ContextVar
from contextlib import asynccontextmanager
from types import FrameType
from typing import Any, ClassVar, Literal

import httpx

from ...domain.contracts import ModelProfile
from ...domain.errors import (
    EmbeddingContextRejectedError,
    GenerationContextRejectedError,
    LMStudioAuthenticationError,
    LMStudioTimeoutError,
    LMStudioUnavailableError,
    ModelIncompatibleError,
    ModelMissingError,
    StructuredOutputError,
)
from .models import LMStudioModel
from .urls import DEFAULT_LM_STUDIO_BASE_URL, validate_lmstudio_base_url


ModelRole = Literal["embedding", "decision", "generation"]
DEFAULT_REQUEST_TIMEOUT_SECONDS = 300.0
DEFAULT_LM_STUDIO_IDLE_TIMEOUT_SECONDS = 30.0
DEFAULT_DECISION_EVAL_BATCH_SIZE = 8192
_SAFE_HTTP_DIAGNOSTIC_PATTERN = re.compile(r"^[A-Za-z0-9_.:/-]{1,128}$")
_DECISION_MODEL_NAME_PATTERN = re.compile(
    r"(?:^|[/_.\s-])(decision|decider)(?:$|[/_.\s-])",
    re.IGNORECASE,
)
logger = logging.getLogger(__name__)


def _safe_http_diagnostic_token(value: Any) -> str:
    if not isinstance(value, str):
        return "unknown"
    normalized = value.strip()
    if not _SAFE_HTTP_DIAGNOSTIC_PATTERN.fullmatch(normalized):
        return "redacted"
    return normalized


def _normalize_lmstudio_model_type(model: dict[str, Any]) -> None:
    if model.get("type") != "llm":
        return

    capabilities = model.get("capabilities")
    if isinstance(capabilities, (list, tuple, set, frozenset)):
        capability_names = {
            str(capability).strip().casefold().replace("_", "-")
            for capability in capabilities
            if isinstance(capability, str)
        }
        if capability_names.intersection({"decision", "decider", "systemone"}):
            model["type"] = "decision"
            return

    identifiers = (
        model.get("key"),
        model.get("id"),
        model.get("display_name"),
        model.get("name"),
    )
    if any(
        isinstance(identifier, str)
        and _DECISION_MODEL_NAME_PATTERN.search(identifier)
        for identifier in identifiers
    ):
        model["type"] = "decision"


def _log_decision_http_failure(
    response: httpx.Response,
    status_code: int,
    *,
    question_count: int,
    elapsed_ms: int,
) -> None:
    request_id = _safe_http_diagnostic_token(
        response.headers.get("x-request-id")
    )
    error: Any = None
    try:
        payload = response.json()
        if isinstance(payload, Mapping):
            error = payload.get("error")
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        pass
    error_type = (
        _safe_http_diagnostic_token(error.get("type"))
        if isinstance(error, Mapping)
        else "unknown"
    )
    error_code = (
        _safe_http_diagnostic_token(error.get("code"))
        if isinstance(error, Mapping)
        else "unknown"
    )
    error_param = (
        _safe_http_diagnostic_token(error.get("param"))
        if isinstance(error, Mapping)
        else "unknown"
    )
    logger.error(
        "LM Studio decision HTTP failure: status=%s request_id=%s "
        "error_type=%s error_code=%s error_param=%s body_bytes=%s "
        "question_count=%s elapsed_ms=%s",
        status_code,
        request_id,
        error_type,
        error_code,
        error_param,
        len(response.content),
        question_count,
        elapsed_ms,
    )


class _ModelLeaseState:
    def __init__(self) -> None:
        self.token: object | None = None
        self.ancestry: tuple[FrameType, ...] = ()
        self.owner_task: asyncio.Task[Any] | None = None

    @property
    def active(self) -> bool:
        return self.token is not None

    def begin(
        self,
        token: object,
        ancestry: tuple[FrameType, ...],
    ) -> None:
        self.token = token
        self.ancestry = ancestry
        self.owner_task = asyncio.current_task()

    def end(self, token: object) -> None:
        if self.token is token:
            self.token = None
            self.ancestry = ()
            self.owner_task = None

    def includes(self, ancestry: tuple[FrameType, ...]) -> bool:
        return any(
            active_frame is current_frame
            for active_frame in self.ancestry
            for current_frame in ancestry
        )


class _RoleBatchState:
    def __init__(
        self,
        gateway: LMStudioGateway,
        model: LMStudioModel,
    ) -> None:
        self.gateway = gateway
        self.model = model
        self.token: object | None = None
        self.ancestry: tuple[FrameType, ...] = ()
        self.owner_task: asyncio.Task[Any] | None = None

    @property
    def active(self) -> bool:
        return self.token is not None

    def begin(
        self,
        token: object,
        ancestry: tuple[FrameType, ...],
    ) -> None:
        self.token = token
        self.ancestry = ancestry
        self.owner_task = asyncio.current_task()

    def end(self, token: object) -> None:
        if self.token is token:
            self.token = None
            self.ancestry = ()
            self.owner_task = None

    def includes(self, ancestry: tuple[FrameType, ...]) -> bool:
        return any(
            active_frame is current_frame
            for active_frame in self.ancestry
            for current_frame in ancestry
        )

    def live_for(self, ancestry: tuple[FrameType, ...]) -> bool:
        if not self.active:
            return False
        current_task = asyncio.current_task()
        return (
            current_task is self.owner_task
            or self.includes(ancestry)
            or (
                self.owner_task is not None
                and current_task is not self.owner_task
            )
        )


class _OwnedResidency:
    def __init__(
        self,
        gateway: LMStudioGateway,
        model: LMStudioModel,
        instance_id: str,
        token: object,
        last_used: float,
        generation: int,
    ) -> None:
        self.gateway = gateway
        self.model = model
        self.model_key = model.key
        self.instance_id = instance_id
        self.token = token
        self.last_used = last_used
        self.generation = generation
        self.timer: threading.Timer | None = None
        self.unloading = False
        self.unload_complete: threading.Event | None = None
        self.unload_error: BaseException | None = None


def _profile_digest(
    model: LMStudioModel,
    role: ModelRole,
    dimensions: int | None,
) -> str:
    identity = (
        model.type,
        model.key,
        model.quantization or "",
        model.size_bytes or 0,
        model.format or "",
        model.variant or "",
        dimensions or 0,
        role,
    )
    canonical = json.dumps(identity, ensure_ascii=False, separators=(",", ":"))
    return f"sha256:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"


class LMStudioGateway:
    provider = "lmstudio"
    _model_lease_lock: ClassVar[threading.Lock] = threading.Lock()
    _model_lease_state_lock: ClassVar[threading.Lock] = threading.Lock()
    _active_model_lease: ClassVar[_ModelLeaseState | None] = None
    _owned_residency_lock: ClassVar[threading.Lock] = threading.Lock()
    _owned_residency: ClassVar[_OwnedResidency | None] = None
    _owned_residency_generation: ClassVar[int] = 0
    _model_lease_owner: ClassVar[ContextVar[_ModelLeaseState | None]] = (
        ContextVar("lmstudio_model_lease_owner", default=None)
    )
    _role_batch_owner: ClassVar[ContextVar[_RoleBatchState | None]] = (
        ContextVar("lmstudio_role_batch_owner", default=None)
    )

    def __init__(
        self,
        base_url: str = DEFAULT_LM_STUDIO_BASE_URL,
        api_token: str | None = None,
        *,
        client: Any | None = None,
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        idle_timeout_seconds: float = DEFAULT_LM_STUDIO_IDLE_TIMEOUT_SECONDS,
    ) -> None:
        if timeout_seconds <= 0:
            raise LMStudioTimeoutError("LM Studio request timeout must be positive.")
        if idle_timeout_seconds < 0:
            raise LMStudioTimeoutError(
                "LM Studio idle residency timeout must not be negative."
            )
        normalized_base_url = validate_lmstudio_base_url(base_url)
        self.base_url = (
            normalized_base_url[:-3]
            if normalized_base_url.endswith("/v1")
            else normalized_base_url
        )
        self.timeout_seconds = float(timeout_seconds)
        self.idle_timeout_seconds = float(idle_timeout_seconds)
        self._api_token = (
            api_token.strip()
            if isinstance(api_token, str) and api_token.strip()
            else None
        )
        self._client: Any = (
            client
            if client is not None
            else httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                follow_redirects=False,
            )
        )
        self._closed = False
        self._close_requested = False
        self._close_finishing = False
        self._close_lock = threading.Lock()
        self._close_complete = threading.Event()

    @classmethod
    def _cancel_residency_locked(
        cls,
        residency: _OwnedResidency,
    ) -> bool:
        if cls._owned_residency is not residency:
            return False
        cls._owned_residency = None
        timer = residency.timer
        residency.timer = None
        if timer is not None:
            timer.cancel()
        return True

    @classmethod
    def _remove_residency_for_instance_locked(
        cls,
        instance_id: str,
    ) -> _OwnedResidency | None:
        residency = cls._owned_residency
        if residency is None or residency.instance_id != instance_id:
            return None
        cls._cancel_residency_locked(residency)
        return residency

    @classmethod
    def _begin_owned_unload_locked(
        cls,
        instance_id: str,
    ) -> tuple[_OwnedResidency | None, bool, threading.Event | None]:
        residency = cls._owned_residency
        if residency is None or residency.instance_id != instance_id:
            return None, False, None
        if residency.unloading:
            if residency.unload_complete is None:
                residency.unload_complete = threading.Event()
            return residency, False, residency.unload_complete
        residency.unloading = True
        residency.unload_complete = threading.Event()
        residency.unload_error = None
        timer = residency.timer
        residency.timer = None
        if timer is not None:
            timer.cancel()
        return residency, True, residency.unload_complete

    @classmethod
    def _finish_owned_unload_locked(
        cls,
        residency: _OwnedResidency,
        *,
        success: bool,
    ) -> None:
        residency.unloading = False
        if success:
            residency.unload_error = None
            if cls._owned_residency is residency:
                cls._cancel_residency_locked(residency)
        if residency.unload_complete is not None:
            residency.unload_complete.set()

    async def _unload_owned_instance_immediately(
        self,
        instance_id: str,
    ) -> None:
        with type(self)._owned_residency_lock:
            residency, should_unload, unload_complete = (
                type(self)._begin_owned_unload_locked(instance_id)
            )
        if not should_unload:
            if residency is not None:
                if unload_complete is not None:
                    await asyncio.to_thread(unload_complete.wait)
                if residency.unload_error is not None:
                    raise residency.unload_error
                return
        try:
            await self.unload_model(instance_id)
        except BaseException as exc:
            if residency is not None:
                with type(self)._owned_residency_lock:
                    residency.unload_error = exc
                    type(self)._finish_owned_unload_locked(
                        residency,
                        success=False,
                    )
                    if type(self)._owned_residency is residency:
                        if self.idle_timeout_seconds > 0:
                            self._arm_residency_timer_locked_with_delay(
                                residency,
                                self.idle_timeout_seconds,
                            )
            raise
        if residency is not None:
            with type(self)._owned_residency_lock:
                type(self)._finish_owned_unload_locked(
                    residency,
                    success=True,
                )

    def _schedule_owned_residency(
        self,
        model: LMStudioModel,
        instance_id: str,
    ) -> _OwnedResidency:
        if self.idle_timeout_seconds <= 0:
            return _OwnedResidency(
                gateway=self,
                model=model,
                instance_id=instance_id,
                token=object(),
                last_used=time.monotonic(),
                generation=type(self)._owned_residency_generation,
            )
        last_used = time.monotonic()
        residency = _OwnedResidency(
            gateway=self,
            model=model,
            instance_id=instance_id,
            token=object(),
            last_used=last_used,
            generation=type(self)._owned_residency_generation,
        )
        with type(self)._owned_residency_lock:
            previous = type(self)._owned_residency
            if previous is not None:
                previous_timer = previous.timer
                previous.timer = None
                if previous_timer is not None:
                    previous_timer.cancel()
            type(self)._owned_residency_generation += 1
            residency.generation = type(self)._owned_residency_generation
            type(self)._owned_residency = residency
            residency.token = object()
            self._arm_residency_timer_locked(residency)
        return residency

    def _arm_residency_timer_locked(
        self,
        residency: _OwnedResidency,
    ) -> None:
        timer = threading.Timer(
            self.idle_timeout_seconds,
            self._idle_residency_expired,
            args=(
                residency.token,
                residency.instance_id,
                residency.last_used,
                residency.generation,
            ),
        )
        timer.daemon = True
        residency.timer = timer
        timer.start()

    def _idle_residency_expired(
        self,
        token: object,
        instance_id: str,
        last_used: float,
        generation: int,
    ) -> None:
        with type(self)._owned_residency_lock:
            residency = type(self)._owned_residency
            if (
                residency is None
                or residency.token is not token
                or residency.instance_id != instance_id
                or residency.last_used != last_used
                or residency.generation != generation
            ):
                return
        with type(self)._model_lease_state_lock:
            active = type(self)._active_model_lease
            if active is not None and active.active:
                with type(self)._owned_residency_lock:
                    current = type(self)._owned_residency
                    if (
                        current is residency
                        and current.last_used == last_used
                        and current.token is token
                        and current.generation == generation
                    ):
                        self._arm_residency_timer_locked_with_delay(
                            current,
                            min(0.05, max(self.idle_timeout_seconds, 0.01)),
                        )
                return
        if not type(self)._model_lease_lock.acquire(blocking=False):
            with type(self)._owned_residency_lock:
                current = type(self)._owned_residency
                if (
                    current is residency
                    and current.last_used == last_used
                    and current.token is token
                    and current.generation == generation
                ):
                    self._arm_residency_timer_locked_with_delay(
                        current,
                        min(0.05, max(self.idle_timeout_seconds, 0.01)),
                    )
            return
        try:
            with type(self)._owned_residency_lock:
                current = type(self)._owned_residency
                if (
                    current is None
                    or current.token is not token
                    or current.instance_id != instance_id
                    or current.last_used != last_used
                    or current.generation != generation
                ):
                    return
                elapsed = time.monotonic() - current.last_used
                if elapsed < self.idle_timeout_seconds:
                    remaining = self.idle_timeout_seconds - elapsed
                    self._arm_residency_timer_locked_with_delay(
                        current,
                        remaining,
                    )
                    return
                if current.unloading:
                    self._arm_residency_timer_locked_with_delay(
                        current,
                        min(0.05, max(self.idle_timeout_seconds, 0.01)),
                    )
                    return
                current.unloading = True
                current.unload_complete = threading.Event()
                current.unload_error = None
                timer = current.timer
                current.timer = None
                if timer is not None:
                    timer.cancel()
                gateway = current.gateway
            try:
                gateway._unload_model_synchronously(instance_id)
            except BaseException as exc:
                with type(self)._owned_residency_lock:
                    current = type(self)._owned_residency
                    if current is residency:
                        current.unloading = False
                        current.unload_error = exc
                        if current.unload_complete is not None:
                            current.unload_complete.set()
                        self._arm_residency_timer_locked_with_delay(
                            current,
                            min(0.05, max(self.idle_timeout_seconds, 0.01)),
                        )
            else:
                with type(self)._owned_residency_lock:
                    current = type(self)._owned_residency
                    if current is residency:
                        type(self)._cancel_residency_locked(current)
                        residency.unload_error = None
                        if residency.unload_complete is not None:
                            residency.unload_complete.set()
        finally:
            type(self)._model_lease_lock.release()

    def _arm_residency_timer_locked_with_delay(
        self,
        residency: _OwnedResidency,
        delay: float,
    ) -> None:
        old_timer = residency.timer
        if old_timer is not None:
            old_timer.cancel()
        timer = threading.Timer(
            max(delay, 0.001),
            self._idle_residency_expired,
            args=(
                residency.token,
                residency.instance_id,
                residency.last_used,
                residency.generation,
            ),
        )
        timer.daemon = True
        residency.timer = timer
        timer.start()

    def _unload_model_synchronously(self, instance_id: str) -> dict[str, Any]:
        if not isinstance(instance_id, str) or not instance_id.strip():
            raise ModelMissingError(
                "An LM Studio model instance identifier is required."
            )
        requested_instance_id = instance_id.strip()
        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                follow_redirects=False,
            ) as client:
                response = client.post(
                    self._url("/api/v1/models/unload"),
                    json={"instance_id": requested_instance_id},
                    headers=self._headers(),
                )
        except (
            TimeoutError,
            httpx.TimeoutException,
            httpx.ConnectError,
        ) as exc:
            raise self._translate_transport_error(
                exc,
                operation="LM Studio model unload",
            ) from exc
        except httpx.HTTPError as exc:
            raise LMStudioUnavailableError(
                "LM Studio model unload is unavailable."
            ) from exc

        status_code = getattr(response, "status_code", 200)
        if status_code in (401, 403):
            raise LMStudioAuthenticationError(
                "LM Studio model unload authentication failed."
            )
        if status_code == 404:
            raise LMStudioUnavailableError(
                "LM Studio model unload endpoint is unavailable."
            )
        if status_code is not None and not 200 <= status_code < 300:
            raise LMStudioUnavailableError(
                "LM Studio model unload request failed."
            )
        try:
            payload = response.json()
        except (json.JSONDecodeError, ValueError):
            raise LMStudioUnavailableError(
                "LM Studio returned malformed model unload JSON."
            ) from None
        if not isinstance(payload, dict):
            raise LMStudioUnavailableError(
                "LM Studio returned malformed model unload JSON."
            )
        response_instance_id = payload.get("instance_id")
        if (
            not isinstance(response_instance_id, str)
            or not response_instance_id.strip()
            or response_instance_id.strip() != requested_instance_id
        ):
            raise LMStudioUnavailableError(
                "LM Studio returned an invalid model unload instance."
            )
        if payload.get("status") != "unloaded":
            raise LMStudioUnavailableError(
                "LM Studio did not finish unloading the model."
            )
        return payload

    def _reuse_owned_residency(
        self,
        model_key: str,
    ) -> tuple[LMStudioModel, str] | None:
        with type(self)._owned_residency_lock:
            residency = type(self)._owned_residency
            if (
                residency is None
                or residency.unloading
                or residency.model_key != model_key
            ):
                return None
            timer = residency.timer
            residency.timer = None
            if timer is not None:
                timer.cancel()
            residency.last_used = time.monotonic()
            type(self)._owned_residency_generation += 1
            residency.token = object()
            residency.generation = type(self)._owned_residency_generation
            if self.idle_timeout_seconds > 0:
                self._arm_residency_timer_locked(residency)
            leased_model = residency.model.model_copy(
                update={
                    "loaded_instances": ({"id": residency.instance_id},),
                }
            )
            return leased_model, residency.instance_id

    async def _swap_owned_residency_before_load(
        self,
        requested_model: str,
    ) -> None:
        with type(self)._owned_residency_lock:
            residency = type(self)._owned_residency
            if residency is None or residency.model_key == requested_model:
                return
        await residency.gateway._unload_residency_immediately(residency)

    async def _unload_residency_immediately(
        self,
        residency: _OwnedResidency,
    ) -> None:
        await self._unload_owned_instance_immediately(residency.instance_id)

    async def _flush_owned_residency(self) -> None:
        await self._acquire_model_lease_lock()
        try:
            with type(self)._owned_residency_lock:
                residency = type(self)._owned_residency
                if residency is None:
                    return
            try:
                await residency.gateway._unload_residency_immediately(
                    residency
                )
            except BaseException:
                pass
        finally:
            type(self)._model_lease_lock.release()

    @staticmethod
    def _status_code(exc: BaseException) -> int | None:
        candidates = [exc]
        response = getattr(exc, "response", None)
        if response is not None:
            candidates.append(response)
        for candidate in candidates:
            for attr in ("status_code", "status", "code"):
                value = getattr(candidate, attr, None)
                if isinstance(value, int):
                    return value
                if isinstance(value, str):
                    try:
                        return int(value)
                    except ValueError:
                        continue
        return None

    @classmethod
    def _translate_transport_error(
        cls,
        exc: BaseException,
        *,
        embedding_context: bool = False,
        operation: str = "LM Studio",
    ) -> LMStudioUnavailableError:
        if isinstance(
            exc,
            (
                LMStudioUnavailableError,
                LMStudioTimeoutError,
                LMStudioAuthenticationError,
                EmbeddingContextRejectedError,
            ),
        ):
            return exc
        if isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)):
            return LMStudioTimeoutError(f"{operation} request timed out.")

        status_code = cls._status_code(exc)
        if status_code in (401, 403):
            return LMStudioAuthenticationError(
                f"{operation} authentication failed."
            )
        if status_code in (408, 504):
            return LMStudioTimeoutError(f"{operation} request timed out.")
        if status_code == 404:
            return LMStudioUnavailableError(
                f"{operation} model or endpoint is unavailable."
            )

        if embedding_context:
            message = str(exc).casefold()
            if any(marker in message for marker in (
                "413",
                "context",
                "token",
                "too long",
                "payload",
            )):
                return EmbeddingContextRejectedError(
                    "LM Studio rejected the embedding input for context limits."
                )
        return LMStudioUnavailableError(
            f"{operation} is unavailable."
        )

    def _headers(self) -> dict[str, str] | None:
        if self._api_token is None:
            return None
        return {"Authorization": f"Bearer {self._api_token}"}

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _close_owns_active_lease(self) -> bool:
        ancestry = self._model_lease_ancestry()
        inherited_state = self._model_lease_owner.get()
        with type(self)._model_lease_state_lock:
            active_state = type(self)._active_model_lease
            return (
                inherited_state is not None
                and inherited_state.active
            ) or (
                active_state is not None
                and active_state.active
                and active_state.includes(ancestry)
            )

    def _reject_acquisition_during_close(self) -> None:
        with self._close_lock:
            closing = self._close_requested or self._closed
        if closing and not self._close_owns_active_lease():
            raise LMStudioUnavailableError(
                "LM Studio gateway is closing."
            )

    def _reject_acquisition_after_model_lease_lock(self) -> None:
        try:
            self._reject_acquisition_during_close()
        except BaseException:
            type(self)._model_lease_lock.release()
            raise

    async def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._close_requested = True
            if self._close_owns_active_lease():
                return
            if self._close_finishing:
                close_complete = self._close_complete
            else:
                close_complete = None
                self._close_complete.clear()
                self._close_finishing = True
        if close_complete is not None:
            await asyncio.to_thread(close_complete.wait)
            return

        try:
            await self._flush_owned_residency()
            with type(self)._owned_residency_lock:
                if type(self)._owned_residency is not None:
                    with self._close_lock:
                        self._close_finishing = False
                        self._close_complete.set()
                    return
            close = getattr(
                self._client,
                "aclose",
                getattr(self._client, "close", None),
            )
            if close is not None:
                result = close()
                if hasattr(result, "__await__"):
                    await result
            with self._close_lock:
                self._closed = True
                self._close_requested = False
                self._close_finishing = False
                self._close_complete.set()
        except BaseException:
            with self._close_lock:
                self._close_finishing = False
                self._close_complete.set()
            raise

    async def system_one(
        self,
        model: str,
        *,
        state: Any,
        questions: Mapping[str, Any],
        keep_alive: float | str | None = None,
    ) -> Mapping[str, Any]:
        del keep_alive
        self._validate_model(model)
        payload = {
            "model": model.strip(),
            "state": state,
            "questions": dict(questions),
        }
        async with self.model_lease(model):
            started_at = time.monotonic()
            try:
                response = await self._client.post(
                    self._url("/v1/systemone"),
                    json=payload,
                    headers=self._headers(),
                )
            except (
                TimeoutError,
                asyncio.TimeoutError,
                httpx.TimeoutException,
                httpx.ConnectError,
            ) as exc:
                raise self._translate_transport_error(
                    exc,
                    operation="LM Studio decision",
                ) from exc
            except httpx.HTTPError as exc:
                raise LMStudioUnavailableError(
                    "LM Studio decision is unavailable."
                ) from exc

            status_code = getattr(response, "status_code", 200)
            if status_code is not None and not 200 <= status_code < 300:
                _log_decision_http_failure(
                    response,
                    status_code,
                    question_count=len(questions),
                    elapsed_ms=int((time.monotonic() - started_at) * 1000),
                )
            if status_code in (401, 403):
                raise LMStudioAuthenticationError(
                    "LM Studio decision authentication failed."
                )
            if status_code == 404:
                raise ModelMissingError(
                    f"LM Studio decision model is not installed: {model}."
                )
            if status_code in (408, 504):
                raise LMStudioTimeoutError(
                    "LM Studio decision request timed out "
                    f"with HTTP {status_code}."
                )
            if status_code is not None and not 200 <= status_code < 300:
                raise LMStudioUnavailableError(
                    "LM Studio decision request failed with "
                    f"HTTP {status_code}."
                )

            try:
                payload = response.json()
            except (json.JSONDecodeError, ValueError):
                raise StructuredOutputError(
                    "LM Studio returned malformed System One JSON."
                ) from None
            answers = payload.get("answers") if isinstance(payload, Mapping) else None
            if not isinstance(answers, Mapping):
                raise StructuredOutputError(
                    "LM Studio System One response is missing an answers mapping."
                )
            return answers

    @staticmethod
    def _validate_model(model: str) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ModelMissingError("An LM Studio model key is required.")
        normalized = model.strip().lower()
        if any(marker in normalized for marker in (
            ":cloud",
            "-cloud",
            "cloud:",
            ".cloud",
        )):
            raise ModelIncompatibleError(
                "Cloud-hosted model variants are not supported in LM Studio."
            )

    def _catalog_models(self, payload: Any) -> tuple[LMStudioModel, ...]:
        raw_models: Any
        if isinstance(payload, list):
            raw_models = payload
        elif isinstance(payload, Mapping):
            raw_models = payload.get("models")
            if raw_models is None:
                raw_models = payload.get("data")
        else:
            raw_models = None
        if not isinstance(raw_models, list):
            raise LMStudioUnavailableError(
                "LM Studio returned a malformed model catalog."
            )

        models: list[LMStudioModel] = []
        for raw in raw_models:
            if not isinstance(raw, Mapping):
                continue
            normalized_raw = dict(raw)
            if "key" not in normalized_raw and isinstance(normalized_raw.get("id"), str):
                model_id = normalized_raw["id"].strip()
                if not model_id:
                    continue
                normalized_raw["key"] = model_id
                normalized_raw["display_name"] = (
                    normalized_raw.get("name")
                    or normalized_raw.get("display_name")
                    or model_id
                )
                normalized_raw["type"] = normalized_raw.get("type") or "llm"
                normalized_raw["max_context_length"] = (
                    normalized_raw.get("max_context_length")
                    or normalized_raw.get("context_length")
                    or 32768
                )
                normalized_raw.setdefault("loaded_instances", [{"id": model_id}])
            quantization = normalized_raw.get("quantization")
            if isinstance(quantization, Mapping):
                quantization_name = quantization.get("name")
                if isinstance(quantization_name, str) and quantization_name.strip():
                    normalized_raw["quantization"] = quantization_name.strip()
            capabilities = normalized_raw.get("capabilities")
            if isinstance(capabilities, Mapping):
                normalized_raw["capabilities"] = tuple(
                    str(name)
                    for name, enabled in capabilities.items()
                    if enabled is True or isinstance(enabled, Mapping)
                )
            elif isinstance(capabilities, list):
                normalized_raw["capabilities"] = tuple(
                    str(item)
                    for item in capabilities
                    if isinstance(item, str)
                )
            _normalize_lmstudio_model_type(normalized_raw)
            try:
                models.append(LMStudioModel.model_validate(normalized_raw))
            except Exception:
                continue
        return tuple(models)

    async def load_model(
        self,
        model: str,
        *,
        context_length: int | None = None,
        eval_batch_size: int | None = None,
        flash_attention: bool | None = None,
    ) -> dict[str, Any]:
        self._validate_model(model)
        payload: dict[str, Any] = {"model": model.strip()}
        if context_length is not None:
            payload["context_length"] = context_length
        if eval_batch_size is not None:
            if isinstance(eval_batch_size, bool) or eval_batch_size <= 0:
                raise LMStudioUnavailableError(
                    "LM Studio evaluation batch size must be positive."
                )
            payload["eval_batch_size"] = eval_batch_size
        if flash_attention is not None:
            payload["flash_attention"] = flash_attention

        try:
            response = await self._client.post(
                self._url("/api/v1/models/load"),
                json=payload,
                headers=self._headers(),
            )
        except (
            TimeoutError,
            asyncio.TimeoutError,
            httpx.TimeoutException,
            httpx.ConnectError,
        ) as exc:
            raise self._translate_transport_error(
                exc,
                operation="LM Studio model load",
            ) from exc
        except httpx.HTTPError as exc:
            raise LMStudioUnavailableError(
                "LM Studio model load is unavailable."
            ) from exc

        status_code = getattr(response, "status_code", 200)
        if status_code in (401, 403):
            raise LMStudioAuthenticationError(
                "LM Studio model load authentication failed."
            )
        if status_code == 404:
            raise LMStudioUnavailableError(
                "LM Studio model load endpoint is unavailable."
            )
        if status_code is not None and not 200 <= status_code < 300:
            raise LMStudioUnavailableError(
                "LM Studio model load request failed."
            )
        try:
            payload = response.json()
        except (json.JSONDecodeError, ValueError):
            raise LMStudioUnavailableError(
                "LM Studio returned malformed model load JSON."
            ) from None
        if not isinstance(payload, dict):
            raise LMStudioUnavailableError(
                "LM Studio returned malformed model load JSON."
            )
        if payload.get("status") != "loaded":
            raise LMStudioUnavailableError(
                "LM Studio did not finish loading the model."
            )
        instance_id = payload.get("instance_id")
        if not isinstance(instance_id, str) or not instance_id.strip():
            raise LMStudioUnavailableError(
                "LM Studio returned an invalid model load instance."
            )
        return payload

    @classmethod
    async def _acquire_model_lease_lock(cls) -> None:
        while not cls._model_lease_lock.acquire(blocking=False):
            await asyncio.sleep(0.001)

    @staticmethod
    def _model_lease_ancestry() -> tuple[FrameType, ...]:
        frames: list[FrameType] = []
        frame = inspect.currentframe()
        try:
            while frame is not None:
                module_name = frame.f_globals.get("__name__", "")
                if isinstance(module_name, str) and module_name.startswith("asyncio."):
                    break
                frames.append(frame)
                frame = frame.f_back
            return tuple(frames)
        finally:
            del frame

    @asynccontextmanager
    async def role_batch(
        self,
        model: str,
        *,
        context_length: int | None = None,
        eval_batch_size: int | None = None,
        flash_attention: bool | None = None,
    ) -> AsyncIterator[LMStudioModel]:
        self._validate_model(model)
        requested_model = model.strip()
        ancestry = self._model_lease_ancestry()
        inherited_batch = self._role_batch_owner.get()
        if inherited_batch is not None and inherited_batch.live_for(ancestry):
            if (
                inherited_batch.gateway is self
                and inherited_batch.model.key == requested_model
            ):
                yield inherited_batch.model
                return
            raise RuntimeError(
                "Cannot nest a different LM Studio role batch while "
                "another role batch is active."
            )

        self._reject_acquisition_during_close()
        inherited_state = self._model_lease_owner.get()
        with self._model_lease_state_lock:
            active_state = self._active_model_lease
            nested = (
                inherited_state is not None and inherited_state.active
            ) or (
                active_state is not None
                and active_state.active
                and active_state.includes(ancestry)
            )
            if nested:
                raise RuntimeError(
                    "The caller already owns an LM Studio model lease in this task "
                    "ancestry; enter role_batch before nested operations."
                )

        await self._acquire_model_lease_lock()
        self._reject_acquisition_after_model_lease_lock()
        lease_token = object()
        lease_state = _ModelLeaseState()
        with self._model_lease_state_lock:
            lease_state.begin(lease_token, ancestry)
            self._active_model_lease = lease_state
        owner_token = self._model_lease_owner.set(lease_state)
        owned_instance_id: str | None = None
        primary_error: BaseException | None = None
        batch_token: object | None = None
        batch_state: _RoleBatchState | None = None
        batch_lifetime_token: object | None = None
        try:
            reused = self._reuse_owned_residency(requested_model)
            if reused is not None:
                reused_model, reused_instance_id = reused
                owned_instance_id = reused_instance_id
                batch_state = _RoleBatchState(self, reused_model)
                batch_token = self._role_batch_owner.set(batch_state)
                batch_lifetime_token = object()
                batch_state.begin(batch_lifetime_token, ancestry)
                yield reused_model
                return

            await self._swap_owned_residency_before_load(requested_model)
            selected = next(
                (
                    candidate
                    for candidate in await self.list_models()
                    if candidate.key == requested_model
                ),
                None,
            )
            if selected is None:
                raise ModelMissingError(
                    f"LM Studio model is not installed: {requested_model}."
                )

            leased_model = selected
            if not selected.loaded_instance_ids:
                if selected.type == "decision" and eval_batch_size is None:
                    eval_batch_size = min(
                        DEFAULT_DECISION_EVAL_BATCH_SIZE,
                        selected.max_context_length
                        or DEFAULT_DECISION_EVAL_BATCH_SIZE,
                    )
                payload = await self.load_model(
                    requested_model,
                    context_length=context_length,
                    eval_batch_size=eval_batch_size,
                    flash_attention=flash_attention,
                )
                instance_id = payload.get("instance_id")
                if not isinstance(instance_id, str) or not instance_id.strip():
                    raise LMStudioUnavailableError(
                        "LM Studio returned an invalid model load instance."
                    )
                owned_instance_id = instance_id.strip()
                leased_model = selected.model_copy(
                    update={
                        "loaded_instances": ({"id": owned_instance_id},),
                    }
                )
                if self.idle_timeout_seconds > 0:
                    self._schedule_owned_residency(
                        leased_model,
                        owned_instance_id,
                    )

            batch_state = _RoleBatchState(self, leased_model)
            batch_token = self._role_batch_owner.set(batch_state)
            batch_lifetime_token = object()
            batch_state.begin(batch_lifetime_token, ancestry)
            yield leased_model
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            try:
                if batch_token is not None:
                    self._role_batch_owner.reset(batch_token)
                if batch_state is not None and batch_lifetime_token is not None:
                    batch_state.end(batch_lifetime_token)
                if owned_instance_id is not None:
                    with type(self)._owned_residency_lock:
                        residency = type(self)._owned_residency
                        resident = (
                            residency is not None
                            and residency.instance_id == owned_instance_id
                        )
                    if primary_error is not None or (
                        self.idle_timeout_seconds <= 0
                        or not resident
                    ):
                        await self._unload_owned_instance_immediately(
                            owned_instance_id
                        )
            except BaseException as unload_error:
                if primary_error is None:
                    raise
                primary_error.add_note(
                    "LM Studio unload cleanup failed for model "
                    f"{requested_model!r}, instance {owned_instance_id!r}: "
                    f"{type(unload_error).__name__}: {unload_error}"
                )
            finally:
                with self._model_lease_state_lock:
                    if self._active_model_lease is lease_state:
                        self._active_model_lease = None
                    lease_state.end(lease_token)
                if lease_state.owner_task is asyncio.current_task():
                    self._model_lease_owner.reset(owner_token)
                else:
                    self._model_lease_owner.set(None)
                self._model_lease_lock.release()
                if self._close_requested:
                    await self.close()

    @asynccontextmanager
    async def model_lease(
        self,
        model: str,
        *,
        context_length: int | None = None,
        eval_batch_size: int | None = None,
        flash_attention: bool | None = None,
    ) -> AsyncIterator[LMStudioModel]:
        self._validate_model(model)
        requested_model = model.strip()
        ancestry = self._model_lease_ancestry()
        inherited_batch = self._role_batch_owner.get()
        if (
            inherited_batch is not None
            and inherited_batch.live_for(ancestry)
            and inherited_batch.gateway is self
            and inherited_batch.model.key == requested_model
        ):
            yield inherited_batch.model
            return
        self._reject_acquisition_during_close()
        inherited_state = self._model_lease_owner.get()
        with self._model_lease_state_lock:
            active_state = self._active_model_lease
            nested = (
                inherited_state is not None and inherited_state.active
            ) or (
                active_state is not None
                and active_state.active
                and active_state.includes(ancestry)
            )
        if nested:
            raise RuntimeError(
                "The caller already owns an LM Studio model lease in this task "
                "ancestry, possibly inherited by a child task; "
                "nested leases are not supported."
            )

        await self._acquire_model_lease_lock()
        self._reject_acquisition_after_model_lease_lock()
        lease_token = object()
        lease_state = _ModelLeaseState()
        with self._model_lease_state_lock:
            lease_state.begin(lease_token, ancestry)
            self._active_model_lease = lease_state
        owner_token = self._model_lease_owner.set(lease_state)
        owned_instance_id: str | None = None
        primary_error: BaseException | None = None
        try:
            reused = self._reuse_owned_residency(requested_model)
            if reused is not None:
                reused_model, reused_instance_id = reused
                owned_instance_id = reused_instance_id
                yield reused_model
                return

            await self._swap_owned_residency_before_load(requested_model)
            selected = next(
                (
                    candidate
                    for candidate in await self.list_models()
                    if candidate.key == requested_model
                ),
                None,
            )
            if selected is None:
                raise ModelMissingError(
                    f"LM Studio model is not installed: {requested_model}."
                )

            if selected.loaded_instance_ids:
                yield selected
                return

            if selected.type == "decision" and eval_batch_size is None:
                eval_batch_size = min(
                    DEFAULT_DECISION_EVAL_BATCH_SIZE,
                    selected.max_context_length
                    or DEFAULT_DECISION_EVAL_BATCH_SIZE,
                )
            payload = await self.load_model(
                requested_model,
                context_length=context_length,
                eval_batch_size=eval_batch_size,
                flash_attention=flash_attention,
            )
            instance_id = payload.get("instance_id")
            if not isinstance(instance_id, str) or not instance_id.strip():
                raise LMStudioUnavailableError(
                    "LM Studio returned an invalid model load instance."
                )
            owned_instance_id = instance_id.strip()
            leased_model = selected.model_copy(
                update={
                    "loaded_instances": ({"id": owned_instance_id},),
                }
            )
            if self.idle_timeout_seconds > 0:
                self._schedule_owned_residency(
                    leased_model,
                    owned_instance_id,
                )
            yield leased_model
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            try:
                if owned_instance_id is not None:
                    with type(self)._owned_residency_lock:
                        residency = type(self)._owned_residency
                        resident = (
                            residency is not None
                            and residency.instance_id == owned_instance_id
                        )
                    if primary_error is not None or (
                        self.idle_timeout_seconds <= 0
                        or not resident
                    ):
                        await self._unload_owned_instance_immediately(
                            owned_instance_id
                        )
            except BaseException as unload_error:
                if primary_error is None:
                    raise
                primary_error.add_note(
                    "LM Studio unload cleanup failed for model "
                    f"{requested_model!r}, instance {owned_instance_id!r}: "
                    f"{type(unload_error).__name__}: {unload_error}"
                )
            finally:
                with self._model_lease_state_lock:
                    if self._active_model_lease is lease_state:
                        self._active_model_lease = None
                    lease_state.end(lease_token)
                if lease_state.owner_task is asyncio.current_task():
                    self._model_lease_owner.reset(owner_token)
                else:
                    self._model_lease_owner.set(None)
                self._model_lease_lock.release()
                if self._close_requested:
                    await self.close()

    async def unload_model(self, instance_id: str) -> dict[str, Any]:
        if not isinstance(instance_id, str) or not instance_id.strip():
            raise ModelMissingError(
                "An LM Studio model instance identifier is required."
            )
        requested_instance_id = instance_id.strip()
        payload = {"instance_id": requested_instance_id}

        try:
            response = await self._client.post(
                self._url("/api/v1/models/unload"),
                json=payload,
                headers=self._headers(),
            )
        except (
            TimeoutError,
            asyncio.TimeoutError,
            httpx.TimeoutException,
            httpx.ConnectError,
        ) as exc:
            raise self._translate_transport_error(
                exc,
                operation="LM Studio model unload",
            ) from exc
        except httpx.HTTPError as exc:
            raise LMStudioUnavailableError(
                "LM Studio model unload is unavailable."
            ) from exc

        status_code = getattr(response, "status_code", 200)
        if status_code in (401, 403):
            raise LMStudioAuthenticationError(
                "LM Studio model unload authentication failed."
            )
        if status_code == 404:
            raise LMStudioUnavailableError(
                "LM Studio model unload endpoint is unavailable."
            )
        if status_code is not None and not 200 <= status_code < 300:
            raise LMStudioUnavailableError(
                "LM Studio model unload request failed."
            )
        try:
            payload = response.json()
        except (json.JSONDecodeError, ValueError):
            raise LMStudioUnavailableError(
                "LM Studio returned malformed model unload JSON."
            ) from None
        if not isinstance(payload, dict):
            raise LMStudioUnavailableError(
                "LM Studio returned malformed model unload JSON."
            )
        response_instance_id = payload.get("instance_id")
        if (
            not isinstance(response_instance_id, str)
            or not response_instance_id.strip()
            or response_instance_id.strip() != requested_instance_id
        ):
            raise LMStudioUnavailableError(
                "LM Studio returned an invalid model unload instance."
            )
        return payload

    async def list_models(self) -> tuple[LMStudioModel, ...]:
        try:
            response = await self._client.get(
                self._url("/api/v1/models"),
                headers=self._headers(),
            )
        except (
            ConnectionError,
            TimeoutError,
            asyncio.TimeoutError,
            httpx.TimeoutException,
            httpx.ConnectError,
        ) as exc:
            raise self._translate_transport_error(exc) from exc
        except httpx.HTTPError as exc:
            raise LMStudioUnavailableError(
                "LM Studio is unavailable."
            ) from exc

        status_code = getattr(response, "status_code", 200)
        if status_code in (401, 403):
            raise LMStudioAuthenticationError(
                "LM Studio authentication failed."
            )
        if status_code == 404 or (
            isinstance(status_code, int)
            and 500 <= status_code <= 599
        ):
            try:
                response = await self._client.get(
                    self._url("/v1/models"),
                    headers=self._headers(),
                )
            except (
                ConnectionError,
                TimeoutError,
                asyncio.TimeoutError,
                httpx.TimeoutException,
                httpx.ConnectError,
            ) as exc:
                raise self._translate_transport_error(exc) from exc
            except httpx.HTTPError as exc:
                raise LMStudioUnavailableError(
                    "LM Studio is unavailable."
                ) from exc

            status_code = getattr(response, "status_code", 200)
            if status_code in (401, 403):
                raise LMStudioAuthenticationError(
                    "LM Studio authentication failed."
                )
            if status_code == 404:
                raise LMStudioUnavailableError(
                    "LM Studio model catalog endpoint is unavailable."
                )
            if status_code is not None and not 200 <= status_code < 300:
                raise LMStudioUnavailableError(
                    f"LM Studio model catalog request failed with HTTP {status_code}."
                )
        if status_code is not None and not 200 <= status_code < 300:
            raise LMStudioUnavailableError(
                f"LM Studio model catalog request failed with HTTP {status_code}."
            )
        try:
            payload = response.json()
        except (json.JSONDecodeError, ValueError):
            raise LMStudioUnavailableError(
                "LM Studio returned malformed JSON."
            ) from None
        return self._catalog_models(payload)

    async def model_profile(
        self,
        role: ModelRole,
        model: str,
    ) -> ModelProfile:
        self._validate_model(model)
        if role not in ("embedding", "decision", "generation"):
            raise ModelIncompatibleError(
                f"Unsupported LM Studio role: {role}."
            )

        models = await self.list_models()
        selected = next(
            (item for item in models if item.key == model.strip()),
            None,
        )
        if selected is None:
            raise ModelMissingError(
                f"LM Studio model is not installed: {model}."
            )
        required_type = {
            "embedding": "embedding",
            "decision": "decision",
            "generation": "llm",
        }[role]
        if selected.type != required_type:
            raise ModelIncompatibleError(
                f"LM Studio model {model} lacks the required {role} capability."
            )

        context_length = selected.max_context_length
        if context_length is None or context_length <= 0:
            raise ModelIncompatibleError(
                f"LM Studio model {model} reports no usable context length."
            )

        dimensions = selected.dimensions if role == "embedding" else None
        capabilities = selected.capabilities
        if role == "generation":
            # LM Studio reports chat models as type "llm" without a "completion"
            # flag; the type check above is the real completion signal.
            capabilities = tuple(dict.fromkeys(("completion", *capabilities)))
        return ModelProfile(
            role=role,
            model=selected.key,
            digest=_profile_digest(selected, role, dimensions),
            context_length=context_length,
            dimensions=dimensions,
            capabilities=capabilities,
        )

    @staticmethod
    def _normalize_messages(
        messages: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            content = message.get("content")
            if not isinstance(role, str):
                continue
            images = message.get("images")
            mime_type = message.get("image_mime_type")
            if isinstance(images, (tuple, list)):
                parts: list[dict[str, Any]] = []
                if content is not None:
                    parts.append({"type": "text", "text": str(content)})
                for image in images:
                    if isinstance(image, (bytes, bytearray, memoryview)):
                        encoded = base64.b64encode(bytes(image)).decode("ascii")
                        mime = (
                            mime_type
                            if isinstance(mime_type, str) and mime_type.strip()
                            else "application/octet-stream"
                        )
                        url = f"data:{mime};base64,{encoded}"
                    elif isinstance(image, str):
                        url = image
                    else:
                        continue
                    parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": url},
                        }
                    )
                normalized.append({"role": role, "content": parts})
            else:
                normalized.append({"role": role, "content": content})
        return normalized

    async def chat(
        self,
        model: str,
        *,
        messages: Sequence[Mapping[str, Any]],
        schema: Mapping[str, Any] | None = None,
        keep_alive: float | str | None = None,
    ) -> str:
        del keep_alive
        self._validate_model(model)
        payload: dict[str, Any] = {
            "model": model.strip(),
            "messages": self._normalize_messages(messages),
            "stream": False,
        }
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "file_tagger_schema",
                    "strict": True,
                    "schema": dict(schema),
                },
            }

        async with self.model_lease(model):
            try:
                response = await self._client.post(
                    self._url("/v1/chat/completions"),
                    json=payload,
                    headers=self._headers(),
                )
            except (
                TimeoutError,
                asyncio.TimeoutError,
                httpx.TimeoutException,
                httpx.ConnectError,
            ) as exc:
                raise self._translate_transport_error(
                    exc,
                    operation="LM Studio chat",
                ) from exc
            except httpx.HTTPError as exc:
                raise LMStudioUnavailableError(
                    "LM Studio chat is unavailable."
                ) from exc

            status_code = getattr(response, "status_code", 200)
            if status_code in (401, 403):
                raise LMStudioAuthenticationError(
                    "LM Studio chat authentication failed."
                )
            if status_code == 404:
                raise ModelMissingError(
                    f"LM Studio model is not installed: {model}."
                )
            if status_code == 413:
                raise GenerationContextRejectedError(
                    "LM Studio chat input exceeded the model context."
                )
            if status_code is not None and not 200 <= status_code < 300:
                raise LMStudioUnavailableError(
                    "LM Studio chat request failed."
                )

            try:
                payload = response.json()
            except (json.JSONDecodeError, ValueError):
                raise StructuredOutputError(
                    "LM Studio returned malformed chat JSON."
                ) from None
            choices = payload.get("choices") if isinstance(payload, Mapping) else None
            if not isinstance(choices, list) or not choices:
                raise StructuredOutputError(
                    "LM Studio returned an empty chat response."
                )
            message = (
                choices[0].get("message")
                if isinstance(choices[0], Mapping)
                else None
            )
            content = message.get("content") if isinstance(message, Mapping) else None
            if not isinstance(content, str) or not content.strip():
                raise StructuredOutputError(
                    "LM Studio returned an empty chat response."
                )
            return content

    async def chat_stream(
        self,
        model: str,
        *,
        messages: Sequence[Mapping[str, Any]],
        schema: Mapping[str, Any] | None = None,
        keep_alive: float | str | None = None,
    ) -> AsyncIterator[str]:
        del keep_alive
        self._validate_model(model)
        payload: dict[str, Any] = {
            "model": model.strip(),
            "messages": self._normalize_messages(messages),
            "stream": True,
        }
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "file_tagger_schema",
                    "strict": True,
                    "schema": dict(schema),
                },
            }

        async with self.model_lease(model):
            stream = getattr(self._client, "stream", None)
            if callable(stream):
                try:
                    async with stream(
                        "POST",
                        self._url("/v1/chat/completions"),
                        json=payload,
                        headers=self._headers(),
                    ) as response:
                        status_code = getattr(response, "status_code", 200)
                        if status_code in (401, 403):
                            raise LMStudioAuthenticationError(
                                "LM Studio chat authentication failed."
                            )
                        if status_code == 404:
                            raise ModelMissingError(
                                f"LM Studio model is not installed: {model}."
                            )
                        if status_code is not None and not 200 <= status_code < 300:
                            raise LMStudioUnavailableError(
                                "LM Studio streaming chat request failed."
                            )
                        async for line in response.aiter_lines():
                            if not isinstance(line, str):
                                continue
                            line = line.strip()
                            if not line.startswith("data:"):
                                continue
                            data = line[5:].strip()
                            if not data or data == "[DONE]":
                                continue
                            try:
                                event = json.loads(data)
                            except json.JSONDecodeError:
                                raise StructuredOutputError(
                                    "LM Studio returned malformed streaming "
                                    "chat JSON."
                                ) from None
                            choices = (
                                event.get("choices")
                                if isinstance(event, Mapping)
                                else None
                            )
                            if not isinstance(choices, list):
                                continue
                            for choice in choices:
                                if not isinstance(choice, Mapping):
                                    continue
                                delta = choice.get("delta")
                                content = (
                                    delta.get("content")
                                    if isinstance(delta, Mapping)
                                    else None
                                )
                                if isinstance(content, str) and content:
                                    yield content
                except (
                    LMStudioUnavailableError,
                    LMStudioTimeoutError,
                    LMStudioAuthenticationError,
                    ModelMissingError,
                    StructuredOutputError,
                ):
                    raise
                except (
                    TimeoutError,
                    asyncio.TimeoutError,
                    httpx.TimeoutException,
                ) as exc:
                    raise LMStudioTimeoutError(
                        "LM Studio streaming chat request timed out."
                    ) from exc
                return

            try:
                response = await self._client.post(
                    self._url("/v1/chat/completions"),
                    json=payload,
                    headers=self._headers(),
                )
            except (
                TimeoutError,
                asyncio.TimeoutError,
                httpx.TimeoutException,
            ) as exc:
                raise LMStudioTimeoutError(
                    "LM Studio streaming chat request timed out."
                ) from exc
            status_code = getattr(response, "status_code", 200)
            if status_code in (401, 403):
                raise LMStudioAuthenticationError(
                    "LM Studio chat authentication failed."
                )
            if status_code == 404:
                raise ModelMissingError(
                    f"LM Studio model is not installed: {model}."
                )
            text = getattr(response, "text", "")
            for line in str(text).splitlines():
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    raise StructuredOutputError(
                        "LM Studio returned malformed streaming chat JSON."
                    ) from None
                choices = (
                    event.get("choices")
                    if isinstance(event, Mapping)
                    else None
                )
                if not isinstance(choices, list):
                    continue
                for choice in choices:
                    if not isinstance(choice, Mapping):
                        continue
                    delta = choice.get("delta")
                    content = (
                        delta.get("content")
                        if isinstance(delta, Mapping)
                        else None
                    )
                    if isinstance(content, str) and content:
                        yield content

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
                "LM Studio embeddings must never request input truncation."
            )
        self._validate_model(model)
        if dimensions is not None and (
            not isinstance(dimensions, int) or dimensions <= 0
        ):
            raise EmbeddingContextRejectedError(
                "LM Studio embedding dimensions must be positive."
            )

        input_value: str | list[str] = (
            text
            if isinstance(text, str)
            else [str(item) for item in text]
        )
        payload: dict[str, Any] = {
            "model": model.strip(),
            "input": input_value,
        }
        if dimensions is not None:
            payload["dimensions"] = dimensions

        async with self.model_lease(model):
            try:
                response = await self._client.post(
                    self._url("/v1/embeddings"),
                    json=payload,
                    headers=self._headers(),
                )
            except (
                TimeoutError,
                asyncio.TimeoutError,
                httpx.TimeoutException,
                httpx.ConnectError,
            ) as exc:
                raise self._translate_transport_error(
                    exc,
                    embedding_context=True,
                    operation="LM Studio embedding",
                ) from exc
            except httpx.HTTPError as exc:
                raise LMStudioUnavailableError(
                    "LM Studio embedding is unavailable."
                ) from exc

            status_code = getattr(response, "status_code", 200)
            if status_code in (401, 403):
                raise LMStudioAuthenticationError(
                    "LM Studio embedding authentication failed."
                )
            if status_code == 404:
                raise ModelMissingError(
                    f"LM Studio embedding model is not installed: {model}."
                )
            if status_code == 413:
                raise EmbeddingContextRejectedError(
                    "LM Studio embedding input exceeded the model context."
                )
            if status_code is not None and not 200 <= status_code < 300:
                raise LMStudioUnavailableError(
                    "LM Studio embedding request failed."
                )

            try:
                payload = response.json()
            except (json.JSONDecodeError, ValueError):
                raise LMStudioUnavailableError(
                    "LM Studio returned malformed embedding JSON."
                ) from None
            data = payload.get("data") if isinstance(payload, Mapping) else None
            if not isinstance(data, list) or not data:
                raise LMStudioUnavailableError(
                    "LM Studio returned a malformed embedding response."
                )

            vectors: list[tuple[float, ...]] = []
            for item in data:
                if not isinstance(item, Mapping):
                    raise LMStudioUnavailableError(
                        "LM Studio returned a malformed embedding response."
                    )
                vector = item.get("embedding")
                if not isinstance(vector, list):
                    raise LMStudioUnavailableError(
                        "LM Studio returned a malformed embedding response."
                    )
                values: list[float] = []
                for value in vector:
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise StructuredOutputError(
                            "LM Studio returned a non-numeric embedding vector."
                        )
                    numeric = float(value)
                    if not math.isfinite(numeric):
                        raise StructuredOutputError(
                            "LM Studio returned a non-finite embedding vector."
                        )
                    values.append(numeric)
                if dimensions is not None and len(values) != dimensions:
                    raise LMStudioUnavailableError(
                        "LM Studio embedding dimensions do not match the requested profile."
                    )
                vectors.append(tuple(values))

            expected_count = 1 if isinstance(text, str) else len(text)
            if len(vectors) != expected_count:
                raise LMStudioUnavailableError(
                    "LM Studio returned one malformed embedding batch."
                )
            return tuple(vectors)
