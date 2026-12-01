from time import perf_counter
from typing import Any
from collections import OrderedDict
from collections.abc import Callable
from time import monotonic
from threading import RLock

from pydantic import BaseModel, ConfigDict, Field

from ..domain.contracts import ModelProfile
from ..domain.errors import FileTaggerError


class BenchmarkResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: str
    model: str
    elapsed_ms: float = Field(ge=0)
    success: bool
    slow: bool = False
    detail: str | None = None
    provider_generation: int = 0
    selections_generation: int = 0
    digest: str | None = None
    dimensions: int | None = None
    recorded_at: float | None = None


class ReadinessReuseCache:
    """Bounded in-memory reuse for successful LM Studio readiness probes."""

    def __init__(
        self,
        *,
        ttl_seconds: float = 300.0,
        max_entries: int = 6,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self.max_entries = max(1, int(max_entries))
        self._clock = clock or monotonic
        self._lock = RLock()
        self._records: OrderedDict[
            tuple[str, str, str, int, int],
            BenchmarkResult,
        ] = OrderedDict()

    def __len__(self) -> int:
        self._purge_expired()
        with self._lock:
            return len(self._records)

    def _purge_expired(self, *, now: float | None = None) -> None:
        if now is None:
            now = self._clock()
        with self._lock:
            records_snapshot = tuple(self._records.items())
            expired = [
                key
                for key, record in records_snapshot
                if record.recorded_at is None
                or now - record.recorded_at >= self.ttl_seconds
            ]
            for key in expired:
                self._records.pop(key, None)

    @staticmethod
    def _key(
        role: str,
        model: str,
        digest: str,
        provider_generation: int,
        selections_generation: int,
    ) -> tuple[str, str, str, int, int]:
        return (
            role,
            model,
            digest,
            provider_generation,
            selections_generation,
        )

    def lookup(
        self,
        role: str,
        *,
        model: str,
        digest: str,
        provider_generation: int = 0,
        selections_generation: int = 0,
    ) -> BenchmarkResult | None:
        now = self._clock()
        key = self._key(
            role,
            model,
            digest,
            provider_generation,
            selections_generation,
        )
        with self._lock:
            self._purge_expired(now=now)
            record = self._records.get(key)
            if record is None or not record.success:
                return None
            self._records.move_to_end(key)
            return record

    def lookup_by_model(
        self,
        role: str,
        *,
        model: str,
        provider_generation: int = 0,
        selections_generation: int = 0,
    ) -> BenchmarkResult | None:
        now = self._clock()
        with self._lock:
            self._purge_expired(now=now)
            for key in reversed(tuple(self._records)):
                record = self._records[key]
                if (
                    key[0] == role
                    and key[1] == model
                    and key[3] == provider_generation
                    and key[4] == selections_generation
                    and record.success
                ):
                    self._records.move_to_end(key)
                    return record
            return None

    def discard(
        self,
        role: str,
        *,
        model: str,
        digest: str,
        provider_generation: int = 0,
        selections_generation: int = 0,
    ) -> None:
        key = self._key(
            role,
            model,
            digest,
            provider_generation,
            selections_generation,
        )
        with self._lock:
            self._records.pop(key, None)

    def publish(
        self,
        role: str | BenchmarkResult,
        *,
        model: str | None = None,
        digest: str | None = None,
        success: bool = True,
        elapsed_ms: float = 0.0,
        slow: bool = False,
        detail: str | None = None,
        provider_generation: int = 0,
        selections_generation: int = 0,
        dimensions: int | None = None,
    ) -> BenchmarkResult:
        if isinstance(role, BenchmarkResult):
            updates: dict[str, Any] = {
                "provider_generation": provider_generation,
                "selections_generation": selections_generation,
                "recorded_at": self._clock(),
            }
            if digest is not None:
                updates["digest"] = digest
            if dimensions is not None:
                updates["dimensions"] = dimensions
            record = role.model_copy(update=updates)
        else:
            recorded_at = self._clock()
            record = BenchmarkResult(
                role=role,
                model=model or "",
                elapsed_ms=elapsed_ms,
                success=success,
                slow=slow,
                detail=detail,
                provider_generation=provider_generation,
                selections_generation=selections_generation,
                digest=digest,
                dimensions=dimensions,
                recorded_at=recorded_at,
            )
        key = self._key(
            record.role,
            record.model,
            record.digest or "",
            record.provider_generation,
            record.selections_generation,
        )
        with self._lock:
            if not record.success:
                self._records.pop(key, None)
                return record
            self._records[key] = record
            self._records.move_to_end(key)
            while len(self._records) > self.max_entries:
                self._records.popitem(last=False)
            return record

    def invalidate(
        self,
        *,
        provider_generation: int | None = None,
        selections_generation: int | None = None,
    ) -> None:
        with self._lock:
            if provider_generation is None and selections_generation is None:
                self._records.clear()
                return
            keys = [
                key
                for key in self._records
                if (
                    provider_generation is not None
                    and key[3] != provider_generation
                )
                or (
                    selections_generation is not None
                    and key[4] != selections_generation
                )
            ]
            for key in keys:
                del self._records[key]


async def run_model_benchmark(
    gateway: Any,
    profile: ModelProfile,
    *,
    slow_threshold_ms: float = 10_000,
    reuse_cache: ReadinessReuseCache | None = None,
    provider_generation: int = 0,
    selections_generation: int = 0,
) -> BenchmarkResult:
    if reuse_cache is not None:
        reusable = reuse_cache.lookup(
            profile.role,
            model=profile.model,
            digest=profile.digest,
            provider_generation=provider_generation,
            selections_generation=selections_generation,
        )
        if reusable is not None:
            return reusable
    started = perf_counter()
    try:
        if profile.role == "embedding":
            await gateway.embed(
                profile.model,
                "File Tagger LM Studio readiness probe.",
                dimensions=profile.dimensions,
            )
        elif profile.role == "decision":
            await gateway.system_one(
                profile.model,
                state={"title": "LM Studio readiness probe"},
                questions={
                    "ready": {
                        "type": "choice",
                        "instructions": "Decide whether the local decision model is ready.",
                        "criteria": {
                            "yes": "The native System One endpoint is available.",
                            "no": "The native System One endpoint is unavailable.",
                        },
                        "selected_choice": "yes",
                    }
                },
            )
        else:
            await gateway.chat(
                profile.model,
                messages=[
                    {
                        "role": "user",
                        "content": "Reply with a short JSON readiness result.",
                    }
                ],
                schema={
                    "type": "object",
                    "properties": {"ready": {"type": "boolean"}},
                    "required": ["ready"],
                },
            )
    except (ConnectionError, TimeoutError, FileTaggerError) as exc:
        elapsed_ms = (perf_counter() - started) * 1_000
        return BenchmarkResult(
            role=profile.role,
            model=profile.model,
            elapsed_ms=elapsed_ms,
            success=False,
            detail=f"{exc.__class__.__name__}: readiness probe failed",
        )
    except (AttributeError, NotImplementedError) as exc:
        elapsed_ms = (perf_counter() - started) * 1_000
        return BenchmarkResult(
            role=profile.role,
            model=profile.model,
            elapsed_ms=elapsed_ms,
            success=False,
            detail=f"{exc.__class__.__name__}: readiness probe unavailable",
        )

    elapsed_ms = (perf_counter() - started) * 1_000
    return BenchmarkResult(
        role=profile.role,
        model=profile.model,
        elapsed_ms=elapsed_ms,
        success=True,
        slow=elapsed_ms >= slow_threshold_ms,
    )
