import asyncio
from contextlib import asynccontextmanager
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import logging
from pathlib import Path
from concurrent.futures import Future
import sqlite3
import sys
import threading
from threading import Event
from types import SimpleNamespace
from typing import Any

from sqlalchemy import select, text
import pytest

from file_tagger.domain.contracts import (
    HardwareReport,
    LMStudioReadiness,
    ModelProfile,
    OpenRouterReadiness,
)
from file_tagger.extraction.docling_adapter import ExtractedDocument, ExtractedPage
from file_tagger.indexing.repository import IndexingRepository
from file_tagger.indexing.service import IndexingService
from file_tagger.infrastructure.database import (
    create_session_factory,
    upgrade_database,
)
from file_tagger.modern_context import (
    ModernIndexingUnavailable,
    ModernSearchUnavailable,
    ModernRuntime,
    ReadinessSnapshot,
    _FreshGeminiEmbeddingGateway,
    _FreshGeminiGateway,
    _FreshLMStudioGateway,
    initialize_modern_runtime,
)
from file_tagger.persistence.models import File, FileTag, Tag
from file_tagger.ollama.readiness import ReadinessReport, RequiredModels
from file_tagger.domain.readiness import LocalModelChoice
from file_tagger.domain.contracts import OllamaReadiness
from file_tagger.lmstudio.benchmarks import ReadinessReuseCache


def _create_legacy_database(path: Path) -> None:
    with sqlite3.connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE files (id INTEGER PRIMARY KEY, path VARCHAR UNIQUE);
            CREATE TABLE tags (
                id INTEGER PRIMARY KEY,
                name VARCHAR UNIQUE,
                color VARCHAR
            );
            CREATE TABLE file_tags (file_id INTEGER, tag_id INTEGER);
            """
        )
        connection.execute("INSERT INTO files VALUES (1, ?)", (r"C:\library\a.pdf",))
        connection.execute("INSERT INTO tags VALUES (1, 'research', '#123456')")
        connection.execute("INSERT INTO file_tags VALUES (1, 1)")


def _paths(tmp_path: Path, monkeypatch: Any):
    from file_tagger.infrastructure.app_paths import AppPaths

    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(tmp_path / "modern"))
    discovered = AppPaths.discover()
    return replace(
        discovered,
        legacy_database=tmp_path / "file_tags.db",
        legacy_chroma=tmp_path / ".chroma",
    )


def _manager_class(monkeypatch):
    from types import ModuleType

    vector_search = ModuleType("file_tagger.vector_search")
    vector_search.VectorSearch = object
    content_extractor = ModuleType("file_tagger.vector_search.content_extractor")
    content_extractor.ContentExtractor = object
    monkeypatch.setitem(sys.modules, "file_tagger.vector_search", vector_search)
    monkeypatch.setitem(
        sys.modules,
        "file_tagger.vector_search.content_extractor",
        content_extractor,
    )
    sys.modules.pop("file_tagger.file_tag_manager", None)
    from file_tagger.file_tag_manager import FileTagManager

    return FileTagManager


@pytest.fixture(autouse=True)
def _clear_legacy_ui_module_cache():
    yield
    sys.modules.pop("file_tagger.file_tag_manager", None)
    sys.modules.pop("file_tagger.tag_suggestion", None)
    package = sys.modules.get("file_tagger")
    if package is not None:
        for name in ("file_tag_manager", "tag_suggestion"):
            if hasattr(package, name):
                delattr(package, name)


class ReloadableConfig:
    def __init__(self, paths) -> None:
        self.paths = paths
        self.reloads = 0

    def reload_after_migration(self) -> None:
        self.reloads += 1


class ProviderConfig:
    def __init__(
        self,
        paths,
        *,
        provider="lmstudio",
        api_key=None,
        openrouter_api_key=None,
        lmstudio_base_url="http://127.0.0.1:1234",
        lmstudio_api_token=None,
    ) -> None:
        self.paths = paths
        self.provider = provider
        self.api_key = api_key
        self.openrouter_api_key = openrouter_api_key
        self.lmstudio_base_url = lmstudio_base_url
        self.lmstudio_api_token = lmstudio_api_token
        self.lmstudio_models: dict[str, str | None] = {}

    def reload_after_migration(self) -> None:
        return None

    def get_ai_provider(self) -> str:
        return self.provider

    def set_ai_provider(self, provider: str) -> bool:
        if provider not in ("lmstudio", "gemini", "openrouter"):
            return False
        self.provider = provider
        return True

    def get_lmstudio_base_url(self) -> str:
        return self.lmstudio_base_url

    def set_lmstudio_base_url(self, base_url: str) -> None:
        self.lmstudio_base_url = base_url

    def get_lmstudio_api_token(self) -> str | None:
        return self.lmstudio_api_token

    def set_lmstudio_api_token(self, api_token: str | None) -> None:
        self.lmstudio_api_token = api_token

    def get_lmstudio_models(self) -> dict[str, str | None]:
        return dict(self.lmstudio_models)

    def set_lmstudio_models(self, models: dict[str, str | None]) -> None:
        self.lmstudio_models = dict(models)

    def get_gemini_api_key(self) -> str | None:
        return self.api_key

    def set_gemini_api_key(self, api_key: str) -> None:
        self.api_key = api_key.strip()

    def clear_gemini_api_key(self) -> None:
        self.api_key = None

    def get_openrouter_api_key(self) -> str | None:
        return self.openrouter_api_key

    def set_openrouter_api_key(self, api_key: str) -> None:
        self.openrouter_api_key = api_key.strip()

    def clear_openrouter_api_key(self) -> None:
        self.openrouter_api_key = None


def test_modern_runtime_wait_for_readiness_returns_published_report(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    runtime = ModernRuntime(paths, None)
    report = ReadinessReport(ready=False, provider="gemini")
    runtime.readiness = report

    class ActiveThread:
        def is_alive(self) -> bool:
            return True

        def join(self, timeout: float) -> None:
            del timeout

    runtime._readiness_thread = ActiveThread()  # type: ignore[assignment]

    assert runtime.wait_for_readiness(timeout_seconds=0.01) is report


def test_modern_runtime_publishes_generation_qualified_readiness_snapshot(
    tmp_path, monkeypatch
) -> None:
    del monkeypatch
    paths = _paths(tmp_path, pytest.MonkeyPatch())
    runtime = ModernRuntime(paths, None, password="password")
    report = ReadinessReport(ready=True, provider="lmstudio")

    async def fake_check(_gateway, _selections):
        return report

    runtime._check_readiness = fake_check
    completion = Future()
    with runtime._lock:
        runtime._readiness_generation = 1
    runtime._initialize_readiness(
        1,
        runtime.provider_generation,
        completion,
        None,
    )

    snapshot = runtime.readiness_snapshot
    assert isinstance(snapshot, ReadinessSnapshot)
    assert snapshot.report is report
    assert snapshot.provider == "lmstudio"
    assert snapshot.provider_generation == runtime.provider_generation
    assert snapshot.selection_generation == runtime.lmstudio_selections_generation

    with pytest.raises(FrozenInstanceError):
        snapshot.provider = "gemini"  # type: ignore[misc]


def test_modern_runtime_snapshot_is_invalidated_by_provider_change(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(paths, provider="lmstudio")
    runtime = ModernRuntime(paths, None, config=config, password="password")
    report = ReadinessReport(ready=True, provider="lmstudio")

    with runtime._lock:
        runtime._readiness_snapshot = ReadinessSnapshot(
            report=report,
            provider="lmstudio",
            provider_generation=runtime._provider_generation,
            selection_generation=runtime._lmstudio_selections_generation,
        )

    runtime.start_readiness = lambda on_complete=None: Future()
    provider_generation = runtime.provider_generation
    runtime.apply_provider("gemini")

    assert runtime.provider_generation == provider_generation + 1
    assert runtime.readiness_snapshot is None


def test_modern_runtime_snapshot_is_invalidated_by_lmstudio_selection_change(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(paths, provider="lmstudio")
    runtime = ModernRuntime(paths, None, config=config, password="password")
    report = ReadinessReport(ready=True, provider="lmstudio")

    with runtime._lock:
        runtime._readiness_snapshot = ReadinessSnapshot(
            report=report,
            provider="lmstudio",
            provider_generation=runtime._provider_generation,
            selection_generation=runtime._lmstudio_selections_generation,
        )

    provider_generation = runtime.provider_generation
    selection_generation = runtime.lmstudio_selections_generation
    runtime.apply_model_selections(
        {
            "generation": "generation-b",
            "decision": "decision-b",
            "embedding": "embedding-b",
        }
    )

    assert runtime.provider_generation == provider_generation + 1
    assert runtime.lmstudio_selections_generation == selection_generation + 1
    assert runtime.readiness_snapshot is None


def test_modern_runtime_deduplicates_retired_gateway_close_and_invalidates_snapshot(
    tmp_path, monkeypatch
) -> None:
    del monkeypatch
    paths = _paths(tmp_path, pytest.MonkeyPatch())
    runtime = ModernRuntime(paths, None, password="password")
    close_calls: list[str] = []

    class FakeGateway:
        async def close(self) -> None:
            assert runtime.readiness_snapshot is None
            close_calls.append("closed")

    gateway = FakeGateway()
    report = ReadinessReport(ready=True, provider="lmstudio")
    with runtime._lock:
        runtime._readiness_snapshot = ReadinessSnapshot(
            report=report,
            provider="lmstudio",
            provider_generation=runtime._provider_generation,
            selection_generation=runtime._lmstudio_selections_generation,
        )
        runtime._readiness_snapshot = None
        runtime._candidate_gateway = gateway
        runtime._decision_gateway = gateway
        runtime._generation_gateway = gateway
        runtime._embedding_gateway = gateway

    runtime._close_retired_gateways(
        [
            gateway,
            gateway,
            gateway,
            gateway,
        ]
    )

    assert close_calls == ["closed"]


def test_provider_switch_closes_each_retired_gateway_before_readiness(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(paths, provider="lmstudio")
    runtime = ModernRuntime(paths, None, config=config, password="password")
    close_events: list[str] = []
    snapshot_seen_during_close: list[bool] = []

    class FakeGateway:
        def __init__(self, name: str) -> None:
            self.name = name

        async def close(self) -> None:
            snapshot_seen_during_close.append(runtime.readiness_snapshot is None)
            close_events.append(self.name)

    shared = FakeGateway("shared")
    other = FakeGateway("other")
    runtime._candidate_gateway = shared
    runtime._decision_gateway = shared
    runtime._generation_gateway = shared
    runtime._embedding_gateway = other
    report = ReadinessReport(ready=True, provider="lmstudio")
    with runtime._lock:
        runtime._readiness_snapshot = ReadinessSnapshot(
            report=report,
            provider="lmstudio",
            provider_generation=runtime._provider_generation,
            selection_generation=runtime._lmstudio_selections_generation,
        )

    completion = Future()
    readiness_events: list[str] = []
    readiness_started = Event()

    def start_readiness(on_complete=None):
        del on_complete
        readiness_events.append("started")
        assert snapshot_seen_during_close == [True, True]
        readiness_started.set()
        return completion

    runtime.start_readiness = start_readiness
    runtime.apply_provider("gemini")

    assert readiness_started.wait(2)
    assert close_events == ["shared", "other"]
    assert readiness_events == ["started"]
    assert runtime.readiness_snapshot is None


def test_model_change_closes_gateways_before_readiness_transition(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(paths)
    runtime = ModernRuntime(paths, None, config=config, password="password")
    close_events: list[str] = []

    class FakeGateway:
        async def close(self) -> None:
            assert runtime.readiness_snapshot is None
            close_events.append("closed")

    gateway = FakeGateway()
    runtime._candidate_gateway = gateway
    runtime._decision_gateway = gateway
    runtime._generation_gateway = gateway
    runtime._embedding_gateway = gateway
    report = ReadinessReport(ready=True, provider="lmstudio")
    with runtime._lock:
        runtime._readiness_snapshot = ReadinessSnapshot(
            report=report,
            provider="lmstudio",
            provider_generation=runtime._provider_generation,
            selection_generation=runtime._lmstudio_selections_generation,
        )

    retirement = runtime.apply_model_selections(
        {
            "generation": "generation-b",
            "decision": "decision-b",
            "embedding": "embedding-b",
        }
    )

    retirement.result(timeout=2)
    assert close_events == ["closed"]
    assert runtime.readiness_snapshot is None
    assert runtime.required_models is not None


@pytest.mark.parametrize("operation", ("provider", "models"))
def test_provider_changes_return_before_gateway_retirement_finishes(
    tmp_path,
    operation: str,
) -> None:
    paths = _paths(tmp_path, pytest.MonkeyPatch())
    config = ProviderConfig(paths, provider="lmstudio")
    runtime = ModernRuntime(paths, None, config=config, password="password")
    close_started = Event()
    release_close = Event()
    call_returned = Event()
    readiness_started = Event()
    returned: list[Future[Any]] = []

    class BlockingGateway:
        async def close(self) -> None:
            close_started.set()
            assert await asyncio.to_thread(release_close.wait, 5)

    gateway = BlockingGateway()
    runtime._candidate_gateway = gateway
    runtime._decision_gateway = gateway
    runtime._generation_gateway = gateway
    runtime._embedding_gateway = gateway
    readiness = Future()
    readiness.set_result(None)

    def start_readiness(on_complete=None):
        del on_complete
        readiness_started.set()
        return readiness

    runtime.start_readiness = start_readiness

    def apply_change() -> None:
        if operation == "provider":
            returned.append(runtime.apply_provider("gemini"))
        else:
            returned.append(
                runtime.apply_model_selections(
                    {
                        "generation": "generation-b",
                        "decision": "decision-b",
                        "embedding": "embedding-b",
                    }
                )
            )
        call_returned.set()

    caller = threading.Thread(target=apply_change)
    caller.start()
    assert close_started.wait(2)
    try:
        assert call_returned.wait(0.2)
        assert not readiness_started.is_set()
    finally:
        release_close.set()
        caller.join(5)

    assert returned
    if operation == "provider":
        assert readiness_started.wait(2)
        assert returned[0].result(timeout=2) is None
    else:
        assert not readiness_started.is_set()
        assert returned[0].result(timeout=2) is None


def test_provider_save_waits_for_prior_model_retirement_before_readiness(
    tmp_path,
) -> None:
    paths = _paths(tmp_path, pytest.MonkeyPatch())
    runtime = ModernRuntime(paths, None, password="password")
    close_started = Event()
    release_close = Event()
    readiness_started = Event()

    class BlockingGateway:
        async def close(self) -> None:
            close_started.set()
            assert await asyncio.to_thread(release_close.wait, 5)

    gateway = BlockingGateway()
    runtime._candidate_gateway = gateway
    runtime._decision_gateway = gateway
    runtime._generation_gateway = gateway
    runtime._embedding_gateway = gateway
    readiness = Future()
    readiness.set_result(None)

    def start_readiness(on_complete=None):
        del on_complete
        readiness_started.set()
        return readiness

    runtime.start_readiness = start_readiness
    model_retirement = runtime.apply_model_selections(
        {
            "generation": "generation-b",
            "decision": "decision-b",
            "embedding": "embedding-b",
        }
    )
    assert close_started.wait(2)

    provider_readiness = runtime.apply_provider("lmstudio")
    try:
        assert not readiness_started.is_set()
    finally:
        release_close.set()

    assert model_retirement.result(timeout=2) is None
    assert readiness_started.wait(2)
    assert provider_readiness.result(timeout=2) is None


def test_provider_readiness_waits_for_active_contextual_session_retirement(
    tmp_path,
) -> None:
    paths = _paths(tmp_path, pytest.MonkeyPatch())
    runtime = ModernRuntime(paths, None, password="password")
    readiness_started = Event()
    session_id = "active-provider-session"
    close_calls: list[str] = []

    class FakeRag:
        def close_session(self, closed_session_id: str) -> None:
            close_calls.append(closed_session_id)

    class FakeSession:
        def close(self) -> None:
            close_calls.append("session")

    with runtime._contextual_rag_condition:
        runtime._contextual_rag_services[session_id] = (
            "old-provider",
            FakeRag(),
            FakeSession(),
        )
        runtime._contextual_rag_active[session_id] = 1

    readiness = Future()
    readiness.set_result(None)

    def start_readiness(on_complete=None):
        del on_complete
        readiness_started.set()
        return readiness

    runtime.start_readiness = start_readiness
    provider_readiness = runtime.apply_provider("gemini")

    assert not readiness_started.wait(0.2)
    with runtime._contextual_rag_condition:
        runtime._contextual_rag_active[session_id] = 0
        runtime._contextual_rag_condition.notify_all()

    assert readiness_started.wait(2)
    assert provider_readiness.result(timeout=2) is None
    assert close_calls == [session_id, "session"]


def test_model_retirement_reports_gateway_close_failure(tmp_path) -> None:
    paths = _paths(tmp_path, pytest.MonkeyPatch())
    runtime = ModernRuntime(paths, None, password="password")

    class FailingGateway:
        async def close(self) -> None:
            raise RuntimeError("unload failed")

    gateway = FailingGateway()
    runtime._candidate_gateway = gateway
    runtime._decision_gateway = gateway
    runtime._generation_gateway = gateway
    runtime._embedding_gateway = gateway

    retirement = runtime.apply_model_selections(
        {
            "generation": "generation-b",
            "decision": "decision-b",
            "embedding": "embedding-b",
        }
    )

    with pytest.raises(RuntimeError, match="retired provider gateway"):
        retirement.result(timeout=2)


def test_modern_runtime_snapshot_property_returns_none_for_mismatched_generations(
    tmp_path, monkeypatch
) -> None:
    del monkeypatch
    paths = _paths(tmp_path, pytest.MonkeyPatch())
    runtime = ModernRuntime(paths, None, password="password")
    report = ReadinessReport(ready=True, provider="lmstudio")

    with runtime._lock:
        runtime._readiness_snapshot = ReadinessSnapshot(
            report=report,
            provider="lmstudio",
            provider_generation=runtime._provider_generation,
            selection_generation=runtime._lmstudio_selections_generation,
        )
        runtime._provider_generation += 1

    assert runtime.readiness_snapshot is None


@pytest.mark.parametrize("changed_generation", ["provider", "selections"])
def test_stale_readiness_exception_does_not_publish_for_newer_configuration(
    tmp_path, monkeypatch, changed_generation
) -> None:
    del monkeypatch
    paths = _paths(tmp_path, pytest.MonkeyPatch())
    runtime = ModernRuntime(paths, None, password="password")
    report = ReadinessReport(ready=True, provider="lmstudio")
    completion = Future()

    with runtime._lock:
        runtime._readiness_generation = 1
        runtime._readiness_snapshot = ReadinessSnapshot(
            report=report,
            provider="lmstudio",
            provider_generation=runtime._provider_generation,
            selection_generation=runtime._lmstudio_selections_generation,
        )
        runtime.readiness = report
        old_provider_generation = runtime._provider_generation
        old_selection_generation = runtime._lmstudio_selections_generation
        if changed_generation == "provider":
            runtime._provider_generation += 1
        else:
            runtime._lmstudio_selections_generation += 1

    async def stale_failure(_gateway, _selections):
        raise RuntimeError("stale worker failed")

    runtime._check_readiness = stale_failure
    runtime._initialize_readiness(
        1,
        old_provider_generation,
        completion,
        None,
        old_selection_generation,
    )

    assert runtime._unavailable_reason is None
    assert runtime.readiness is report
    assert runtime.readiness_snapshot is None


def test_modern_runtime_seeds_active_gemini_provider_and_key(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(paths, provider="gemini", api_key="stored-key")

    runtime = initialize_modern_runtime(
        paths,
        config,
        "password",
        start_readiness=False,
    )

    assert runtime.active_provider == "gemini"


def test_apply_provider_persists_provider_and_preserves_blank_key(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(paths, provider="ollama", api_key="stored-key")
    runtime = ModernRuntime(paths, None, config=config, password="password")
    completion = Future()
    completion.set_result(None)
    runtime.start_readiness = lambda on_complete=None: completion

    returned = runtime.apply_provider("gemini", gemini_api_key="   ")

    assert returned is completion
    assert runtime.active_provider == "gemini"
    assert config.provider == "gemini"
    assert config.api_key == "stored-key"


def test_apply_provider_replaces_gemini_key_and_restarts_readiness(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(paths, provider="ollama", api_key=None)
    runtime = ModernRuntime(paths, None, config=config, password="password")
    completion = Future()
    completion.set_result(None)
    runtime.start_readiness = lambda on_complete=None: completion

    returned = runtime.apply_provider("gemini", gemini_api_key="new-key")

    assert returned is completion
    assert runtime.active_provider == "gemini"
    assert config.api_key == "new-key"


def test_lmstudio_readiness_reuse_is_invalidated_by_provider_and_selection_changes(
    tmp_path,
) -> None:
    paths = _paths(tmp_path, pytest.MonkeyPatch())
    runtime = ModernRuntime(paths, None, password="password")
    completion = Future()
    completion.set_result(None)
    runtime.start_readiness = lambda on_complete=None: completion

    runtime._lmstudio_readiness_reuse_cache.publish(
        role="generation",
        model="llm-a",
        digest="sha256:g",
        success=True,
    )
    assert len(runtime._lmstudio_readiness_reuse_cache) == 1

    runtime.apply_provider("gemini")
    assert len(runtime._lmstudio_readiness_reuse_cache) == 0

    runtime.apply_provider("lmstudio")
    runtime._lmstudio_readiness_reuse_cache.publish(
        role="decision",
        model="decision-a",
        digest="sha256:d",
        success=True,
    )
    runtime.apply_model_selections(
        {
            "generation": "llm-b",
            "decision": "decision-b",
            "embedding": "embedding-b",
        }
    )
    assert len(runtime._lmstudio_readiness_reuse_cache) == 0


def test_apply_lmstudio_provider_persists_base_and_token(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(
        paths,
        provider="gemini",
        lmstudio_base_url="http://127.0.0.1:1234",
        lmstudio_api_token="old-token",
    )
    runtime = ModernRuntime(paths, None, config=config, password="password")
    completion = Future()
    completion.set_result(None)
    runtime.start_readiness = lambda on_complete=None: completion

    returned = runtime.apply_provider(
        "lmstudio",
        lmstudio_base_url="http://localhost:1234",
        lmstudio_api_token="new-token",
    )

    assert returned is completion
    assert runtime.active_provider == "lmstudio"
    assert config.provider == "lmstudio"
    assert config.lmstudio_base_url == "http://localhost:1234"
    assert config.lmstudio_api_token == "new-token"


def test_apply_provider_persist_false_does_not_mutate_config(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(
        paths,
        provider="gemini",
        api_key="stored-key",
        lmstudio_base_url="http://127.0.0.1:1234",
        lmstudio_api_token="stored-token",
    )
    runtime = ModernRuntime(paths, None, config=config, password="password")
    completion = Future()
    completion.set_result(None)
    runtime.start_readiness = lambda on_complete=None: completion

    returned = runtime.apply_provider(
        "lmstudio",
        gemini_api_key="draft-key",
        lmstudio_base_url="http://localhost:2345",
        lmstudio_api_token="draft-token",
        persist=False,
    )

    assert returned is completion
    assert runtime.active_provider == "lmstudio"
    assert runtime._lmstudio_base_url == "http://localhost:2345"
    assert runtime._lmstudio_api_token == "draft-token"
    assert runtime._gemini_api_key == "draft-key"
    assert config.provider == "gemini"
    assert config.api_key == "stored-key"
    assert config.lmstudio_base_url == "http://127.0.0.1:1234"
    assert config.lmstudio_api_token == "stored-token"


def test_apply_provider_clear_flags_override_credentials(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(
        paths,
        provider="lmstudio",
        api_key="stored-key",
        lmstudio_api_token="stored-token",
    )
    runtime = ModernRuntime(paths, None, config=config, password="password")
    completion = Future()
    completion.set_result(None)
    runtime.start_readiness = lambda on_complete=None: completion

    returned = runtime.apply_provider(
        "gemini",
        gemini_api_key="ignored-draft-key",
        lmstudio_api_token="ignored-draft-token",
        persist=False,
        clear_gemini_key=True,
        clear_lmstudio_token=True,
    )

    assert returned is completion
    assert runtime._gemini_api_key is None
    assert runtime._lmstudio_api_token is None
    assert config.api_key == "stored-key"
    assert config.lmstudio_api_token == "stored-token"


def test_apply_model_selections_persists_role_choices(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(paths)
    runtime = ModernRuntime(paths, None, config=config, password="password")
    runtime.readiness = ReadinessReport(
        ready=False,
        provider="lmstudio",
        available_models=(),
    )
    completion = Future()
    completion.set_result(None)
    runtime.start_readiness = lambda on_complete=None: completion

    returned = runtime.apply_model_selections(
        {
            "generation": "llm-key",
            "decision": "decision-key",
            "embedding": "embedding-key",
        }
    )

    assert returned.done()
    assert config.lmstudio_models["inference"] == "llm-key"
    assert config.lmstudio_models["decision"] == "decision-key"
    assert config.lmstudio_models["embedding"] == "embedding-key"


def test_apply_model_selections_accepts_catalog_refresh_choices_when_runtime_catalog_is_stale(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(paths)
    runtime = ModernRuntime(paths, None, config=config, password="password")
    runtime.readiness = ReadinessReport(
        ready=False,
        provider="lmstudio",
        available_models=(
            LocalModelChoice(
                role="generation",
                model="old-llm",
                display_name="Old LLM",
                loaded=True,
            ),
        ),
    )
    completion = Future()
    completion.set_result(None)
    runtime.start_readiness = lambda on_complete=None: completion

    returned = runtime.apply_model_selections(
        {
            "generation": "new-llm",
            "decision": "new-decision",
            "embedding": "new-embedding",
        }
    )

    assert returned.done()
    assert config.lmstudio_models["inference"] == "new-llm"
    assert config.lmstudio_models["decision"] == "new-decision"
    assert config.lmstudio_models["embedding"] == "new-embedding"


def test_apply_model_selections_persists_without_starting_full_readiness(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(paths)
    runtime = ModernRuntime(paths, None, config=config, password="password")
    runtime.readiness = ReadinessReport(
        ready=False,
        provider="lmstudio",
        available_models=(),
        profiles=(
            ModelProfile(
                role="embedding",
                model="old-embedding",
                digest="old-digest",
                context_length=4096,
                dimensions=768,
                capabilities=("embedding",),
            ),
        ),
    )

    start_calls = []

    def unexpected_start(on_complete=None):
        del on_complete
        start_calls.append(True)
        raise AssertionError("saving model choices must not start full readiness")

    runtime.start_readiness = unexpected_start

    runtime.apply_model_selections(
        {
            "generation": "qwen-generation",
            "decision": "kev-decision",
            "embedding": "qwen-embedding",
        }
    )

    assert start_calls == []
    assert config.lmstudio_models["inference"] == "qwen-generation"
    assert config.lmstudio_models["decision"] == "kev-decision"
    assert config.lmstudio_models["embedding"] == "qwen-embedding"
    assert runtime.readiness is None
    assert runtime.selected_profile("embedding") is None


def test_provider_switch_cancels_old_index_request(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(paths, provider="ollama", api_key="stored-key")
    runtime = initialize_modern_runtime(
        paths,
        config,
        "password",
        start_readiness=False,
    )
    source = tmp_path / "provider-race.txt"
    source.write_text("provider race", encoding="utf-8")
    runtime.sync_file(str(source), ())
    started = Event()
    release = Event()
    active_cancellation_check = None

    class BlockingService:
        def queue(self, path: str) -> int:
            del path
            return 1

        def reindex(
            self,
            path: str,
            *,
            cancellation_check: Any = None,
            job_id: int | None = None,
        ) -> SimpleNamespace:
            del path, job_id
            nonlocal active_cancellation_check
            active_cancellation_check = cancellation_check
            started.set()
            assert release.wait(5)
            return SimpleNamespace(status="completed")

    runtime._indexing_service = BlockingService()
    runtime.index_file_async(source)
    assert started.wait(5)

    completion = Future()
    completion.set_result(None)
    runtime.start_readiness = lambda on_complete=None: completion
    runtime.apply_provider("gemini", gemini_api_key="new-key")

    assert active_cancellation_check is not None
    assert active_cancellation_check() is True
    release.set()
    runtime._index_queue.join()


def test_apply_provider_retires_cached_contextual_rag_session(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(paths, provider="ollama", api_key=None)
    runtime = ModernRuntime(paths, None, config=config, password="password")
    completion = Future()
    completion.set_result(None)
    runtime.start_readiness = lambda on_complete=None: completion

    rag_close_calls = []
    session_close_calls = []

    class FakeRag:
        def close_session(self, session_id: str) -> None:
            rag_close_calls.append(session_id)

    class FakeSession:
        def close(self) -> None:
            session_close_calls.append(self)

    fake_rag = FakeRag()
    fake_session = FakeSession()
    session_id = "conversation-provider-switch"
    with runtime._contextual_rag_condition:
        runtime._contextual_rag_services[session_id] = (
            "old-provider-key",
            fake_rag,
            fake_session,
        )
        runtime._contextual_rag_epochs[session_id] = 3
        runtime._contextual_rag_active[session_id] = 0

    retired_at_close = []
    close_retired = runtime._close_retired_contextual_rag

    def capture_retired(session_id_to_close: str) -> None:
        with runtime._contextual_rag_condition:
            retired_at_close.extend(
                runtime._retired_contextual_rag.get(session_id_to_close, [])
            )
        close_retired(session_id_to_close)

    runtime._close_retired_contextual_rag = capture_retired

    runtime.apply_provider("gemini", gemini_api_key="new-key")

    assert session_id not in runtime._contextual_rag_services
    assert session_id in runtime._contextual_rag_closed
    assert runtime._contextual_rag_epochs[session_id] == 4
    assert retired_at_close == [(3, fake_rag, fake_session)]
    assert session_id not in runtime._retired_contextual_rag
    assert rag_close_calls == [session_id]
    assert session_close_calls == [fake_session]


def test_fresh_gemini_embedding_gateway_creates_and_closes_one_gateway(
    monkeypatch,
) -> None:
    created: list[tuple[str, object]] = []

    class FakeGateway:
        def __init__(self, api_key) -> None:
            self.closed = False
            created.append((api_key, self))

        async def embed(self, *args, **kwargs):
            return ((0.1, 0.2),)

        async def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(
        "file_tagger.modern_context.GeminiGateway",
        FakeGateway,
    )
    wrapper = _FreshGeminiEmbeddingGateway("test-secret")

    async def invoke() -> tuple[tuple[tuple[float, ...], ...], FakeGateway]:
        result = await wrapper.embed("gemini-embedding-2", "source")
        gateway = created[0][1]
        return result, gateway

    result, gateway = asyncio.run(invoke())

    assert result == ((0.1, 0.2),)
    assert created == [("test-secret", gateway)]
    assert gateway.closed is True


def test_modern_runtime_reuses_gemini_tagging_across_event_loops(
    tmp_path,
    monkeypatch,
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(paths, provider="gemini", api_key="stored-key")
    created: list[Any] = []

    class LoopBoundGeminiGateway:
        def __init__(self, api_key) -> None:
            assert api_key == "stored-key"
            self.bound_loop: asyncio.AbstractEventLoop | None = None
            self.closed = False
            created.append(self)

        def _bind_loop(self) -> None:
            loop = asyncio.get_running_loop()
            if self.bound_loop is not None and (
                self.bound_loop is not loop or self.bound_loop.is_closed()
            ):
                raise RuntimeError("Event loop is closed")
            self.bound_loop = loop

        async def readiness(self, required_models):
            return OllamaReadiness(
                available=True,
                version=None,
                base_url="https://generativelanguage.googleapis.com",
            )

        async def model_profile(self, role, model):
            return ModelProfile(
                role=role,
                model=model,
                digest=f"sha256:gemini-{role}",
                context_length=128,
                dimensions=768 if role == "embedding" else None,
                capabilities=(role,),
            )

        async def chat(self, model, *, messages, schema=None):
            del model, messages, schema
            self._bind_loop()
            return "candidate"

        async def system_one(self, model, *, state, questions):
            del model, state, questions
            self._bind_loop()
            return {"q": {"choice": "accept"}}

        async def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(
        "file_tagger.modern_context.GeminiGateway",
        LoopBoundGeminiGateway,
    )
    runtime = initialize_modern_runtime(
        paths,
        config,
        "password",
        start_readiness=False,
    )
    runtime.start_readiness().result(timeout=5)

    for _ in range(2):
        assert (
            asyncio.run(
                runtime.candidate_gateway.chat(
                    "gemini-4-hydrogen",
                    messages=({"role": "user", "content": "tag this"},),
                )
            )
            == "candidate"
        )
        assert asyncio.run(
            runtime.decision_gateway.system_one(
                "gemini-decision-1",
                state="document",
                questions={"q": {}},
            )
        ) == {"q": {"choice": "accept"}}

    assert all(gateway.closed for gateway in created)


def test_modern_runtime_reuses_lmstudio_tagging_across_event_loops(
    tmp_path,
    monkeypatch,
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(
        paths,
        provider="lmstudio",
        lmstudio_base_url="http://localhost:1235/v1",
        lmstudio_api_token="stored-token",
    )

    class LoopBoundLMStudioGateway:
        def __init__(self, base_url, api_token=None) -> None:
            assert base_url == "http://localhost:1235/v1"
            assert api_token == "stored-token"
            self.bound_loop: asyncio.AbstractEventLoop | None = None

        def _bind_loop(self) -> None:
            loop = asyncio.get_running_loop()
            if self.bound_loop is not None and (
                self.bound_loop is not loop or self.bound_loop.is_closed()
            ):
                raise RuntimeError("Event loop is closed")
            self.bound_loop = loop

        @asynccontextmanager
        async def role_batch(self, model):
            self._bind_loop()
            yield SimpleNamespace(key=model)

        async def model_profile(self, role, model):
            self._bind_loop()
            return ModelProfile(
                role=role,
                model=model,
                digest=f"sha256:{role}",
                context_length=32_768,
                capabilities=(role,),
            )

        async def chat(self, model, *, messages, schema=None):
            del model, messages, schema
            self._bind_loop()
            return "candidate"

        async def system_one(self, model, *, state, questions):
            del model, state, questions
            self._bind_loop()
            return {"q": {"choice": "accept"}}

        async def close(self) -> None:
            return None

    monkeypatch.setattr(
        "file_tagger.modern_context.LMStudioGateway",
        LoopBoundLMStudioGateway,
    )
    runtime = initialize_modern_runtime(
        paths,
        config,
        "password",
        start_readiness=False,
    )
    decision = ModelProfile(
        role="decision",
        model="decision-a",
        digest="sha256:decision-a",
        context_length=32_768,
        capabilities=("systemone",),
    )
    generation = ModelProfile(
        role="generation",
        model="generation-a",
        digest="sha256:generation-a",
        context_length=32_768,
        capabilities=("completion",),
    )
    report = ReadinessReport(
        ready=False,
        provider="lmstudio",
        blocked_roles=("indexing", "search"),
        blocked_model_roles=("embedding",),
        profiles=(decision, generation),
        selected_models=RequiredModels(
            embedding="embedding-a",
            decision=decision.model,
            generation=generation.model,
        ),
    )

    async def check_readiness(gateway, required):
        del gateway, required
        return report

    monkeypatch.setattr(runtime, "_check_readiness", check_readiness)
    runtime.start_readiness().result(timeout=5)

    async def invoke_once() -> None:
        async with runtime.candidate_gateway.role_batch(generation.model):
            assert (
                await runtime.candidate_gateway.chat(
                    generation.model,
                    messages=({"role": "user", "content": "tag this"},),
                )
                == "candidate"
            )
        async with runtime.decision_gateway.role_batch(decision.model):
            assert await runtime.decision_gateway.system_one(
                decision.model,
                state="document",
                questions={"q": {}},
            ) == {"q": {"choice": "accept"}}

    asyncio.run(invoke_once())
    asyncio.run(invoke_once())


def test_modern_runtime_routes_ready_gemini_role_gateways(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(paths, provider="gemini", api_key="stored-key")

    class FakeGeminiGateway:
        def __init__(self, api_key) -> None:
            assert api_key == "stored-key"

        async def readiness(self, required_models):
            return OllamaReadiness(
                available=True,
                version=None,
                base_url="https://generativelanguage.googleapis.com",
            )

        async def model_profile(self, role, model):
            return ModelProfile(
                role=role,
                model=model,
                digest=f"sha256:gemini-{role}",
                context_length=128,
                dimensions=768 if role == "embedding" else None,
                capabilities=(role,),
            )

        async def close(self) -> None:
            return None

    monkeypatch.setattr(
        "file_tagger.modern_context.GeminiGateway",
        FakeGeminiGateway,
    )
    runtime = initialize_modern_runtime(
        paths,
        config,
        "password",
        start_readiness=False,
    )
    completion = runtime.start_readiness()
    report = completion.result(timeout=5)

    assert report is not None
    assert report.provider == "gemini"
    assert report.ready is True
    assert runtime.active_provider == "gemini"
    assert isinstance(runtime.candidate_gateway, _FreshGeminiGateway)
    assert isinstance(runtime.decision_gateway, _FreshGeminiGateway)
    assert isinstance(runtime.generation_gateway, _FreshGeminiGateway)
    assert isinstance(runtime.embedding_gateway, _FreshGeminiEmbeddingGateway)
    assert runtime._indexing_service is not None
    assert (
        runtime._indexing_service._extractor.vision_gateway
        is runtime.generation_gateway
    )


def test_modern_runtime_routes_tagging_gateways_when_embedding_is_blocked(
    tmp_path,
    monkeypatch,
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(paths, provider="lmstudio")

    class FakeLMStudioGateway:
        def __init__(self, base_url, api_token=None) -> None:
            self.base_url = base_url
            self.api_token = api_token

        async def close(self) -> None:
            return None

    monkeypatch.setattr(
        "file_tagger.modern_context.LMStudioGateway",
        FakeLMStudioGateway,
    )
    runtime = initialize_modern_runtime(
        paths,
        config,
        "password",
        start_readiness=False,
    )
    decision = ModelProfile(
        role="decision",
        model="decision-a",
        digest="sha256:decision-a",
        context_length=32_768,
        capabilities=("systemone",),
    )
    generation = ModelProfile(
        role="generation",
        model="generation-a",
        digest="sha256:generation-a",
        context_length=32_768,
        capabilities=("completion",),
    )
    report = ReadinessReport(
        ready=False,
        provider="lmstudio",
        blocked_roles=("indexing", "search"),
        blocked_model_roles=("embedding",),
        profiles=(decision, generation),
        selected_models=RequiredModels(
            embedding="embedding-a",
            decision=decision.model,
            generation=generation.model,
        ),
    )

    async def check_readiness(gateway, required):
        del gateway, required
        return report

    monkeypatch.setattr(runtime, "_check_readiness", check_readiness)

    completion = runtime.start_readiness()
    assert completion.result(timeout=5) is report

    assert isinstance(runtime.generation_gateway, _FreshLMStudioGateway)
    assert isinstance(runtime.candidate_gateway, _FreshLMStudioGateway)
    assert isinstance(runtime.decision_gateway, _FreshLMStudioGateway)
    assert runtime.embedding_gateway is None
    assert runtime._indexing_service is None


def test_openrouter_provider_builds_openrouter_gateways(tmp_path, monkeypatch) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(
        paths,
        provider="openrouter",
        openrouter_api_key="stored-key",
    )

    class FakeOpenRouterGateway:
        def __init__(self, api_key) -> None:
            assert api_key == "stored-key"

        async def readiness(self):
            return OpenRouterReadiness(
                available=True,
                key_configured=True,
                api_key_configured=True,
            )

        async def model_profile(self, role, model):
            return ModelProfile(
                role=role,
                model=model,
                digest=f"sha256:openrouter-{role}",
                context_length=2048,
                capabilities=(role,),
            )

        async def probe_embedding_dimension(self) -> int:
            return 768

        async def close(self) -> None:
            return None

    class UnexpectedLMStudioGateway:
        def __init__(self, *args, **kwargs) -> None:
            raise AssertionError("OpenRouter must not construct LM Studio gateways.")

    monkeypatch.setattr(
        "file_tagger.modern_context.OpenRouterGateway",
        FakeOpenRouterGateway,
    )
    monkeypatch.setattr(
        "file_tagger.modern_context.LMStudioGateway",
        UnexpectedLMStudioGateway,
    )
    runtime = initialize_modern_runtime(
        paths,
        config,
        "password",
        start_readiness=False,
    )
    report = runtime.start_readiness().result(timeout=5)

    assert report is not None
    assert report.provider == "openrouter"
    assert report.ready is True
    assert runtime.active_provider == "openrouter"
    for gateway in (
        runtime.candidate_gateway,
        runtime.decision_gateway,
        runtime.generation_gateway,
        runtime.embedding_gateway,
    ):
        assert gateway is not None
        assert gateway.provider == "openrouter"
        assert not isinstance(gateway, (_FreshLMStudioGateway, _FreshGeminiGateway))
    assert runtime._indexing_service is not None


def test_openrouter_provider_without_key_reports_blocked_roles(
    tmp_path,
    monkeypatch,
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(paths, provider="openrouter")

    class UnexpectedGateway:
        def __init__(self, *args, **kwargs) -> None:
            raise AssertionError("A keyless OpenRouter runtime must not build gateways.")

    monkeypatch.setattr(
        "file_tagger.modern_context.OpenRouterGateway",
        UnexpectedGateway,
    )
    monkeypatch.setattr(
        "file_tagger.modern_context.LMStudioGateway",
        UnexpectedGateway,
    )
    runtime = initialize_modern_runtime(
        paths,
        config,
        "password",
        start_readiness=False,
    )
    report = runtime.start_readiness().result(timeout=5)

    assert report is not None
    assert report.provider == "openrouter"
    assert report.ready is False
    assert report.openrouter is not None
    assert report.openrouter.missing_key is True
    assert set(report.blocked_model_roles) == {"decision", "embedding", "generation"}
    assert runtime.candidate_gateway is None
    assert runtime.decision_gateway is None
    assert runtime.generation_gateway is None
    assert runtime.embedding_gateway is None
    assert runtime._indexing_service is None


def test_modern_database_unavailable_reason_includes_missing_module(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "file_tagger.modern_context.upgrade_database",
        lambda database: (_ for _ in ()).throw(
            ModuleNotFoundError("No module named 'alembic'")
        ),
    )

    runtime = initialize_modern_runtime(
        paths,
        ReloadableConfig(paths),
        "password",
        start_readiness=False,
    )

    assert runtime.session_factory is None
    assert "No module named 'alembic'" in runtime.unavailable_reason


def test_startup_upgrades_and_idempotently_migrates_legacy_tags(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    _create_legacy_database(paths.legacy_database)
    config = ReloadableConfig(paths)

    first = initialize_modern_runtime(
        paths,
        config,
        "password",
        start_readiness=False,
    )
    second = initialize_modern_runtime(
        paths,
        config,
        "password",
        start_readiness=False,
    )

    assert first.session_factory is not None
    assert first.sqlite_migration is not None
    assert second.sqlite_migration is not None
    assert second.sqlite_migration.files_migrated == 0
    assert second.sqlite_migration.tags_migrated == 0
    assert second.sqlite_migration.associations_migrated == 0
    with first.session_factory() as session:
        file = session.scalar(select(File))
        tag = session.scalar(select(Tag))
        association = session.scalar(select(FileTag))
        assert file is not None and file.canonical_path == r"C:\library\a.pdf"
        assert tag is not None and tag.name == "research"
        assert association is not None


def test_startup_reconciles_legacy_snapshot_changes(tmp_path, monkeypatch) -> None:
    paths = _paths(tmp_path, monkeypatch)
    _create_legacy_database(paths.legacy_database)
    config = ReloadableConfig(paths)

    initialize_modern_runtime(
        paths,
        config,
        "password",
        start_readiness=False,
    )
    with sqlite3.connect(paths.legacy_database) as connection:
        connection.executescript(
            """
            UPDATE tags SET color = '#654321' WHERE name = 'research';
            DELETE FROM file_tags;
            DELETE FROM files;
            INSERT INTO files VALUES (2, 'C:\\library\\renamed.pdf');
            INSERT INTO file_tags VALUES (2, 1);
            """
        )

    reconciled = initialize_modern_runtime(
        paths,
        config,
        "password",
        start_readiness=False,
    )
    converged = initialize_modern_runtime(
        paths,
        config,
        "password",
        start_readiness=False,
    )

    assert reconciled.sqlite_migration is not None
    assert reconciled.sqlite_migration.files_migrated == 1
    assert converged.sqlite_migration is not None
    assert converged.sqlite_migration.files_migrated == 0
    assert converged.sqlite_migration.tags_migrated == 0
    assert converged.sqlite_migration.associations_migrated == 0
    assert reconciled.session_factory is not None
    with reconciled.session_factory() as session:
        files = set(session.execute(select(File.canonical_path)).scalars())
        tag = session.scalar(select(Tag))
        association = session.execute(
            select(File.canonical_path, Tag.name)
            .join(FileTag, FileTag.file_id == File.id)
            .join(Tag, Tag.id == FileTag.tag_id)
        ).one()
        assert files == {r"C:\library\renamed.pdf"}
        assert tag is not None and tag.color == "#654321"
        assert association == (r"C:\library\renamed.pdf", "research")


def test_startup_reloads_config_only_after_a_real_legacy_config_migration(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ReloadableConfig(paths)
    monkeypatch.setattr(
        "file_tagger.modern_context.migrate_legacy_config",
        lambda *args, **kwargs: SimpleNamespace(skipped=False, errors=()),
    )

    initialize_modern_runtime(
        paths,
        config,
        "password",
        start_readiness=False,
    )

    assert config.reloads == 1

    monkeypatch.setattr(
        "file_tagger.modern_context.migrate_legacy_config",
        lambda *args, **kwargs: SimpleNamespace(skipped=True, errors=()),
    )
    initialize_modern_runtime(
        paths,
        config,
        "password",
        start_readiness=False,
    )
    assert config.reloads == 1


def test_pending_legacy_config_does_not_bootstrap_a_modern_password(
    tmp_path, monkeypatch
) -> None:
    from file_tagger.config import Config

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(tmp_path / "modern"))
    (tmp_path / "config.encrypted").write_bytes(b"legacy")

    Config("candidate-password")

    paths = _paths(tmp_path, monkeypatch)
    assert not paths.password_hash_file.exists()
    assert not paths.recovery_file.exists()


def test_pending_legacy_config_ignores_stale_target_salt(
    tmp_path, monkeypatch
) -> None:
    from file_tagger.config import Config

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(tmp_path / "modern"))
    (tmp_path / "config.encrypted").write_bytes(b"legacy")
    stale_paths = _paths(tmp_path, monkeypatch)
    stale_paths.ensure_directories()
    stale_paths.salt_file.write_bytes(b"stale-salt")

    config = Config("candidate-password")

    assert config._vault is None
    assert stale_paths.salt_file.read_bytes() == b"stale-salt"
    assert not stale_paths.password_hash_file.exists()


def test_bad_pending_legacy_password_fails_instead_of_poisoning_startup(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    (paths.legacy_database.parent / "config.encrypted").write_bytes(b"legacy")
    monkeypatch.setattr(
        "file_tagger.modern_context.migrate_legacy_config",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("wrong password")),
    )

    try:
        initialize_modern_runtime(
            paths,
            ReloadableConfig(paths),
            "wrong-password",
            start_readiness=False,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("A pending legacy config must authenticate successfully.")


def test_manager_commit_synchronizes_only_after_legacy_success(
    monkeypatch,
) -> None:
    events: list[str] = []

    class LegacySession:
        def commit(self) -> None:
            events.append("legacy-commit")

    class Modern:
        def sync_tag(self, name: str, color: str | None) -> None:
            events.append(f"modern-tag:{name}")

        def sync_file(self, path: str, tags: list[tuple[str, str | None]]) -> None:
            events.append(f"modern-file:{path}")

        def delete_tag(self, name: str) -> None:
            events.append(f"modern-delete-tag:{name}")

        def delete_file(self, path: str) -> None:
            events.append(f"modern-delete-file:{path}")

    manager_class = _manager_class(monkeypatch)
    manager = manager_class.__new__(manager_class)
    manager.db_session = LegacySession()
    manager.modern_runtime = Modern()
    manager.logger = logging.getLogger("startup-sync-test")
    manager.modern_index_status_text = ""

    manager._commit_legacy_changes(
        tag_upserts=[("research", "#123456")],
        file_paths=[("C:\\library\\a.pdf", [("research", "#123456")])],
    )

    assert events == [
        "legacy-commit",
        "modern-tag:research",
        "modern-file:C:\\library\\a.pdf",
    ]


def test_manager_uses_atomic_modern_snapshot_when_supported(monkeypatch) -> None:
    events: list[str] = []

    class LegacySession:
        def commit(self) -> None:
            events.append("legacy-commit")

    class Modern:
        def sync_legacy_changes(self, **changes) -> None:
            events.append(
                f"modern:{changes['tag_upserts'][0][0]}:"
                f"{changes['file_paths'][0][0]}"
            )

    manager_class = _manager_class(monkeypatch)
    manager = manager_class.__new__(manager_class)
    manager.db_session = LegacySession()
    manager.modern_runtime = Modern()
    manager.logger = logging.getLogger("startup-atomic-sync-test")

    assert manager._commit_legacy_changes(
        tag_upserts=[("research", "#123456")],
        file_paths=[("C:\\library\\a.pdf", [("research", "#123456")])],
    )
    assert events == ["legacy-commit", "modern:research:C:\\library\\a.pdf"]


def test_manager_reports_unavailable_modern_index_without_affecting_legacy(
    tmp_path, monkeypatch
) -> None:
    class Status:
        def start(self, path: str) -> None:
            raise ModernIndexingUnavailable("Ollama embedding profile is not ready.")

    manager_class = _manager_class(monkeypatch)
    manager = manager_class.__new__(manager_class)
    manager.indexing_status = Status()
    manager.modern_runtime = object()
    manager.logger = logging.getLogger("startup-reindex-test")
    manager.modern_index_status_text = ""

    assert manager._index_modern_file(str(tmp_path / "file.txt")) is False
    assert manager.modern_index_status_text == (
        "Modern indexing unavailable: Ollama embedding profile is not ready."
    )


def test_manager_delegates_available_reindex_to_threaded_ui_status(
    tmp_path, monkeypatch
) -> None:
    started: list[str] = []

    class Available:
        def index_file(self, path: str) -> None:
            raise AssertionError("the UI thread must not perform modern indexing")

    manager_class = _manager_class(monkeypatch)
    manager = manager_class.__new__(manager_class)
    manager.modern_runtime = Available()
    manager.indexing_status = SimpleNamespace(start=started.append)
    manager.logger = logging.getLogger("startup-reindex-success-test")
    manager.modern_index_status_text = ""
    path = str(tmp_path / "file.txt")

    assert manager._index_modern_file(path) is True
    assert started == [path]
    assert manager.modern_index_status_text == "Modern indexing started."


def test_manager_never_falls_back_to_synchronous_modern_index(
    tmp_path, monkeypatch
) -> None:
    calls: list[str] = []

    class SynchronousOnly:
        def index_file(self, path: str):
            calls.append(path)
            return SimpleNamespace(status="completed")

    manager_class = _manager_class(monkeypatch)
    manager = manager_class.__new__(manager_class)
    manager.modern_runtime = SynchronousOnly()
    manager.logger = logging.getLogger("startup-reindex-failed-test")
    manager.modern_index_status_text = ""

    assert manager._index_modern_file(str(tmp_path / "file.txt")) is False
    assert calls == []


def test_manager_never_calls_runtime_async_when_status_widget_is_missing(
    tmp_path, monkeypatch
) -> None:
    calls: list[str] = []

    class AsyncOnly:
        def index_file_async(self, path: str) -> None:
            calls.append(path)
            raise AssertionError("the manager must use the IndexingStatus QThread")

    manager_class = _manager_class(monkeypatch)
    manager = manager_class.__new__(manager_class)
    manager.modern_runtime = AsyncOnly()
    manager.logger = logging.getLogger("startup-reindex-missing-status-test")
    manager.modern_index_status_text = ""
    path = str(tmp_path / "file.txt")

    assert manager._index_modern_file(path) is False
    assert calls == []
    assert manager.modern_index_status_text == (
        "Modern indexing unavailable: indexing status UI is not initialized."
    )


@pytest.mark.parametrize("had_existing_tags", [False, True])
def test_tag_suggestion_never_uses_legacy_vector_search_for_indexing(
    monkeypatch, had_existing_tags: bool
) -> None:
    from types import ModuleType

    from file_tagger import tag_suggestion

    class ItemList:
        def __init__(self, selected: bool) -> None:
            self.selected = selected

        def selectedItems(self) -> list[object]:
            return [object()] if self.selected else []

        def itemWidget(self, item: object) -> SimpleNamespace:
            del item
            return SimpleNamespace(tag_name="research")

    class FileRecord:
        def __init__(self) -> None:
            self.tags = (
                [SimpleNamespace(name="existing", color="#111111")]
                if had_existing_tags
                else []
            )

    class Session:
        def __init__(self) -> None:
            self.file = FileRecord()
            self.tag = SimpleNamespace(name="research", color="#123456")
            self.queries = 0

        def query(self, model: Any):
            del model
            self.queries += 1
            selected = self.file if self.queries == 1 else self.tag
            return SimpleNamespace(
                filter_by=lambda **kwargs: SimpleNamespace(
                    first=lambda: selected
                )
            )

        def commit(self) -> None:
            return None

        def rollback(self) -> None:
            raise AssertionError("tag application unexpectedly failed")

        def add(self, value: object) -> None:
            del value

    legacy_calls: list[str] = []
    queued: list[str] = []
    accepted: list[bool] = []
    runtime_syncs: list[str] = []

    class LegacySearch:
        def index_file(self, path: str, content: str) -> None:
            del content
            legacy_calls.append(path)

        def update_metadata(self, path: str) -> None:
            legacy_calls.append(path)

    class Runtime:
        def sync_file(self, path: str, tags: Any) -> None:
            del tags
            runtime_syncs.append(path)

    parent = SimpleNamespace(
        vector_search=LegacySearch(),
        _index_modern_file=lambda path: queued.append(path),
    )
    session = Session()
    dialog = SimpleNamespace(
        existing_list=ItemList(True),
        new_list=ItemList(False),
        file_path="C:\\library\\guide.md",
        db_session=session,
        modern_runtime=Runtime(),
        config=SimpleNamespace(),
        parent=lambda: parent,
        accept=lambda: accepted.append(True),
    )
    extractor_module = ModuleType("file_tagger.vector_search.content_extractor")

    class CompatExtractor:
        @staticmethod
        def extract_file_content_async(
            path, complete, progress, *, pdf_extractor
        ) -> None:
            del path, progress, pdf_extractor
            complete({"content": "guide"})

    extractor_module.ContentExtractor = CompatExtractor
    monkeypatch.setitem(
        sys.modules,
        "file_tagger.vector_search.content_extractor",
        extractor_module,
    )

    tag_suggestion.TagSuggestionDialog.apply_tags(dialog)

    assert runtime_syncs == ["C:\\library\\guide.md"]
    assert queued == ["C:\\library\\guide.md"]
    assert legacy_calls == []
    assert accepted == [True]


def test_runtime_indexes_queued_files_through_one_worker(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    runtime = initialize_modern_runtime(
        paths,
        ReloadableConfig(paths),
        "password",
        start_readiness=False,
    )
    first = tmp_path / "one.txt"
    second = tmp_path / "two.txt"
    first.write_text("one", encoding="utf-8")
    second.write_text("two", encoding="utf-8")
    runtime.sync_file(str(first), ())
    runtime.sync_file(str(second), ())
    calls: list[str] = []
    worker_ids: set[int] = set()

    class RecordingService:
        def __init__(self) -> None:
            self._next_job_id = 1

        def queue(self, path: str) -> int:
            job_id = self._next_job_id
            self._next_job_id += 1
            return job_id

        def reindex(
            self,
            path: str,
            *,
            cancellation_check: Any = None,
            job_id: int | None = None,
        ):
            del cancellation_check, job_id
            calls.append(path)
            worker_ids.add(threading.get_ident())
            return SimpleNamespace(status="completed")

    runtime._indexing_service = RecordingService()

    runtime.index_file_async(first)
    runtime.index_file_async(second)
    runtime._index_queue.join()

    assert calls == [str(first.resolve()), str(second.resolve())]
    assert len(worker_ids) == 1


@pytest.mark.parametrize("deletion_method", ("delete_file", "sync_legacy_changes"))
def test_runtime_removes_pending_queue_entry_when_file_is_deleted(
    tmp_path, monkeypatch, deletion_method: str
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    runtime = initialize_modern_runtime(
        paths,
        ReloadableConfig(paths),
        "password",
        start_readiness=False,
    )
    first = tmp_path / "first.txt"
    deleted = tmp_path / "deleted.txt"
    first.write_text("first", encoding="utf-8")
    deleted.write_text("deleted", encoding="utf-8")
    runtime.sync_file(str(first), ())
    runtime.sync_file(str(deleted), ())
    first_started = Event()
    release_first = Event()
    calls: list[str] = []

    class BlockingService:
        def __init__(self) -> None:
            self._next_job_id = 1

        def queue(self, path: str) -> int:
            job_id = self._next_job_id
            self._next_job_id += 1
            return job_id

        def reindex(
            self,
            path: str,
            *,
            cancellation_check: Any = None,
            job_id: int | None = None,
        ):
            del cancellation_check, job_id
            calls.append(str(path))
            if Path(path).resolve() == first.resolve():
                first_started.set()
                assert release_first.wait(5)
            return SimpleNamespace(status="completed")

    runtime._indexing_service = BlockingService()

    runtime.index_file_async(first)
    assert first_started.wait(5)
    runtime.index_file_async(deleted)
    if deletion_method == "delete_file":
        runtime.delete_file(str(deleted))
    else:
        runtime.sync_legacy_changes(file_deletes=(str(deleted),))
    release_first.set()
    runtime._index_queue.join()

    assert calls == [str(first.resolve())]
    assert runtime.session_factory is not None
    with runtime.session_factory() as session:
        assert session.scalar(
            select(File).where(File.canonical_path == str(deleted.resolve()))
        ) is None


def test_runtime_deletion_during_worker_does_not_resurrect_file(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    runtime = initialize_modern_runtime(
        paths,
        ReloadableConfig(paths),
        "password",
        start_readiness=False,
    )
    source = tmp_path / "racing.txt"
    source.write_text("source", encoding="utf-8")
    runtime.sync_file(str(source), ())
    worker_started = Event()
    release_worker = Event()

    class QueueRaceService:
        def queue(self, path: str) -> int:
            return 1

        def reindex(
            self,
            path: str,
            *,
            cancellation_check: Any = None,
            job_id: int | None = None,
        ):
            del cancellation_check
            worker_started.set()
            assert release_worker.wait(5)
            if job_id is None:
                runtime.sync_file(path, ())
            return SimpleNamespace(status="completed")

    runtime._indexing_service = QueueRaceService()

    runtime.index_file_async(source)
    assert worker_started.wait(5)
    runtime.delete_file(str(source))
    release_worker.set()
    runtime._index_queue.join()

    assert runtime.session_factory is not None
    with runtime.session_factory() as session:
        assert session.scalar(
            select(File).where(File.canonical_path == str(source.resolve()))
        ) is None


def test_runtime_deletion_cancels_slow_active_embedding(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    runtime = initialize_modern_runtime(
        paths,
        ReloadableConfig(paths),
        "password",
        start_readiness=False,
    )
    source = tmp_path / "active.txt"
    source.write_text("source text", encoding="utf-8")
    runtime.sync_file(str(source), ())
    assert runtime.session_factory is not None
    document = ExtractedDocument(
        file_path=str(source.resolve()),
        file_hash=sha256(source.read_bytes()).hexdigest(),
        parser_version="test",
        status="complete",
        pages=(
            ExtractedPage(
                number=1,
                ordinal=0,
                text="source text",
                markdown="source text",
            ),
        ),
    )

    class Extractor:
        def extract(self, file_path: str) -> ExtractedDocument:
            assert Path(file_path) == source.resolve()
            return document

    embed_started = Event()
    release_embed = Event()

    class BlockingGateway:
        async def embed(
            self,
            model: str,
            text: str,
            *,
            dimensions: int | None = None,
            truncate: bool = False,
            keep_alive: str = "5m",
        ) -> tuple[tuple[float, ...],]:
            del model, truncate, keep_alive
            assert text == "source text"
            embed_started.set()
            assert release_embed.wait(5)
            assert dimensions is not None
            return (tuple(0.0 for _ in range(dimensions)),)

    repository = IndexingRepository(runtime.session_factory)
    checkpoints_after_delete = 0
    deleted = False
    original_checkpoint = repository.checkpoint

    def tracked_checkpoint(*args, **kwargs):
        nonlocal checkpoints_after_delete
        if deleted:
            checkpoints_after_delete += 1
        return original_checkpoint(*args, **kwargs)

    repository.checkpoint = tracked_checkpoint  # type: ignore[method-assign]
    service = IndexingService(
        repository,
        Extractor(),
        embedding_gateway=BlockingGateway(),
        embedding_profile=ModelProfile(
            role="embedding",
            model="embeddinggemma-2:270m",
            digest="sha256:embedding",
            context_length=1_000,
            dimensions=256,
        ),
        recover_on_startup=False,
    )
    active_cancellation_check = None
    original_reindex = service.reindex

    def tracked_reindex(
        path: str,
        *,
        cancellation_check: Any = None,
        job_id: int | None = None,
    ):
        nonlocal active_cancellation_check
        active_cancellation_check = cancellation_check
        return original_reindex(
            path,
            cancellation_check=cancellation_check,
            job_id=job_id,
        )

    service.reindex = tracked_reindex  # type: ignore[method-assign]
    runtime._indexing_service = service

    runtime.index_file_async(source)
    assert embed_started.wait(5)
    runtime.delete_file(str(source))
    deleted = True
    cancellation_detected = bool(
        active_cancellation_check is not None and active_cancellation_check()
    )
    release_embed.set()
    runtime._index_queue.join()

    assert cancellation_detected
    assert checkpoints_after_delete == 0
    with runtime.session_factory() as session:
        assert session.scalar(
            select(File).where(File.canonical_path == str(source.resolve()))
        ) is None
        vector_count = session.execute(
            text("SELECT COUNT(*) FROM chunk_embeddings_256")
        ).scalar_one()
        assert vector_count == 0


def test_legacy_commit_failure_does_not_touch_modern_database(monkeypatch) -> None:
    events: list[str] = []

    class LegacySession:
        def commit(self) -> None:
            events.append("legacy-commit")
            raise RuntimeError("commit failed")

    class Modern:
        def sync_tag(self, name: str, color: str | None) -> None:
            events.append(f"modern-tag:{name}")

    manager_class = _manager_class(monkeypatch)
    manager = manager_class.__new__(manager_class)
    manager.db_session = LegacySession()
    manager.modern_runtime = Modern()
    manager.logger = logging.getLogger("startup-commit-failure-test")

    try:
        manager._commit_legacy_changes(tag_upserts=[("research", "#123456")])
    except RuntimeError:
        pass
    else:
        raise AssertionError("The legacy commit error should propagate.")

    assert events == ["legacy-commit"]


def test_modern_runtime_sync_updates_tags_and_exact_file_associations(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    runtime = initialize_modern_runtime(
        paths,
        ReloadableConfig(paths),
        "password",
        start_readiness=False,
    )

    runtime.sync_tag("research", "#123456")
    runtime.sync_tag("reference", "#abcdef")
    runtime.sync_file(
        r"C:\library\a.pdf",
        [("research", "#123456"), ("reference", "#abcdef")],
    )
    runtime.sync_file(
        r"C:\library\a.pdf",
        [("reference", "#999999")],
    )
    runtime.delete_tag("reference")

    assert runtime.session_factory is not None
    with runtime.session_factory() as session:
        file = session.scalar(select(File))
        assert file is not None
        assert [row[0] for row in session.execute(
            select(Tag.name).join(FileTag).where(FileTag.file_id == file.id)
        )] == []
        assert session.scalar(select(Tag).where(Tag.name == "reference")) is None


def test_readiness_listener_receives_checking_then_ready(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = SimpleNamespace(
        get_lmstudio_models=lambda: {
            "generation": "generation-a",
            "decision": None,
            "embedding": None,
        }
    )
    runtime = ModernRuntime(paths, object(), config=config)
    generation = ModelProfile(
        role="generation",
        model="generation-a",
        digest="sha256:generation-a",
        context_length=32_768,
        capabilities=("completion",),
    )
    report = ReadinessReport(
        ready=True,
        provider="lmstudio",
        profiles=(generation,),
        selected_models=RequiredModels(generation=generation.model),
        lm_studio=LMStudioReadiness(
            available=True,
            base_url="http://localhost:1234/v1",
        ),
    )

    async def check_readiness(gateway, required):
        del gateway, required
        return report

    monkeypatch.setattr(runtime, "_check_readiness", check_readiness)
    states: list = []
    runtime.add_readiness_listener(states.append)

    runtime.start_readiness().result(timeout=5)

    assert [state.status for state in states] == ["checking", "ready"]
    assert states[-1].report is report
    assert states[-1].reason is None


def test_readiness_listener_publishes_error_without_session_factory(
    tmp_path, monkeypatch
) -> None:
    runtime = ModernRuntime(_paths(tmp_path, monkeypatch), None)
    states: list = []
    runtime.add_readiness_listener(states.append)

    assert runtime.start_readiness().result(timeout=5) is None

    assert [state.status for state in states] == ["error"]
    assert states[0].report is None
    assert states[0].reason


def test_late_readiness_listener_receives_last_published_state(
    tmp_path, monkeypatch
) -> None:
    runtime = ModernRuntime(_paths(tmp_path, monkeypatch), None)
    assert runtime.start_readiness().result(timeout=5) is None

    states: list = []
    runtime.add_readiness_listener(states.append)

    assert [state.status for state in states] == ["error"]


def test_readiness_listener_publishes_no_models_without_selections(
    tmp_path, monkeypatch
) -> None:
    config = SimpleNamespace(
        get_lmstudio_models=lambda: {
            "generation": None,
            "decision": None,
            "embedding": None,
        }
    )
    runtime = ModernRuntime(
        _paths(tmp_path, monkeypatch),
        object(),
        config=config,
    )

    async def check_readiness(gateway, required):
        del gateway, required
        return ReadinessReport(ready=False, provider="lmstudio")

    monkeypatch.setattr(runtime, "_check_readiness", check_readiness)
    states: list = []
    runtime.add_readiness_listener(states.append)

    runtime.start_readiness().result(timeout=5)

    assert [state.status for state in states] == ["checking", "no_models"]


def test_readiness_listener_publishes_not_ready_for_unready_report(
    tmp_path, monkeypatch
) -> None:
    config = SimpleNamespace(
        get_lmstudio_models=lambda: {
            "generation": "generation-a",
            "decision": None,
            "embedding": None,
        }
    )
    runtime = ModernRuntime(_paths(tmp_path, monkeypatch), object(), config=config)

    async def check_readiness(gateway, required):
        del gateway, required
        return ReadinessReport(ready=False, provider="lmstudio")

    monkeypatch.setattr(runtime, "_check_readiness", check_readiness)
    states: list = []
    runtime.add_readiness_listener(states.append)

    runtime.start_readiness().result(timeout=5)

    assert [state.status for state in states] == ["checking", "not_ready"]
    assert states[-1].report is not None


def test_readiness_listener_publishes_error_when_check_raises(
    tmp_path, monkeypatch
) -> None:
    config = SimpleNamespace(
        get_lmstudio_models=lambda: {
            "generation": "generation-a",
            "decision": None,
            "embedding": None,
        }
    )
    runtime = ModernRuntime(_paths(tmp_path, monkeypatch), object(), config=config)

    async def check_readiness(gateway, required):
        del gateway, required
        raise RuntimeError("boom")

    monkeypatch.setattr(runtime, "_check_readiness", check_readiness)
    states: list = []
    runtime.add_readiness_listener(states.append)

    runtime.start_readiness().result(timeout=5)

    assert [state.status for state in states] == ["checking", "error"]
    assert states[-1].reason == "RuntimeError: modern readiness is unavailable."


def test_readiness_listener_ignores_superseded_check(tmp_path, monkeypatch) -> None:
    config = SimpleNamespace(
        get_lmstudio_models=lambda: {
            "generation": "generation-a",
            "decision": None,
            "embedding": None,
        }
    )
    runtime = ModernRuntime(_paths(tmp_path, monkeypatch), object(), config=config)
    first_started = threading.Event()
    release_first = threading.Event()
    call_count = 0

    async def check_readiness(gateway, required):
        nonlocal call_count
        del gateway, required
        call_count += 1
        if call_count == 1:
            first_started.set()
            release_first.wait(timeout=5)
            return ReadinessReport(ready=False, provider="lmstudio")
        return ReadinessReport(
            ready=True,
            provider="lmstudio",
            lm_studio=LMStudioReadiness(
                available=True,
                base_url="http://localhost:1235/v1",
            ),
        )

    monkeypatch.setattr(runtime, "_check_readiness", check_readiness)
    states: list = []
    runtime.add_readiness_listener(states.append)

    stale_start = runtime.start_readiness()
    stale_thread = runtime._readiness_thread
    assert first_started.wait(timeout=5)
    runtime.start_readiness().result(timeout=5)
    release_first.set()
    stale_start.result(timeout=5)
    assert stale_thread is not None
    stale_thread.join(timeout=5)

    assert [state.status for state in states] == ["checking", "checking", "ready"]


def test_readiness_future_resolves_after_terminal_state_is_published(
    tmp_path, monkeypatch
) -> None:
    config = SimpleNamespace(
        get_lmstudio_models=lambda: {
            "generation": "generation-a",
            "decision": None,
            "embedding": None,
        }
    )
    runtime = ModernRuntime(_paths(tmp_path, monkeypatch), object(), config=config)

    async def check_readiness(gateway, required):
        del gateway, required
        return ReadinessReport(
            ready=True,
            provider="lmstudio",
            lm_studio=LMStudioReadiness(
                available=True,
                base_url="http://localhost:1235/v1",
            ),
        )

    monkeypatch.setattr(runtime, "_check_readiness", check_readiness)
    future_holder: dict[str, Future] = {}
    future_ready = threading.Event()
    future_done_during_ready: list[bool] = []

    def listener(state) -> None:
        if state.status == "ready":
            future_ready.wait(timeout=5)
            future_done_during_ready.append(future_holder["future"].done())

    runtime.add_readiness_listener(listener)
    future_holder["future"] = runtime.start_readiness()
    future_ready.set()
    future_holder["future"].result(timeout=5)

    assert future_done_during_ready == [False]


def test_failing_readiness_listener_is_logged_and_does_not_block_others(
    tmp_path, monkeypatch
) -> None:
    from file_tagger import modern_context

    runtime = ModernRuntime(_paths(tmp_path, monkeypatch), None)

    def broken_listener(state) -> None:
        raise RuntimeError(f"listener broke on {state.status}")

    warnings: list[str] = []
    monkeypatch.setattr(
        modern_context.logger,
        "warning",
        lambda message, *args, **kwargs: warnings.append(message),
    )
    states: list = []
    runtime.add_readiness_listener(broken_listener)
    runtime.add_readiness_listener(states.append)

    runtime.start_readiness().result(timeout=5)

    assert [state.status for state in states] == ["error"]
    assert warnings == ["A readiness state listener failed."]


def test_readiness_thread_does_not_block_runtime_initialization(
    tmp_path, monkeypatch
) -> None:
    started: list[bool] = []
    paths = _paths(tmp_path, monkeypatch)

    class NonBlockingRuntime(ModernRuntime):
        def start_readiness(self) -> None:
            started.append(True)

    monkeypatch.setattr(
        "file_tagger.modern_context.ModernRuntime",
        NonBlockingRuntime,
    )

    runtime = initialize_modern_runtime(
        paths,
        ReloadableConfig(paths),
        "password",
    )

    assert runtime is not None
    assert started == [True]


def test_lmstudio_readiness_publishes_indexing_and_tagging_services(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    paths.ensure_directories()
    upgrade_database(paths.database)
    config = ProviderConfig(paths)
    runtime = ModernRuntime(
        paths,
        create_session_factory(paths.database),
        config=config,
    )
    selected = RequiredModels(
        embedding="embedding-a",
        decision="decision-a",
        generation="generation-a",
    )
    report = ReadinessReport(
        ready=True,
        provider="lmstudio",
        profiles=(
            ModelProfile(
                role="embedding",
                model="embedding-a",
                digest="sha256:embedding-a",
                context_length=8192,
                dimensions=768,
                capabilities=("embedding",),
            ),
            ModelProfile(
                role="decision",
                model="decision-a",
                digest="sha256:decision-a",
                context_length=8192,
                capabilities=("systemone",),
            ),
            ModelProfile(
                role="generation",
                model="generation-a",
                digest="sha256:generation-a",
                context_length=8192,
                capabilities=("completion",),
            ),
        ),
        selected_models=selected,
    )

    async def ready(gateway, selections):
        del gateway, selections
        return report

    monkeypatch.setattr(runtime, "_check_readiness", ready)

    completed = runtime.start_readiness()

    assert completed.result(timeout=5) is report
    assert runtime.readiness is not None
    assert runtime.readiness.ready is True
    assert runtime.candidate_model == "generation-a"
    assert runtime.decision_model == "decision-a"
    assert runtime.embedding_gateway is not None
    assert runtime.candidate_gateway is not None
    assert runtime.decision_gateway is not None
    assert runtime._indexing_service is not None


def test_runtime_persists_model_selections_and_refreshes(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    config = ProviderConfig(paths)
    runtime = ModernRuntime(
        paths,
        object(),  # type: ignore[arg-type]
        config=config,
    )
    refreshed: list[RequiredModels | None] = []
    profiles = (
        ModelProfile(
            role="embedding",
            model="embeddinggemma-2:440m",
            digest="embedding",
            context_length=8192,
            dimensions=512,
            capabilities=("embedding",),
        ),
        ModelProfile(
            role="decision",
            model="tev1:4b",
            digest="decision",
            context_length=8192,
            capabilities=("systemone",),
        ),
        ModelProfile(
            role="generation",
            model="gemma4:e2b",
            digest="generation",
            context_length=8192,
            capabilities=("completion",),
        ),
    )
    runtime.readiness = ReadinessReport(
        ready=True,
        profiles=profiles,
        ollama=OllamaReadiness(
            available=True,
            version="0.35.0",
            base_url="http://127.0.0.1:11434",
        ),
    )

    def start_readiness():
        refreshed.append(runtime.required_models)
        return None

    monkeypatch.setattr(runtime, "start_readiness", start_readiness)
    selected = {
        "embedding": "embeddinggemma-2:440m",
        "decision": "tev1:4b",
        "generation": "gemma4:e2b",
    }

    runtime.apply_model_selections(selected)
    assert runtime.readiness is None
    assert runtime.selected_profile("embedding") is None
    assert refreshed == []
    restarted = ModernRuntime(
        paths,
        object(),  # type: ignore[arg-type]
        config=config,
    )

    assert refreshed == []
    assert restarted.model_overrides == selected


def test_runtime_resolves_active_profile_by_selection_not_catalog_order(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    runtime = ModernRuntime(paths, object())  # type: ignore[arg-type]
    selected = RequiredModels(
        embedding="embedding-a",
        decision="decision-a",
        generation="generation-a",
    )
    embedding_a = ModelProfile(
        role="embedding",
        model="embedding-a",
        digest="embedding-a-digest",
        context_length=8192,
        dimensions=256,
        capabilities=("embedding",),
    )
    embedding_b = ModelProfile(
        role="embedding",
        model="embedding-b",
        digest="embedding-b-digest",
        context_length=8192,
        dimensions=512,
        capabilities=("embedding",),
    )
    runtime.required_models = selected
    runtime.readiness = ReadinessReport(
        ready=True,
        profiles=(embedding_a, embedding_b),
        selected_models=selected,
    )

    assert runtime.embedding_profile == embedding_a
    assert runtime.embedding_profile != embedding_b


def test_runtime_does_not_expose_blocked_embedding_profile(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    runtime = ModernRuntime(paths, object())  # type: ignore[arg-type]
    selected = RequiredModels(
        embedding="embedding-unsupported",
        decision="decision-a",
        generation="generation-a",
    )
    runtime.required_models = selected
    runtime.readiness = ReadinessReport(
        ready=False,
        blocked_roles=("indexing", "search"),
        blocked_model_roles=("embedding",),
        profiles=(
            ModelProfile(
                role="embedding",
                model="embedding-unsupported",
                digest="embedding-unsupported-digest",
                context_length=8192,
                dimensions=512,
                capabilities=("embedding",),
            ),
        ),
        selected_models=selected,
    )

    assert runtime.embedding_profile is None


def test_modern_runtime_search_uses_active_profile_and_embedding_gateway(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    session = SimpleNamespace(close=lambda: None)

    class Factory:
        def __call__(self):
            return session

    runtime = ModernRuntime(paths, Factory())  # type: ignore[arg-type]
    profile = ModelProfile(
        role="embedding",
        model="embedding-active",
        digest="embedding-active-digest",
        context_length=8192,
        dimensions=256,
        capabilities=("embedding",),
    )
    selected = RequiredModels(
        embedding=profile.model,
        decision="decision-active",
        generation="generation-active",
    )
    runtime.required_models = selected
    runtime.readiness = ReadinessReport(
        ready=True,
        profiles=(profile,),
        selected_models=selected,
    )
    gateway = object()
    runtime._embedding_gateway = gateway
    calls: list[tuple[Any, ...]] = []
    expected = (SimpleNamespace(path="C:\\library\\guide.md"),)

    class FakeHybridSearch:
        def __init__(self, selected_session, *, embedding_profile):
            calls.append(("hybrid", selected_session, embedding_profile))

    monkeypatch.setattr(
        "file_tagger.modern_context.HybridSearch",
        FakeHybridSearch,
    )

    def execute(
        plan,
        search,
        *,
        embedding_gateway,
        embedding_profile,
        model_digest,
        index_version,
        per_query_limit,
        limit,
        max_sections_per_file,
    ):
        calls.append(
            (
                "execute",
                plan,
                search,
                embedding_gateway,
                embedding_profile,
                model_digest,
                index_version,
                per_query_limit,
                limit,
                max_sections_per_file,
            )
        )
        return expected

    monkeypatch.setattr(
        "file_tagger.modern_context.execute_search_plan",
        execute,
    )
    monkeypatch.setattr(
        "file_tagger.modern_context.merge_results",
        lambda values, *, limit: tuple(values),
    )

    results = runtime.search_content(
        "query",
        tags=("research",),
        use_and=True,
        limit=7,
    )

    assert results == expected
    assert calls[0] == ("hybrid", session, profile)
    assert calls[1][3:5] == (gateway, profile)
    assert calls[1][5:7] == (
        profile.digest,
        profile.default_index_version,
    )


def test_modern_runtime_evicts_contextual_service_and_closes_session(
    tmp_path,
    monkeypatch,
) -> None:
    closed = []

    class FakeSession:
        def close(self) -> None:
            closed.append(self)

    class FakeFactory:
        def __call__(self):
            return FakeSession()

    class FakeSearch:
        def __init__(self, *args, **kwargs):
            del args, kwargs

    class FakeRag:
        def __init__(self, *args, **kwargs):
            del args, kwargs

    monkeypatch.setattr("file_tagger.modern_context.HybridSearch", FakeSearch)
    monkeypatch.setattr("file_tagger.modern_context.RagService", FakeRag)

    runtime = ModernRuntime(_paths(tmp_path, monkeypatch), FakeFactory())
    runtime._contextual_rag_cache_limit = 2
    profile = ModelProfile(
        role="embedding",
        model="embedding-active",
        digest="sha256:embedding",
        context_length=4096,
        capabilities=("embedding",),
    )
    generation = ModelProfile(
        role="generation",
        model="generation-active",
        digest="sha256:generation",
        context_length=4096,
        capabilities=("completion",),
    )

    runtime._get_contextual_rag_service("conversation-1", profile=profile, generation_profile=generation)
    runtime._get_contextual_rag_service("conversation-2", profile=profile, generation_profile=generation)
    runtime._get_contextual_rag_service("conversation-3", profile=profile, generation_profile=generation)

    assert "conversation-1" not in runtime._contextual_rag_services
    assert len(closed) == 1

    runtime.close_contextual_session("conversation-2")

    assert "conversation-2" not in runtime._contextual_rag_services
    assert len(closed) == 2


def test_modern_runtime_timeout_retires_bundle_until_last_worker_ends(
    tmp_path,
    monkeypatch,
) -> None:
    sessions_closed = []
    rag_sessions_closed = []

    class FakeSession:
        def close(self) -> None:
            sessions_closed.append(self)

    class FakeFactory:
        def __call__(self):
            return FakeSession()

    class FakeSearch:
        def __init__(self, *args, **kwargs):
            del args, kwargs

    class FakeRag:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def close_session(self, session_id: str) -> None:
            rag_sessions_closed.append(session_id)

    monkeypatch.setattr("file_tagger.modern_context.HybridSearch", FakeSearch)
    monkeypatch.setattr("file_tagger.modern_context.RagService", FakeRag)

    runtime = ModernRuntime(_paths(tmp_path, monkeypatch), FakeFactory())
    profile = ModelProfile(
        role="embedding",
        model="embedding-active",
        digest="sha256:embedding",
        context_length=4096,
        capabilities=("embedding",),
    )
    generation = ModelProfile(
        role="generation",
        model="generation-active",
        digest="sha256:generation",
        context_length=4096,
        capabilities=("completion",),
    )

    conversation_id, _rag, stale_epoch = runtime._begin_contextual_rag_use(
        "conversation-1",
        profile=profile,
        generation_profile=generation,
    )

    runtime.close_contextual_session(conversation_id, timeout=0.0)
    runtime.close_contextual_session(conversation_id, timeout=0.0)

    assert rag_sessions_closed == []
    assert sessions_closed == []
    assert conversation_id in runtime._retired_contextual_rag

    with pytest.raises(ModernSearchUnavailable, match="retired"):
        runtime._get_contextual_rag_service(
            conversation_id,
            profile=profile,
            generation_profile=generation,
            expected_epoch=stale_epoch,
        )

    runtime._end_contextual_rag_use(conversation_id, stale_epoch)
    runtime._end_contextual_rag_use(conversation_id, stale_epoch)

    assert rag_sessions_closed == ["conversation-1"]
    assert len(sessions_closed) == 1
    assert conversation_id not in runtime._retired_contextual_rag


def test_modern_runtime_close_before_cache_insert_retires_future_worker(
    tmp_path,
    monkeypatch,
) -> None:
    import threading

    created = []
    factory_entered = threading.Event()
    release_factory = threading.Event()

    class FakeSession:
        def close(self) -> None:
            created.append("closed")

    class FakeFactory:
        def __call__(self):
            created.append("factory")
            factory_entered.set()
            assert release_factory.wait(1)
            return FakeSession()

    class FakeSearch:
        def __init__(self, *args, **kwargs):
            del args, kwargs

    class FakeRag:
        def __init__(self, *args, **kwargs):
            del args, kwargs

    monkeypatch.setattr("file_tagger.modern_context.HybridSearch", FakeSearch)
    monkeypatch.setattr("file_tagger.modern_context.RagService", FakeRag)

    runtime = ModernRuntime(_paths(tmp_path, monkeypatch), FakeFactory())
    profile = ModelProfile(
        role="embedding",
        model="embedding-active",
        digest="sha256:embedding",
        context_length=4096,
        capabilities=("embedding",),
    )
    generation = ModelProfile(
        role="generation",
        model="generation-active",
        digest="sha256:generation",
        context_length=4096,
        capabilities=("completion",),
    )

    outcome = []

    def begin():
        try:
            runtime._begin_contextual_rag_use(
                "conversation-before-cache",
                profile=profile,
                generation_profile=generation,
            )
        except Exception as exc:
            outcome.append(exc)

    worker = threading.Thread(target=begin)
    worker.start()
    assert factory_entered.wait(1)

    runtime.close_contextual_session("conversation-before-cache")
    assert runtime._contextual_rag_epochs["conversation-before-cache"] == 1
    release_factory.set()
    worker.join(1)

    assert not worker.is_alive()
    assert len(outcome) == 1
    assert isinstance(outcome[0], ModernSearchUnavailable)
    assert "retired" in str(outcome[0])
    assert created == ["factory", "closed"]
    assert "conversation-before-cache" not in runtime._contextual_rag_services


def test_modern_runtime_active_stream_blocks_eviction_and_close(
    tmp_path,
    monkeypatch,
) -> None:
    import threading

    class FakeSession:
        def close(self) -> None:
            pass

    class FakeFactory:
        def __call__(self):
            return FakeSession()

    class FakeSearch:
        def __init__(self, *args, **kwargs):
            del args, kwargs

    class FakeRag:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def close_session(self, session_id: str) -> None:
            del session_id

    monkeypatch.setattr("file_tagger.modern_context.HybridSearch", FakeSearch)
    monkeypatch.setattr("file_tagger.modern_context.RagService", FakeRag)

    runtime = ModernRuntime(_paths(tmp_path, monkeypatch), FakeFactory())
    runtime._contextual_rag_cache_limit = 1
    profile = ModelProfile(
        role="embedding",
        model="embedding-active",
        digest="sha256:embedding",
        context_length=4096,
        capabilities=("embedding",),
    )
    generation = ModelProfile(
        role="generation",
        model="generation-active",
        digest="sha256:generation",
        context_length=4096,
        capabilities=("completion",),
    )

    conversation_id, _rag, epoch = runtime._begin_contextual_rag_use(
        "conversation-1",
        profile=profile,
        generation_profile=generation,
    )
    entered = threading.Event()
    entered.set()

    eviction = threading.Thread(
        target=runtime._begin_contextual_rag_use,
        args=("conversation-2",),
        kwargs={"profile": profile, "generation_profile": generation},
    )
    eviction.start()
    entered.wait(1)
    eviction.join(timeout=0.05)

    assert eviction.is_alive()
    assert "conversation-1" in runtime._contextual_rag_services

    runtime._end_contextual_rag_use(conversation_id, epoch)
    eviction.join(timeout=1)

    assert not eviction.is_alive()


def test_modern_runtime_reuses_contextual_rag_service_for_conversation(
    tmp_path,
    monkeypatch,
) -> None:
    created = []

    class FakeSession:
        def close(self) -> None:
            pass

    class FakeFactory:
        def __call__(self):
            return FakeSession()

    class FakeSearch:
        def __init__(self, *args, **kwargs):
            del args, kwargs

    class FakeRag:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            created.append(self)

    monkeypatch.setattr("file_tagger.modern_context.HybridSearch", FakeSearch)
    monkeypatch.setattr("file_tagger.modern_context.RagService", FakeRag)

    runtime = ModernRuntime(_paths(tmp_path, monkeypatch), FakeFactory())
    profile = ModelProfile(
        role="embedding",
        model="embedding-active",
        digest="sha256:embedding",
        context_length=4096,
        capabilities=("embedding",),
    )
    generation = ModelProfile(
        role="generation",
        model="generation-active",
        digest="sha256:generation",
        context_length=4096,
        capabilities=("completion",),
    )

    first_id, first = runtime._get_contextual_rag_service(
        "conversation-1",
        profile=profile,
        generation_profile=generation,
    )
    second_id, second = runtime._get_contextual_rag_service(
        "conversation-1",
        profile=profile,
        generation_profile=generation,
    )

    assert first_id == second_id == "conversation-1"
    assert first is second
    assert len(created) == 1


def test_contextual_rag_search_identity_uses_embedding_digest(
    tmp_path,
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeSession:
        def close(self) -> None:
            pass

    class FakeFactory:
        def __call__(self):
            return FakeSession()

    class FakeSearch:
        def __init__(self, *args, **kwargs):
            del args, kwargs

    class FakeRag:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("file_tagger.modern_context.HybridSearch", FakeSearch)
    monkeypatch.setattr("file_tagger.modern_context.RagService", FakeRag)

    runtime = ModernRuntime(_paths(tmp_path, monkeypatch), FakeFactory())
    profile = ModelProfile(
        role="embedding",
        model="embedding-active",
        digest="sha256:embedding",
        context_length=4096,
        capabilities=("embedding",),
        dimensions=768,
    )
    generation = ModelProfile(
        role="generation",
        model="generation-active",
        digest="sha256:generation",
        context_length=4096,
        capabilities=("completion",),
    )

    runtime._get_contextual_rag_service(
        "conversation-1",
        profile=profile,
        generation_profile=generation,
    )

    # Search results are indexed by the embedding digest; the generation
    # digest must never be used as the index identity.
    assert captured["model_digest"] == "sha256:embedding"


def test_modern_runtime_search_reports_unavailable_without_active_profile(
    tmp_path, monkeypatch
) -> None:
    runtime = ModernRuntime(_paths(tmp_path, monkeypatch), object())  # type: ignore[arg-type]

    with pytest.raises(ModernSearchUnavailable):
        runtime.search_content("query")


def _ready_embedding_report() -> ReadinessReport:
    selected = RequiredModels(
        embedding="embedding-a",
        decision="decision-a",
        generation="generation-a",
    )
    return ReadinessReport(
        ready=True,
        provider="lmstudio",
        profiles=(
            ModelProfile(
                role="embedding",
                model="embedding-a",
                digest="sha256:embedding-a",
                context_length=8192,
                dimensions=768,
                capabilities=("embedding",),
            ),
            ModelProfile(
                role="decision",
                model="decision-a",
                digest="sha256:decision-a",
                context_length=8192,
                capabilities=("systemone",),
            ),
            ModelProfile(
                role="generation",
                model="generation-a",
                digest="sha256:generation-a",
                context_length=8192,
                capabilities=("completion",),
            ),
        ),
        selected_models=selected,
    )


def test_search_waits_for_in_flight_readiness_check(tmp_path, monkeypatch) -> None:
    paths = _paths(tmp_path, monkeypatch)
    paths.ensure_directories()
    upgrade_database(paths.database)
    runtime = ModernRuntime(
        paths,
        create_session_factory(paths.database),
        config=ProviderConfig(paths),
    )
    report = _ready_embedding_report()
    check_started = threading.Event()
    release_check = threading.Event()

    async def check_readiness(gateway, required):
        del gateway, required
        check_started.set()
        release_check.wait(timeout=5)
        return report

    monkeypatch.setattr(runtime, "_check_readiness", check_readiness)
    monkeypatch.setattr(
        "file_tagger.modern_context.execute_search_plan",
        lambda *args, **kwargs: [],
    )

    runtime.start_readiness()
    assert check_started.wait(timeout=5)
    release = threading.Timer(0.05, release_check.set)
    release.start()
    try:
        assert not runtime.search_content("query")
    finally:
        release.cancel()

    assert runtime.embedding_profile is not None


def test_search_starts_readiness_check_when_state_is_stale_unavailable(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    paths.ensure_directories()
    upgrade_database(paths.database)
    runtime = ModernRuntime(
        paths,
        create_session_factory(paths.database),
        config=ProviderConfig(paths),
    )
    report = _ready_embedding_report()
    checks: list[str] = []

    async def check_readiness(gateway, required):
        del gateway, required
        checks.append("checked")
        return report

    monkeypatch.setattr(runtime, "_check_readiness", check_readiness)
    monkeypatch.setattr(
        "file_tagger.modern_context.execute_search_plan",
        lambda *args, **kwargs: [],
    )
    runtime._unavailable_reason = "RuntimeError: modern readiness is unavailable."

    assert not runtime.search_content("query")
    assert checks == ["checked"]
    assert runtime._unavailable_reason is None


def test_manager_content_search_never_constructs_legacy_vector_search(
    qtbot, monkeypatch, tmp_path
) -> None:
    manager_class = _manager_class(monkeypatch)
    manager = manager_class.__new__(manager_class)
    file_tag_manager = sys.modules["file_tagger.file_tag_manager"]
    file_tag_manager.QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    source = tmp_path / "search-fixture.txt"
    source.write_text("modern", encoding="utf-8")
    calls: list[tuple[str, tuple[str, ...], bool, int]] = []

    class Runtime:
        def search_content(self, query, *, tags=(), use_and=True, limit=20):
            calls.append((query, tuple(tags), use_and, limit))
            return (
                {
                    "path": str(source),
                    "score": 0.9,
                    "summary": "modern result",
                    "snippets": ["modern"],
                    "tags": [],
                },
            )

    manager.modern_runtime = Runtime()
    manager.vector_search = SimpleNamespace(
        search=lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("legacy VectorSearch must not be used")
        )
    )
    tab = manager.create_rag_search_tab()
    qtbot.addWidget(tab)
    manager.query_input.setText("modern")

    try:
        manager.search_by_content()
        qtbot.waitUntil(lambda: bool(calls))
        qtbot.waitUntil(lambda: bool(manager.current_search_results))
    finally:
        source.unlink(missing_ok=True)

    assert calls == [("modern", (), True, 10)]
    assert manager.current_search_results[0]["summary"] == "modern result"
    assert manager.rag_search_results.count() > 0


def test_chat_with_results_scopes_dialog_to_checked_results(
    qtbot, monkeypatch
) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QListWidgetItem

    manager_class = _manager_class(monkeypatch)
    manager = manager_class.__new__(manager_class)
    file_tag_manager = sys.modules["file_tagger.file_tag_manager"]
    file_tag_manager.QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    opened: list[dict[str, object]] = []
    messages: list[str] = []

    class FakeDialog:
        def __init__(self, parent, **kwargs):
            opened.append(kwargs)

        def setAttribute(self, *_args):
            pass

        def open(self):
            pass

    monkeypatch.setattr(file_tag_manager, "ContextualSearchDialog", FakeDialog)
    monkeypatch.setattr(
        file_tag_manager.QMessageBox,
        "information",
        lambda _parent, title, _text: messages.append(title),
    )
    results = [{"path": f"C:\\docs\\{name}.md"} for name in ("a", "b", "c")]
    manager.current_search_results = results
    manager.result_document_items = {}
    for result in results:
        item = QListWidgetItem(result["path"])
        item.setCheckState(Qt.CheckState.Unchecked)
        manager.result_document_items[result["path"]] = item

    manager.chat_with_results()
    assert opened == []
    assert messages == ["No Documents Selected"]

    manager.result_document_items[results[2]["path"]].setCheckState(Qt.CheckState.Checked)
    manager.result_document_items[results[0]["path"]].setCheckState(Qt.CheckState.Checked)
    manager.chat_with_results()

    assert [kwargs["scope_paths"] for kwargs in opened] == [
        (results[0]["path"], results[2]["path"]),
    ]


def test_content_results_render_one_card_per_file_and_gate_chat_selection(
    qtbot, monkeypatch, tmp_path
) -> None:
    from PySide6.QtCore import Qt
    from file_tagger.ui.result_cards import RESULT_ROLE

    manager_class = _manager_class(monkeypatch)
    manager = manager_class.__new__(manager_class)
    file_tag_manager = sys.modules["file_tagger.file_tag_manager"]
    file_tag_manager.QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    tab = manager.create_rag_search_tab()
    qtbot.addWidget(tab)
    paths = []
    for name in ("a", "b", "c", "d"):
        path = tmp_path / f"{name}.txt"
        path.write_text(name, encoding="utf-8")
        paths.append(str(path))
    results = [
        {"path": path, "score": 0.9, "summary": "s", "snippets": ["x"], "tags": ["t"]}
        for path in paths
    ]

    manager._render_content_search_results(results)

    assert manager.rag_search_results.count() == len(paths)
    first = manager.rag_search_results.item(0)
    assert first.data(RESULT_ROLE)["path"] == paths[0]
    assert first.checkState() == Qt.CheckState.Unchecked
    assert manager.chat_results_btn.isEnabled() is False

    for i in range(3):
        manager.rag_search_results.item(i).setCheckState(Qt.CheckState.Checked)
    assert manager.chat_results_btn.isEnabled() is True

    manager.rag_search_results.item(3).setCheckState(Qt.CheckState.Checked)
    assert manager.chat_results_btn.isEnabled() is False
    assert manager.selection_label.text() == "4 selected (chat allows up to 3)"

    manager._clear_result_selection()
    assert manager.chat_results_btn.isEnabled() is False
    assert manager.clear_selection_btn.isEnabled() is False


def test_manager_content_search_runs_runtime_work_on_qthread(
    qtbot, monkeypatch, tmp_path
) -> None:
    from PySide6.QtCore import QThread

    manager_class = _manager_class(monkeypatch)
    manager = manager_class.__new__(manager_class)
    file_tag_manager = sys.modules["file_tagger.file_tag_manager"]
    file_tag_manager.QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    source = tmp_path / "threaded-search.txt"
    source.write_text("modern", encoding="utf-8")
    entered = Event()
    release = Event()
    worker_threads: list[object] = []

    class Runtime:
        def search_content(
            self,
            query,
            *,
            tags=(),
            use_and=True,
            limit=20,
            cancellation_check=None,
        ):
            del query, tags, use_and, limit, cancellation_check
            worker_threads.append(QThread.currentThread())
            entered.set()
            assert release.wait(2)
            return (
                {
                    "path": str(source),
                    "score": 0.9,
                    "summary": "threaded result",
                    "snippets": ["modern"],
                    "tags": [],
                },
            )

    manager.modern_runtime = Runtime()
    manager.vector_search = SimpleNamespace(
        search=lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("legacy VectorSearch must not be used")
        )
    )
    tab = manager.create_rag_search_tab()
    qtbot.addWidget(tab)
    manager.query_input.setText("modern")

    manager.search_by_content()
    assert entered.wait(1)
    assert manager.current_search_results == []
    assert worker_threads[0] is not QThread.currentThread()

    release.set()
    qtbot.waitUntil(
        lambda: bool(manager.current_search_results)
        and manager.current_search_results[0]["summary"] == "threaded result"
    )


def test_manager_content_search_cancellation_does_not_publish_results(
    qtbot, monkeypatch
) -> None:
    manager_class = _manager_class(monkeypatch)
    manager = manager_class.__new__(manager_class)
    file_tag_manager = sys.modules["file_tagger.file_tag_manager"]
    file_tag_manager.QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    entered = Event()

    class Runtime:
        def search_content(self, *args, cancellation_check=None, **kwargs):
            del args, kwargs
            entered.set()
            assert cancellation_check is not None
            while not cancellation_check():
                Event().wait(0.01)
            return ({"path": "cancelled"},)

    manager.modern_runtime = Runtime()
    tab = manager.create_rag_search_tab()
    qtbot.addWidget(tab)
    manager.query_input.setText("cancel")

    manager.search_by_content()
    assert entered.wait(1)
    manager.cancel_content_search()
    qtbot.waitUntil(lambda: manager._content_search_worker is None)

    assert manager.current_search_results == []
    assert manager.cancel_content_search_btn.isEnabled() is False
    assert manager.search_content_btn.isEnabled() is True


def test_manager_content_search_reports_modern_unavailable(
    qtbot, monkeypatch
) -> None:
    from file_tagger.file_tag_manager import FileTagManager

    manager = FileTagManager.__new__(FileTagManager)
    from PySide6.QtWidgets import QMainWindow

    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    warnings: list[str] = []
    tab = manager.create_rag_search_tab()
    qtbot.addWidget(tab)
    manager.modern_runtime = None
    manager.query_input.setText("modern")
    monkeypatch.setattr(
        "file_tagger.file_tag_manager.QMessageBox.warning",
        lambda parent, title, message: warnings.append(message),
    )

    manager.search_by_content()

    assert warnings == []
    assert "unavailable" in manager.content_search_status.text().lower()
    assert manager.current_search_results == []


def test_runtime_blocks_search_until_profile_full_reindex_is_complete(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    database = tmp_path / "runtime-profile-reindex.sqlite3"
    upgrade_database(database)
    session_factory = create_session_factory(database)
    source = tmp_path / "old-index.md"
    source.write_text("source", encoding="utf-8")
    old_profile = ModelProfile(
        role="embedding",
        model="embedding-old",
        digest="sha256:old",
        context_length=1_000,
        dimensions=256,
    )
    new_profile = ModelProfile(
        role="embedding",
        model="embedding-new",
        digest="sha256:new",
        context_length=1_000,
        dimensions=512,
    )

    class OldGateway:
        async def embed(self, *args, **kwargs):
            del args, kwargs
            return (tuple(float(index) for index in range(256)),)

    old_service = IndexingService(
        IndexingRepository(session_factory),
        extractor=SimpleNamespace(
            extract=lambda path: ExtractedDocument(
                file_path=str(path),
                file_hash=sha256(Path(path).read_bytes()).hexdigest(),
                parser="test",
                parser_version="1",
                status="complete",
                pages=(
                    ExtractedPage(
                        number=1,
                        ordinal=0,
                        text="old indexed content",
                        markdown="old indexed content",
                    ),
                ),
            )
        ),
        embedding_gateway=OldGateway(),
        embedding_profile=old_profile,
    )
    assert old_service.reindex(source).status == "completed"

    runtime = ModernRuntime(paths, session_factory)
    runtime.required_models = RequiredModels(
        embedding=new_profile.model,
        decision="decision",
        generation="generation",
    )
    runtime.readiness = ReadinessReport(
        ready=True,
        profiles=(new_profile,),
        selected_models=runtime.required_models,
    )
    runtime._embedding_gateway = object()

    with pytest.raises(ModernSearchUnavailable, match="reindex"):
        runtime.search_content("old indexed content")
    assert runtime.readiness is not None
    assert runtime.readiness.ready is False
    assert "search" in runtime.readiness.blocked_roles


def test_runtime_readiness_completion_ignores_stale_overlapping_result(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    runtime = ModernRuntime(paths, object())  # type: ignore[arg-type]
    started = (Event(), Event())
    release = (Event(), Event())
    call_count = 0
    callbacks: list[ReadinessReport | None] = []

    hardware = HardwareReport(
        cpu_architecture="AMD64",
        logical_processors=8,
        total_ram_bytes=32 * 1024**3,
        available_ram_bytes=24 * 1024**3,
        available_disk_bytes=100 * 1024**3,
    )
    monkeypatch.setattr(
        "file_tagger.modern_context.profile_hardware",
        lambda: hardware,
    )
    monkeypatch.setattr(
        "file_tagger.modern_context.IndexingService",
        lambda *args, **kwargs: SimpleNamespace(
            recover_abandoned=lambda **kwargs: ()
        ),
    )

    async def check_readiness(gateway, required):
        nonlocal call_count
        required = RequiredModels(
            embedding=required.embedding or "embedding-key",
            decision=required.decision or "decision-key",
            generation=required.generation or "generation-key",
        )
        call_index = call_count
        call_count += 1
        started[call_index].set()
        release[call_index].wait()
        return ReadinessReport(
            ready=True,
            profiles=(
                ModelProfile(
                    role="embedding",
                    model=required.embedding or "embedding-key",
                    digest=f"embedding-{call_index}",
                    context_length=8192,
                    dimensions=768,
                    capabilities=("embedding",),
                ),
            ),
            ollama=OllamaReadiness(
                available=True,
                version="0.35.0",
                base_url="http://127.0.0.1:11434",
            ),
            selected_models=required,
            warnings=(f"result-{call_index}",),
        )

    monkeypatch.setattr(runtime, "_check_readiness", check_readiness)

    first = runtime.start_readiness(callbacks.append)
    assert started[0].wait(2)
    second = runtime.start_readiness(callbacks.append)
    assert started[1].wait(2)

    release[1].set()
    assert second.result(timeout=2) is runtime.readiness
    release[0].set()
    assert first.result(timeout=2) is None

    assert runtime.readiness is not None
    assert runtime.readiness.warnings == ("result-1",)
    assert callbacks[-1] is None
    assert any(report and report.warnings == ("result-1",) for report in callbacks)


def test_overlapping_readiness_only_recovers_published_service(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    runtime = ModernRuntime(paths, object())  # type: ignore[arg-type]
    started = (Event(), Event())
    release = (Event(), Event())
    call_count = 0
    recovered_digests: list[str] = []

    hardware = HardwareReport(
        cpu_architecture="AMD64",
        logical_processors=8,
        total_ram_bytes=32 * 1024**3,
        available_ram_bytes=24 * 1024**3,
        available_disk_bytes=100 * 1024**3,
    )
    monkeypatch.setattr(
        "file_tagger.modern_context.profile_hardware",
        lambda: hardware,
    )

    class FakeIndexingService:
        def __init__(
            self,
            *args,
            embedding_profile,
            recover_on_startup=True,
            **kwargs,
        ) -> None:
            self.embedding_profile = embedding_profile
            if recover_on_startup:
                self.recover_abandoned()

        def recover_abandoned(self, *, claim_guard=None) -> tuple[()]:
            assert claim_guard is None or claim_guard()
            recovered_digests.append(self.embedding_profile.digest)
            return ()

    monkeypatch.setattr(
        "file_tagger.modern_context.IndexingService",
        FakeIndexingService,
    )

    async def check_readiness(gateway, required):
        nonlocal call_count
        required = RequiredModels(
            embedding=required.embedding or "embedding-key",
            decision=required.decision or "decision-key",
            generation=required.generation or "generation-key",
        )
        call_index = call_count
        call_count += 1
        started[call_index].set()
        release[call_index].wait()
        return ReadinessReport(
            ready=True,
            profiles=(
                ModelProfile(
                    role="embedding",
                    model=required.embedding or "embedding-key",
                    digest=f"embedding-{call_index}",
                    context_length=8192,
                    dimensions=768,
                    capabilities=("embedding",),
                ),
            ),
            ollama=OllamaReadiness(
                available=True,
                version="0.35.0",
                base_url="http://127.0.0.1:11434",
            ),
            selected_models=required,
        )

    monkeypatch.setattr(runtime, "_check_readiness", check_readiness)

    first = runtime.start_readiness()
    assert started[0].wait(2)
    second = runtime.start_readiness()
    assert started[1].wait(2)

    release[1].set()
    assert second.result(timeout=2) is runtime.readiness
    release[0].set()
    assert first.result(timeout=2) is None

    assert recovered_digests == ["embedding-1"]


def test_slow_recovery_does_not_hold_modern_runtime_lock(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    runtime = ModernRuntime(paths, object())  # type: ignore[arg-type]
    recovery_started = Event()
    release_recovery = Event()
    lock_probe_finished = Event()
    hardware = HardwareReport(
        cpu_architecture="AMD64",
        logical_processors=8,
        total_ram_bytes=32 * 1024**3,
        available_ram_bytes=24 * 1024**3,
        available_disk_bytes=100 * 1024**3,
    )
    monkeypatch.setattr(
        "file_tagger.modern_context.profile_hardware",
        lambda: hardware,
    )

    class SlowRecoveryService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def recover_abandoned(self, *, claim_guard=None) -> tuple[()]:
            assert claim_guard is None or claim_guard()
            recovery_started.set()
            assert release_recovery.wait(5)
            return ()

    monkeypatch.setattr(
        "file_tagger.modern_context.IndexingService",
        SlowRecoveryService,
    )

    async def check_readiness(gateway, required):
        required = RequiredModels(
            embedding=required.embedding or "embedding-key",
            decision=required.decision or "decision-key",
            generation=required.generation or "generation-key",
        )
        return ReadinessReport(
            ready=True,
            profiles=(
                ModelProfile(
                    role="embedding",
                    model=required.embedding or "embedding-key",
                    digest="embedding",
                    context_length=8192,
                    dimensions=768,
                    capabilities=("embedding",),
                ),
            ),
            ollama=OllamaReadiness(
                available=True,
                version="0.35.0",
                base_url="http://127.0.0.1:11434",
            ),
            selected_models=required,
        )

    monkeypatch.setattr(runtime, "_check_readiness", check_readiness)
    completion = runtime.start_readiness()
    assert recovery_started.wait(2)

    def inspect_published_runtime() -> None:
        assert runtime.selected_models is not None
        lock_probe_finished.set()

    probe = threading.Thread(target=inspect_published_runtime)
    probe.start()
    try:
        assert lock_probe_finished.wait(0.5)
    finally:
        release_recovery.set()
        probe.join(2)
        completion.result(timeout=2)


def test_initialization_worker_exposes_modern_runtime_to_login(
    monkeypatch,
) -> None:
    from types import ModuleType

    vector_search_module = ModuleType("file_tagger.vector_search")
    vector_search_module.VectorSearch = lambda session, config: (_ for _ in ()).throw(
        AssertionError("startup must not construct legacy VectorSearch")
    )
    monkeypatch.setitem(sys.modules, "file_tagger.vector_search", vector_search_module)
    from file_tagger import initialization

    modern_session = object()
    config = SimpleNamespace(paths=SimpleNamespace())
    runtime = SimpleNamespace(session_factory=lambda: modern_session)
    monkeypatch.setattr(initialization, "Config", lambda password: config)
    monkeypatch.setattr(
        initialization,
        "initialize_modern_runtime",
        lambda paths, active_config, password: runtime,
    )
    monkeypatch.setattr(initialization.time, "sleep", lambda duration: None)
    results = []

    worker = initialization.InitializationWorker("password")
    worker.finished_signal.connect(results.append)
    worker.run()

    assert len(results) == 1
    assert results[0] == (modern_session, config, runtime)


def test_initialization_worker_failure_emits_three_tuple(monkeypatch) -> None:
    from file_tagger import initialization

    def fail_modern_runtime(*args, **kwargs):
        raise RuntimeError("modern database unavailable")

    config = SimpleNamespace(paths=SimpleNamespace())
    monkeypatch.setattr(initialization, "Config", lambda password: config)
    monkeypatch.setattr(initialization, "initialize_modern_runtime", fail_modern_runtime)
    results = []

    worker = initialization.InitializationWorker("password")
    worker.finished_signal.connect(results.append)
    worker.run()

    assert len(results) == 1
    assert results[0] == (None, config, None)
    assert len(results[0]) == 3


def test_partial_pending_legacy_migration_failure_is_not_suppressed(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path, monkeypatch)
    (paths.legacy_database.parent / "config.encrypted").write_bytes(b"legacy")

    def partially_migrate(*args, **kwargs):
        paths.config_file.parent.mkdir(parents=True, exist_ok=True)
        paths.config_file.write_bytes(b"partial")
        raise ValueError("migration failed")

    monkeypatch.setattr(
        "file_tagger.modern_context.migrate_legacy_config",
        partially_migrate,
    )

    with pytest.raises(ValueError, match="migration failed"):
        initialize_modern_runtime(
            paths,
            ReloadableConfig(paths),
            "password",
            start_readiness=False,
        )


def test_login_screen_reports_modern_database_unavailability(monkeypatch, qtbot) -> None:
    from types import SimpleNamespace

    from file_tagger.login import LoginScreen

    screen = LoginScreen()
    qtbot.addWidget(screen)
    errors: list[str] = []
    cleaned_up: list[bool] = []
    monkeypatch.setattr(screen, "show_error", errors.append)
    monkeypatch.setattr(screen, "cleanup_worker", lambda: cleaned_up.append(True))
    config = SimpleNamespace(pending_recovery_key=None)
    runtime = SimpleNamespace(
        session_factory=None,
        unavailable_reason="DatabaseExtensionError: sqlite-vec unavailable.",
    )

    screen.on_initialization_finished((None, config, runtime))

    assert len(errors) == 1
    assert "sqlite-vec unavailable" in errors[0]
    assert cleaned_up == [True]


def test_login_accepts_modern_runtime_without_legacy_search(
    qtbot, monkeypatch
) -> None:
    from types import ModuleType

    from PySide6.QtWidgets import QWidget

    from file_tagger.login import LoginScreen

    constructed: list[tuple[object, object, object]] = []

    class Window(QWidget):
        def __init__(self, *args: object) -> None:
            super().__init__()
            constructed.append((args[0], args[1], args[2]))

    manager_module = ModuleType("file_tagger.file_tag_manager")
    manager_module.FileTagManager = Window
    monkeypatch.setitem(sys.modules, "file_tagger.file_tag_manager", manager_module)
    screen = LoginScreen()
    qtbot.addWidget(screen)
    monkeypatch.setattr(screen, "hide", lambda: None)
    monkeypatch.setattr(screen, "close", lambda: None)
    modern_runtime = object()
    legacy_session = object()
    config = object()

    screen.on_initialization_finished(
        (legacy_session, config, modern_runtime)
    )

    assert constructed == [
        (legacy_session, config, modern_runtime)
    ]
