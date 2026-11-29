import logging
from threading import Event
from types import SimpleNamespace

import pytest
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QMessageBox

from file_tagger.ui.indexing_status import IndexingStatus
from file_tagger.cost_estimator import estimate_cloud_cost
from file_tagger.indexing.chunker import DocumentChunk


class CancellationService:
    cancel_requested = False
    previous_revision_available = True


def test_index_cancel_does_not_delete_previous_revision(qtbot) -> None:
    service = CancellationService()
    status = IndexingStatus(service)
    qtbot.addWidget(status)

    status.cancel()

    assert service.cancel_requested is True
    assert service.previous_revision_available is True


def test_previous_revision_availability_comes_from_committed_state(qtbot) -> None:
    class Service:
        cancel_requested = False

        def queue(self, path: str) -> int:
            del path
            return 4

        def state(self, job_id: int):
            assert job_id == 4
            return SimpleNamespace(revision=None, status="running")

        def resume(self, job_id: int, *, cancellation_check=None):
            del job_id, cancellation_check
            return SimpleNamespace(
                revision=None,
                status="queued",
                failure=None,
            )

    status = IndexingStatus(Service())
    qtbot.addWidget(status)
    status.start("C:\\library\\first.md")

    assert status.previous_revision_available is False


def test_indexing_runs_off_the_ui_thread_and_commits_after_success(qtbot) -> None:
    entered = Event()
    release = Event()

    class Service:
        cancel_requested = False
        previous_revision_available = True

        def queue(self, path: str) -> int:
            assert path == "C:\\library\\guide.pdf"
            return 7

        def state(self, job_id: int):
            assert job_id == 7
            return SimpleNamespace(
                job_id=job_id,
                status="running",
                file_path="C:\\library\\guide.pdf",
                revision=None,
                total_count=2,
                processed_count=1,
                failed_count=0,
                retry_count=0,
                failure=None,
            )

        def resume(self, job_id: int, *, cancellation_check=None):
            entered.set()
            assert release.wait(2)
            assert cancellation_check is not None
            return SimpleNamespace(
                job_id=job_id,
                status="completed",
                file_path="C:\\library\\guide.pdf",
                revision=2,
                total_count=2,
                processed_count=2,
                failed_count=0,
                retry_count=0,
                failure=None,
            )

    status = IndexingStatus(Service())
    qtbot.addWidget(status)

    assert status.start("C:\\library\\guide.pdf") == 7
    assert entered.wait(1)
    assert "embed" in status.phase_label.text().lower()

    release.set()
    qtbot.waitUntil(
        lambda: "completed" in status.phase_label.text().lower()
    )

    assert status.progress_bar.value() == 100
    assert status.previous_revision_available is True


def test_indexing_queues_a_second_ui_request_while_worker_is_running(qtbot) -> None:
    release_first = Event()
    first_started = Event()
    resumed: list[int] = []

    class Service:
        cancel_requested = False
        previous_revision_available = True

        def __init__(self) -> None:
            self.next_job_id = 1

        def queue(self, path: str) -> int:
            del path
            job_id = self.next_job_id
            self.next_job_id += 1
            return job_id

        def state(self, job_id: int):
            return SimpleNamespace(
                status="running",
                total_count=1,
                processed_count=0,
            )

        def resume(self, job_id: int, *, cancellation_check=None):
            del cancellation_check
            resumed.append(job_id)
            if job_id == 1:
                first_started.set()
                assert release_first.wait(2)
            return SimpleNamespace(status="completed")

    status = IndexingStatus(Service())
    qtbot.addWidget(status)

    assert status.start("C:\\library\\one.md") == 1
    assert first_started.wait(1)
    assert status.start("C:\\library\\two.md") is None

    release_first.set()
    qtbot.waitUntil(lambda: resumed == [1, 2])


def test_indexing_status_discovers_job_created_after_construction(qtbot) -> None:
    resumed: list[int] = []
    jobs: list[SimpleNamespace] = []

    class Service:
        cancel_requested = False
        previous_revision_available = True

        def resumable_jobs(self):
            return tuple(jobs)

        def resume(self, job_id: int, *, cancellation_check=None):
            del cancellation_check
            resumed.append(job_id)
            return SimpleNamespace(job_id=job_id, status="completed")

    status = IndexingStatus(Service())
    qtbot.addWidget(status)
    jobs.append(
        SimpleNamespace(
            job_id=23,
            file_path="C:\\library\\created-later.md",
            status="queued",
        )
    )

    qtbot.waitUntil(lambda: resumed == [23])

    assert status._timer.isActive()
    qtbot.wait(250)
    assert resumed == [23]


def test_indexing_status_discovers_late_latest_resumable_job(qtbot) -> None:
    resumed: list[int] = []
    latest: list[SimpleNamespace] = []

    class Service:
        cancel_requested = False
        previous_revision_available = True

        def latest_resumable_job(self):
            return latest[0] if latest else None

        def resume(self, job_id: int, *, cancellation_check=None):
            del cancellation_check
            resumed.append(job_id)
            return SimpleNamespace(job_id=job_id, status="completed")

    status = IndexingStatus(Service())
    qtbot.addWidget(status)
    latest.append(
        SimpleNamespace(
            job_id=29,
            file_path="C:\\library\\latest-later.md",
            status="failed",
        )
    )

    qtbot.waitUntil(lambda: resumed == [29])


def test_indexing_status_starts_pending_job_after_late_readiness(
    qtbot,
) -> None:
    resumed: list[int] = []
    pending = SimpleNamespace(
        job_id=31,
        file_path="C:\\library\\needs-late-model.md",
        status="pending",
    )

    class Runtime:
        cancel_requested = False
        previous_revision_available = True

        def __init__(self) -> None:
            self._indexing_service = None

        def resumable_jobs(self):
            return (pending,)

    class ReadyService:
        def resume(self, job_id: int, *, cancellation_check=None):
            del cancellation_check
            resumed.append(job_id)
            return SimpleNamespace(job_id=job_id, status="completed")

    runtime = Runtime()
    status = IndexingStatus(runtime)
    qtbot.addWidget(status)

    qtbot.waitUntil(lambda: status._timer.isActive())
    assert status._worker is None

    stale_service = object()
    runtime._indexing_service = stale_service
    ready_service = ReadyService()
    runtime._indexing_service = ready_service

    qtbot.waitUntil(lambda: resumed == [31])
    assert status._active_service is ready_service
    qtbot.wait(250)
    assert resumed == [31]


def test_close_mid_batch_restores_and_resumes_every_remaining_job(qtbot) -> None:
    entered = Event()
    paths = [
        "C:\\library\\one.md",
        "C:\\library\\two.md",
        "C:\\library\\three.md",
    ]

    class DurableService:
        cancel_requested = False
        previous_revision_available = True

        def __init__(self) -> None:
            self.jobs: dict[int, SimpleNamespace] = {}
            self.next_job_id = 1
            self.resumed: list[str] = []

        def queue(self, path: str) -> int:
            job_id = self.next_job_id
            self.next_job_id += 1
            self.jobs[job_id] = SimpleNamespace(
                job_id=job_id,
                file_path=path,
                status="queued",
                total_count=0,
                processed_count=0,
                failed_count=0,
                retry_count=0,
                revision=None,
                failure=None,
            )
            return job_id

        def queue_many(self, file_paths):
            return tuple(self.queue(path) for path in file_paths)

        def resumable_jobs(self):
            return tuple(
                job
                for job in self.jobs.values()
                if job.status not in {"completed", "running"}
            )

        def state(self, job_id: int):
            return self.jobs[job_id]

        def cancel(self, job_id: int):
            job = self.jobs[job_id]
            job.status = "queued"
            return job

        def resume(self, job_id: int, *, cancellation_check=None):
            job = self.jobs[job_id]
            assert len(self.jobs) == 3
            self.resumed.append(job.file_path)
            if len(self.resumed) == 1:
                entered.set()
                while cancellation_check is not None and not cancellation_check():
                    Event().wait(0.01)
                job.status = "queued"
                return job
            job.status = "completed"
            return job

    service = DurableService()
    status = IndexingStatus(service)
    qtbot.addWidget(status)
    status.start_many(paths)
    assert entered.wait(1)

    assert [job.file_path for job in service.jobs.values()] == paths
    assert status.shutdown(1_000)

    restarted = IndexingStatus(service)
    qtbot.addWidget(restarted)
    qtbot.waitUntil(
        lambda: all(job.status == "completed" for job in service.jobs.values())
    )

    assert sorted(service.resumed.count(path) for path in paths) == [1, 1, 2]


def test_indexing_status_does_not_call_runtime_async_queue(qtbot) -> None:
    calls: list[str] = []

    class AsyncOnlyService:
        def index_file_async(self, path: str) -> None:
            calls.append(path)
            raise AssertionError("indexing must run in the QThread worker")

    status = IndexingStatus(AsyncOnlyService())
    qtbot.addWidget(status)

    with pytest.raises(
        RuntimeError, match="Modern indexing is not available"
    ):
        status.start("C:\\library\\guide.md")

    assert calls == []


def test_stale_qthread_callbacks_do_not_clear_replacement_worker(qtbot) -> None:
    first_entered = Event()
    release_first = Event()
    second_entered = Event()
    release_second = Event()
    completed: list[int] = []

    class Service:
        cancel_requested = False
        previous_revision_available = True

        def __init__(self) -> None:
            self.next_job_id = 1

        def queue(self, path: str) -> int:
            del path
            job_id = self.next_job_id
            self.next_job_id += 1
            return job_id

        def state(self, job_id: int):
            return SimpleNamespace(
                status="running",
                total_count=1,
                processed_count=0,
            )

        def resume(self, job_id: int, *, cancellation_check=None):
            del cancellation_check
            if job_id == 1:
                first_entered.set()
                assert release_first.wait(2)
                return SimpleNamespace(job_id=job_id, status="failed")
            second_entered.set()
            assert release_second.wait(2)
            completed.append(job_id)
            return SimpleNamespace(job_id=job_id, status="completed")

    status = IndexingStatus(Service())
    qtbot.addWidget(status)

    assert status.start("C:\\library\\first.md") == 1
    assert first_entered.wait(1)
    first_worker = status._worker
    assert first_worker is not None
    release_first.set()
    assert first_worker.wait(1_000)

    assert status.start("C:\\library\\second.md") == 2
    replacement = status._worker
    assert replacement is not None
    assert replacement is not first_worker
    assert second_entered.wait(1)

    status._worker_finished(first_worker, 1)
    assert status._worker is replacement
    assert "failed" not in status.phase_label.text().lower()

    release_second.set()
    qtbot.waitUntil(lambda: completed == [2])
    qtbot.waitUntil(
        lambda: "completed" in status.phase_label.text().lower()
    )


def test_shutdown_waits_for_real_qthread_and_manager_rejects_timeout(
    qtbot, monkeypatch
) -> None:
    entered = Event()
    release = Event()

    class Service:
        cancel_requested = False
        previous_revision_available = True

        def queue(self, path: str) -> int:
            del path
            return 9

        def resume(self, job_id: int, *, cancellation_check=None):
            entered.set()
            while not release.wait(0.01):
                if cancellation_check is not None and cancellation_check():
                    pass
            return SimpleNamespace(job_id=job_id, status="completed")

        def state(self, job_id: int):
            return SimpleNamespace(
                status="running",
                total_count=1,
                processed_count=0,
            )

    status = IndexingStatus(Service())
    qtbot.addWidget(status)
    status.start("C:\\library\\slow.md")
    assert entered.wait(1)

    assert status.shutdown(25) is False

    release.set()
    assert status.shutdown(1_000) is True
    assert status.wait(0) is True
    assert status._worker is None

    from file_tagger import file_tag_manager

    manager = file_tag_manager.FileTagManager.__new__(
        file_tag_manager.FileTagManager
    )
    file_tag_manager.QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.logger = logging.getLogger("indexing-shutdown-test")
    manager.indexing_status = SimpleNamespace(shutdown=lambda: False)
    event = QCloseEvent()

    manager.closeEvent(event)

    assert event.isAccepted() is False


def test_new_status_restores_and_resumes_persisted_latest_job(qtbot) -> None:
    resumed: list[int] = []
    persisted = SimpleNamespace(
        id=17,
        job_id=17,
        status="running",
        file_path="C:\\library\\persisted.md",
        total_count=4,
        processed_count=2,
        failed_count=1,
        retry_count=1,
        revision=1,
        failure={
            "code": "cancel_requested",
            "summary": "resume this checkpoint",
        },
    )

    class Service:
        cancel_requested = False
        previous_revision_available = True

        def latest_resumable_job(self):
            return persisted

        def resume(self, job_id: int, *, cancellation_check=None):
            resumed.append(job_id)
            return SimpleNamespace(
                job_id=job_id,
                status="completed",
                revision=2,
            )

    status = IndexingStatus(Service())
    qtbot.addWidget(status)

    assert status._job_id == 17
    assert status.resume_button.isEnabled()
    assert "cancelled" in status.phase_label.text().lower()
    assert status.resume() == 17
    qtbot.waitUntil(lambda: resumed == [17])


def test_failed_job_is_resumable_without_losing_previous_revision(qtbot) -> None:
    attempts = 0

    class Service:
        cancel_requested = False
        previous_revision_available = True

        def queue(self, path: str) -> int:
            del path
            return 3

        def state(self, job_id: int):
            return SimpleNamespace(
                job_id=job_id,
                status="failed",
                file_path="C:\\library\\guide.pdf",
                revision=1,
                total_count=3,
                processed_count=1,
                failed_count=1,
                retry_count=0,
                failure={
                    "code": "index_transaction_failed",
                    "summary": "The commit did not replace the previous revision.",
                },
            )

        def resume(self, job_id: int, *, cancellation_check=None):
            nonlocal attempts
            del cancellation_check
            attempts += 1
            return SimpleNamespace(
                job_id=job_id,
                status="failed" if attempts == 1 else "completed",
                file_path="C:\\library\\guide.pdf",
                revision=1,
                total_count=3,
                processed_count=1 if attempts == 1 else 3,
                failed_count=1,
                retry_count=attempts - 1,
                failure=(
                    {
                        "code": "index_transaction_failed",
                        "summary": "The commit did not replace the previous revision.",
                    }
                    if attempts == 1
                    else None
                ),
            )

    status = IndexingStatus(Service())
    qtbot.addWidget(status)
    status.start("C:\\library\\guide.pdf")
    qtbot.waitUntil(lambda: status.resume_button.isEnabled())

    status.resume()
    qtbot.waitUntil(
        lambda: "completed" in status.phase_label.text().lower()
    )

    assert attempts == 2
    assert status.progress_bar.value() == 100
    assert status.previous_revision_available is True


def test_manager_reindex_all_uses_modern_status_only(qtbot, monkeypatch) -> None:
    from file_tagger import file_tag_manager

    queued: list[list[str]] = []
    manager = file_tag_manager.FileTagManager.__new__(
        file_tag_manager.FileTagManager
    )
    file_tag_manager.QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.logger = logging.getLogger("indexing-status-test")
    manager.db_session = SimpleNamespace(
        query=lambda model: SimpleNamespace(
            all=lambda: [
                SimpleNamespace(path="C:\\library\\one.md"),
                SimpleNamespace(path="C:\\library\\two.md"),
            ]
        )
    )
    manager.vector_search = SimpleNamespace(
        reindex_all=lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("legacy VectorSearch must not reindex production data")
        )
    )
    manager.indexing_status = SimpleNamespace(start_many=queued.append)
    monkeypatch.setattr(
        file_tag_manager.QMessageBox,
        "question",
        lambda *args, **kwargs: QMessageBox.StandardButton.Yes,
    )

    manager.reindex_files()

    assert queued == [[
        "C:\\library\\one.md",
        "C:\\library\\two.md",
    ]]


def test_manager_reindex_all_reports_missing_status_without_runtime_fallback(
    qtbot, monkeypatch
) -> None:
    from file_tagger import file_tag_manager

    calls: list[str] = []

    class Runtime:
        def index_file_async(self, path: str) -> None:
            calls.append(path)
            raise AssertionError("the manager must not queue runtime indexing")

    manager = file_tag_manager.FileTagManager.__new__(
        file_tag_manager.FileTagManager
    )
    file_tag_manager.QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.logger = logging.getLogger("indexing-status-test")
    manager.db_session = SimpleNamespace(
        query=lambda model: SimpleNamespace(
            all=lambda: [SimpleNamespace(path="C:\\library\\one.md")]
        )
    )
    manager.modern_runtime = Runtime()
    manager.modern_index_status_text = ""
    shown: list[str] = []
    monkeypatch.setattr(
        file_tag_manager.QMessageBox,
        "question",
        lambda *args, **kwargs: QMessageBox.StandardButton.Yes,
    )
    monkeypatch.setattr(
        file_tag_manager.QMessageBox,
        "warning",
        lambda parent, title, message: shown.append(message),
    )

    manager.reindex_files()

    assert calls == []
    assert manager.modern_index_status_text == (
        "Modern indexing unavailable: indexing status UI is not initialized."
    )
    assert shown == [manager.modern_index_status_text]


def test_batch_tagging_queues_paths_as_one_indexing_status_job(
    qtbot, monkeypatch
) -> None:
    from file_tagger import file_tag_manager

    manager = file_tag_manager.FileTagManager.__new__(
        file_tag_manager.FileTagManager
    )
    file_tag_manager.QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.logger = logging.getLogger("indexing-status-test")
    paths = ["C:\\library\\one.md", "C:\\library\\two.md"]
    queued: list[list[str]] = []
    manager.db_session = SimpleNamespace(
        query=lambda model: SimpleNamespace(
            filter_by=lambda **kwargs: SimpleNamespace(
                one=lambda: SimpleNamespace(tags=[])
            )
        )
    )
    manager.apply_tags_to_file = lambda path, tags: None
    manager._commit_legacy_changes = lambda **kwargs: None
    manager.indexing_status = SimpleNamespace(
        start_many=lambda values: queued.append(list(values))
    )
    manager.modern_runtime = SimpleNamespace(
        index_file_async=lambda path: (_ for _ in ()).throw(
            AssertionError("the manager must use the IndexingStatus QThread")
        )
    )
    manager.refresh_tags = lambda: None
    manager.refresh_file_tags = lambda: None
    monkeypatch.setattr(
        file_tag_manager.QMessageBox,
        "information",
        lambda *args, **kwargs: None,
    )

    manager.apply_tags_to_files(paths, ["research"])

    assert queued == [paths]


def test_suggestion_batching_queues_paths_as_one_indexing_status_job(
    qtbot, monkeypatch
) -> None:
    from file_tagger import file_tag_manager

    manager = file_tag_manager.FileTagManager.__new__(
        file_tag_manager.FileTagManager
    )
    file_tag_manager.QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.logger = logging.getLogger("indexing-status-test")
    paths = ["C:\\library\\one.md", "C:\\library\\two.md"]
    queued: list[list[str]] = []
    manager.file_suggestions_map = {
        path: {"research": 0.9}
        for path in paths
    }
    manager.db_session = SimpleNamespace(
        query=lambda model: SimpleNamespace(
            filter_by=lambda **kwargs: SimpleNamespace(
                one=lambda: SimpleNamespace(tags=[])
            )
        )
    )
    manager.apply_tags_to_file = lambda path, tags: None
    manager._commit_legacy_changes = lambda **kwargs: None
    manager.indexing_status = SimpleNamespace(
        start_many=lambda values: queued.append(list(values))
    )
    manager.modern_runtime = SimpleNamespace(
        index_file_async=lambda path: (_ for _ in ()).throw(
            AssertionError("the manager must use the IndexingStatus QThread")
        )
    )
    monkeypatch.setattr(
        file_tag_manager.QMessageBox,
        "information",
        lambda *args, **kwargs: None,
    )

    manager.apply_all_suggestions_to_files(paths)

    assert queued == [paths]


def test_safe_legacy_cleanup_requires_confirmation(qtbot, monkeypatch, tmp_path) -> None:
    from file_tagger import file_tag_manager

    legacy_chroma = tmp_path / ".chroma"
    legacy_chroma.mkdir()
    manager = file_tag_manager.FileTagManager.__new__(
        file_tag_manager.FileTagManager
    )
    file_tag_manager.QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.logger = logging.getLogger("indexing-status-test")
    manager.modern_runtime = SimpleNamespace(
        paths=SimpleNamespace(legacy_chroma=legacy_chroma)
    )
    shown: list[str] = []
    monkeypatch.setattr(
        file_tag_manager.QMessageBox,
        "question",
        lambda *args, **kwargs: QMessageBox.StandardButton.No,
    )
    monkeypatch.setattr(
        file_tag_manager.QMessageBox,
        "information",
        lambda parent, title, message: shown.append(message),
    )

    assert manager.cleanup_legacy_search_data() is False
    assert legacy_chroma.exists()
    assert shown


def test_migration_inventory_reports_modern_migration_counts(
    qtbot, tmp_path
) -> None:
    from file_tagger import file_tag_manager

    chroma = tmp_path / ".chroma"
    chroma.mkdir()
    manager = file_tag_manager.FileTagManager.__new__(
        file_tag_manager.FileTagManager
    )
    file_tag_manager.QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.logger = logging.getLogger("indexing-status-test")
    manager.modern_runtime = SimpleNamespace(
        paths=SimpleNamespace(legacy_chroma=chroma),
        sqlite_migration=SimpleNamespace(
            files_seen=4,
            files_migrated=2,
            tags_migrated=1,
            associations_migrated=3,
            suggestions_preserved=0,
            errors=(),
        ),
        config_migration=SimpleNamespace(
            skipped=False,
            cloud_fields_removed=1,
            errors=(),
        ),
    )

    inventory = manager.migration_inventory()

    assert inventory["legacy_chroma_found"] is True
    assert inventory["files_seen"] == 4
    assert inventory["files_migrated"] == 2
    assert inventory["requires_full_reindex"] is False


def test_single_file_reindex_does_not_require_legacy_vector_search(
    qtbot, tmp_path, monkeypatch
) -> None:
    from file_tagger import file_tag_manager

    source = tmp_path / "guide.md"
    source.write_text("guide", encoding="utf-8")
    manager = file_tag_manager.FileTagManager.__new__(
        file_tag_manager.FileTagManager
    )
    file_tag_manager.QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.logger = logging.getLogger("indexing-status-test")
    manager.db_session = SimpleNamespace(
        query=lambda model: SimpleNamespace(
            filter_by=lambda **kwargs: SimpleNamespace(
                first=lambda: object()
            )
        )
    )
    started: list[str] = []
    manager.indexing_status = SimpleNamespace(start=started.append)
    manager.modern_runtime = SimpleNamespace(
        index_file=lambda path: (_ for _ in ()).throw(
            AssertionError("the UI thread must not perform modern indexing")
        )
    )
    manager.vector_search = SimpleNamespace()

    assert manager.force_reindex_file(str(source)) is True
    assert started == [str(source)]


def test_single_file_reindex_requires_status_without_runtime_fallback(
    qtbot, tmp_path
) -> None:
    from file_tagger import file_tag_manager

    source = tmp_path / "guide.md"
    source.write_text("guide", encoding="utf-8")
    calls: list[str] = []

    class Runtime:
        def index_file_async(self, path: str) -> None:
            calls.append(path)
            raise AssertionError("the manager must not queue runtime indexing")

    manager = file_tag_manager.FileTagManager.__new__(
        file_tag_manager.FileTagManager
    )
    file_tag_manager.QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.logger = logging.getLogger("indexing-status-test")
    manager.db_session = SimpleNamespace(
        query=lambda model: SimpleNamespace(
            filter_by=lambda **kwargs: SimpleNamespace(
                first=lambda: object()
            )
        )
    )
    manager.modern_runtime = Runtime()
    manager.modern_index_status_text = ""

    assert manager.force_reindex_file(str(source)) is False
    assert calls == []
    assert manager.modern_index_status_text == (
        "Modern indexing unavailable: indexing status UI is not initialized."
    )


def test_indexing_menu_exposes_resume_inventory_and_safe_cleanup(qtbot) -> None:
    from file_tagger import file_tag_manager

    manager = file_tag_manager.FileTagManager.__new__(
        file_tag_manager.FileTagManager
    )
    file_tag_manager.QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.logger = logging.getLogger("indexing-status-test")
    manager.config = SimpleNamespace(get_pdf_extractor=lambda: "accurate")

    manager.setup_menus()

    labels = [
        action.text()
        for menu_action in manager.menuBar().actions()
        for action in (
            menu_action.menu().actions() if menu_action.menu() else ()
        )
        if menu_action.text() == "Indexing"
    ]
    assert "Resume Indexing" in labels
    assert "Migration Inventory" in labels
    assert "Clean Legacy Search Data" in labels
    assert "Reindex All Files" in labels


def test_confirming_batch_does_not_resume_again_while_worker_is_running(
    qtbot,
) -> None:
    status = IndexingStatus(CancellationService())
    qtbot.addWidget(status)
    status._active_service = SimpleNamespace(
        confirm_cloud_cost=lambda job_id: job_id == 41
    )
    status._worker = SimpleNamespace(isRunning=lambda: True)

    assert status.confirm_cloud_cost(41) is True
    assert getattr(status, "_resume_after_confirmation_job_id", None) == 41
    status._worker = None


def test_indexing_status_emits_cost_confirmation_before_completion(qtbot) -> None:
    estimate = estimate_cloud_cost(
        [
            DocumentChunk(
                stable_id="chunk-1",
                ordinal=0,
                page_number=1,
                text="x" * 400,
                source_span=(0, 400),
                content_hash="hash",
            )
        ],
        document_state="z" * 400,
        provider="gemini",
    )

    class Service:
        cancel_requested = False
        previous_revision_available = True

        def queue(self, path: str) -> int:
            del path
            return 41

        def cloud_cost_estimate(self, job_id: int):
            assert job_id == 41
            return estimate

        def confirm_cloud_cost(self, job_id: int) -> bool:
            assert job_id == 41
            return True

        def resume(self, job_id: int, *, cancellation_check=None):
            del cancellation_check
            return SimpleNamespace(
                job_id=job_id,
                status="awaiting_confirmation",
                file_path="C:\\library\\guide.md",
                revision=None,
                total_count=1,
                processed_count=0,
                failed_count=0,
                retry_count=0,
                failure={
                    "code": "cloud_cost_confirmation_required",
                    "summary": "approval required",
                },
            )

    status = IndexingStatus(Service())
    qtbot.addWidget(status)

    with qtbot.waitSignal(status.cost_confirmation_required, timeout=3000) as blocker:
        status.start("C:\\library\\guide.md")

    payload = blocker.args[0]
    assert payload["job_id"] == 41
    assert payload["estimate"].provider == "gemini"
    assert "awaiting" in status.phase_label.text().lower()


def test_gemini_directory_batch_shows_one_popup_and_starts_all_jobs(
    qtbot, monkeypatch
) -> None:
    from dataclasses import fields as dataclass_fields

    from PySide6.QtWidgets import QDialog

    from file_tagger import file_tag_manager
    from file_tagger.cost_estimator import estimate_directory_gemini_batch_cost
    from file_tagger.domain.contracts import TagDecision
    from file_tagger.indexing.service import GeminiDirectoryBatchEstimate
    from file_tagger.tagging.directory_scan import (
        DirectoryScanFile,
        DirectoryScanPreflight,
        DirectoryScanResult,
    )

    paths = [
        "C:\\library\\one.md",
        "C:\\library\\two.md",
        "C:\\library\\three.md",
    ]
    document_states = tuple(f"document body {index}" * 40 for index in range(len(paths)))
    chunk_tuples = tuple(
        (
            DocumentChunk(
                stable_id=f"chunk-{index}",
                ordinal=0,
                page_number=1,
                text="x" * 400,
                source_span=(0, 400),
                content_hash=f"hash-{index}",
            ),
        )
        for index in range(len(paths))
    )
    file_hashes = tuple(f"file-hash-{index}" for index in range(len(paths)))

    base_estimate = estimate_directory_gemini_batch_cost(
        document_states,
        chunk_tuples,
        provider="gemini",
        file_paths=tuple(paths),
        file_hashes=file_hashes,
    )
    estimate_values = {
        field.name: getattr(base_estimate, field.name)
        for field in dataclass_fields(base_estimate)
    }
    estimate = GeminiDirectoryBatchEstimate(batch_id="batch-1", **estimate_values)

    scan_files = tuple(
        DirectoryScanFile(
            path=path,
            document_state=document_states[index],
            file_hash=file_hashes[index],
            size=100,
            modified_ns=1,
        )
        for index, path in enumerate(paths)
    )
    chunks_by_file = {
        path: chunk_tuples[index] for index, path in enumerate(paths)
    }
    preflight = DirectoryScanPreflight(
        files=scan_files,
        provider="gemini",
        estimate=estimate,
        chunks_by_file=chunks_by_file,
    )

    manager = file_tag_manager.FileTagManager.__new__(
        file_tag_manager.FileTagManager
    )
    file_tag_manager.QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.logger = logging.getLogger("directory-batch-popup-test")

    shown_estimates = []

    class CountingDialog:
        def __init__(self, dialog_estimate, parent=None):
            del parent
            shown_estimates.append(dialog_estimate)

        def exec(self):
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr(
        file_tag_manager,
        "CloudCostConfirmationDialog",
        CountingDialog,
    )

    manager.modern_runtime = SimpleNamespace(
        approve_gemini_directory_batch=lambda batch_id: batch_id == "batch-1",
    )

    continued = []

    def fake_continue(received_preflight):
        continued.append(received_preflight)
        result = DirectoryScanResult(
            file_decisions={
                path: (
                    TagDecision(
                        tag="research", decision="accept", confidence=0.95
                    ),
                )
                for path in paths
            }
        )
        manager.apply_directory_scan_result(result, "C:\\library")

    manager._continue_directory_scan = fake_continue
    manager.apply_tags_to_file = lambda path, tags: True
    manager._get_file = lambda path: None
    manager._commit_legacy_changes = lambda **kwargs: None
    monkeypatch.setattr(
        file_tag_manager.QMessageBox,
        "information",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        file_tag_manager.QMessageBox,
        "warning",
        lambda *args, **kwargs: None,
    )

    class BatchIndexingService:
        cancel_requested = False

        def __init__(self) -> None:
            self.queued_paths: tuple[str, ...] = ()
            self.queued_batch_id: str | None = None
            self._next_job_id = 500
            self._resume_calls: dict[int, int] = {}
            self.cost_popups: list[int] = []

        def queue_many(self, job_paths, *, batch_id=None):
            self.queued_paths = tuple(job_paths)
            self.queued_batch_id = batch_id
            job_ids = []
            for _ in job_paths:
                job_id = self._next_job_id
                self._next_job_id += 1
                self._resume_calls[job_id] = 0
                job_ids.append(job_id)
            return job_ids

        def batch_approval_is_valid(self, job_id) -> bool:
            del job_id
            return True

        def resume(self, job_id, *, cancellation_check=None):
            del cancellation_check
            self._resume_calls[job_id] += 1
            if self._resume_calls[job_id] == 1:
                return SimpleNamespace(
                    job_id=job_id,
                    status="awaiting_confirmation",
                    file_path="",
                    revision=None,
                    total_count=1,
                    processed_count=0,
                    failed_count=0,
                    retry_count=0,
                    failure={
                        "code": "cloud_cost_confirmation_required",
                        "summary": "approval required",
                    },
                )
            return SimpleNamespace(
                job_id=job_id,
                status="completed",
                file_path="",
                revision=1,
                total_count=1,
                processed_count=1,
                failed_count=0,
                retry_count=0,
                failure=None,
            )

        def cloud_cost_estimate(self, job_id):
            self.cost_popups.append(job_id)
            raise AssertionError(
                "a per-file cost popup must not be requested once the "
                "directory batch is approved"
            )

    service = BatchIndexingService()
    status = IndexingStatus(service)
    qtbot.addWidget(status)
    manager.indexing_status = status

    per_file_popups: list[object] = []
    status.cost_confirmation_required.connect(
        lambda payload: per_file_popups.append(payload)
    )

    manager.prepare_directory_scan(preflight)

    qtbot.waitUntil(
        lambda: len(service._resume_calls) == 3
        and all(count >= 2 for count in service._resume_calls.values()),
        timeout=5000,
    )

    assert continued == [preflight]
    assert shown_estimates == [estimate]
    assert service.queued_batch_id == "batch-1"
    assert service.queued_paths == tuple(paths)
    assert per_file_popups == []
    assert service.cost_popups == []

