from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import (
    QDialog,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
)
from PySide6.QtGui import QCloseEvent

from file_tagger.file_tag_manager import FileTagManager, hide_scan_progress
from file_tagger.persistence.models import File, Tag
from file_tagger.tag_suggestion import TagSuggester
from file_tagger.utils import is_hidden_path, iter_visible_files
from file_tagger.cost_estimator import estimate_tag_analysis_cost
from file_tagger.domain.contracts import TagDecision
from file_tagger.tagging.directory_scan import (
    DirectoryScanPreflight,
    DirectoryScanResult,
)
from file_tagger.ui.directory_scan import (
    DirectoryScanOptionsDialog,
    DirectoryScanWorker,
)


@pytest.fixture(autouse=True)
def accept_directory_scan_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        DirectoryScanOptionsDialog,
        "exec",
        lambda self: QDialog.DialogCode.Accepted,
    )


def test_directory_scan_options_defaults_to_recursive(qtbot) -> None:
    dialog = DirectoryScanOptionsDialog("/scan/root")
    qtbot.addWidget(dialog)

    assert dialog.include_subfolders.isChecked() is True
    assert dialog.recursive is True


def test_directory_scan_options_can_disable_recursion(qtbot) -> None:
    dialog = DirectoryScanOptionsDialog("/scan/root")
    qtbot.addWidget(dialog)
    dialog.include_subfolders.setChecked(False)

    assert dialog.recursive is False


def test_directory_worker_passes_recursive_choice(
    tmp_path: Path,
) -> None:
    worker = DirectoryScanWorker(
        str(tmp_path),
        SimpleNamespace(),
        SimpleNamespace(),
        None,
        recursive=False,
    )

    assert worker.recursive is False


def test_directory_worker_run_passes_recursive_choice_to_discovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = {}

    def fake_iter_visible_files(directory, *, recursive=True, should_stop=None):
        captured["directory"] = directory
        captured["recursive"] = recursive
        return iter(())

    monkeypatch.setattr(
        "file_tagger.ui.directory_scan.iter_visible_files",
        fake_iter_visible_files,
    )
    worker = DirectoryScanWorker(
        str(tmp_path),
        SimpleNamespace(),
        SimpleNamespace(),
        None,
        recursive=False,
    )

    worker.run()

    assert captured == {
        "directory": str(tmp_path),
        "recursive": False,
    }


def test_directory_scan_options_cancel_starts_no_worker_or_progress(
    tmp_path: Path,
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = FileTagManager.__new__(FileTagManager)
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.path_display = QLineEdit(str(tmp_path))
    manager.db_session = SimpleNamespace()
    manager.config = SimpleNamespace()
    manager.modern_runtime = None

    monkeypatch.setattr(
        DirectoryScanOptionsDialog,
        "exec",
        lambda self: QDialog.DialogCode.Rejected,
    )
    monkeypatch.setattr(
        "file_tagger.file_tag_manager.DirectoryScanWorker",
        lambda *args, **kwargs: pytest.fail(
            "cancelled options must not construct a worker"
        ),
    )
    monkeypatch.setattr(
        "file_tagger.file_tag_manager.QProgressDialog",
        lambda *args, **kwargs: pytest.fail(
            "cancelled options must not construct progress"
        ),
    )
    monkeypatch.setattr(
        TagSuggester,
        "prepare_directory_scan",
        lambda *args, **kwargs: pytest.fail(
            "cancelled options must not prepare provider analysis"
        ),
    )
    monkeypatch.setattr(
        TagSuggester,
        "suggest_tags_for_file",
        lambda *args, **kwargs: pytest.fail(
            "cancelled options must not call tag analysis"
        ),
    )

    manager.scan_directory_for_untagged()


def test_directory_scan_manager_passes_top_level_choice(
    tmp_path: Path,
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = FileTagManager.__new__(FileTagManager)
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.path_display = QLineEdit(str(tmp_path))
    manager.db_session = SimpleNamespace()
    manager.config = SimpleNamespace()
    manager.modern_runtime = None

    captured = {}

    class FakeSignal:
        def connect(self, *args, **kwargs) -> None:
            pass

    class FakeWorker:
        def __init__(self, *args, recursive=True, **kwargs) -> None:
            captured["recursive"] = recursive
            self.stop_requested = False
            self.scan_progress = FakeSignal()
            self.preflight_ready = FakeSignal()
            self.scan_finished = FakeSignal()
            self.scan_error = FakeSignal()

        def start(self) -> None:
            captured["started"] = True

    def reject_subfolders(self) -> int:
        self.include_subfolders.setChecked(False)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(DirectoryScanOptionsDialog, "exec", reject_subfolders)
    monkeypatch.setattr(
        "file_tagger.file_tag_manager.DirectoryScanWorker",
        FakeWorker,
    )

    manager.scan_directory_for_untagged()

    assert captured == {
        "recursive": False,
        "started": True,
    }


def test_iter_visible_files_top_level_only_excludes_nested_files(
    tmp_path: Path,
) -> None:
    (tmp_path / "root.txt").write_text("root", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "child.txt").write_text("child", encoding="utf-8")

    assert list(iter_visible_files(tmp_path, recursive=False)) == [
        str(tmp_path / "root.txt")
    ]


def test_iter_visible_files_recursive_defaults_to_true(
    tmp_path: Path,
) -> None:
    (tmp_path / "root.txt").write_text("root", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "child.txt").write_text("child", encoding="utf-8")

    assert set(iter_visible_files(tmp_path)) == {
        str(tmp_path / "root.txt"),
        str(tmp_path / "nested" / "child.txt"),
    }


def test_iter_visible_files_top_level_only_skips_hidden_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    visible = tmp_path / "visible.txt"
    visible.write_text("visible", encoding="utf-8")
    (tmp_path / ".hidden.txt").write_text("hidden", encoding="utf-8")
    hidden_directory = tmp_path / ".hidden"
    hidden_directory.mkdir()
    (hidden_directory / "child.txt").write_text("hidden", encoding="utf-8")
    (tmp_path / "windows-hidden.txt").write_text(
        "hidden",
        encoding="utf-8",
    )
    windows_hidden_directory = tmp_path / "windows-hidden"
    windows_hidden_directory.mkdir()
    (windows_hidden_directory / "child.txt").write_text(
        "hidden",
        encoding="utf-8",
    )
    monkeypatch.setattr("file_tagger.utils.os.name", "nt")
    monkeypatch.setattr(
        "file_tagger.utils.os.stat",
        lambda path: SimpleNamespace(
            st_file_attributes=(
                0x2
                if Path(path).name
                in {"windows-hidden.txt", "windows-hidden"}
                else 0
            )
        ),
    )

    assert list(iter_visible_files(tmp_path, recursive=False)) == [str(visible)]


def test_iter_visible_files_top_level_only_skips_symlinks(
    tmp_path: Path,
) -> None:
    target = tmp_path / "target.txt"
    target.write_text("target", encoding="utf-8")
    file_link = tmp_path / "file-link.txt"
    directory_target = tmp_path / "directory-target"
    directory_target.mkdir()
    (directory_target / "inside.txt").write_text("inside", encoding="utf-8")
    directory_link = tmp_path / "directory-link"

    try:
        file_link.symlink_to(target)
        directory_link.symlink_to(directory_target, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links require platform privileges")

    assert list(iter_visible_files(tmp_path, recursive=False)) == [str(target)]


def test_iter_visible_files_top_level_only_skips_junction_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    visible = tmp_path / "visible.txt"
    visible.write_text("visible", encoding="utf-8")
    junction_file = tmp_path / "junction-file.txt"
    junction_file.write_text("junction", encoding="utf-8")
    junction_directory = tmp_path / "junction-directory"
    junction_directory.mkdir()
    (junction_directory / "inside.txt").write_text("inside", encoding="utf-8")
    monkeypatch.setattr(
        "file_tagger.utils.os.path.isjunction",
        lambda path: Path(path).name in {
            "junction-file.txt",
            "junction-directory",
        },
        raising=False,
    )

    assert list(iter_visible_files(tmp_path, recursive=False)) == [str(visible)]


def test_iter_visible_files_top_level_only_cancellation_before_yield(
    tmp_path: Path,
) -> None:
    (tmp_path / "root.txt").write_text("root", encoding="utf-8")

    assert list(
        iter_visible_files(
            tmp_path,
            recursive=False,
            should_stop=lambda: True,
        )
    ) == []


def test_iter_visible_files_includes_root_and_nested_files(tmp_path: Path) -> None:
    (tmp_path / "root.txt").write_text("root", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "child.md").write_text("child", encoding="utf-8")

    assert set(iter_visible_files(tmp_path)) == {
        str(tmp_path / "root.txt"),
        str(tmp_path / "nested" / "child.md"),
    }


def test_iter_visible_files_skips_hidden_files(tmp_path: Path) -> None:
    (tmp_path / ".hidden.txt").write_text("hidden", encoding="utf-8")
    visible = tmp_path / "visible.txt"
    visible.write_text("visible", encoding="utf-8")

    assert list(iter_visible_files(tmp_path)) == [str(visible)]


def test_iter_visible_files_skips_hidden_directories(tmp_path: Path) -> None:
    visible = tmp_path / "visible.txt"
    visible.write_text("visible", encoding="utf-8")
    hidden_directory = tmp_path / ".hidden"
    hidden_directory.mkdir()
    (hidden_directory / "child.txt").write_text("hidden", encoding="utf-8")

    assert list(iter_visible_files(tmp_path)) == [str(visible)]


def test_iter_visible_files_skips_hidden_root(tmp_path: Path) -> None:
    hidden_root = tmp_path / ".hidden-root"
    hidden_root.mkdir()
    (hidden_root / "child.txt").write_text("hidden", encoding="utf-8")
    assert list(iter_visible_files(hidden_root)) == []


def test_iter_visible_files_cancellation_suppresses_walk_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cancelled = False

    def cancelled_walk(*args, **kwargs):
        nonlocal cancelled
        del args
        cancelled = True
        kwargs["onerror"](PermissionError("cancelled scan"))
        return iter(())

    monkeypatch.setattr("file_tagger.utils.os.walk", cancelled_walk)
    assert list(iter_visible_files(tmp_path, should_stop=lambda: cancelled)) == []


def test_is_hidden_path_detects_windows_hidden_attribute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hidden = tmp_path / "hidden.txt"
    hidden.write_text("hidden", encoding="utf-8")
    monkeypatch.setattr("file_tagger.utils.os.name", "nt")
    monkeypatch.setattr(
        "file_tagger.utils.os.stat",
        lambda path: SimpleNamespace(st_file_attributes=0x2),
    )

    assert is_hidden_path(hidden)


def test_iter_visible_files_stops_when_cancelled(tmp_path: Path) -> None:
    (tmp_path / "first.txt").write_text("first", encoding="utf-8")
    (tmp_path / "second.txt").write_text("second", encoding="utf-8")
    should_stop = False

    iterator = iter(
        iter_visible_files(
            tmp_path,
            should_stop=lambda: should_stop,
        )
    )
    first = next(iterator)
    assert first in {str(tmp_path / "first.txt"), str(tmp_path / "second.txt")}

    should_stop = True
    assert list(iterator) == []


def test_iter_visible_files_skips_symlinks(tmp_path: Path) -> None:
    target = tmp_path / "target.txt"
    target.write_text("target", encoding="utf-8")
    file_link = tmp_path / "file-link.txt"
    directory_target = tmp_path / "directory-target"
    directory_target.mkdir()
    (directory_target / "inside.txt").write_text("inside", encoding="utf-8")
    directory_link = tmp_path / "directory-link"

    try:
        file_link.symlink_to(target)
        directory_link.symlink_to(directory_target, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links require platform privileges")

    visible_files = set(iter_visible_files(tmp_path))
    assert str(target) in visible_files
    assert str(directory_target / "inside.txt") in visible_files
    assert str(directory_link / "inside.txt") not in visible_files
    assert str(file_link) not in visible_files


def test_iter_visible_files_skips_junction_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    junction_root = tmp_path / "junction-root"
    junction_root.mkdir()
    (junction_root / "child.txt").write_text("hidden", encoding="utf-8")
    monkeypatch.setattr(
        "file_tagger.utils.os.path.isjunction",
        lambda path: Path(path).name == "junction-root",
        raising=False,
    )

    assert list(iter_visible_files(junction_root)) == []


def test_iter_visible_files_skips_junction_directories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    junction_directory = tmp_path / "junction-directory"
    junction_directory.mkdir()
    (junction_directory / "inside.txt").write_text("hidden", encoding="utf-8")
    monkeypatch.setattr(
        "file_tagger.utils.os.path.isjunction",
        lambda path: Path(path).name == "junction-directory",
        raising=False,
    )

    assert list(iter_visible_files(tmp_path)) == []


def test_iter_visible_files_skips_junction_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    junction_file = tmp_path / "junction-file.txt"
    junction_file.write_text("hidden", encoding="utf-8")
    monkeypatch.setattr(
        "file_tagger.utils.os.path.isjunction",
        lambda path: Path(path).name == "junction-file.txt",
        raising=False,
    )

    assert list(iter_visible_files(tmp_path)) == []


def test_iter_visible_files_propagates_walk_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def denied_walk(*args, **kwargs):
        del args
        kwargs["onerror"](PermissionError("directory denied"))
        return iter(())

    monkeypatch.setattr("file_tagger.utils.os.walk", denied_walk)

    with pytest.raises(PermissionError, match="directory denied"):
        list(iter_visible_files(tmp_path))


def test_hide_scan_progress_does_not_emit_cancelled(qtbot) -> None:
    progress = QProgressDialog()
    qtbot.addWidget(progress)
    cancelled = False

    def mark_cancelled() -> None:
        nonlocal cancelled
        cancelled = True

    progress.canceled.connect(mark_cancelled)
    hide_scan_progress(progress)

    assert cancelled is False


def test_scan_directory_for_untagged_rejects_overlapping_scan(
    tmp_path: Path,
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = FileTagManager.__new__(FileTagManager)
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.path_display = QLineEdit(str(tmp_path))
    manager.db_session = SimpleNamespace()
    manager.config = SimpleNamespace()
    manager.modern_runtime = None
    manager.scan_thread = SimpleNamespace(isRunning=lambda: True)

    warnings = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda *args, **kwargs: warnings.append((args, kwargs)),
    )

    manager.scan_directory_for_untagged()

    assert len(warnings) == 1


def test_close_event_stops_running_scan_and_waits(
    qtbot,
) -> None:
    manager = FileTagManager.__new__(FileTagManager)
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)

    waited_for = []
    manager.scan_thread = SimpleNamespace(
        stop_requested=False,
        isRunning=lambda: True,
        requestInterruption=lambda: None,
        wait=lambda timeout: waited_for.append(timeout) or False,
    )
    event = QCloseEvent()

    manager.closeEvent(event)

    assert manager.scan_thread.stop_requested is True
    assert waited_for == [1000]
    assert event.isAccepted() is False


def test_show_untagged_files_dialog_lists_nested_file_and_suggestion(
    tmp_path: Path,
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nested_directory = tmp_path / "nested"
    nested_directory.mkdir()
    nested_file = nested_directory / "nested.txt"
    nested_file.write_text("nested", encoding="utf-8")

    manager = FileTagManager.__new__(FileTagManager)
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.db_session = SimpleNamespace(
        query=lambda model: SimpleNamespace(
            all=lambda: [] if model is Tag else pytest.fail(
                f"unexpected query model: {model}"
            )
        )
    )
    monkeypatch.setattr(QDialog, "exec", lambda self: 0)

    manager.show_untagged_files_dialog(
        {str(nested_file): {"nested-tag": 0.9}},
        str(tmp_path),
    )

    assert manager.untagged_files_list.count() == 1
    file_item = manager.untagged_files_list.item(0)
    assert file_item.toolTip() == str(nested_file)

    manager.untagged_files_list.setCurrentRow(-1)
    manager.untagged_files_list.setCurrentRow(0)
    assert manager.file_suggestions_list.count() == 1
    assert "nested-tag" in manager.file_suggestions_list.item(0).text()


def test_scan_directory_for_untagged_runs_qthread_and_finds_nested_file(
    tmp_path: Path,
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nested_directory = tmp_path / "nested"
    nested_directory.mkdir()
    nested_file = nested_directory / "nested.txt"
    nested_file.write_text("nested", encoding="utf-8")
    nested_path = str(nested_file.resolve())

    manager = FileTagManager.__new__(FileTagManager)
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.path_display = QLineEdit(str(tmp_path))
    manager.db_session = SimpleNamespace(
        query=lambda model: (
            SimpleNamespace(
                filter_by=lambda **kwargs: SimpleNamespace(first=lambda: None)
            )
            if model is File
            else SimpleNamespace(all=lambda: [])
            if model is Tag
            else pytest.fail(f"unexpected query model: {model}")
        )
    )
    manager.config = SimpleNamespace()
    manager.modern_runtime = None

    monkeypatch.setattr(TagSuggester, "__init__", lambda self, *args, **kwargs: None)
    monkeypatch.setattr(
        TagSuggester,
        "suggest_tags_for_file",
        lambda self, file_path: {"nested-tag": 0.9},
    )

    captured = {}

    def capture_files(files, directory):
        captured["files"] = files
        captured["directory"] = directory

    monkeypatch.setattr(manager, "show_untagged_files_dialog", capture_files)
    monkeypatch.setattr(
        manager,
        "apply_directory_scan_result",
        lambda result, directory: capture_files(
            {
                file_path: {
                    decision.tag: decision.confidence
                    for decision in decisions
                    if decision.decision != "reject"
                }
                for file_path, decisions in result.file_decisions.items()
            },
            directory,
        ),
    )

    manager.scan_directory_for_untagged()

    qtbot.waitUntil(
        lambda: nested_path in captured.get("files", {}),
        timeout=5000,
    )
    assert nested_path in captured["files"]
    assert captured["directory"] == str(tmp_path)


def test_scan_directory_uses_dedicated_bound_session(
    tmp_path: Path,
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nested_directory = tmp_path / "nested"
    nested_directory.mkdir()
    nested_file = nested_directory / "nested.txt"
    nested_file.write_text("nested", encoding="utf-8")

    manager = FileTagManager.__new__(FileTagManager)
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.path_display = QLineEdit(str(tmp_path))
    manager.config = SimpleNamespace()
    manager.modern_runtime = None

    bind = object()
    manager.db_session = SimpleNamespace(
        get_bind=lambda: bind,
        query=lambda model: pytest.fail("scan used the shared database session"),
    )

    dedicated_session = SimpleNamespace(
        closed=False,
        query=lambda model: SimpleNamespace(
            filter_by=lambda **kwargs: SimpleNamespace(first=lambda: None)
        ),
        close=lambda: setattr(dedicated_session, "closed", True),
    )
    factory_calls = []

    import file_tagger.file_tag_manager as file_tag_manager_module

    def fake_sessionmaker(*, bind):
        factory_calls.append(bind)
        return lambda: dedicated_session

    monkeypatch.setattr(
        file_tag_manager_module,
        "sessionmaker",
        fake_sessionmaker,
        raising=False,
    )
    monkeypatch.setattr(TagSuggester, "__init__", lambda self, *args, **kwargs: None)
    monkeypatch.setattr(
        TagSuggester,
        "suggest_tags_for_file",
        lambda self, file_path: {},
    )

    captured = {}
    monkeypatch.setattr(
        manager,
        "show_untagged_files_dialog",
        lambda files, directory: captured.update(files=files, directory=directory),
    )
    monkeypatch.setattr(
        manager,
        "apply_directory_scan_result",
        lambda result, directory: captured.update(
            files={
                file_path: {
                    decision.tag: decision.confidence
                    for decision in decisions
                    if decision.decision != "reject"
                }
                for file_path, decisions in result.file_decisions.items()
            },
            directory=directory,
        ),
    )

    manager.scan_directory_for_untagged()

    qtbot.waitUntil(
        lambda: "files" in captured,
        timeout=5000,
    )
    assert factory_calls == [bind]
    assert dedicated_session.closed is True


def test_scan_result_uses_captured_thread_not_replaced_manager_thread(
    tmp_path: Path,
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nested_file = tmp_path / "nested.txt"
    nested_file.write_text("nested", encoding="utf-8")

    manager = FileTagManager.__new__(FileTagManager)
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.path_display = QLineEdit(str(tmp_path))
    manager.db_session = SimpleNamespace(
        query=lambda model: SimpleNamespace(
            filter_by=lambda **kwargs: SimpleNamespace(first=lambda: None)
        )
    )
    manager.config = SimpleNamespace()
    manager.modern_runtime = None

    monkeypatch.setattr(TagSuggester, "__init__", lambda self, *args, **kwargs: None)
    monkeypatch.setattr(
        TagSuggester,
        "suggest_tags_for_file",
        lambda self, file_path: {},
    )

    captured = {}
    monkeypatch.setattr(
        manager,
        "show_untagged_files_dialog",
        lambda files, directory: captured.update(files=files, directory=directory),
    )
    monkeypatch.setattr(
        manager,
        "apply_directory_scan_result",
        lambda result, directory: captured.update(
            files={
                file_path: {
                    decision.tag: decision.confidence
                    for decision in decisions
                    if decision.decision != "reject"
                }
                for file_path, decisions in result.file_decisions.items()
            },
            directory=directory,
        ),
    )

    manager.scan_directory_for_untagged()
    manager.scan_thread = SimpleNamespace(stop_requested=True)

    qtbot.waitUntil(
        lambda: "files" in captured,
        timeout=5000,
    )
    assert str(nested_file.resolve()) in captured["files"]


def test_directory_preflight_accept_starts_approved_analysis(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = FileTagManager.__new__(FileTagManager)
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    preflight = DirectoryScanPreflight(
        files=(),
        provider="gemini",
        estimate=estimate_tag_analysis_cost(("x" * 400,), provider="gemini"),
    )
    continued = []
    monkeypatch.setattr(
        manager,
        "_continue_directory_scan",
        lambda received: continued.append(received),
    )
    monkeypatch.setattr(
        "file_tagger.file_tag_manager.CloudCostConfirmationDialog.exec",
        lambda self: QDialog.DialogCode.Accepted,
    )

    manager.prepare_directory_scan(preflight)

    assert continued == [preflight]


def test_directory_preflight_cancel_does_not_start_analysis(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = FileTagManager.__new__(FileTagManager)
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    preflight = DirectoryScanPreflight(
        files=(),
        provider="gemini",
        estimate=estimate_tag_analysis_cost(("x" * 400,), provider="gemini"),
    )
    continued = []
    monkeypatch.setattr(
        manager,
        "_continue_directory_scan",
        lambda received: continued.append(received),
    )
    monkeypatch.setattr(
        "file_tagger.file_tag_manager.CloudCostConfirmationDialog.exec",
        lambda self: QDialog.DialogCode.Rejected,
    )

    manager.prepare_directory_scan(preflight)

    assert continued == []


def _batch_preflight_with_id(batch_id: str) -> DirectoryScanPreflight:
    from dataclasses import fields as dataclass_fields

    from file_tagger.cost_estimator import estimate_directory_gemini_batch_cost
    from file_tagger.indexing.service import GeminiDirectoryBatchEstimate

    base_estimate = estimate_directory_gemini_batch_cost(
        (), (), provider="gemini", file_paths=(), file_hashes=()
    )
    estimate_values = {
        field.name: getattr(base_estimate, field.name)
        for field in dataclass_fields(base_estimate)
    }
    estimate = GeminiDirectoryBatchEstimate(batch_id=batch_id, **estimate_values)
    return DirectoryScanPreflight(files=(), provider="gemini", estimate=estimate)


def test_cancel_directory_batch_shows_no_secondary_popup(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = FileTagManager.__new__(FileTagManager)
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    preflight = _batch_preflight_with_id("batch-cancelled")

    shown_estimates = []

    class CountingDialog:
        def __init__(self, estimate, parent=None):
            del parent
            shown_estimates.append(estimate)

        def exec(self):
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(
        "file_tagger.file_tag_manager.CloudCostConfirmationDialog",
        CountingDialog,
    )

    approval_calls = []
    manager.modern_runtime = SimpleNamespace(
        approve_gemini_directory_batch=lambda batch_id: approval_calls.append(
            batch_id
        )
        or True,
    )

    continued = []
    monkeypatch.setattr(
        manager,
        "_continue_directory_scan",
        lambda received: continued.append(received),
    )

    manager.prepare_directory_scan(preflight)

    assert len(shown_estimates) == 1
    assert continued == []
    assert approval_calls == []


def test_stale_directory_batch_restart_requires_one_new_popup(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = FileTagManager.__new__(FileTagManager)
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    stale_preflight = _batch_preflight_with_id("stale-batch")
    fresh_preflight = _batch_preflight_with_id("fresh-batch")

    shown_estimates = []

    class CountingDialog:
        def __init__(self, estimate, parent=None):
            del parent
            shown_estimates.append(estimate)

        def exec(self):
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr(
        "file_tagger.file_tag_manager.CloudCostConfirmationDialog",
        CountingDialog,
    )

    approval_calls = []
    manager.modern_runtime = SimpleNamespace(
        approve_gemini_directory_batch=lambda batch_id: approval_calls.append(
            batch_id
        )
        or batch_id == "fresh-batch",
    )

    continued = []
    monkeypatch.setattr(
        manager,
        "_continue_directory_scan",
        lambda received: continued.append(received),
    )
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *args, **kwargs: None,
    )

    manager.prepare_directory_scan(stale_preflight)
    assert len(shown_estimates) == 1
    assert continued == []

    manager.prepare_directory_scan(fresh_preflight)
    assert len(shown_estimates) == 2
    assert continued == [fresh_preflight]
    assert approval_calls == ["stale-batch", "fresh-batch"]


def test_apply_directory_scan_result_auto_applies_only_accepted_090(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = FileTagManager.__new__(FileTagManager)
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.db_session = SimpleNamespace()
    result = DirectoryScanResult(
        file_decisions={
            "file.txt": (
                TagDecision(tag="tax", decision="accept", confidence=0.90),
                TagDecision(tag="ＴＡＸ", decision="accept", confidence=0.91),
                TagDecision(tag="finance", decision="accept", confidence=0.89),
                TagDecision(tag="receipt", decision="review", confidence=0.99),
            )
        }
    )

    applied = []
    commits = []
    indexed = []
    remaining = []
    summaries = []

    monkeypatch.setattr(
        manager,
        "apply_tags_to_file",
        lambda file_path, tag_names: applied.append((file_path, tuple(tag_names))) or True,
    )
    monkeypatch.setattr(manager, "_get_file", lambda file_path: None)
    monkeypatch.setattr(
        manager,
        "_commit_legacy_changes",
        lambda **kwargs: commits.append(kwargs) or True,
    )
    monkeypatch.setattr(
        manager,
        "_index_modern_files",
        lambda paths: indexed.append(tuple(paths)),
    )
    monkeypatch.setattr(
        manager,
        "show_untagged_files_dialog",
        lambda suggestions, directory: remaining.append((suggestions, directory)),
    )
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda *args, **kwargs: summaries.append(args[2]) if len(args) >= 3 else None,
    )

    manager.apply_directory_scan_result(result, "directory")

    assert applied == [("file.txt", ("tax", "ＴＡＸ"))]
    assert len(commits) == 1
    assert indexed == [("file.txt",)]
    assert any(
        "Scanned 1 eligible file(s)" in summary
        and "1 normalized tag(s)" in summary
        for summary in summaries
    )
    assert remaining == [
        (
            {
                "file.txt": {
                    "finance": 0.89,
                    "receipt": 0.99,
                }
            },
            "directory",
        )
    ]


def test_apply_tags_to_file_reuses_normalized_existing_tag(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = FileTagManager.__new__(FileTagManager)
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)

    existing_tag = Tag(id=1, name="tax", color="#336699")
    file_obj = SimpleNamespace(
        tags=[SimpleNamespace(tag=existing_tag)],
    )
    manager.db_session = SimpleNamespace(
        query=lambda model: SimpleNamespace(
            all=lambda: [existing_tag],
        )
    )
    monkeypatch.setattr(manager, "_get_file", lambda file_path: file_obj)

    changed = manager.apply_tags_to_file("file.txt", ("ＴＡＸ",))

    assert changed is False


def test_apply_directory_scan_result_reports_skipped_file_type(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = FileTagManager.__new__(FileTagManager)
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.db_session = SimpleNamespace()

    from file_tagger.tagging.directory_scan import DirectoryScanSkippedFile

    result = DirectoryScanResult(
        file_decisions={},
        skipped_files=(
            DirectoryScanSkippedFile(
                path="C:/Arcane/table.weird",
                file_type=".weird",
                reason="The file format is unsupported.",
            ),
        ),
    )
    warnings = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *args, **kwargs: warnings.append((args, kwargs)),
    )
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        manager,
        "show_untagged_files_dialog",
        lambda *args, **kwargs: None,
    )

    manager.apply_directory_scan_result(result, "C:/Arcane")

    assert len(warnings) == 1
    message = warnings[0][0][2]
    assert "table.weird" in message
    assert ".weird" in message
    assert "unsupported" in message
