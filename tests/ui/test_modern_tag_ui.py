from pathlib import Path

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QDialog, QListWidget, QMainWindow, QMessageBox
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from file_tagger.infrastructure.database import create_database_engine, upgrade_database
from file_tagger.persistence.models import File, FileTag, Tag


def test_refresh_file_tags_uses_modern_canonical_path(tmp_path: Path, qtbot) -> None:
    from file_tagger.file_tag_manager import FileTagManager

    database_path = tmp_path / "file-tagger.sqlite3"
    upgrade_database(database_path)
    engine = create_database_engine(database_path)
    session_factory = sessionmaker(bind=engine)

    with session_factory.begin() as session:
        file = File(
            canonical_path=r"E:\Google Drive",
            indexing_state="not_indexed",
        )
        tag = Tag(name="research", color="#123456")
        session.add_all([file, tag])
        session.flush()
        session.add(FileTag(file=file, tag=tag))

    manager = FileTagManager.__new__(FileTagManager)
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.db_session = session_factory()
    manager.current_file_path = r"E:\Google Drive"
    manager.file_tags_list = QListWidget()
    qtbot.addWidget(manager.file_tags_list)

    manager.refresh_file_tags()

    assert manager.file_tags_list.count() == 1
    assert manager.file_tags_list.item(0).text() == "research"

    manager.db_session.close()
    manager.close()
    engine.dispose()


def test_add_tag_to_file_creates_modern_association(tmp_path: Path, qtbot) -> None:
    from file_tagger.file_tag_manager import FileTagManager

    database_path = tmp_path / "file-tagger.sqlite3"
    upgrade_database(database_path)
    engine = create_database_engine(database_path)
    session_factory = sessionmaker(bind=engine)

    with session_factory.begin() as session:
        file = File(
            canonical_path=r"E:\Google Drive",
            indexing_state="not_indexed",
        )
        tag = Tag(name="research", color="#123456")
        session.add_all([file, tag])

    manager = FileTagManager.__new__(FileTagManager)
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.db_session = session_factory()
    manager.current_file_path = r"E:\Google Drive"
    manager.tag_list = QListWidget()
    manager.tag_list.addItem("research")
    manager.tag_list.item(0).setSelected(True)
    manager.file_tags_list = QListWidget()
    qtbot.addWidget(manager.tag_list)
    qtbot.addWidget(manager.file_tags_list)
    manager.modern_runtime = None
    manager.logger = __import__("logging").getLogger("modern-tag-add-test")
    manager._index_modern_file = lambda _path: True

    manager.add_tag_to_file()

    with session_factory() as session:
        association = session.scalar(select(FileTag))
        assert association is not None
        assert association.tag.name == "research"
        assert association.file.canonical_path == r"E:\Google Drive"

    manager.db_session.close()
    manager.close()
    engine.dispose()


def test_remove_tag_from_file_removes_modern_association(tmp_path: Path, qtbot) -> None:
    from file_tagger.file_tag_manager import FileTagManager

    database_path = tmp_path / "file-tagger.sqlite3"
    upgrade_database(database_path)
    engine = create_database_engine(database_path)
    session_factory = sessionmaker(bind=engine)

    with session_factory.begin() as session:
        file = File(
            canonical_path=r"E:\Google Drive",
            indexing_state="not_indexed",
        )
        tag = Tag(name="research", color="#123456")
        session.add_all([file, tag])
        session.flush()
        session.add(FileTag(file=file, tag=tag))

    manager = FileTagManager.__new__(FileTagManager)
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.db_session = session_factory()
    manager.current_file_path = r"E:\Google Drive"
    manager.file_tags_list = QListWidget()
    manager.file_tags_list.addItem("research")
    manager.file_tags_list.item(0).setSelected(True)
    qtbot.addWidget(manager.file_tags_list)
    manager.modern_runtime = None
    manager.logger = __import__("logging").getLogger("modern-tag-remove-test")

    manager.remove_tag_from_file()

    with session_factory() as session:
        assert session.scalar(select(FileTag)) is None

    manager.db_session.close()
    manager.close()
    engine.dispose()


def test_generate_random_tag_color_avoids_existing_color(monkeypatch) -> None:
    from file_tagger import file_tag_manager

    values = iter((0, 255, 255, 120, 255, 255))
    monkeypatch.setattr(
        file_tag_manager.random,
        "randint",
        lambda _low, _high: next(values),
    )

    color = file_tag_manager.generate_random_tag_color({"#ff0000"})

    assert color.isValid()
    assert color.name().lower() != "#ff0000"


def test_tag_edit_dialog_assign_random_updates_preview_only(qtbot, monkeypatch) -> None:
    import file_tagger.file_tag_manager as file_tag_manager

    dialog = file_tag_manager.TagEditDialog(
        tag_name="work",
        initial_color=QColor("#123456"),
        existing_colors={"#123456"},
    )
    qtbot.addWidget(dialog)

    values = iter((0, 255, 255, 120, 255, 255))
    monkeypatch.setattr(
        file_tag_manager.random,
        "randint",
        lambda _low, _high: next(values),
    )
    initial_color = dialog.selected_color
    dialog.assign_random_color()

    assert dialog.selected_color.isValid()
    assert dialog.selected_color != initial_color


def test_tag_edit_dialog_duplicate_name_keeps_dialog_open(
    qtbot,
    monkeypatch,
) -> None:
    import file_tagger.file_tag_manager as file_tag_manager

    warnings = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *_args, **_kwargs: warnings.append(_args),
    )

    dialog = file_tag_manager.TagEditDialog(
        tag_name="contracts",
        existing_names={"contracts"},
    )
    qtbot.addWidget(dialog)
    dialog.show()

    dialog.accept()

    assert warnings
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert dialog.isVisible()


def test_tag_edit_dialog_rejects_other_exact_duplicate_name(
    qtbot,
    monkeypatch,
) -> None:
    import file_tagger.file_tag_manager as file_tag_manager

    warnings = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *_args, **_kwargs: warnings.append(_args),
    )

    dialog = file_tag_manager.TagEditDialog(
        tag_name="Work",
        existing_names={"Work", "work"},
        excluded_name="Work",
    )
    qtbot.addWidget(dialog)
    dialog.name_input.setText("work")

    dialog.accept()

    assert warnings
    assert dialog.result() != QDialog.DialogCode.Accepted


def test_tag_edit_dialog_rejects_trimmed_existing_name(
    qtbot,
    monkeypatch,
) -> None:
    import file_tagger.file_tag_manager as file_tag_manager

    warnings = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *_args, **_kwargs: warnings.append(_args),
    )

    dialog = file_tag_manager.TagEditDialog(
        tag_name="",
        existing_names={" Work "},
        excluded_name=None,
    )
    qtbot.addWidget(dialog)
    dialog.name_input.setText("Work")

    dialog.accept()

    assert warnings
    assert dialog.result() != QDialog.DialogCode.Accepted


def test_tag_edit_dialog_accepts_exact_excluded_name(
    qtbot,
) -> None:
    import file_tagger.file_tag_manager as file_tag_manager

    dialog = file_tag_manager.TagEditDialog(
        tag_name="Work",
        existing_names={"Work"},
        excluded_name="Work",
    )
    qtbot.addWidget(dialog)
    dialog.name_input.setText("Work")

    dialog.accept()

    assert dialog.result() == QDialog.DialogCode.Accepted


def test_tag_edit_dialog_trims_names_but_preserves_exact_case(
    qtbot,
) -> None:
    import file_tagger.file_tag_manager as file_tag_manager

    dialog = file_tag_manager.TagEditDialog(
        tag_name=" Work ",
        existing_names={" Work ", " work ", "Work"},
        excluded_name=" Work ",
    )
    qtbot.addWidget(dialog)

    assert dialog.existing_names == {"Work", "work"}
    assert dialog.excluded_name == "Work"

    dialog.name_input.setText("Work")
    dialog.accept()

    assert dialog.result() == QDialog.DialogCode.Accepted


def test_add_tag_uses_shared_dialog_and_persists_chosen_tag(
    tmp_path: Path,
    qtbot,
    monkeypatch,
) -> None:
    import file_tagger.file_tag_manager as file_tag_manager

    database_path = tmp_path / "file-tagger.sqlite3"
    upgrade_database(database_path)
    engine = create_database_engine(database_path)
    session_factory = sessionmaker(bind=engine)

    class AcceptedTagDialog:
        def __init__(
            self,
            parent=None,
            *,
            tag_name: str = "",
            initial_color: QColor | None = None,
            existing_colors=(),
            existing_names=(),
        ) -> None:
            assert parent is not None
            assert tag_name == ""

        def exec(self) -> QDialog.DialogCode:
            return QDialog.DialogCode.Accepted

        def get_tag_name(self) -> str:
            return "contracts"

        def get_selected_color(self) -> QColor:
            return QColor("#123456")

    monkeypatch.setattr(
        file_tag_manager,
        "TagEditDialog",
        AcceptedTagDialog,
        raising=False,
    )

    def reject_legacy_dialog(*_args, **_kwargs):
        raise AssertionError("add_tag must use the shared TagEditDialog")

    monkeypatch.setattr(
        file_tag_manager.QInputDialog,
        "getText",
        reject_legacy_dialog,
    )

    manager = file_tag_manager.FileTagManager.__new__(
        file_tag_manager.FileTagManager
    )
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.db_session = session_factory()
    manager.modern_runtime = None
    manager.tag_list = QListWidget()
    manager.tag_filter_list = QListWidget()
    manager.search_tag_list = QListWidget()
    manager.file_tags_list = QListWidget()
    qtbot.addWidget(manager.tag_list)
    qtbot.addWidget(manager.tag_filter_list)
    qtbot.addWidget(manager.search_tag_list)
    qtbot.addWidget(manager.file_tags_list)

    manager.add_tag()

    with session_factory() as session:
        tag = session.scalar(select(Tag).where(Tag.name == "contracts"))
        assert tag is not None
        assert tag.color == "#123456"

    assert "contracts" in [
        manager.tag_list.item(index).text()
        for index in range(manager.tag_list.count())
    ]

    manager.db_session.close()
    manager.close()
    engine.dispose()


def test_edit_tag_uses_shared_dialog_and_persists_rename(
    tmp_path: Path,
    qtbot,
    monkeypatch,
) -> None:
    import file_tagger.file_tag_manager as file_tag_manager

    database_path = tmp_path / "file-tagger.sqlite3"
    upgrade_database(database_path)
    engine = create_database_engine(database_path)
    session_factory = sessionmaker(bind=engine)

    with session_factory.begin() as session:
        session.add(Tag(name="work", color="#123456"))

    class AcceptedTagDialog:
        def __init__(
            self,
            parent=None,
            *,
            tag_name: str = "",
            initial_color: QColor | None = None,
            existing_colors=(),
            existing_names=(),
            excluded_name: str | None = None,
        ) -> None:
            assert parent is not None
            assert tag_name == "work"
            assert initial_color == QColor("#123456")
            assert "work" in existing_names
            assert excluded_name == "work"

        def exec(self) -> QDialog.DialogCode:
            return QDialog.DialogCode.Accepted

        def get_tag_name(self) -> str:
            return "contracts"

        def get_selected_color(self) -> QColor:
            return QColor("#123456")

    monkeypatch.setattr(
        file_tag_manager,
        "TagEditDialog",
        AcceptedTagDialog,
        raising=False,
    )

    def reject_legacy_dialog(*_args, **_kwargs):
        raise AssertionError("edit_tag must use the shared TagEditDialog")

    monkeypatch.setattr(
        file_tag_manager.QInputDialog,
        "getText",
        reject_legacy_dialog,
    )

    manager = file_tag_manager.FileTagManager.__new__(
        file_tag_manager.FileTagManager
    )
    QMainWindow.__init__(manager)
    qtbot.addWidget(manager)
    manager.db_session = session_factory()
    manager.modern_runtime = None
    manager.tag_list = QListWidget()
    manager.tag_list.addItem("work")
    manager.tag_list.item(0).setSelected(True)
    manager.tag_filter_list = QListWidget()
    manager.search_tag_list = QListWidget()
    manager.file_tags_list = QListWidget()
    qtbot.addWidget(manager.tag_list)
    qtbot.addWidget(manager.tag_filter_list)
    qtbot.addWidget(manager.search_tag_list)
    qtbot.addWidget(manager.file_tags_list)
    manager.current_file_path = None

    manager.edit_tag()

    with session_factory() as session:
        old_tag = session.scalar(select(Tag).where(Tag.name == "work"))
        assert old_tag is None
        renamed_tag = session.scalar(select(Tag).where(Tag.name == "contracts"))
        assert renamed_tag is not None
        assert renamed_tag.color == "#123456"

    tag_names = [
        manager.tag_list.item(index).text()
        for index in range(manager.tag_list.count())
    ]
    assert "work" not in tag_names
    assert "contracts" in tag_names

    manager.db_session.close()
    manager.close()
    engine.dispose()
