import logging
from pathlib import Path

from file_tagger.infrastructure.app_paths import AppPaths


def test_paths_are_built_under_platformdirs(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(tmp_path))
    paths = AppPaths.discover()
    assert paths.database == tmp_path / "file_tagger.sqlite3"
    assert paths.legacy_database != paths.database


def test_portable_override_contains_runtime_paths(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(tmp_path))

    paths = AppPaths.discover()

    for path in (
        paths.database,
        paths.config_file,
        paths.logs_dir,
        paths.cache_dir,
        paths.temp_dir,
    ):
        assert path.is_relative_to(tmp_path)
    assert paths.legacy_database == Path.cwd().resolve() / "file_tags.db"
    assert paths.legacy_chroma == Path.cwd().resolve() / ".chroma"


def test_source_checkout_writes_logs_to_checkout_logs_folder(monkeypatch) -> None:
    monkeypatch.delenv("FILE_TAGGER_DATA_DIR", raising=False)
    checkout_root = Path(__file__).resolve().parents[2]

    paths = AppPaths.discover()

    assert paths.logs_dir == checkout_root / "logs"


def test_config_state_uses_discovered_config_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(tmp_path))
    from file_tagger.config import store_password_hash

    store_password_hash("password")

    assert (tmp_path / "config" / ".passhash").is_file()


def test_main_log_path_uses_discovered_logs_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(tmp_path))
    from file_tagger.main import setup_logging

    root_logger = logging.getLogger()
    original_handlers = tuple(root_logger.handlers)
    log_file = setup_logging()

    try:
        assert log_file.parent == tmp_path / "logs"
        logger = logging.getLogger("file_tagger.test.persistent_error")
        logger.error("persistent diagnostic marker")
        for handler in root_logger.handlers:
            handler.flush()
        assert "persistent diagnostic marker" in log_file.read_text(encoding="utf-8")
    finally:
        for handler in tuple(root_logger.handlers):
            if handler not in original_handlers:
                root_logger.removeHandler(handler)
                handler.close()


def test_init_db_requires_explicit_database_path() -> None:
    from file_tagger.models import init_db

    try:
        init_db()
    except TypeError:
        return
    raise AssertionError("init_db must require an explicit legacy/migration database")


def test_init_db_accepts_explicit_legacy_database(tmp_path, monkeypatch) -> None:
    from file_tagger.models import init_db

    monkeypatch.setenv("FILE_TAGGER_DATA_DIR", str(tmp_path / "modern"))
    explicit_legacy = tmp_path / "migration" / "legacy.sqlite3"

    session = init_db(explicit_legacy)

    assert session.bind is not None
    assert session.bind.url.database is not None
    assert Path(session.bind.url.database).resolve() == explicit_legacy.resolve()
    assert explicit_legacy.is_file()
