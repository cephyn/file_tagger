from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal
from sqlalchemy.orm import sessionmaker

from ..domain.contracts import TagDecision
from ..persistence.models import File
from ..tag_suggestion import TagSuggester
from ..tagging.directory_scan import DirectoryScanPreflight, DirectoryScanResult
from ..utils import iter_visible_files


class DirectoryScanWorker(QThread):
    scan_progress = Signal(int, int)
    preflight_ready = Signal(object)
    scan_finished = Signal(object)
    scan_error = Signal(str)

    def __init__(
        self,
        directory: str,
        db_session: Any,
        config: Any,
        modern_runtime: Any | None,
        *,
        preflight: DirectoryScanPreflight | None = None,
        cost_confirmed: bool = False,
        sessionmaker_factory: Callable[..., Any] = sessionmaker,
    ) -> None:
        super().__init__()
        self.directory = directory
        self.db_session = db_session
        self.config = config
        self.modern_runtime = modern_runtime
        self.preflight = preflight
        self.cost_confirmed = cost_confirmed
        self._sessionmaker_factory = sessionmaker_factory
        self.stop_requested = False

    def run(self) -> None:
        scan_session = None
        owns_scan_session = False
        try:
            bind = None
            get_bind = getattr(self.db_session, "get_bind", None)
            if callable(get_bind):
                bind = get_bind()
            if bind is None:
                bind = getattr(self.db_session, "bind", None)

            if bind is not None:
                scan_session = self._sessionmaker_factory(bind=bind)()
                owns_scan_session = True
            else:
                scan_session = self.db_session

            if self.preflight is not None:
                tag_suggester = TagSuggester(
                    self.config,
                    scan_session,
                    modern_runtime=self.modern_runtime,
                )
                result = tag_suggester.recommend_preflight_tags(
                    self.preflight,
                    cost_confirmed=self.cost_confirmed,
                    cancellation_check=lambda: self.stop_requested,
                )
                if self.stop_requested:
                    return
                self.scan_finished.emit(result)
                return

            files = list(
                iter_visible_files(
                    self.directory,
                    should_stop=lambda: self.stop_requested,
                )
            )
            if self.stop_requested:
                return

            eligible_files: list[str] = []
            for file_path in files:
                if self.stop_requested:
                    return
                canonical_path = str(Path(file_path).expanduser().resolve())
                file_obj = (
                    scan_session.query(File)
                    .filter_by(canonical_path=canonical_path)
                    .first()
                )
                if not file_obj or not file_obj.tags:
                    eligible_files.append(canonical_path)

            if not eligible_files:
                self.scan_finished.emit(DirectoryScanResult(file_decisions={}))
                return

            tag_suggester = TagSuggester(
                self.config,
                scan_session,
                modern_runtime=self.modern_runtime,
            )
            if self.modern_runtime is None:
                file_decisions: dict[str, tuple[TagDecision, ...]] = {}
                for index, file_path in enumerate(eligible_files, start=1):
                    if self.stop_requested:
                        return
                    suggestions = tag_suggester.suggest_tags_for_file(file_path)
                    decisions = tuple(
                        TagDecision(
                            tag=tag,
                            decision="accept",
                            confidence=confidence,
                        )
                        for tag, confidence in suggestions.items()
                    )
                    file_decisions[file_path] = decisions
                    self.scan_progress.emit(index, len(eligible_files))
                if self.stop_requested:
                    return
                self.scan_finished.emit(
                    DirectoryScanResult(file_decisions=file_decisions)
                )
                return

            preflight = tag_suggester.prepare_directory_scan(
                eligible_files,
                cancellation_check=lambda: self.stop_requested,
            )
            if (
                preflight.provider == "gemini"
                and preflight.estimate.requires_confirmation
            ):
                if self.stop_requested:
                    return
                self.preflight_ready.emit(preflight)
                return

            result = tag_suggester.recommend_preflight_tags(
                preflight,
                cost_confirmed=True,
                cancellation_check=lambda: self.stop_requested,
            )
            if self.stop_requested:
                return
            self.scan_finished.emit(result)
        except Exception as exc:
            if not self.stop_requested:
                self.scan_error.emit(str(exc))
        finally:
            if (
                owns_scan_session
                and scan_session is not None
                and callable(getattr(scan_session, "close", None))
            ):
                scan_session.close()
