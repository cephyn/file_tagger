from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QLabel

from file_tagger.ui.ai_readiness_indicator import light_for_state

if TYPE_CHECKING:
    from file_tagger.modern_context import ReadinessState


_LIGHT_STYLESHEET = "color: {color}; font-weight: bold; padding: 0 6px;"
_LIGHT_COLORS = {"red": "#c62828", "yellow": "#f9a825", "green": "#2e7d32"}


class ReadinessBridge(QObject):
    """Forwards runtime readiness states to the GUI thread.

    Runtime listeners run on worker threads; the queued signal makes sure
    the label is only touched from the GUI thread.
    """

    state_changed = Signal(object)

    def publish(self, state: ReadinessState) -> None:
        self.state_changed.emit(state)


class AiReadinessLabel(QLabel):
    """Status-bar light that shows the AI readiness color and text.

    Emits ``clicked`` when pressed so the window can open the readiness dialog.
    """

    clicked = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.set_state_display("yellow", "AI: checking…", "A readiness check is in progress.")

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt override
        self.clicked.emit()
        super().mousePressEvent(event)

    def set_state(self, state: ReadinessState) -> None:
        light = light_for_state(state)
        self.set_state_display(light.color, light.text, light.tooltip)

    def set_state_display(self, color: str, text: str, tooltip: str) -> None:
        self.setText(f"● {text}")
        self.setStyleSheet(
            _LIGHT_STYLESHEET.format(color=_LIGHT_COLORS.get(color, "#555555"))
        )
        self.setToolTip(tooltip)
