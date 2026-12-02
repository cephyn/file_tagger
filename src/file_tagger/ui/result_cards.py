import html
import re

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPalette, QTextDocument
from PySide6.QtWidgets import QApplication, QStyle, QStyledItemDelegate, QStyleOptionViewItem

RESULT_ROLE = Qt.ItemDataRole.UserRole + 1
MAX_SNIPPETS = 3
ACCENT_PADDING = 4
CARD_PADDING = 8

_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_CONTEXT_RE = re.compile(r"^\[([^\]]+)\]\s*")

_ACCENT_COLORS = (
    (0.8, "#2e7d32"),
    (0.6, "#f9a825"),
    (0.4, "#ef6c00"),
    (0.0, "#9e9e9e"),
)


def _inline_markup(text: str) -> str:
    escaped = html.escape(text)
    return _BOLD_RE.sub(r"<b>\1</b>", escaped)


def _snippet_html(snippet: str) -> str:
    match = _CONTEXT_RE.match(snippet)
    if match:
        context = html.escape(match.group(1)) + ":"
        body = _inline_markup(snippet[match.end():])
        return f"<i>{context}</i> {body}"
    return _inline_markup(snippet)


def accent_color_for(score: float | None) -> str:
    if score is None:
        return _ACCENT_COLORS[-1][1]
    for threshold, color in _ACCENT_COLORS:
        if score >= threshold:
            return color
    return _ACCENT_COLORS[-1][1]


def result_card_html(result: dict) -> str:
    path = str(result.get("path", ""))
    name = html.escape(path.replace("\\", "/").rsplit("/", 1)[-1])
    parts = [f"<div><b>{name}</b>"]

    score = result.get("score")
    if score is not None:
        parts.append(f" <span style='color:#888'>{float(score):.2f}</span>")
    parts.append("</div>")

    tags = result.get("tags") or []
    if tags:
        tag_text = ", ".join(html.escape(str(tag)) for tag in tags)
        parts.append(f"<div style='color:#888'>{tag_text}</div>")

    summary = result.get("summary")
    if summary:
        parts.append(f"<div>{_inline_markup(str(summary))}</div>")

    for snippet in (result.get("snippets") or [])[:MAX_SNIPPETS]:
        parts.append(f"<div style='color:#888'>{_snippet_html(str(snippet))}</div>")

    return "".join(parts)


class ResultCardDelegate(QStyledItemDelegate):
    """Paints one result per row as a card with a score-coloured accent bar."""

    def _document_for(
        self,
        result: dict,
        width: int,
        text_color: str | None = None,
    ) -> QTextDocument:
        document = QTextDocument()
        document.setDocumentMargin(0)
        if text_color is not None:
            document.setDefaultStyleSheet(f"body {{ color: {text_color}; }}")
        document.setHtml(result_card_html(result))
        document.setTextWidth(max(width, 1))
        return document

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:
        viewport_width = option.widget.viewport().width() if option.widget else 400
        width = viewport_width - 2 * CARD_PADDING - ACCENT_PADDING
        document = self._document_for(index.data(RESULT_ROLE) or {}, width)
        return QSize(viewport_width, int(document.size().height()) + 2 * CARD_PADDING)

    def paint(self, painter, option: QStyleOptionViewItem, index) -> None:
        style = option.widget.style() if option.widget else QApplication.style()
        styled = QStyleOptionViewItem(option)
        self.initStyleOption(styled, index)
        styled.text = ""
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, styled, painter, option.widget)

        result = index.data(RESULT_ROLE) or {}
        painter.save()
        painter.fillRect(
            QRectF(option.rect.left(), option.rect.top(), ACCENT_PADDING, option.rect.height()),
            QColor(accent_color_for(result.get("score"))),
        )
        painter.restore()

        text_rect = style.subElementRect(
            QStyle.SubElement.SE_ItemViewItemText, styled, option.widget
        )
        text_rect.adjust(ACCENT_PADDING, CARD_PADDING, 0, -CARD_PADDING)
        highlighted = bool(option.state & QStyle.StateFlag.State_Selected)
        role = (
            QPalette.ColorRole.HighlightedText if highlighted else QPalette.ColorRole.Text
        )
        text_color = option.palette.color(QPalette.ColorGroup.Active, role).name()
        document = self._document_for(result, text_rect.width(), text_color)

        painter.save()
        painter.translate(text_rect.topLeft())
        document.drawContents(painter, QRectF(0, 0, text_rect.width(), text_rect.height()))
        painter.restore()
