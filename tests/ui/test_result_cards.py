from PySide6.QtCore import QRect, Qt
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QStyleOptionViewItem

from file_tagger.ui.result_cards import (
    RESULT_ROLE,
    ResultCardDelegate,
    result_card_html,
)


def test_card_html_escapes_untrusted_text_and_renders_match_markers() -> None:
    html = result_card_html(
        {
            "path": "C:/docs/<script>.md",
            "score": 0.75,
            "summary": "a & b <i>",
            "tags": ["<b>tag</b>"],
            "snippets": ["[heading] the **match** here"],
        }
    )

    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "a &amp; b &lt;i&gt;" in html
    assert "&lt;b&gt;tag&lt;/b&gt;" in html
    assert "<b>match</b>" in html
    assert "<i>heading:</i>" in html
    assert "0.75" in html


def test_card_html_omits_score_when_result_has_none() -> None:
    html = result_card_html({"path": "C:/docs/tagged.md", "tags": ["alpha"]})

    assert "tagged.md" in html
    assert "alpha" in html
    assert "0.00" not in html


def test_delegate_size_grows_with_snippet_content(qtbot) -> None:
    view = QListWidget()
    qtbot.addWidget(view)
    view.resize(400, 300)
    view.setItemDelegate(ResultCardDelegate(view))
    short_item = QListWidgetItem("short.md")
    short_item.setData(RESULT_ROLE, {"path": "C:/short.md", "snippets": []})
    long_item = QListWidgetItem("long.md")
    long_item.setData(
        RESULT_ROLE,
        {"path": "C:/long.md", "summary": "word " * 80, "snippets": ["x " * 60]},
    )
    view.addItem(short_item)
    view.addItem(long_item)
    view.show()

    delegate = view.itemDelegate()
    option = QStyleOptionViewItem()
    option.initFrom(view)
    option.widget = view
    option.rect = QRect(0, 0, view.viewport().width(), 0)
    short_height = delegate.sizeHint(option, view.model().index(0, 0)).height()
    long_height = delegate.sizeHint(option, view.model().index(1, 0)).height()

    assert long_height > short_height > 0


def test_delegate_paints_cards_without_error(qtbot) -> None:
    view = QListWidget()
    qtbot.addWidget(view)
    view.resize(420, 300)
    view.setItemDelegate(ResultCardDelegate(view))
    item = QListWidgetItem("doc.md")
    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
    item.setCheckState(Qt.CheckState.Checked)
    item.setData(
        RESULT_ROLE,
        {"path": "C:/doc.md", "score": 0.9, "summary": "**hit** text", "snippets": ["[h] **x**"]},
    )
    view.addItem(item)
    view.show()

    pixmap = view.grab()

    assert not pixmap.isNull()
    assert pixmap.width() == 420
