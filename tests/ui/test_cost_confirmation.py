from PySide6.QtWidgets import QDialog

from file_tagger.cost_estimator import (
    estimate_cloud_cost,
    estimate_directory_gemini_batch_cost,
    estimate_tag_analysis_cost,
)
from file_tagger.indexing.chunker import DocumentChunk
from file_tagger.ui.cost_confirmation import CloudCostConfirmationDialog


def _estimate(provider: str = "gemini"):
    chunk = DocumentChunk(
        stable_id="chunk-1",
        ordinal=0,
        page_number=1,
        text="x" * 400,
        source_span=(0, 400),
        content_hash="hash",
    )
    return estimate_cloud_cost(
        [chunk],
        document_state="z" * 400,
        provider=provider,
    )


def test_dialog_shows_cost_range_models_and_requires_explicit_accept(
    qtbot,
) -> None:
    dialog = CloudCostConfirmationDialog(_estimate())
    qtbot.addWidget(dialog)

    text = "\n".join(
        label.text()
        for label in (
            dialog.title_label,
            dialog.cost_label,
            dialog.range_label,
            dialog.token_label,
            dialog.models_label,
            dialog.assumptions_label,
        )
    )
    assert "gemini-embedding-2" in text
    assert "gemini-4-hydrogen" in text
    assert "gemini-decision-1" in text
    assert "$" in text
    assert "1" in text

    dialog.reject()
    assert dialog.result() == QDialog.DialogCode.Rejected

    dialog.start_button.click()
    assert dialog.result() == QDialog.DialogCode.Accepted


def test_dialog_cancel_does_not_emit_accept(qtbot) -> None:
    dialog = CloudCostConfirmationDialog(_estimate())
    qtbot.addWidget(dialog)

    dialog.cancel_button.click()

    assert dialog.result() == QDialog.DialogCode.Rejected


def test_dialog_identifies_directory_tag_analysis_estimate(qtbot) -> None:
    estimate = estimate_tag_analysis_cost(
        ("a" * 400, "b" * 400),
        provider="gemini",
    )
    dialog = CloudCostConfirmationDialog(estimate)
    qtbot.addWidget(dialog)

    text = "\n".join(
        label.text()
        for label in (
            dialog.title_label,
            dialog.cost_label,
            dialog.range_label,
            dialog.token_label,
            dialog.models_label,
            dialog.assumptions_label,
        )
    )

    assert "directory" in text.lower()
    assert "tag analysis" in text.lower()


def _directory_batch_estimate():
    chunk = DocumentChunk(
        stable_id="chunk-1",
        ordinal=0,
        page_number=1,
        text="x" * 400,
        source_span=(0, 400),
        content_hash="hash",
    )
    return estimate_directory_gemini_batch_cost(
        ("z" * 400,),
        [(chunk,)],
        provider="gemini",
        file_paths=("C:\\library\\a.md",),
        file_hashes=("hash-a",),
    )


def test_directory_batch_dialog_shows_combined_tag_and_embedding_copy(qtbot) -> None:
    dialog = CloudCostConfirmationDialog(_directory_batch_estimate())
    qtbot.addWidget(dialog)

    text = "\n".join(
        label.text()
        for label in (
            dialog.title_label,
            dialog.scope_label,
            dialog.token_label,
        )
    )

    assert (
        "Includes tag analysis and embeddings for the complete directory "
        "batch" in text
    )


def test_single_file_dialog_does_not_show_directory_batch_scope_copy(qtbot) -> None:
    dialog = CloudCostConfirmationDialog(_estimate())
    qtbot.addWidget(dialog)

    assert dialog.scope_label.text() == ""
    assert "complete directory batch" not in dialog.scope_label.text()


def test_openrouter_estimate_requires_confirmation(qtbot) -> None:
    estimate = _estimate(provider="openrouter")
    assert estimate.requires_confirmation is True
    dialog = CloudCostConfirmationDialog(estimate)
    qtbot.addWidget(dialog)

    assert "OpenRouter" in dialog.windowTitle()
    assert "Gemini" not in dialog.windowTitle()
    assert "openrouter/free" in dialog.models_label.text()

    dialog.cancel_button.click()
    assert dialog.result() == QDialog.DialogCode.Rejected

    dialog = CloudCostConfirmationDialog(estimate)
    qtbot.addWidget(dialog)
    dialog.start_button.click()
    assert dialog.result() == QDialog.DialogCode.Accepted
