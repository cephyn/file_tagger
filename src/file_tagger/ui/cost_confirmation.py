from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from ..cost_estimator import CloudCostEstimate, DirectoryGeminiBatchEstimate
from ..provider_ids import CLOUD_PROVIDERS

_PROVIDER_NAMES = {"gemini": "Gemini", "openrouter": "OpenRouter"}


class CloudCostConfirmationDialog(QDialog):
    def __init__(
        self,
        estimate: CloudCostEstimate,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.estimate = estimate
        provider_name = _PROVIDER_NAMES.get(estimate.provider, "Cloud")
        self.setWindowTitle(f"Confirm {provider_name} Cloud Processing")
        self.setModal(True)
        self.setMinimumWidth(520)

        layout = QVBoxLayout(self)
        is_directory_batch = isinstance(
            estimate,
            DirectoryGeminiBatchEstimate,
        )
        is_directory_tag_analysis = (
            not is_directory_batch
            and estimate.chunk_count == 0
            and estimate.embedding_tokens == 0
            and estimate.provider in CLOUD_PROVIDERS
        )
        self.title_label = QLabel(
            (
                f"Estimated {provider_name} directory batch cost"
                if is_directory_batch
                else (
                    f"Estimated {provider_name} directory tag analysis cost"
                    if is_directory_tag_analysis
                    else f"Estimated {provider_name} cost"
                )
            )
        )
        self.title_label.setObjectName("cloud_cost_title")
        layout.addWidget(self.title_label)

        self.cost_label = QLabel(
            f"Estimated cost: ${estimate.estimated_usd_expected:.6f}"
        )
        self.cost_label.setObjectName("cloud_cost_expected")
        layout.addWidget(self.cost_label)

        self.range_label = QLabel(
            "Range: "
            f"${estimate.estimated_usd_minimum:.6f} - "
            f"${estimate.estimated_usd_maximum:.6f}"
        )
        self.range_label.setObjectName("cloud_cost_range")
        layout.addWidget(self.range_label)

        self.scope_label = QLabel(
            (
                "Includes tag analysis and embeddings for the complete "
                "directory batch."
                if is_directory_batch
                else ""
            )
        )
        self.scope_label.setObjectName("cloud_cost_scope")
        self.scope_label.setWordWrap(True)
        if is_directory_batch:
            layout.addWidget(self.scope_label)

        self.token_label = QLabel(
            (
                f"Eligible files: {estimate.file_count}\n"
                if is_directory_batch
                else ""
            )
            + f"Chunks: {estimate.chunk_count}\n"
            f"Embedding input: {estimate.embedding_tokens} tokens\n"
            f"Candidate input: {estimate.candidate_input_tokens} tokens\n"
            f"Decision input: {estimate.decision_input_tokens} tokens\n"
            f"Estimated output: {estimate.expected_output_tokens} tokens"
        )
        self.token_label.setObjectName("cloud_cost_tokens")
        layout.addWidget(self.token_label)

        self.models_label = QLabel(
            "Models: " + ", ".join(estimate.model_ids)
        )
        self.models_label.setObjectName("cloud_cost_models")
        layout.addWidget(self.models_label)

        self.assumptions_label = QLabel(
            "Assumptions:\n" + "\n".join(
                f"- {assumption}" for assumption in estimate.assumptions
            )
            + "\nActual provider billing may differ."
        )
        self.assumptions_label.setObjectName("cloud_cost_assumptions")
        self.assumptions_label.setWordWrap(True)
        layout.addWidget(self.assumptions_label)

        button_layout = QHBoxLayout()
        button_layout.addStretch()
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("cancel_cloud_cost")
        self.cancel_button.clicked.connect(self.reject)
        self.start_button = QPushButton(f"Start {provider_name} Processing")
        self.start_button.setObjectName("start_gemini_processing")
        self.start_button.clicked.connect(self.accept)
        button_layout.addWidget(self.cancel_button)
        button_layout.addWidget(self.start_button)
        layout.addLayout(button_layout)
