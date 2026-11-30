from collections.abc import Callable, Mapping
from concurrent.futures import Future
import queue
from typing import Any

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..adapters.lmstudio.urls import (
    DEFAULT_LM_STUDIO_BASE_URL,
    validate_lmstudio_base_url,
)
from ..domain.contracts import HardwareReport
from ..domain.readiness import ReadinessReport


NO_COMPATIBLE_MODEL = "No compatible installed model"


class AIProviderSettingsDialog(QDialog):
    """Provider settings and readiness controls for LM Studio and Gemini."""

    def __init__(
        self,
        report: ReadinessReport,
        hardware: HardwareReport | None = None,
        recommendation: Any | None = None,
        runtime_refresh_provider: Any | None = None,
        parent: QWidget | None = None,
        model_selection_applier: Callable[[Mapping[str, str | None]], Any] | None = None,
        *,
        hardware_report: HardwareReport | None = None,
        refresh_provider: Any | None = None,
        config: Any | None = None,
        provider_applier: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(parent)
        del hardware, recommendation, hardware_report
        self._report = report
        self._config = config
        self._model_selection_applier = model_selection_applier
        self._refresh_provider = runtime_refresh_provider or refresh_provider
        self._provider_applier = provider_applier
        if self._provider_applier is None and self._refresh_provider is not None:
            self._provider_applier = getattr(
                self._refresh_provider,
                "apply_provider",
                None,
            )
        self._refresh_future: Future[ReadinessReport | None] | None = None
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(50)
        self._refresh_timer.timeout.connect(self._poll_refresh)
        self._completion_queue: queue.Queue[
            tuple[int, ReadinessReport | None]
        ] = queue.Queue()
        self._refresh_generation = 0
        self._clear_lmstudio_token = False
        self._clear_gemini_key = False
        self._build_ui()
        self.set_report(report)

    def _build_ui(self) -> None:
        self.setWindowTitle("AI Provider & Readiness")
        self.setModal(True)
        self.resize(760, 700)

        root = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        scroll.setWidget(content)
        root.addWidget(scroll)

        provider_group = QGroupBox("AI Provider")
        provider_layout = QFormLayout(provider_group)
        self.provider_selector = QComboBox()
        self.provider_selector.setObjectName("provider_selector")
        self.provider_selector.addItems(("LM Studio", "Gemini"))
        provider_layout.addRow("Provider:", self.provider_selector)
        layout.addWidget(provider_group)

        self.lmstudio_group = QGroupBox("LM Studio")
        self.lmstudio_group.setObjectName("lmstudio_group")
        lm_layout = QFormLayout(self.lmstudio_group)

        self.lmstudio_base_url = QLineEdit()
        self.lmstudio_base_url.setObjectName("lmstudio_base_url")
        self.base_url = self.lmstudio_base_url
        lm_layout.addRow("Base URL:", self.lmstudio_base_url)

        self.lmstudio_api_token = QLineEdit()
        self.lmstudio_api_token.setObjectName("lmstudio_api_token")
        self.lmstudio_api_token.setEchoMode(QLineEdit.EchoMode.Password)
        self.lmstudio_api_token.setPlaceholderText(
            "Leave blank to keep the existing token"
        )
        lm_layout.addRow("API token:", self.lmstudio_api_token)

        self.lmstudio_token_status = QLabel()
        self.lmstudio_token_status.setObjectName("lmstudio_token_status")
        lm_layout.addRow("Token status:", self.lmstudio_token_status)

        self.clear_lmstudio_token_button = QPushButton("Clear LM Studio Token")
        self.clear_lmstudio_token_button.setObjectName("clear_lmstudio_token")
        self.clear_lmstudio_key_button = self.clear_lmstudio_token_button
        lm_layout.addRow("", self.clear_lmstudio_token_button)

        self.lmstudio_status = QLabel()
        self.lmstudio_status.setObjectName("lmstudio_status")
        self.lmstudio_status.setWordWrap(True)
        lm_layout.addRow("Readiness:", self.lmstudio_status)

        self.lmstudio_catalog_status = QLabel()
        self.lmstudio_catalog_status.setObjectName("lmstudio_catalog_status")
        lm_layout.addRow("Catalog:", self.lmstudio_catalog_status)

        self.model_selectors: dict[str, QComboBox] = {}
        role_labels = (
            ("generation", "Inference"),
            ("decision", "Decision"),
            ("embedding", "Embedding"),
        )
        for role, label in role_labels:
            selector = QComboBox()
            selector.setObjectName(
                "inference_selector"
                if role == "generation"
                else f"{role}_selector"
            )
            lm_layout.addRow(f"{label}:", selector)
            self.model_selectors[role] = selector
        layout.addWidget(self.lmstudio_group)

        self.gemini_group = QGroupBox("Gemini")
        gemini_layout = QFormLayout(self.gemini_group)
        self.gemini_api_key = QLineEdit()
        self.gemini_api_key.setObjectName("gemini_api_key")
        self.gemini_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.gemini_api_key.setPlaceholderText(
            "Leave blank to keep the existing key"
        )
        gemini_layout.addRow("API key:", self.gemini_api_key)
        self.gemini_key_status = QLabel()
        self.gemini_key_status.setObjectName("gemini_key_status")
        gemini_layout.addRow("Key status:", self.gemini_key_status)
        self.clear_gemini_key_button = QPushButton("Clear Gemini Key")
        self.clear_gemini_key_button.setObjectName("clear_gemini_key")
        gemini_layout.addRow("", self.clear_gemini_key_button)
        self.gemini_readiness_status = QLabel()
        gemini_layout.addRow("Readiness:", self.gemini_readiness_status)
        self.gemini_readiness_detail = QLabel()
        self.gemini_readiness_detail.setObjectName("gemini_readiness_detail")
        self.gemini_readiness_detail.setWordWrap(True)
        gemini_layout.addRow("Details:", self.gemini_readiness_detail)
        self.gemini_model_labels: dict[str, QLabel] = {}
        layout.addWidget(self.gemini_group)

        self.instructions = QLabel()
        self.instructions.setObjectName("instructions")
        self.instructions.setWordWrap(True)
        layout.addWidget(self.instructions)

        self.hardware_summary = QLabel()
        self.hardware_summary.setObjectName("hardware_summary")
        self.hardware_summary.setWordWrap(True)
        layout.addWidget(self.hardware_summary)

        self.installed_models = QLabel()
        self.installed_models.setObjectName("installed_models")
        self.installed_models.setWordWrap(True)
        layout.addWidget(self.installed_models)

        self.benchmark_results = QLabel()
        self.benchmark_results.setObjectName("benchmark_results")
        self.benchmark_results.setWordWrap(True)
        layout.addWidget(self.benchmark_results)

        button_row = QHBoxLayout()
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.setObjectName("refresh_button")
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("cancel_button")
        self.ok_button = QPushButton("Save")
        self.ok_button.setObjectName("ok_button")
        button_row.addWidget(self.refresh_button)
        button_row.addStretch()
        button_row.addWidget(self.cancel_button)
        button_row.addWidget(self.ok_button)
        root.addLayout(button_row)

        self.provider_selector.currentTextChanged.connect(self._provider_changed)
        self.clear_lmstudio_token_button.clicked.connect(
            self._clear_lmstudio_token_action
        )
        self.clear_gemini_key_button.clicked.connect(
            self._clear_gemini_key_action
        )
        self.refresh_button.clicked.connect(self.refresh)
        self.cancel_button.clicked.connect(self.reject)
        self.ok_button.clicked.connect(self.accept)

    def _get_initial_provider(self) -> str:
        if self._config is not None:
            get_provider = getattr(self._config, "get_ai_provider", None)
            if callable(get_provider):
                try:
                    provider = get_provider()
                    if provider in ("lmstudio", "gemini"):
                        return provider
                except Exception:
                    pass
        return (
            "gemini"
            if self._report.provider == "gemini"
            else "lmstudio"
        )

    def set_report(self, report: ReadinessReport) -> None:
        self._report = report

        initial_provider = self._get_initial_provider()
        text = "Gemini" if initial_provider == "gemini" else "LM Studio"
        index = self.provider_selector.findText(text)
        if index >= 0:
            self.provider_selector.setCurrentIndex(index)
        self._provider_changed(text)

        if self._config is not None:
            get_url = getattr(self._config, "get_lmstudio_base_url", None)
            if callable(get_url):
                try:
                    base_url = get_url()
                    if isinstance(base_url, str) and base_url:
                        self.lmstudio_base_url.setText(base_url)
                except Exception:
                    pass
            get_token = getattr(self._config, "get_lmstudio_api_token", None)
            if callable(get_token):
                try:
                    token = get_token()
                    self.lmstudio_token_status.setText(
                        "Configured" if token else "Not configured"
                    )
                except Exception:
                    self.lmstudio_token_status.setText("Not configured")
        else:
            lmstudio = getattr(report, "lm_studio", None)
            base_url = (
                lmstudio.base_url
                if lmstudio is not None
                else DEFAULT_LM_STUDIO_BASE_URL
            )
            self.lmstudio_base_url.setText(base_url)
            self.lmstudio_token_status.setText("Not configured")

        choices: dict[str, list[Any]] = {
            "generation": [],
            "decision": [],
            "embedding": [],
        }
        for choice in report.available_models:
            if choice.role in choices:
                choices[choice.role].append(choice)

        for role, selector in self.model_selectors.items():
            selector.blockSignals(True)
            selector.clear()
            role_choices = choices[role]
            if not role_choices:
                selector.addItem(NO_COMPATIBLE_MODEL)
                selector.setEnabled(False)
            else:
                for choice in role_choices:
                    label = choice.model
                    if choice.loaded is False:
                        label = f"{choice.model} (load required)"
                    selector.addItem(label)
                selector.setEnabled(True)
                current = (
                    report.selected_models.as_mapping().get(role)
                    if report.selected_models is not None
                    else None
                )
                if isinstance(current, str):
                    idx = selector.findText(current)
                    if idx >= 0:
                        selector.setCurrentIndex(idx)
                    else:
                        unloaded_exact = selector.findText(
                            f"{current} (load required)"
                        )
                        if unloaded_exact >= 0:
                            selector.setCurrentIndex(unloaded_exact)
            selector.blockSignals(False)

        lmstudio = getattr(report, "lm_studio", None)
        if lmstudio is not None:
            self.lmstudio_status.setText(
                "Available" if lmstudio.available else "Unavailable"
            )
        else:
            self.lmstudio_status.setText(
                "Available" if report.ready else "Unavailable"
            )
        count = len(report.available_models)
        self.lmstudio_catalog_status.setText(
            f"{count} compatible model choice{'s' if count != 1 else ''}"
        )

        if report.instructions:
            self.instructions.setText("\n".join(report.instructions))
        elif report.errors:
            self.instructions.setText("\n".join(report.errors))
        elif report.ready:
            self.instructions.setText("Ready. No installation steps are required.")
        else:
            self.instructions.setText(
                "Start LM Studio, refresh the catalog, and select a model for each role."
            )

        self._update_gemini_status()
        self.hardware_summary.setText("")
        self.installed_models.setText(
            "\n".join(
                f"{choice.role}: {choice.model}"
                for choice in report.available_models
            )
        )
        self.benchmark_results.setText(
            "\n".join(
                f"{benchmark.model}: "
                f"{benchmark.elapsed_ms:.0f} ms"
                for benchmark in report.benchmarks
            )
        )
        self._update_save_state()

    def _update_gemini_status(self) -> None:
        gemini = getattr(self._report, "gemini", None)
        if gemini is not None:
            self.gemini_key_status.setText(
                "Configured"
                if (gemini.key_configured or gemini.api_key_configured)
                else "Not configured"
            )
            self.gemini_readiness_status.setText(
                "Ready" if gemini.ready else "Not ready"
            )
            self.gemini_readiness_detail.setText(
                "\n".join(gemini.errors or ())
                if gemini.errors
                else ""
            )
        else:
            self.gemini_key_status.setText("Not configured")
            self.gemini_readiness_status.setText("Not ready")
            self.gemini_readiness_detail.setText("")

    def _provider_changed(self, provider: str) -> None:
        lmstudio = provider == "LM Studio"
        self.lmstudio_group.setVisible(lmstudio)
        self.gemini_group.setVisible(not lmstudio)
        self._update_save_state()

    def _clear_lmstudio_token_action(self) -> None:
        self._clear_lmstudio_token = True
        self.lmstudio_api_token.clear()
        self.lmstudio_token_status.setText("Not configured")
        if self._config is not None:
            set_token = getattr(
                self._config,
                "set_lmstudio_api_token",
                None,
            )
            if callable(set_token):
                set_token(None)

    def _clear_gemini_key_action(self) -> None:
        self._clear_gemini_key = True
        self.gemini_api_key.clear()
        self.gemini_key_status.setText("Not configured")

    def _update_save_state(self) -> None:
        if self.provider_selector.currentText() == "Gemini":
            self.ok_button.setEnabled(True)
            return
        base_url = self.lmstudio_base_url.text()
        try:
            validate_lmstudio_base_url(base_url)
            valid = True
        except ValueError:
            valid = False
        self.ok_button.setEnabled(valid)

    def selected_models(self) -> dict[str, str | None]:
        result: dict[str, str | None] = {}
        for role, selector in self.model_selectors.items():
            text = selector.currentText()
            if (
                not selector.isEnabled()
                or text in ("", NO_COMPATIBLE_MODEL)
            ):
                result[role] = None
            elif text.endswith(" (load required)"):
                result[role] = text[: -len(" (load required)")].strip()
            else:
                result[role] = text
        return result

    def refresh(self) -> None:
        if callable(self._refresh_provider):
            future = self._refresh_provider()
        elif hasattr(self._refresh_provider, "start_readiness"):
            future = self._refresh_provider.start_readiness()
        else:
            future = None
        if isinstance(future, ReadinessReport):
            self.set_report(future)
        elif isinstance(future, Future):
            self._refresh_future = future
            self._refresh_timer.start()

    def _poll_refresh(self) -> None:
        future = self._refresh_future
        if future is None or not future.done():
            return
        self._refresh_timer.stop()
        try:
            report = future.result(timeout=0)
        except Exception:
            report = None
        self._refresh_future = None
        if isinstance(report, ReadinessReport):
            self.set_report(report)

    def accept(self) -> bool:
        provider = (
            "gemini"
            if self.provider_selector.currentText() == "Gemini"
            else "lmstudio"
        )

        if provider == "lmstudio":
            base_url = self.lmstudio_base_url.text()
            try:
                base_url = validate_lmstudio_base_url(base_url)
            except ValueError as exc:
                QMessageBox.warning(self, "LM Studio", str(exc))
                return False

            set_provider = getattr(self._config, "set_ai_provider", None) if self._config else None
            if callable(set_provider):
                if not set_provider("lmstudio"):
                    return False
            set_url = getattr(self._config, "set_lmstudio_base_url", None) if self._config else None
            if callable(set_url):
                set_url(base_url)

            token = self.lmstudio_api_token.text()
            set_token = getattr(self._config, "set_lmstudio_api_token", None) if self._config else None
            if callable(set_token):
                if self._clear_lmstudio_token:
                    set_token(None)
                elif token.strip():
                    set_token(token.strip())

            set_models = getattr(self._config, "set_lmstudio_models", None) if self._config else None
            models = self.selected_models()
            if callable(set_models):
                set_models(
                    {
                        "inference": models.get("generation"),
                        "decision": models.get("decision"),
                        "embedding": models.get("embedding"),
                    }
                )

            if callable(self._provider_applier):
                try:
                    token_arg = (
                        None
                        if self._clear_lmstudio_token
                        else (
                            token.strip()
                            if token.strip()
                            else None
                        )
                    )
                    self._provider_applier(
                        "lmstudio",
                        lmstudio_base_url=base_url,
                        lmstudio_api_token=token_arg,
                    )
                except Exception as exc:
                    QMessageBox.warning(
                        self,
                        "LM Studio",
                        f"Could not apply LM Studio settings: {exc}",
                    )
                    return False
            if callable(self._model_selection_applier):
                try:
                    self._model_selection_applier(models)
                except Exception as exc:
                    QMessageBox.warning(
                        self,
                        "LM Studio Models",
                        f"Could not apply the selected models: {exc}",
                    )
                    return False
        else:
            set_provider = getattr(self._config, "set_ai_provider", None) if self._config else None
            if callable(set_provider):
                set_provider("gemini")
            key = self.gemini_api_key.text()
            set_key = getattr(self._config, "set_gemini_api_key", None) if self._config else None
            clear_key = getattr(self._config, "clear_gemini_api_key", None) if self._config else None
            if callable(set_key) and key.strip():
                set_key(key.strip())
            elif callable(clear_key) and self._clear_gemini_key:
                clear_key()
            if callable(self._provider_applier):
                try:
                    self._provider_applier(
                        "gemini",
                        gemini_api_key=(
                            key.strip()
                            if key.strip()
                            else None
                        ),
                    )
                except Exception as exc:
                    QMessageBox.warning(
                        self,
                        "Gemini",
                        f"Could not apply Gemini settings: {exc}",
                    )
                    return False

        super().accept()
        return True
