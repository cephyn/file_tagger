import asyncio
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
import inspect
import logging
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
    QProgressBar,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..adapters.lmstudio.gateway import LMStudioGateway
from ..adapters.lmstudio.models import LMStudioModel
from ..adapters.lmstudio.urls import (
    DEFAULT_LM_STUDIO_BASE_URL,
    validate_lmstudio_base_url,
)
from ..domain.contracts import HardwareReport, LMStudioReadiness
from ..domain.readiness import (
    LocalModelChoice,
    ReadinessReport,
    RequiredModels,
)


NO_COMPATIBLE_MODEL = "No compatible installed model"
_PROVIDER_LABELS = {
    "lmstudio": "LM Studio",
    "gemini": "Gemini",
    "openrouter": "OpenRouter",
}
_PROVIDER_IDS = {label: provider for provider, label in _PROVIDER_LABELS.items()}
logger = logging.getLogger(__name__)


class AIProviderSettingsDialog(QDialog):
    """Provider settings and readiness controls for LM Studio, Gemini, and OpenRouter."""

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
        self._lmstudio_catalog_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="lmstudio-catalog",
        )
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(50)
        self._refresh_timer.timeout.connect(self._poll_refresh)
        self._completion_queue: queue.Queue[
            tuple[int, ReadinessReport | None]
        ] = queue.Queue()
        self._refresh_generation = 0
        self._refresh_future_generation = 0
        self._refreshing = False
        self._refresh_origin_provider: str | None = None
        self._clear_lmstudio_token = False
        self._clear_gemini_key = False
        self._lmstudio_report: ReadinessReport | None = None
        self._gemini_report: ReadinessReport | None = None
        self._openrouter_report: ReadinessReport | None = None
        self._clear_openrouter_key = False
        self._openrouter_draft_applied = False
        self._runtime_draft_snapshot: dict[str, Any] | None = None
        self._lmstudio_draft_models: dict[str, str | None] | None = None
        self._build_ui()
        self._initial_dialog_setup = True
        self.set_report(report)
        self._initial_dialog_setup = False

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
        self.provider_selector.addItems(("LM Studio", "Gemini", "OpenRouter"))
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

        self.lmstudio_refresh_detail = QLabel()
        self.lmstudio_refresh_detail.setObjectName("lmstudio_refresh_detail")
        self.lmstudio_refresh_detail.setWordWrap(True)
        lm_layout.addRow("Details:", self.lmstudio_refresh_detail)

        self.lmstudio_refresh_progress = QProgressBar()
        self.lmstudio_refresh_progress.setObjectName("lmstudio_refresh_progress")
        self.lmstudio_refresh_progress.setRange(0, 0)
        self.lmstudio_refresh_progress.setVisible(False)
        lm_layout.addRow("", self.lmstudio_refresh_progress)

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

        self.openrouter_group = QGroupBox("OpenRouter")
        self.openrouter_group.setObjectName("openrouter_group")
        openrouter_layout = QFormLayout(self.openrouter_group)
        self.openrouter_api_key = QLineEdit()
        self.openrouter_api_key.setObjectName("openrouter_api_key")
        self.openrouter_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.openrouter_api_key.setPlaceholderText(
            "Leave blank to keep the existing key"
        )
        openrouter_layout.addRow("API key:", self.openrouter_api_key)
        self.openrouter_key_status = QLabel()
        self.openrouter_key_status.setObjectName("openrouter_key_status")
        openrouter_layout.addRow("Key status:", self.openrouter_key_status)
        self.clear_openrouter_key_button = QPushButton("Clear OpenRouter Key")
        self.clear_openrouter_key_button.setObjectName("clear_openrouter_key")
        openrouter_layout.addRow("", self.clear_openrouter_key_button)
        self.openrouter_readiness_status = QLabel()
        self.openrouter_readiness_status.setObjectName(
            "openrouter_readiness_status"
        )
        openrouter_layout.addRow("Readiness:", self.openrouter_readiness_status)
        self.openrouter_readiness_detail = QLabel()
        self.openrouter_readiness_detail.setObjectName(
            "openrouter_readiness_detail"
        )
        self.openrouter_readiness_detail.setWordWrap(True)
        openrouter_layout.addRow("Details:", self.openrouter_readiness_detail)
        layout.addWidget(self.openrouter_group)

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
        self.lmstudio_base_url.textChanged.connect(self._update_save_state)
        self.lmstudio_api_token.textChanged.connect(
            self._lmstudio_token_changed
        )
        self.gemini_api_key.textChanged.connect(
            self._gemini_key_changed
        )
        self.clear_lmstudio_token_button.clicked.connect(
            self._clear_lmstudio_token_action
        )
        self.clear_gemini_key_button.clicked.connect(
            self._clear_gemini_key_action
        )
        self.openrouter_api_key.textChanged.connect(
            self._openrouter_key_changed
        )
        self.clear_openrouter_key_button.clicked.connect(
            self._clear_openrouter_key_action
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
                    if provider in _PROVIDER_LABELS:
                        return provider
                except Exception:
                    pass
        return (
            self._report.provider
            if self._report.provider in ("gemini", "openrouter")
            else "lmstudio"
        )

    def set_report(self, report: ReadinessReport) -> None:
        self._report = report
        provider = getattr(report, "provider", None)
        if provider == "lmstudio" or (
            provider is None
            and getattr(report, "lm_studio", None) is not None
        ):
            self._lmstudio_report = report
        if provider == "gemini" or (
            provider is None
            and getattr(report, "gemini", None) is not None
        ):
            self._gemini_report = report
        if provider == "openrouter":
            self._openrouter_report = report

        if getattr(self, "_initial_dialog_setup", False):
            initial_provider = self._get_initial_provider()
            text = _PROVIDER_LABELS.get(initial_provider, "LM Studio")
            index = self.provider_selector.findText(text)
            if index >= 0:
                self.provider_selector.setCurrentIndex(index)
        else:
            text = self.provider_selector.currentText()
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
        saved_models_by_role: dict[str, str] = {}
        for choice in report.available_models:
            if choice.role in choices:
                choices[choice.role].append(choice)
        catalog_role_by_model = {
            choice.model: choice.role
            for choice in report.available_models
        }

        if self._config is not None:
            get_models = getattr(self._config, "get_lmstudio_models", None)
            if callable(get_models):
                try:
                    saved_models = get_models()
                except Exception:
                    saved_models = {}
                if isinstance(saved_models, Mapping):
                    for role in ("generation", "decision", "embedding"):
                        saved = saved_models.get(role)
                        if not isinstance(saved, str) or not saved.strip():
                            continue
                        saved = saved.strip()
                        if any(
                            choice.model == saved
                            for choice in choices[role]
                        ):
                            saved_models_by_role[role] = saved
                            continue
                        if (
                            catalog_role_by_model.get(saved) is not None
                            and catalog_role_by_model[saved] != role
                        ):
                            continue
                        choices[role].insert(
                            0,
                            LocalModelChoice(
                                role=role,
                                model=saved,
                                display_name=saved,
                                loaded=False,
                            ),
                        )
                        saved_models_by_role[role] = saved

        for role, selector in self.model_selectors.items():
            selector.blockSignals(True)
            selector.clear()
            role_choices = choices[role]
            role_choices.sort(key=lambda choice: choice.model)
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
                current = saved_models_by_role.get(role)
                if current is None:
                    current = saved_models_by_role.get(role)
                    if current is None:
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
        selected_mapping = (
            report.selected_models.as_mapping()
            if report.selected_models is not None
            else {}
        )
        detail_lines: list[str] = []
        role_labels = (
            ("generation", "Inference"),
            ("decision", "Decision"),
            ("embedding", "Embedding"),
        )
        for role, label in role_labels:
            role_choices = choices[role]
            if not role_choices:
                selected = None
            else:
                selected = saved_models_by_role.get(role)
                if not isinstance(selected, str):
                    selected = selected_mapping.get(role)
                if not isinstance(selected, str):
                    selected = role_choices[0].model
            detail_lines.append(
                f"{label}: {selected or NO_COMPATIBLE_MODEL}"
            )
        self.lmstudio_refresh_detail.setText("\n".join(detail_lines))
        self.lmstudio_refresh_progress.setRange(0, 1)
        self.lmstudio_refresh_progress.setValue(0)
        self.lmstudio_refresh_progress.hide()
        self.refresh_button.setText("Refresh")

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
        self._update_openrouter_status()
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
        gemini_report = self._gemini_report
        if gemini_report is None:
            gemini_report = self._report
        gemini = getattr(gemini_report, "gemini", None)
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

    def _update_openrouter_status(self) -> None:
        openrouter_report = (
            self._openrouter_report
            if self._openrouter_report is not None
            else self._report
        )
        openrouter = getattr(openrouter_report, "openrouter", None)
        if openrouter is not None:
            self.openrouter_key_status.setText(
                "Configured"
                if (openrouter.key_configured or openrouter.api_key_configured)
                else "Not configured"
            )
            self.openrouter_readiness_status.setText(
                "Ready" if openrouter.ready else "Not ready"
            )
            self.openrouter_readiness_detail.setText(
                "\n".join(openrouter.errors or ())
            )
        else:
            self.openrouter_key_status.setText("Not configured")
            self.openrouter_readiness_status.setText("Not ready")
            self.openrouter_readiness_detail.setText("")

    def _provider_changed(self, provider: str) -> None:
        lmstudio = provider == "LM Studio"
        self.lmstudio_group.setVisible(lmstudio)
        self.gemini_group.setVisible(provider == "Gemini")
        self.openrouter_group.setVisible(provider == "OpenRouter")
        if (
            not lmstudio
            and self._refresh_origin_provider in ("LM Studio", "OpenRouter")
            and self._refreshing
        ):
            self.cancel_pending_refresh()
            self._rollback_runtime_draft()
            self.provider_selector.setCurrentText(provider)
        if (
            lmstudio
            and self._refresh_origin_provider in ("Gemini", "OpenRouter")
            and self._refreshing
        ):
            self.cancel_pending_refresh()
            self._update_gemini_status()
        self._update_save_state()

    def _clear_lmstudio_token_action(self) -> None:
        self._clear_lmstudio_token = True
        self.lmstudio_api_token.clear()
        self.lmstudio_token_status.setText("Not configured")

    def _clear_gemini_key_action(self) -> None:
        self._clear_gemini_key = True
        self.gemini_api_key.clear()
        self.gemini_key_status.setText("Not configured")

    def _lmstudio_token_changed(self, token: str) -> None:
        if token.strip():
            self._clear_lmstudio_token = False
            self.lmstudio_token_status.setText("Configured")

    def _gemini_key_changed(self, key: str) -> None:
        if key.strip():
            self._clear_gemini_key = False
            self.gemini_key_status.setText("Configured")

    def _clear_openrouter_key_action(self) -> None:
        self._clear_openrouter_key = True
        self.openrouter_api_key.clear()
        self.openrouter_key_status.setText("Not configured")

    def _openrouter_key_changed(self, key: str) -> None:
        if key.strip():
            self._clear_openrouter_key = False
            self.openrouter_key_status.setText("Configured")

    def _update_save_state(self) -> None:
        if self._refreshing:
            self.ok_button.setEnabled(False)
            return
        if self.provider_selector.currentText() in ("Gemini", "OpenRouter"):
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

    def _fetch_lmstudio_catalog(
        self,
        base_url: str,
        api_token: str | None,
    ) -> ReadinessReport:
        gateway = LMStudioGateway(
            base_url,
            api_token=api_token,
        )

        async def fetch() -> tuple[LMStudioModel, ...]:
            try:
                return await gateway.list_models()
            finally:
                await gateway.close()

        catalog = asyncio.run(fetch())
        choices: list[LocalModelChoice] = []
        choices_by_role: dict[str, list[LocalModelChoice]] = {
            "generation": [],
            "decision": [],
            "embedding": [],
        }
        for model in catalog:
            role = {
                "llm": "generation",
                "decision": "decision",
                "embedding": "embedding",
            }.get(model.type)
            if role is None:
                continue
            choice = LocalModelChoice(
                role=role,
                model=model.key,
                display_name=model.display_name,
                loaded=model.loaded,
            )
            choices.append(choice)
            choices_by_role[role].append(choice)

        selected_values: dict[str, str | None] = {}
        draft = dict(self._lmstudio_draft_models or {})
        if self._config is not None:
            get_models = getattr(self._config, "get_lmstudio_models", None)
            if callable(get_models):
                try:
                    saved_models = get_models()
                except Exception:
                    saved_models = {}
                if isinstance(saved_models, Mapping):
                    for role in ("generation", "decision", "embedding"):
                        saved = saved_models.get(role)
                        if (
                            role == "generation"
                            and not isinstance(saved, str)
                        ):
                            saved = saved_models.get("inference")
                        if isinstance(saved, str) and saved.strip():
                            saved = saved.strip()
                            draft.setdefault(role, saved)
        for role in ("generation", "decision", "embedding"):
            role_choices = choices_by_role[role]
            role_choices.sort(key=lambda choice: choice.model)
            saved = draft.get(role)
            catalog_role = next(
                (
                    candidate_role
                    for candidate_role, candidates in choices_by_role.items()
                    if any(
                        isinstance(saved, str)
                        and candidate.model == saved
                        for candidate in candidates
                    )
                ),
                None,
            )
            if (
                isinstance(saved, str)
                and saved
                and catalog_role is None
                and not any(choice.model == saved for choice in role_choices)
            ):
                choice = LocalModelChoice(
                    role=role,
                    model=saved,
                    display_name=saved,
                    loaded=False,
                )
                role_choices.append(choice)
                choices.append(choice)
                selected_values[role] = saved
            elif isinstance(saved, str) and any(
                choice.model == saved for choice in role_choices
            ):
                selected_values[role] = saved
            elif role_choices:
                selected_values[role] = role_choices[0].model
            else:
                selected_values[role] = None

        lmstudio = LMStudioReadiness(
            available=True,
            base_url=base_url,
        )
        return ReadinessReport(
            ready=bool(choices),
            provider="lmstudio",
            lm_studio=lmstudio,
            available_models=tuple(choices),
            selected_models=RequiredModels.model_validate(selected_values),
        )

    def _capture_runtime_snapshot(self) -> dict[str, Any]:
        provider = self._get_initial_provider()

        base_url = DEFAULT_LM_STUDIO_BASE_URL
        if self._config is not None:
            get_url = getattr(self._config, "get_lmstudio_base_url", None)
            if callable(get_url):
                try:
                    stored = get_url()
                    if isinstance(stored, str) and stored.strip():
                        base_url = stored.strip()
                except Exception:
                    pass
        lmstudio = getattr(self._report, "lm_studio", None)
        if lmstudio is not None:
            report_url = getattr(lmstudio, "base_url", None)
            if (
                isinstance(report_url, str)
                and report_url.strip()
                and base_url == DEFAULT_LM_STUDIO_BASE_URL
            ):
                base_url = report_url.strip()

        token: str | None = None
        gemini_key: str | None = None
        openrouter_key: str | None = None
        lmstudio_models: dict[str, str | None] = {}
        if self._config is not None:
            get_token = getattr(self._config, "get_lmstudio_api_token", None)
            if callable(get_token):
                try:
                    stored = get_token()
                    token = stored if isinstance(stored, str) else None
                except Exception:
                    token = None
            get_key = getattr(self._config, "get_gemini_api_key", None)
            if callable(get_key):
                try:
                    stored = get_key()
                    gemini_key = stored if isinstance(stored, str) else None
                except Exception:
                    gemini_key = None
            get_openrouter_key = getattr(
                self._config,
                "get_openrouter_api_key",
                None,
            )
            if callable(get_openrouter_key):
                try:
                    stored = get_openrouter_key()
                    openrouter_key = stored if isinstance(stored, str) else None
                except Exception:
                    openrouter_key = None
            get_models = getattr(self._config, "get_lmstudio_models", None)
            if callable(get_models):
                try:
                    stored = get_models()
                    if isinstance(stored, Mapping):
                        lmstudio_models = {
                            "generation": (
                                stored.get("generation")
                                if isinstance(stored.get("generation"), str)
                                else stored.get("inference")
                                if isinstance(stored.get("inference"), str)
                                else None
                            ),
                            "decision": (
                                stored.get("decision")
                                if isinstance(stored.get("decision"), str)
                                else None
                            ),
                            "embedding": (
                                stored.get("embedding")
                                if isinstance(stored.get("embedding"), str)
                                else None
                            ),
                        }
                except Exception:
                    lmstudio_models = {}

        if not any(
            isinstance(value, str) and value.strip()
            for value in lmstudio_models.values()
        ) and self._report is not None and self._report.selected_models is not None:
            lmstudio_models = {
                role: value
                for role, value in self._report.selected_models.as_mapping().items()
                if role in ("generation", "decision", "embedding")
            }

        snapshot: dict[str, Any] = {
            "provider": provider,
            "lmstudio_base_url": base_url,
            "lmstudio_api_token": token,
            "gemini_api_key": gemini_key,
            "openrouter_api_key": openrouter_key,
            "lmstudio_models": lmstudio_models,
        }
        return snapshot

    @staticmethod
    def _observe_background_result(result: Any, operation: str) -> None:
        if not isinstance(result, Future):
            return

        def report_failure(future: Future[Any]) -> None:
            try:
                future.result()
            except Exception:
                logger.warning(
                    "AI provider %s failed in the background.",
                    operation,
                    exc_info=True,
                )

        result.add_done_callback(report_failure)

    def _restore_model_selection_ui(
        self,
        models: Mapping[str, str | None] | None,
    ) -> None:
        if not isinstance(models, Mapping):
            return
        for role, selector in self.model_selectors.items():
            model = models.get(role)
            if not isinstance(model, str):
                selector.blockSignals(True)
                selector.clear()
                selector.addItem(NO_COMPATIBLE_MODEL)
                selector.setCurrentIndex(0)
                selector.setEnabled(False)
                selector.blockSignals(False)
                continue
            index = selector.findText(model)
            if index < 0:
                index = selector.findText(f"{model} (load required)")
            if index < 0:
                selector.blockSignals(True)
                selector.addItem(f"{model} (load required)")
                index = selector.findText(f"{model} (load required)")
                selector.setEnabled(True)
                selector.blockSignals(False)
            if index >= 0:
                selector.blockSignals(True)
                selector.setCurrentIndex(index)
                selector.blockSignals(False)

    def _rollback_runtime_draft(self) -> None:
        snapshot = self._runtime_draft_snapshot
        if snapshot is None:
            return
        self._runtime_draft_snapshot = None

        token = snapshot["lmstudio_api_token"]
        key = snapshot["gemini_api_key"]
        openrouter_key = snapshot["openrouter_api_key"]
        models = snapshot.get("lmstudio_models")
        if callable(self._model_selection_applier):
            try:
                result = self._model_selection_applier(dict(models))
                self._observe_background_result(
                    result,
                    "rollback model retirement",
                )
            except Exception:
                pass

        openrouter_kwargs: dict[str, Any] = {}
        if snapshot["provider"] == "openrouter" or self._openrouter_draft_applied:
            openrouter_kwargs = {
                "openrouter_api_key": openrouter_key,
                "clear_openrouter_key": openrouter_key is None,
            }
        self._openrouter_draft_applied = False
        if callable(self._provider_applier):
            try:
                result = self._provider_applier(
                    snapshot["provider"],
                    lmstudio_base_url=snapshot["lmstudio_base_url"],
                    lmstudio_api_token=token,
                    gemini_api_key=key,
                    persist=False,
                    clear_lmstudio_token=token is None,
                    clear_gemini_key=key is None,
                    **openrouter_kwargs,
                )
                self._observe_background_result(
                    result,
                    "rollback provider readiness",
                )
            except Exception:
                pass

        if isinstance(models, Mapping):
            self._restore_model_selection_ui(models)

        self.provider_selector.setCurrentText(
            _PROVIDER_LABELS.get(snapshot["provider"], "LM Studio")
        )
        self.lmstudio_base_url.setText(snapshot["lmstudio_base_url"])
        self.lmstudio_api_token.clear()
        self._clear_lmstudio_token = False
        self.lmstudio_token_status.setText(
            "Configured" if token else "Not configured"
        )
        self.gemini_api_key.clear()
        self._clear_gemini_key = False
        self.gemini_key_status.setText(
            "Configured" if key else "Not configured"
        )
        self.openrouter_api_key.clear()
        self._clear_openrouter_key = False
        self.openrouter_key_status.setText(
            "Configured" if openrouter_key else "Not configured"
        )
        self._update_gemini_status()
        self._update_openrouter_status()

    def _restore_persisted_snapshot(self, snapshot: dict[str, Any]) -> None:
        if self._config is None:
            return

        set_provider = getattr(self._config, "set_ai_provider", None)
        if callable(set_provider):
            try:
                set_provider(snapshot["provider"])
            except Exception:
                pass

        set_url = getattr(self._config, "set_lmstudio_base_url", None)
        if callable(set_url):
            try:
                set_url(snapshot["lmstudio_base_url"])
            except Exception:
                pass

        set_token = getattr(self._config, "set_lmstudio_api_token", None)
        if callable(set_token):
            try:
                set_token(snapshot["lmstudio_api_token"])
            except Exception:
                pass

        models = snapshot.get("lmstudio_models")
        set_models = getattr(self._config, "set_lmstudio_models", None)
        if isinstance(models, dict) and callable(set_models):
            try:
                set_models(models)
            except Exception:
                pass

        key = snapshot["gemini_api_key"]
        if key is None:
            clear_key = getattr(self._config, "clear_gemini_api_key", None)
            if callable(clear_key):
                try:
                    clear_key()
                except Exception:
                    pass
        else:
            set_key = getattr(self._config, "set_gemini_api_key", None)
            if callable(set_key):
                try:
                    set_key(key)
                except Exception:
                    pass

        openrouter_key = snapshot.get("openrouter_api_key")
        if openrouter_key is None:
            clear_openrouter_key = getattr(
                self._config,
                "clear_openrouter_api_key",
                None,
            )
            if callable(clear_openrouter_key):
                try:
                    clear_openrouter_key()
                except Exception:
                    pass
        else:
            set_openrouter_key = getattr(
                self._config,
                "set_openrouter_api_key",
                None,
            )
            if callable(set_openrouter_key):
                try:
                    set_openrouter_key(openrouter_key)
                except Exception:
                    pass

    def cancel_pending_refresh(self) -> None:
        origin = self._refresh_origin_provider
        self._refresh_generation += 1
        self._refresh_timer.stop()
        self._refresh_future = None
        self._refresh_future_generation = 0
        self._refresh_origin_provider = None
        while True:
            try:
                self._completion_queue.get_nowait()
            except queue.Empty:
                break
        self._set_refreshing(False)

        if origin == "LM Studio":
            report = self._lmstudio_report or self._report
            if isinstance(report, ReadinessReport):
                self._apply_lmstudio_report(report)
        elif origin == "Gemini":
            self._update_gemini_status()
        elif origin == "OpenRouter":
            self._update_openrouter_status()

    def reject(self) -> None:
        if self._runtime_draft_snapshot is None:
            self._runtime_draft_snapshot = self._capture_runtime_snapshot()
        self.cancel_pending_refresh()
        self._rollback_runtime_draft()
        super().reject()

    def closeEvent(self, event: Any) -> None:
        if self._runtime_draft_snapshot is None:
            self._runtime_draft_snapshot = self._capture_runtime_snapshot()
        self.cancel_pending_refresh()
        self._rollback_runtime_draft()
        super().closeEvent(event)

    def refresh(self) -> None:
        if self._refreshing:
            return

        selected_provider = self.provider_selector.currentText()
        lmstudio_refresh = selected_provider == "LM Studio"
        openrouter_refresh = selected_provider == "OpenRouter"
        if self._runtime_draft_snapshot is None:
            self._runtime_draft_snapshot = self._capture_runtime_snapshot()
        if lmstudio_refresh:
            self._lmstudio_draft_models = self.selected_models()
        self._refresh_generation += 1
        generation = self._refresh_generation
        self._refresh_origin_provider = selected_provider
        self._refresh_future = None
        self._refresh_future_generation = 0
        while True:
            try:
                self._completion_queue.get_nowait()
            except queue.Empty:
                break

        if lmstudio_refresh:
            try:
                base_url = validate_lmstudio_base_url(
                    self.lmstudio_base_url.text()
                )
            except ValueError as exc:
                self._complete_refresh(error=exc, generation=generation)
                return

            token = self.lmstudio_api_token.text()
            api_token = (
                None
                if self._clear_lmstudio_token
                else (
                    token.strip()
                    if token.strip()
                    else None
                )
            )
            self._set_refreshing(True)
            catalog_future = self._lmstudio_catalog_executor.submit(
                self._fetch_lmstudio_catalog,
                base_url,
                api_token,
            )
            self._refresh_future = catalog_future
            self._refresh_future_generation = generation
            self._refresh_timer.start()
            return

        if callable(self._provider_applier):
            try:
                if lmstudio_refresh:
                    token = self.lmstudio_api_token.text()
                    applier_result = self._provider_applier(
                        "lmstudio",
                        lmstudio_base_url=self.lmstudio_base_url.text().strip(),
                        lmstudio_api_token=(
                            None
                            if self._clear_lmstudio_token
                            else (
                                token.strip()
                                if token.strip()
                                else None
                            )
                        ),
                        persist=False,
                        clear_lmstudio_token=self._clear_lmstudio_token,
                    )
                elif openrouter_refresh:
                    key = self.openrouter_api_key.text()
                    self._openrouter_draft_applied = True
                    applier_result = self._provider_applier(
                        "openrouter",
                        openrouter_api_key=(
                            None
                            if self._clear_openrouter_key
                            else (
                                key.strip()
                                if key.strip()
                                else None
                            )
                        ),
                        persist=False,
                        clear_openrouter_key=self._clear_openrouter_key,
                    )
                else:
                    key = self.gemini_api_key.text()
                    applier_result = self._provider_applier(
                        "gemini",
                        gemini_api_key=(
                            None
                            if self._clear_gemini_key
                            else (
                                key.strip()
                                if key.strip()
                                else None
                            )
                        ),
                        persist=False,
                        clear_gemini_key=self._clear_gemini_key,
                    )
            except Exception as exc:
                self._complete_refresh(error=exc, generation=generation)
                return

            if isinstance(applier_result, Future):
                self._set_refreshing(True)
                self._refresh_future = applier_result
                self._refresh_future_generation = generation
                self._refresh_timer.start()
                return

        self._set_refreshing(True)

        if callable(self._refresh_provider):
            operation = self._refresh_provider
        else:
            operation = getattr(self._refresh_provider, "start_readiness", None)
        if operation is None:
            self._complete_refresh(
                error=RuntimeError("No refresh provider available."),
                generation=generation,
            )
            return

        try:
            result, callback_supported = self._invoke_refresh(operation, generation)
        except Exception as exc:
            self._complete_refresh(error=exc, generation=generation)
            return

        if lmstudio_refresh:
            if isinstance(result, ReadinessReport):
                self._complete_refresh(result, generation=generation)
            elif isinstance(result, Future):
                self._refresh_future = result
                self._refresh_future_generation = generation
                self._refresh_timer.start()
            elif callback_supported:
                self._refresh_timer.start()
            else:
                self._complete_refresh(report=None, generation=generation)
        elif isinstance(result, ReadinessReport):
            self._complete_refresh(result, generation=generation)
        elif isinstance(result, Future):
            self._refresh_future = result
            self._refresh_future_generation = generation
            self._refresh_timer.start()
        elif callback_supported:
            self._refresh_timer.start()
        else:
            self._complete_refresh(report=None, generation=generation)

    def _invoke_refresh(
        self,
        operation: Callable[..., Any],
        generation: int,
    ) -> tuple[Any, bool]:
        def callback(report: ReadinessReport | None) -> None:
            self._completion_queue.put((generation, report))

        try:
            signature = inspect.signature(operation)
        except (TypeError, ValueError):
            return operation(), False

        parameters = signature.parameters
        for name in ("on_complete", "callback", "completion_callback"):
            if name in parameters:
                return operation(**{name: callback}), True
        if any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        ):
            return operation(on_complete=callback), True
        positional = [
            parameter
            for parameter in parameters.values()
            if parameter.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        if len(positional) == 1 and positional[0].default is inspect.Parameter.empty:
            return operation(callback), True
        return operation(), False

    def _poll_refresh(self) -> None:
        while True:
            try:
                generation, report = self._completion_queue.get_nowait()
            except queue.Empty:
                break
            if generation == self._refresh_generation:
                self._complete_refresh(report, generation=generation)
                return

        future = self._refresh_future
        if future is None:
            return
        if self._refresh_future_generation != self._refresh_generation:
            return
        if not future.done():
            return
        try:
            report = future.result(timeout=0)
        except Exception as exc:
            self._complete_refresh(
                error=exc,
                generation=self._refresh_generation,
            )
            return

        self._complete_refresh(
            report,
            generation=self._refresh_generation,
        )

    def _set_refreshing(self, refreshing: bool) -> None:
        self._refreshing = refreshing
        if refreshing:
            self.refresh_button.setText("Refreshing...")
            self.refresh_button.setEnabled(False)
            self.ok_button.setEnabled(False)
            self.cancel_button.setEnabled(True)
            if self._refresh_origin_provider == "LM Studio":
                base_url = self.lmstudio_base_url.text()
                self.lmstudio_status.setText("Checking LM Studio...")
                self.lmstudio_catalog_status.setText("Checking catalog...")
                self.lmstudio_refresh_detail.setText(
                    f"Connecting to {base_url}, "
                    "loading catalog, probing compatible models..."
                )
                self.lmstudio_refresh_progress.setRange(0, 0)
                self.lmstudio_refresh_progress.show()
                for selector in self.model_selectors.values():
                    selector.setEnabled(False)
            elif self._refresh_origin_provider == "OpenRouter":
                self.openrouter_readiness_status.setText("Checking OpenRouter...")
                self.openrouter_readiness_detail.setText(
                    "Checking API key and OpenRouter readiness..."
                )
            else:
                self.gemini_readiness_status.setText("Checking Gemini...")
                self.gemini_readiness_detail.setText(
                    "Checking API key and Gemini readiness..."
                )
                self.lmstudio_refresh_progress.setRange(0, 1)
                self.lmstudio_refresh_progress.setValue(0)
                self.lmstudio_refresh_progress.hide()
        else:
            self.refresh_button.setText("Refresh")
            self.refresh_button.setEnabled(True)
            self.lmstudio_refresh_progress.setRange(0, 1)
            self.lmstudio_refresh_progress.setValue(0)
            self.lmstudio_refresh_progress.hide()
            self._update_save_state()

    def _complete_refresh(
        self,
        report: ReadinessReport | None = None,
        *,
        error: Exception | None = None,
        generation: int | None = None,
    ) -> None:
        if (
            generation is not None
            and generation != self._refresh_generation
        ):
            return

        origin = self._refresh_origin_provider
        self._refresh_generation += 1
        self._refresh_timer.stop()
        self._refresh_future = None
        self._refresh_future_generation = 0
        self._refresh_origin_provider = None
        while True:
            try:
                self._completion_queue.get_nowait()
            except queue.Empty:
                break
        self._set_refreshing(False)

        if origin == "OpenRouter":
            if isinstance(report, ReadinessReport):
                self._apply_openrouter_report(report)
                return

            if error is not None:
                failure = str(error) or error.__class__.__name__
            else:
                failure = getattr(
                    self._refresh_provider,
                    "unavailable_reason",
                    "The readiness refresh completed without a result.",
                )
                failure = str(failure)
            if self.provider_selector.currentText() == "OpenRouter":
                self._show_openrouter_refresh_failure(failure)
            return

        if origin == "Gemini":
            if isinstance(report, ReadinessReport):
                self._apply_gemini_report(report)
                self._lmstudio_draft_models = None
                return

            if error is not None:
                failure = str(error) or error.__class__.__name__
            else:
                failure = getattr(
                    self._refresh_provider,
                    "unavailable_reason",
                    "The readiness refresh completed without a result.",
                )
                failure = str(failure)
            if self.provider_selector.currentText() == "Gemini":
                self._show_gemini_refresh_failure(failure)
            self._lmstudio_draft_models = None
            return

        if isinstance(report, ReadinessReport):
            lmstudio = getattr(report, "lm_studio", None)
            if lmstudio is not None and not lmstudio.available:
                errors = lmstudio.errors or report.errors
                failure = (
                    "\n".join(errors)
                    if errors
                    else "\n".join(report.instructions)
                    if report.instructions
                    else "LM Studio readiness refresh failed."
                )
                self._lmstudio_report = report
                if self.provider_selector.currentText() == "LM Studio":
                    self._show_refresh_failure(
                        failure,
                        instructions=report.instructions,
                    )
                self._lmstudio_draft_models = None
                return
            self._apply_lmstudio_report(report)
            self._lmstudio_draft_models = None
            return

        if error is not None:
            failure = str(error) or error.__class__.__name__
        else:
            failure = getattr(
                self._refresh_provider,
                "unavailable_reason",
                "The readiness refresh completed without a result.",
            )
            failure = str(failure)
        if self.provider_selector.currentText() == "LM Studio":
            self._show_refresh_failure(failure)
        self._lmstudio_draft_models = None

    def _apply_lmstudio_report(self, report: ReadinessReport) -> None:
        self._lmstudio_report = report
        self._report = report

        choices: dict[str, list[Any]] = {
            "generation": [],
            "decision": [],
            "embedding": [],
        }
        for choice in report.available_models:
            if choice.role in choices:
                choices[choice.role].append(choice)

        saved_models_by_role: dict[str, str] = {}
        if self._config is not None:
            get_models = getattr(self._config, "get_lmstudio_models", None)
            if callable(get_models):
                try:
                    saved_models = get_models()
                except Exception:
                    saved_models = {}
                if isinstance(saved_models, Mapping):
                    for role in ("generation", "decision", "embedding"):
                        saved = saved_models.get(role)
                        if role == "generation" and not isinstance(saved, str):
                            saved = saved_models.get("inference")
                        if not isinstance(saved, str) or not saved.strip():
                            continue
                        saved = saved.strip()
                        saved_models_by_role[role] = saved

        report_selected_by_role = (
            report.selected_models.as_mapping()
            if report.selected_models is not None
            else {}
        )
        resolved_by_role: dict[str, str] = {}
        draft_models = self._lmstudio_draft_models or {}
        catalog_role_by_model = {
            choice.model: choice.role
            for role_choices in choices.values()
            for choice in role_choices
        }
        for role in ("generation", "decision", "embedding"):
            resolved = None
            candidates = (
                draft_models.get(role),
                saved_models_by_role.get(role),
                report_selected_by_role.get(role),
            )
            for candidate in candidates:
                if not isinstance(candidate, str) or not candidate.strip():
                    continue
                candidate = candidate.strip()
                candidate_role = catalog_role_by_model.get(candidate)
                if candidate_role is not None and candidate_role != role:
                    continue
                resolved = candidate
                break
            if resolved is None:
                continue
            resolved_by_role[role] = resolved
            if not any(choice.model == resolved for choice in choices[role]):
                choices[role].insert(
                    0,
                    LocalModelChoice(
                        role=role,
                        model=resolved,
                        display_name=resolved,
                        loaded=False,
                    ),
                )

        for role, selector in self.model_selectors.items():
            selector.blockSignals(True)
            selector.clear()
            role_choices = choices[role]
            role_choices.sort(key=lambda choice: choice.model)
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
                current = resolved_by_role.get(role)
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
        detail_lines: list[str] = []
        role_labels = (
            ("generation", "Inference"),
            ("decision", "Decision"),
            ("embedding", "Embedding"),
        )
        for role, label in role_labels:
            role_choices = choices[role]
            if not role_choices:
                selected = None
            else:
                selected = resolved_by_role.get(role)
                if not isinstance(selected, str):
                    selected = role_choices[0].model
            detail_lines.append(
                f"{label}: {selected or NO_COMPATIBLE_MODEL}"
            )
        self.lmstudio_refresh_detail.setText("\n".join(detail_lines))
        self.lmstudio_refresh_progress.setRange(0, 1)
        self.lmstudio_refresh_progress.setValue(0)
        self.lmstudio_refresh_progress.hide()
        self.installed_models.setText(
            "\n".join(
                f"{choice.role}: {choice.model}"
                for choice in report.available_models
            )
        )

        if self.provider_selector.currentText() == "LM Studio":
            if report.instructions:
                self.instructions.setText("\n".join(report.instructions))
            elif report.errors:
                self.instructions.setText("\n".join(report.errors))
            elif report.ready:
                self.instructions.setText(
                    "Ready. No installation steps are required."
                )
            else:
                self.instructions.setText(
                    "Start LM Studio, refresh the catalog, "
                    "and select a model for each role."
                )
        self._update_save_state()

    def _apply_gemini_report(self, report: ReadinessReport) -> None:
        self._gemini_report = report
        self._report = report
        self._update_gemini_status()

        if self.provider_selector.currentText() == "Gemini":
            if report.instructions:
                self.instructions.setText("\n".join(report.instructions))
            elif report.errors:
                self.instructions.setText("\n".join(report.errors))
            elif report.ready:
                self.instructions.setText(
                    "Ready. No installation steps are required."
                )
            else:
                self.instructions.setText(
                    "Configure a Gemini API key and refresh readiness."
                )
        self._update_save_state()

    def _show_gemini_refresh_failure(self, failure: str) -> None:
        failure = failure.strip() or "Gemini refresh failed."
        self.gemini_readiness_status.setText("Not ready")
        self.gemini_readiness_detail.setText(f"Refresh failed: {failure}")
        self.instructions.setText(f"Gemini refresh failed: {failure}")
        self.refresh_button.setText("Refresh")
        self.refresh_button.setEnabled(True)
        self._update_save_state()
        self.cancel_button.setEnabled(True)

    def _apply_openrouter_report(self, report: ReadinessReport) -> None:
        self._openrouter_report = report
        self._report = report
        self._update_openrouter_status()

        if self.provider_selector.currentText() == "OpenRouter":
            if report.instructions:
                self.instructions.setText("\n".join(report.instructions))
            elif report.errors:
                self.instructions.setText("\n".join(report.errors))
            elif report.ready:
                self.instructions.setText(
                    "Ready. No installation steps are required."
                )
            else:
                self.instructions.setText(
                    "Configure an OpenRouter API key and refresh readiness."
                )
        self._update_save_state()

    def _show_openrouter_refresh_failure(self, failure: str) -> None:
        failure = failure.strip() or "OpenRouter refresh failed."
        self.openrouter_readiness_status.setText("Not ready")
        self.openrouter_readiness_detail.setText(f"Refresh failed: {failure}")
        self.instructions.setText(f"OpenRouter refresh failed: {failure}")
        self.refresh_button.setText("Refresh")
        self.refresh_button.setEnabled(True)
        self._update_save_state()
        self.cancel_button.setEnabled(True)

    def _show_refresh_failure(
        self,
        failure: str,
        *,
        instructions: tuple[str, ...] = (),
    ) -> None:
        base_url = self.lmstudio_base_url.text().strip()
        if not base_url:
            lmstudio = getattr(self._report, "lm_studio", None)
            base_url = (
                lmstudio.base_url
                if lmstudio is not None
                else DEFAULT_LM_STUDIO_BASE_URL
            )

        failure = failure.strip() or "LM Studio refresh failed."
        self.lmstudio_status.setText("Unavailable")
        self.lmstudio_catalog_status.setText("0 compatible model choices")
        self.lmstudio_refresh_detail.setText(f"Refresh failed: {failure}")
        if instructions:
            visible_instructions = list(instructions)
            if base_url and base_url not in "\n".join(visible_instructions):
                visible_instructions.append(f"Base URL: {base_url}")
            self.instructions.setText("\n".join(visible_instructions))
        else:
            self.instructions.setText(
                f"LM Studio refresh failed: {failure}\nBase URL: {base_url}"
            )
        self.installed_models.setText("")
        for selector in self.model_selectors.values():
            selector.blockSignals(True)
            selector.clear()
            selector.addItem(NO_COMPATIBLE_MODEL)
            selector.setCurrentIndex(0)
            selector.setEnabled(False)
            selector.blockSignals(False)
        self.refresh_button.setText("Refresh")
        self.refresh_button.setEnabled(True)
        self._update_save_state()
        self.cancel_button.setEnabled(True)

    def accept(self) -> bool:
        provider = _PROVIDER_IDS.get(
            self.provider_selector.currentText(),
            "lmstudio",
        )
        snapshot = self._runtime_draft_snapshot
        if snapshot is None:
            snapshot = self._capture_runtime_snapshot()
            self._runtime_draft_snapshot = snapshot

        models = self.selected_models()
        if (
            provider == "lmstudio"
            and self._refreshing
            and self._refresh_origin_provider == "LM Studio"
            and self._lmstudio_draft_models is not None
        ):
            models = dict(self._lmstudio_draft_models)
        self.cancel_pending_refresh()

        changed = provider != snapshot["provider"]
        if provider == "lmstudio":
            stored_models = snapshot.get("lmstudio_models")
            changed = changed or models != (
                dict(stored_models)
                if isinstance(stored_models, Mapping)
                else {}
            )
            base_url = self.lmstudio_base_url.text().strip()
            changed = changed or base_url != snapshot["lmstudio_base_url"]
            token = self.lmstudio_api_token.text().strip()
            desired_token = (
                None
                if self._clear_lmstudio_token
                else token or snapshot["lmstudio_api_token"]
            )
            changed = changed or desired_token != snapshot["lmstudio_api_token"]
        elif provider == "openrouter":
            key = self.openrouter_api_key.text().strip()
            desired_key = (
                None
                if self._clear_openrouter_key
                else key or snapshot["openrouter_api_key"]
            )
            changed = changed or desired_key != snapshot["openrouter_api_key"]
        else:
            key = self.gemini_api_key.text().strip()
            desired_key = (
                None
                if self._clear_gemini_key
                else key or snapshot["gemini_api_key"]
            )
            changed = changed or desired_key != snapshot["gemini_api_key"]

        if not changed:
            self._runtime_draft_snapshot = None
            super().accept()
            return True

        if provider == "lmstudio":
            base_url = self.lmstudio_base_url.text()
            try:
                base_url = validate_lmstudio_base_url(base_url)
            except ValueError as exc:
                self._rollback_runtime_draft()
                QMessageBox.warning(self, "LM Studio", str(exc))
                return False

            token = self.lmstudio_api_token.text()
            token_arg = (
                None
                if self._clear_lmstudio_token
                else (
                    token.strip()
                    if token.strip()
                    else None
                )
            )
            if callable(self._model_selection_applier):
                try:
                    result = self._model_selection_applier(models)
                    self._observe_background_result(
                        result,
                        "model application",
                    )
                except Exception as exc:
                    self._rollback_runtime_draft()
                    QMessageBox.warning(
                        self,
                        "LM Studio Models",
                        f"Could not apply the selected models: {exc}",
                    )
                    return False
            if callable(self._provider_applier):
                try:
                    result = self._provider_applier(
                        "lmstudio",
                        lmstudio_base_url=base_url,
                        lmstudio_api_token=token_arg,
                        persist=False,
                        clear_lmstudio_token=self._clear_lmstudio_token,
                    )
                    self._observe_background_result(
                        result,
                        "readiness refresh",
                    )
                except Exception as exc:
                    self._rollback_runtime_draft()
                    QMessageBox.warning(
                        self,
                        "LM Studio",
                        f"Could not apply LM Studio settings: {exc}",
                    )
                    return False

            try:
                set_provider = getattr(self._config, "set_ai_provider", None) if self._config else None
                if callable(set_provider):
                    if not set_provider("lmstudio"):
                        raise ValueError("Could not persist the LM Studio provider.")
                set_url = getattr(self._config, "set_lmstudio_base_url", None) if self._config else None
                if callable(set_url):
                    set_url(base_url)

                set_token = getattr(self._config, "set_lmstudio_api_token", None) if self._config else None
                if callable(set_token):
                    if self._clear_lmstudio_token:
                        set_token(None)
                    elif token.strip():
                        set_token(token.strip())

                set_models = getattr(self._config, "set_lmstudio_models", None) if self._config else None
                if callable(set_models):
                    set_models(
                        {
                            "inference": models.get("generation"),
                            "decision": models.get("decision"),
                            "embedding": models.get("embedding"),
                        }
                    )
            except Exception as exc:
                self._restore_persisted_snapshot(snapshot)
                self._rollback_runtime_draft()
                QMessageBox.warning(
                    self,
                    "LM Studio",
                    f"Could not save LM Studio settings: {exc}",
                )
                return False
        elif provider == "openrouter":
            key = self.openrouter_api_key.text()
            if callable(self._provider_applier):
                try:
                    self._openrouter_draft_applied = True
                    result = self._provider_applier(
                        "openrouter",
                        openrouter_api_key=(
                            key.strip()
                            if key.strip()
                            else None
                        ),
                        persist=False,
                        clear_openrouter_key=self._clear_openrouter_key,
                    )
                    self._observe_background_result(
                        result,
                        "readiness refresh",
                    )
                except Exception as exc:
                    self._rollback_runtime_draft()
                    QMessageBox.warning(
                        self,
                        "OpenRouter",
                        f"Could not apply OpenRouter settings: {exc}",
                    )
                    return False

            try:
                set_provider = getattr(self._config, "set_ai_provider", None) if self._config else None
                if callable(set_provider):
                    if not set_provider("openrouter"):
                        raise ValueError("Could not persist the OpenRouter provider.")
                set_key = getattr(self._config, "set_openrouter_api_key", None) if self._config else None
                clear_key = getattr(self._config, "clear_openrouter_api_key", None) if self._config else None
                if callable(set_key) and key.strip():
                    set_key(key.strip())
                elif callable(clear_key) and self._clear_openrouter_key:
                    clear_key()
            except Exception as exc:
                self._restore_persisted_snapshot(snapshot)
                self._rollback_runtime_draft()
                QMessageBox.warning(
                    self,
                    "OpenRouter",
                    f"Could not save OpenRouter settings: {exc}",
                )
                return False
        else:
            key = self.gemini_api_key.text()
            if callable(self._provider_applier):
                try:
                    result = self._provider_applier(
                        "gemini",
                        gemini_api_key=(
                            key.strip()
                            if key.strip()
                            else None
                        ),
                        persist=False,
                        clear_gemini_key=self._clear_gemini_key,
                    )
                    self._observe_background_result(
                        result,
                        "readiness refresh",
                    )
                except Exception as exc:
                    self._rollback_runtime_draft()
                    QMessageBox.warning(
                        self,
                        "Gemini",
                        f"Could not apply Gemini settings: {exc}",
                    )
                    return False

            try:
                set_provider = getattr(self._config, "set_ai_provider", None) if self._config else None
                if callable(set_provider):
                    if not set_provider("gemini"):
                        raise ValueError("Could not persist the Gemini provider.")
                set_key = getattr(self._config, "set_gemini_api_key", None) if self._config else None
                clear_key = getattr(self._config, "clear_gemini_api_key", None) if self._config else None
                if callable(set_key) and key.strip():
                    set_key(key.strip())
                elif callable(clear_key) and self._clear_gemini_key:
                    clear_key()
            except Exception as exc:
                self._restore_persisted_snapshot(snapshot)
                self._rollback_runtime_draft()
                QMessageBox.warning(
                    self,
                    "Gemini",
                    f"Could not save Gemini settings: {exc}",
                )
                return False

        self._runtime_draft_snapshot = None
        super().accept()
        return True
