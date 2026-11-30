from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLineEdit

from file_tagger.domain.contracts import LMStudioReadiness
from file_tagger.domain.readiness import (
    LocalModelChoice,
    ReadinessReport,
)
from file_tagger.ui.ai_provider_settings import AIProviderSettingsDialog


def lmstudio_report(*, ready: bool = True) -> ReadinessReport:
    choices = (
        LocalModelChoice(
            role="generation",
            model="llm-key",
            display_name="LLM",
            loaded=True,
        ),
        LocalModelChoice(
            role="embedding",
            model="embedding-key",
            display_name="Embedding",
            loaded=True,
        ),
        LocalModelChoice(
            role="decision",
            model="decision-key",
            display_name="Decision",
            loaded=ready,
        ),
    )
    return ReadinessReport(
        ready=ready,
        provider="lmstudio",
        blocked_roles=() if ready else ("tagging",),
        instructions=(
            ()
            if ready
            else ("Load the selected LM Studio decision model decision-key in LM Studio.",)
        ),
        lm_studio=LMStudioReadiness(
            available=True,
            base_url="http://127.0.0.1:1234",
        ),
        available_models=choices,
    )


class Config:
    provider = "lmstudio"
    lmstudio_base_url = "http://127.0.0.1:1234"
    lmstudio_api_token = "stored-token"

    def get_ai_provider(self) -> str:
        return self.provider

    def get_lmstudio_base_url(self) -> str:
        return self.lmstudio_base_url

    def get_lmstudio_api_token(self) -> str | None:
        return self.lmstudio_api_token

    def set_ai_provider(self, provider: str) -> bool:
        self.provider = provider
        return True

    def set_lmstudio_base_url(self, base_url: str) -> None:
        self.lmstudio_base_url = base_url

    def set_lmstudio_api_token(self, token: str | None) -> None:
        self.lmstudio_api_token = token

    def set_lmstudio_models(self, models) -> None:
        del models

    def get_gemini_api_key(self) -> str | None:
        return None


def test_provider_selector_and_role_labels(qtbot) -> None:
    dialog = AIProviderSettingsDialog(lmstudio_report())
    qtbot.addWidget(dialog)

    assert dialog.provider_selector.count() == 2
    assert {
        dialog.provider_selector.itemText(index)
        for index in range(dialog.provider_selector.count())
    } == {"LM Studio", "Gemini"}
    assert dialog.provider_selector.currentText() == "LM Studio"
    assert set(dialog.model_selectors) == {"generation", "decision", "embedding"}
    assert dialog.model_selectors["generation"].objectName() == "inference_selector"
    assert dialog.model_selectors["embedding"].count() == 1
    assert dialog.model_selectors["embedding"].itemText(0) == "embedding-key"


def test_missing_decision_catalog_disables_only_decision(qtbot) -> None:
    report = lmstudio_report().model_copy(
        update={
            "available_models": tuple(
                choice
                for choice in lmstudio_report().available_models
                if choice.role != "decision"
            )
        }
    )
    dialog = AIProviderSettingsDialog(report)
    qtbot.addWidget(dialog)

    assert not dialog.model_selectors["decision"].isEnabled()
    assert dialog.model_selectors["decision"].currentText() == (
        "No compatible installed model"
    )
    assert dialog.model_selectors["generation"].isEnabled()
    assert dialog.model_selectors["embedding"].isEnabled()


def test_unloaded_decision_shows_manual_load_instruction(qtbot) -> None:
    dialog = AIProviderSettingsDialog(lmstudio_report(ready=False))
    qtbot.addWidget(dialog)

    assert "load" in dialog.instructions.text().lower()
    assert "decision-key" in dialog.instructions.text()


def test_lmstudio_token_is_masked_and_clear_removes_it(qtbot) -> None:
    config = Config()
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        config=config,
    )
    qtbot.addWidget(dialog)

    assert dialog.lmstudio_api_token.echoMode() == QLineEdit.EchoMode.Password
    assert dialog.lmstudio_api_token.text() == ""
    assert dialog.lmstudio_token_status.text() == "Configured"

    qtbot.mouseClick(
        dialog.clear_lmstudio_token_button,
        Qt.MouseButton.LeftButton,
    )
    assert config.lmstudio_api_token is None
    assert dialog.lmstudio_token_status.text() == "Not configured"
