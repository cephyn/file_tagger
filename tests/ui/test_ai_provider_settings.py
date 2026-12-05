from concurrent.futures import Future

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox, QLineEdit

from file_tagger.adapters.lmstudio.gateway import LMStudioGateway
from file_tagger.adapters.lmstudio.models import LMStudioModel
from file_tagger.domain.contracts import (
    GeminiReadiness,
    LMStudioReadiness,
    OpenRouterReadiness,
)
from file_tagger.domain.readiness import (
    LocalModelChoice,
    ReadinessReport,
    RequiredModels,
)
from file_tagger.ui.ai_provider_settings import AIProviderSettingsDialog


def patch_lmstudio_catalog(monkeypatch, catalog: tuple[LMStudioModel, ...]) -> None:
    async def fake_list_models(self) -> tuple[LMStudioModel, ...]:
        del self
        return catalog

    monkeypatch.setattr(LMStudioGateway, "list_models", fake_list_models)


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
        selected_models=RequiredModels(
            generation="llm-key",
            decision="decision-key",
            embedding="embedding-key",
        ),
    )


class Config:
    provider = "lmstudio"
    lmstudio_base_url = "http://127.0.0.1:1234"
    lmstudio_api_token = "stored-token"
    lmstudio_models = {
        "generation": "llm-key",
        "decision": "decision-key",
        "embedding": "embedding-key",
    }
    gemini_api_key = None
    openrouter_api_key = None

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
        self.lmstudio_models = dict(models)

    def get_lmstudio_models(self) -> dict[str, str | None]:
        return dict(self.lmstudio_models)

    def get_gemini_api_key(self) -> str | None:
        return self.gemini_api_key

    def set_gemini_api_key(self, key: str | None) -> None:
        self.gemini_api_key = key

    def clear_gemini_api_key(self) -> None:
        self.gemini_api_key = None

    def get_openrouter_api_key(self) -> str | None:
        return self.openrouter_api_key

    def set_openrouter_api_key(self, key: str | None) -> None:
        if not key:
            raise ValueError("OpenRouter API key must not be blank.")
        self.openrouter_api_key = key

    def clear_openrouter_api_key(self) -> None:
        self.openrouter_api_key = None


def test_provider_selector_and_role_labels(qtbot) -> None:
    dialog = AIProviderSettingsDialog(lmstudio_report())
    qtbot.addWidget(dialog)

    assert dialog.provider_selector.count() == 3
    assert {
        dialog.provider_selector.itemText(index)
        for index in range(dialog.provider_selector.count())
    } == {"LM Studio", "Gemini", "OpenRouter"}
    assert dialog.provider_selector.currentText() == "LM Studio"
    assert set(dialog.model_selectors) == {"generation", "decision", "embedding"}
    assert dialog.model_selectors["generation"].objectName() == "inference_selector"
    assert dialog.model_selectors["embedding"].count() == 1
    assert dialog.model_selectors["embedding"].itemText(0) == "embedding-key"


def test_lmstudio_refresh_preserves_draft_missing_selection(
    qtbot,
) -> None:
    config = Config()
    config.lmstudio_models = {
        "generation": "saved-generation",
        "decision": "decision-key",
        "embedding": "embedding-key",
    }
    dialog = AIProviderSettingsDialog(lmstudio_report(), config=config)
    qtbot.addWidget(dialog)

    generation = dialog.model_selectors["generation"]
    generation.addItem("draft-generation")
    generation.setCurrentText("draft-generation")
    dialog._lmstudio_draft_models = dialog.selected_models()
    refreshed_report = lmstudio_report().model_copy(
        update={
            "available_models": (
                LocalModelChoice(
                    role="generation",
                    model="live-generation",
                    display_name="Live Generation",
                    loaded=True,
                ),
            ),
        }
    )
    dialog._apply_lmstudio_report(refreshed_report)

    assert generation.currentText() == "draft-generation (load required)"
    assert generation.findText("draft-generation (load required)") >= 0


def test_saved_models_missing_from_catalog_remain_selected_for_all_roles(qtbot) -> None:
    config = Config()
    config.lmstudio_models = {
        "generation": "missing-generation",
        "decision": "missing-decision",
        "embedding": "missing-embedding",
    }
    report = lmstudio_report().model_copy(
        update={
            "available_models": (
                LocalModelChoice(
                    role="generation",
                    model="live-generation",
                    display_name="Live Generation",
                    loaded=True,
                ),
                LocalModelChoice(
                    role="decision",
                    model="live-decision",
                    display_name="Live Decision",
                    loaded=True,
                ),
                LocalModelChoice(
                    role="embedding",
                    model="live-embedding",
                    display_name="Live Embedding",
                    loaded=True,
                ),
            ),
        }
    )

    dialog = AIProviderSettingsDialog(report, config=config)
    qtbot.addWidget(dialog)

    expected = {
        "generation": "missing-generation",
        "decision": "missing-decision",
        "embedding": "missing-embedding",
    }
    for role, model in expected.items():
        selector = dialog.model_selectors[role]
        assert selector.currentText() == f"{model} (load required)"
        assert selector.findText(f"{model} (load required)") >= 0


def test_reclassified_saved_model_is_not_reinserted_in_old_role(qtbot) -> None:
    config = Config()
    config.lmstudio_models = {
        "generation": "perplexity-ai/pplx-decider-flash-v1.2",
        "decision": "perplexity-ai/pplx-decider-flash-v1.2",
        "embedding": "embedding-key",
    }
    report = lmstudio_report().model_copy(
        update={
            "available_models": (
                LocalModelChoice(
                    role="generation",
                    model="gemma-key",
                    display_name="Gemma",
                    loaded=True,
                ),
                LocalModelChoice(
                    role="decision",
                    model="perplexity-ai/pplx-decider-flash-v1.2",
                    display_name="pplx-decider-flash-v1.2",
                    loaded=False,
                ),
                LocalModelChoice(
                    role="embedding",
                    model="embedding-key",
                    display_name="Embedding",
                    loaded=True,
                ),
            ),
        }
    )
    dialog = AIProviderSettingsDialog(report, config=config)
    qtbot.addWidget(dialog)

    generation_items = {
        dialog.model_selectors["generation"].itemText(index)
        for index in range(dialog.model_selectors["generation"].count())
    }
    decision_items = {
        dialog.model_selectors["decision"].itemText(index)
        for index in range(dialog.model_selectors["decision"].count())
    }
    assert not any(
        item.startswith("perplexity-ai/pplx-decider-flash-v1.2")
        for item in generation_items
    )
    assert (
        "perplexity-ai/pplx-decider-flash-v1.2 (load required)"
        in decision_items
    )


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
    assert "Decision: No compatible installed model" in (
        dialog.lmstudio_refresh_detail.text()
    )


def test_unloaded_decision_shows_manual_load_instruction(qtbot) -> None:
    dialog = AIProviderSettingsDialog(lmstudio_report(ready=False))
    qtbot.addWidget(dialog)

    assert "load" in dialog.instructions.text().lower()
    assert "decision-key" in dialog.instructions.text()


def test_lmstudio_url_validation_updates_live(qtbot) -> None:
    dialog = AIProviderSettingsDialog(lmstudio_report())
    qtbot.addWidget(dialog)

    assert dialog.ok_button.isEnabled()

    dialog.lmstudio_base_url.setText("not a valid URL")
    assert not dialog.ok_button.isEnabled()

    dialog.lmstudio_base_url.setText("http://localhost:1234")
    assert dialog.ok_button.isEnabled()


def test_lmstudio_token_masking_cancel_and_accept_semantics(qtbot) -> None:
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
    assert config.lmstudio_api_token == "stored-token"
    assert dialog.lmstudio_token_status.text() == "Not configured"

    dialog.cancel_button.click()

    assert config.lmstudio_api_token == "stored-token"

    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        config=config,
    )
    qtbot.addWidget(dialog)
    qtbot.mouseClick(
        dialog.clear_lmstudio_token_button,
        Qt.MouseButton.LeftButton,
    )
    dialog.accept()

    assert config.lmstudio_api_token is None


class DeferredRefreshProvider:
    def __init__(self) -> None:
        self.future: Future[ReadinessReport] = Future()

    def __call__(self) -> Future[ReadinessReport]:
        return self.future

    def complete(self, report: ReadinessReport) -> None:
        self.future.set_result(report)


class FailingRefreshProvider:
    def __init__(self) -> None:
        self.future: Future[ReadinessReport] = Future()

    def __call__(self) -> Future[ReadinessReport]:
        return self.future

    def fail(self, error: Exception) -> None:
        self.future.set_exception(error)


class MultiDeferredRefreshProvider:
    def __init__(self) -> None:
        self.futures: list[Future[ReadinessReport]] = []

    def __call__(self) -> Future[ReadinessReport]:
        future: Future[ReadinessReport] = Future()
        self.futures.append(future)
        return future

    def complete(self, index: int, report: ReadinessReport) -> None:
        self.futures[index].set_result(report)


def test_gemini_refresh_applies_unsaved_key_before_readiness(qtbot) -> None:
    refresh_future: Future[ReadinessReport] = Future()
    applied: dict[str, object] = {}

    class ProviderWithApplier:
        def apply_provider(self, provider: str, **settings: object) -> Future[ReadinessReport]:
            applied["provider"] = provider
            applied.update(settings)
            return refresh_future

        def start_readiness(self) -> ReadinessReport:
            raise AssertionError("start_readiness should be replaced by the applier Future")

    provider = ProviderWithApplier()
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        refresh_provider=provider,
        provider_applier=provider.apply_provider,
    )
    qtbot.addWidget(dialog)
    dialog.provider_selector.setCurrentText("Gemini")
    dialog.gemini_api_key.setText("  fresh-gemini-key  ")

    dialog.refresh()

    assert applied == {
        "provider": "gemini",
        "gemini_api_key": "fresh-gemini-key",
        "persist": False,
        "clear_gemini_key": False,
    }
    assert dialog.gemini_readiness_status.text() == "Checking Gemini..."
    assert dialog.refresh_button.text() == "Refreshing..."

    refresh_future.set_result(
        lmstudio_report().model_copy(
            update={
                "provider": "gemini",
                "gemini": GeminiReadiness(
                    available=True,
                    key_configured=True,
                ),
            }
        )
    )
    qtbot.wait(100)

    assert dialog.gemini_readiness_status.text() == "Ready"


def test_lmstudio_refresh_polls_draft_url_without_applying_provider(
    qtbot,
    monkeypatch,
) -> None:
    applied: dict[str, object] = {}
    patch_lmstudio_catalog(monkeypatch, (
        LMStudioModel(
            key="llm-key",
            display_name="LLM",
            type="llm",
            max_context_length=32_768,
        ),
    ))
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        provider_applier=lambda provider, **settings: applied.update(
            {"provider": provider, **settings}
        ),
    )
    qtbot.addWidget(dialog)
    dialog.lmstudio_base_url.setText("http://localhost:2345")
    dialog.lmstudio_api_token.setText("  fresh-lmstudio-token  ")

    dialog.refresh()
    qtbot.waitUntil(
        lambda: dialog.lmstudio_catalog_status.text() == "3 compatible model choices",
        timeout=5000,
    )

    assert applied == {}
    assert dialog.lmstudio_status.text() == "Available"


def test_refresh_passes_clear_flags_without_persisting(qtbot, monkeypatch) -> None:
    gemini_refresh_future: Future[ReadinessReport] = Future()
    applied: list[dict[str, object]] = []

    class ProviderWithApplier:
        def apply_provider(
            self,
            provider: str,
            **settings: object,
        ) -> Future[ReadinessReport]:
            applied.append({"provider": provider, **settings})
            return gemini_refresh_future

    patch_lmstudio_catalog(monkeypatch, (
        LMStudioModel(
            key="llm-key",
            display_name="LLM",
            type="llm",
            max_context_length=32_768,
        ),
    ))

    provider = ProviderWithApplier()
    config = Config()
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        config=config,
        refresh_provider=provider,
        provider_applier=provider.apply_provider,
    )
    qtbot.addWidget(dialog)

    dialog.clear_lmstudio_token_button.click()
    dialog.refresh()
    qtbot.waitUntil(
        lambda: dialog.lmstudio_catalog_status.text() == "3 compatible model choices",
        timeout=5000,
    )
    assert applied == []

    dialog.provider_selector.setCurrentText("Gemini")
    dialog.clear_gemini_key_button.click()
    dialog.refresh()
    assert applied[-1]["provider"] == "gemini"
    assert applied[-1]["persist"] is False
    assert applied[-1]["clear_gemini_key"] is True

    assert config.provider == "lmstudio"
    assert config.lmstudio_api_token == "stored-token"
    assert config.gemini_api_key is None


def test_cancel_after_refresh_does_not_persist_draft_credentials(
    qtbot,
    monkeypatch,
) -> None:
    applied: list[dict[str, object]] = []

    class ProviderWithApplier:
        def apply_provider(
            self,
            provider: str,
            **settings: object,
        ) -> Future[ReadinessReport]:
            applied.append({"provider": provider, **settings})
            return Future()

    patch_lmstudio_catalog(monkeypatch, (
        LMStudioModel(
            key="llm-key",
            display_name="LLM",
            type="llm",
            max_context_length=32_768,
        ),
    ))

    provider = ProviderWithApplier()
    config = Config()
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        config=config,
        refresh_provider=provider,
        provider_applier=provider.apply_provider,
    )
    qtbot.addWidget(dialog)

    dialog.lmstudio_base_url.setText("http://localhost:2345")
    dialog.lmstudio_api_token.setText("draft-lmstudio-token")
    dialog.refresh()
    dialog.cancel_button.click()

    assert applied[-1]["provider"] == "lmstudio"
    assert applied[-1]["lmstudio_base_url"] == "http://127.0.0.1:1234"
    assert applied[-1]["lmstudio_api_token"] == "stored-token"
    assert config.provider == "lmstudio"
    assert config.gemini_api_key is None
    assert config.lmstudio_base_url == "http://127.0.0.1:1234"
    assert config.lmstudio_api_token == "stored-token"


def test_pending_cancel_invalidates_future_timer_and_refresh_state(qtbot) -> None:
    refresh_future: Future[ReadinessReport] = Future()

    class CatalogExecutor:
        def submit(self, function, *args):
            del function, args
            return refresh_future

    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        refresh_provider=lambda: refresh_future,
    )
    dialog._lmstudio_catalog_executor = CatalogExecutor()
    qtbot.addWidget(dialog)

    dialog.refresh()
    old_generation = dialog._refresh_generation

    assert dialog._refresh_future is refresh_future
    assert dialog._refresh_timer.isActive()
    assert dialog._refreshing

    dialog.cancel_button.click()

    assert dialog._refresh_generation > old_generation
    assert dialog._refresh_future is None
    assert dialog._refresh_future_generation == 0
    assert not dialog._refresh_timer.isActive()
    assert dialog._refresh_origin_provider is None
    assert not dialog._refreshing
    assert dialog.refresh_button.isEnabled()
    assert dialog.refresh_button.text() == "Refresh"
    assert dialog.cancel_button.isEnabled()

    refresh_future.set_result(lmstudio_report())
    qtbot.wait(100)

    assert dialog.lmstudio_status.text() != "Checking LM Studio..."


def test_cancel_restores_lmstudio_model_snapshot(qtbot) -> None:
    config = Config()
    config.lmstudio_models = {
        "generation": "stored-generation",
        "decision": "stored-decision",
        "embedding": "stored-embedding",
    }
    model_applies: list[dict[str, str | None]] = []

    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        config=config,
        model_selection_applier=model_applies.append,
    )
    qtbot.addWidget(dialog)

    dialog.model_selectors["generation"].addItem("draft-generation")
    dialog.model_selectors["generation"].setCurrentText("draft-generation")
    dialog.reject()

    assert model_applies[-1] == config.lmstudio_models


def test_accept_without_changes_does_not_restart_provider_readiness(qtbot) -> None:
    config = Config()
    applied: list[tuple[str, object]] = []
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        config=config,
        provider_applier=lambda provider, **settings: applied.append(
            ("provider", (provider, settings))
        ),
        model_selection_applier=lambda models: applied.append(
            ("models", dict(models))
        ),
    )
    qtbot.addWidget(dialog)

    assert dialog.accept()

    assert applied == []


def test_accept_applies_changed_models_before_starting_provider_readiness(
    qtbot,
) -> None:
    config = Config()
    applied: list[tuple[str, object]] = []
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        config=config,
        provider_applier=lambda provider, **settings: applied.append(
            ("provider", (provider, settings))
        ),
        model_selection_applier=lambda models: applied.append(
            ("models", dict(models))
        ),
    )
    qtbot.addWidget(dialog)
    dialog.model_selectors["generation"].addItem("draft-generation")
    dialog.model_selectors["generation"].setCurrentText("draft-generation")

    assert dialog.accept()

    assert [kind for kind, _value in applied] == ["models", "provider"]


def test_accepting_provider_switch_preserves_transition_order(qtbot) -> None:
    config = Config()
    applied: list[tuple[str, dict[str, object]]] = []

    def apply_provider(provider: str, **settings: object) -> None:
        applied.append(("provider", {"provider": provider, **settings}))

    def apply_models(models: dict[str, str | None]) -> None:
        applied.append(("models", dict(models)))

    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        config=config,
        provider_applier=apply_provider,
        model_selection_applier=apply_models,
    )
    qtbot.addWidget(dialog)

    dialog.provider_selector.setCurrentText("Gemini")
    dialog.gemini_api_key.setText("fresh-gemini-key")

    assert dialog.accept()
    assert [kind for kind, _value in applied] == ["provider"]
    assert applied[0][1]["provider"] == "gemini"
    assert applied[0][1]["gemini_api_key"] == "fresh-gemini-key"
    assert dialog.provider_selector.count() == 3


def test_cancel_restores_models_before_restarting_provider_readiness(
    qtbot,
) -> None:
    config = Config()
    applied: list[tuple[str, object]] = []
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        config=config,
        provider_applier=lambda provider, **settings: applied.append(
            ("provider", (provider, settings))
        ),
        model_selection_applier=lambda models: applied.append(
            ("models", dict(models))
        ),
    )
    qtbot.addWidget(dialog)

    dialog.reject()

    assert [kind for kind, _value in applied][-2:] == ["models", "provider"]


def test_failed_model_application_rolls_back_provider_and_models(
    qtbot,
    monkeypatch,
) -> None:
    config = Config()
    config.lmstudio_models = {
        "generation": "llm-key",
        "decision": "decision-key",
        "embedding": "embedding-key",
    }
    provider_applies: list[dict[str, object]] = []
    model_applies: list[dict[str, str | None]] = []
    warnings: list[tuple[object, str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *args: warnings.append((args[0], args[1], args[2])),
    )
    patch_lmstudio_catalog(monkeypatch, (
        LMStudioModel(
            key="llm-key",
            display_name="LLM",
            type="llm",
            max_context_length=32_768,
        ),
    ))

    def apply_provider(provider: str, **settings: object) -> None:
        provider_applies.append({"provider": provider, **settings})

    def apply_models(models: dict[str, str | None]) -> None:
        model_applies.append(dict(models))
        if models["generation"] == "draft-generation":
            raise RuntimeError("model application failed")

    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        config=config,
        provider_applier=apply_provider,
        model_selection_applier=apply_models,
    )
    qtbot.addWidget(dialog)
    dialog.show()

    dialog.model_selectors["generation"].addItem("draft-generation")
    dialog.model_selectors["generation"].setCurrentText("draft-generation")

    assert dialog.accept() is False

    assert dialog.isVisible()
    assert warnings[-1][1:] == (
        "LM Studio Models",
        "Could not apply the selected models: model application failed",
    )
    assert provider_applies[-1]["provider"] == "lmstudio"
    assert provider_applies[-1]["lmstudio_base_url"] == "http://127.0.0.1:1234"
    assert provider_applies[-1]["lmstudio_api_token"] == "stored-token"
    assert model_applies[-1] == {
        "generation": "llm-key",
        "decision": "decision-key",
        "embedding": "embedding-key",
    }
    assert config.lmstudio_models["generation"] == "llm-key"


def test_gemini_refresh_cancel_restores_old_provider_settings(qtbot) -> None:
    refresh_future: Future[ReadinessReport] = Future()
    applied: list[dict[str, object]] = []

    class ProviderWithApplier:
        def apply_provider(
            self,
            provider: str,
            **settings: object,
        ) -> Future[ReadinessReport]:
            applied.append({"provider": provider, **settings})
            return refresh_future

    provider = ProviderWithApplier()
    config = Config()
    config.provider = "lmstudio"
    config.lmstudio_base_url = "http://127.0.0.1:1234"
    config.lmstudio_api_token = "stored-lmstudio-token"
    config.gemini_api_key = "stored-gemini-key"

    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        config=config,
        refresh_provider=provider,
        provider_applier=provider.apply_provider,
    )
    qtbot.addWidget(dialog)

    dialog.provider_selector.setCurrentText("Gemini")
    dialog.gemini_api_key.setText("draft-gemini-key")
    dialog.refresh()
    dialog.cancel_button.click()

    assert applied[-1] == {
        "provider": "lmstudio",
        "lmstudio_base_url": "http://127.0.0.1:1234",
        "lmstudio_api_token": "stored-lmstudio-token",
        "gemini_api_key": "stored-gemini-key",
        "persist": False,
        "clear_lmstudio_token": False,
        "clear_gemini_key": False,
    }
    assert config.provider == "lmstudio"
    assert config.lmstudio_base_url == "http://127.0.0.1:1234"
    assert config.lmstudio_api_token == "stored-lmstudio-token"
    assert config.gemini_api_key == "stored-gemini-key"


def test_lmstudio_catalog_choices_and_defaults_use_alphabetical_order(
    qtbot,
    monkeypatch,
) -> None:
    catalog = (
        LMStudioModel(
            key="zeta-llm",
            display_name="Zeta LLM",
            type="llm",
            max_context_length=32_768,
            loaded_instances=[{"id": "zeta-instance"}],
        ),
        LMStudioModel(
            key="alpha-llm",
            display_name="Alpha LLM",
            type="llm",
            max_context_length=32_768,
            loaded_instances=[{"id": "alpha-instance"}],
        ),
        LMStudioModel(
            key="zeta-decision",
            display_name="Zeta Decision",
            type="decision",
            max_context_length=64_000,
            loaded_instances=[{"id": "zeta-decision-instance"}],
        ),
        LMStudioModel(
            key="alpha-decision",
            display_name="Alpha Decision",
            type="decision",
            max_context_length=64_000,
            loaded_instances=[{"id": "alpha-decision-instance"}],
        ),
        LMStudioModel(
            key="zeta-embedding",
            display_name="Zeta Embedding",
            type="embedding",
            max_context_length=8_192,
            loaded_instances=[{"id": "zeta-embedding-instance"}],
        ),
        LMStudioModel(
            key="alpha-embedding",
            display_name="Alpha Embedding",
            type="embedding",
            max_context_length=8_192,
            loaded_instances=[{"id": "alpha-embedding-instance"}],
        ),
    )
    patch_lmstudio_catalog(monkeypatch, catalog)

    report = lmstudio_report().model_copy(
        update={
            "available_models": tuple(
                LocalModelChoice(
                    role={
                        "llm": "generation",
                        "decision": "decision",
                        "embedding": "embedding",
                    }[model.type],
                    model=model.key,
                    display_name=model.display_name,
                    loaded=bool(model.loaded_instances),
                )
                for model in catalog
            ),
            "selected_models": RequiredModels(
                generation="zeta-llm",
                decision="zeta-decision",
                embedding="zeta-embedding",
            ),
        }
    )
    dialog = AIProviderSettingsDialog(report, refresh_provider=object())
    qtbot.addWidget(dialog)
    dialog.refresh()

    qtbot.waitUntil(
        lambda: dialog.lmstudio_catalog_status.text() == "6 compatible model choices",
        timeout=5000,
    )

    expected = {
        "generation": ["alpha-llm", "zeta-llm"],
        "decision": ["alpha-decision", "zeta-decision"],
        "embedding": ["alpha-embedding", "zeta-embedding"],
    }
    for role, choices in expected.items():
        selector = dialog.model_selectors[role]
        assert [
            selector.itemText(index) for index in range(selector.count())
        ] == choices
        assert selector.currentText() == choices[-1]

    assert dialog.lmstudio_refresh_detail.text() == (
        "Inference: zeta-llm\n"
        "Decision: zeta-decision\n"
        "Embedding: zeta-embedding"
    )


def test_lmstudio_saved_selections_remain_current_when_catalog_is_sorted(
    qtbot,
) -> None:
    config = Config()
    config.lmstudio_models = {
        "generation": "zeta-llm",
        "decision": "zeta-decision",
        "embedding": "zeta-embedding",
    }
    unsorted_report = lmstudio_report().model_copy(
        update={
            "available_models": (
                LocalModelChoice(
                    role="generation",
                    model="zeta-llm",
                    display_name="Zeta LLM",
                    loaded=True,
                ),
                LocalModelChoice(
                    role="generation",
                    model="alpha-llm",
                    display_name="Alpha LLM",
                    loaded=True,
                ),
                LocalModelChoice(
                    role="decision",
                    model="zeta-decision",
                    display_name="Zeta Decision",
                    loaded=True,
                ),
                LocalModelChoice(
                    role="decision",
                    model="alpha-decision",
                    display_name="Alpha Decision",
                    loaded=True,
                ),
                LocalModelChoice(
                    role="embedding",
                    model="zeta-embedding",
                    display_name="Zeta Embedding",
                    loaded=True,
                ),
                LocalModelChoice(
                    role="embedding",
                    model="alpha-embedding",
                    display_name="Alpha Embedding",
                    loaded=True,
                ),
            ),
        }
    )

    dialog = AIProviderSettingsDialog(unsorted_report, config=config)
    qtbot.addWidget(dialog)

    assert dialog.model_selectors["generation"].currentText() == "zeta-llm"
    assert dialog.model_selectors["decision"].currentText() == "zeta-decision"
    assert dialog.model_selectors["embedding"].currentText() == "zeta-embedding"


def test_lmstudio_refresh_polls_catalog_without_full_runtime_readiness(
    qtbot,
    monkeypatch,
) -> None:
    catalog = (
        LMStudioModel(
            key="llm-key",
            display_name="LLM",
            type="llm",
            max_context_length=32_768,
            loaded_instances=[{"id": "llm-instance"}],
        ),
        LMStudioModel(
            key="decision-key",
            display_name="Decision",
            type="decision",
            max_context_length=64_000,
            loaded_instances=[],
        ),
        LMStudioModel(
            key="embedding-key",
            display_name="Embedding",
            type="embedding",
            max_context_length=8_192,
            loaded_instances=[],
        ),
    )

    async def fake_list_models(self) -> tuple[LMStudioModel, ...]:
        del self
        return catalog

    monkeypatch.setattr(LMStudioGateway, "list_models", fake_list_models)
    provider_applies: list[dict[str, object]] = []

    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        refresh_provider=object(),
        provider_applier=lambda provider, **settings: provider_applies.append(
            {"provider": provider, **settings}
        ),
    )
    qtbot.addWidget(dialog)
    dialog.lmstudio_base_url.setText("http://localhost:1235/v1")

    dialog.refresh()

    qtbot.waitUntil(
        lambda: dialog.lmstudio_catalog_status.text() == "3 compatible model choices",
        timeout=5000,
    )

    assert provider_applies == []
    assert dialog.lmstudio_status.text() == "Available"
    assert dialog.lmstudio_catalog_status.text() == "3 compatible model choices"
    assert dialog.lmstudio_refresh_detail.text() == (
        "Inference: llm-key\n"
        "Decision: decision-key\n"
        "Embedding: embedding-key"
    )
    assert dialog.refresh_button.isEnabled()
    assert dialog.lmstudio_refresh_progress.isHidden()


def test_lmstudio_refresh_pending_and_success_states(
    qtbot,
    monkeypatch,
) -> None:
    patch_lmstudio_catalog(monkeypatch, (
        LMStudioModel(
            key="llm-key",
            display_name="LLM",
            type="llm",
            max_context_length=32_768,
        ),
        LMStudioModel(
            key="decision-key",
            display_name="Decision",
            type="decision",
            max_context_length=64_000,
        ),
        LMStudioModel(
            key="embedding-key",
            display_name="Embedding",
            type="embedding",
            max_context_length=8_192,
        ),
    ))
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
    )
    qtbot.addWidget(dialog)

    dialog.refresh()

    assert dialog.refresh_button.text() == "Refreshing..."
    assert dialog.lmstudio_status.text() == "Checking LM Studio..."
    assert dialog.lmstudio_catalog_status.text() == "Checking catalog..."
    assert dialog.lmstudio_refresh_detail.text() == (
        "Connecting to http://127.0.0.1:1234, "
        "loading catalog, probing compatible models..."
    )
    assert dialog.lmstudio_refresh_progress.isVisibleTo(dialog)
    assert dialog.lmstudio_refresh_progress.maximum() == 0
    assert not dialog.refresh_button.isEnabled()
    assert not dialog.ok_button.isEnabled()
    assert not dialog.cancel_button.isHidden()
    assert all(
        not selector.isEnabled()
        for selector in dialog.model_selectors.values()
    )

    qtbot.waitUntil(
        lambda: dialog.lmstudio_catalog_status.text() == "3 compatible model choices",
        timeout=5000,
    )

    assert dialog.refresh_button.text() == "Refresh"
    assert dialog.refresh_button.isEnabled()
    assert dialog.ok_button.isEnabled()
    assert dialog.lmstudio_status.text() == "Available"
    assert dialog.lmstudio_catalog_status.text() == "3 compatible model choices"
    assert dialog.lmstudio_refresh_detail.text() == (
        "Inference: llm-key\n"
        "Decision: decision-key\n"
        "Embedding: embedding-key"
    )
    assert dialog.lmstudio_refresh_progress.isHidden()
    assert all(
        selector.isEnabled()
        for selector in dialog.model_selectors.values()
    )


def test_lmstudio_refresh_exception_clears_stale_success_state(
    qtbot,
    monkeypatch,
) -> None:
    async def fake_list_models(self) -> tuple[LMStudioModel, ...]:
        del self
        raise RuntimeError("connection refused")

    monkeypatch.setattr(LMStudioGateway, "list_models", fake_list_models)
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
    )
    qtbot.addWidget(dialog)

    dialog.refresh()
    qtbot.waitUntil(
        lambda: dialog.lmstudio_status.text() == "Unavailable",
        timeout=5000,
    )

    assert dialog.refresh_button.text() == "Refresh"
    assert dialog.refresh_button.isEnabled()
    assert dialog.ok_button.isEnabled()
    assert dialog.lmstudio_status.text() == "Unavailable"
    assert dialog.lmstudio_catalog_status.text() == "0 compatible model choices"
    assert dialog.lmstudio_refresh_detail.text() == (
        "Refresh failed: connection refused"
    )
    assert "LM Studio" in dialog.instructions.text()
    assert "connection refused" in dialog.instructions.text()
    assert "http://127.0.0.1:1234" in dialog.instructions.text()
    assert dialog.lmstudio_refresh_progress.isHidden()
    assert all(
        not selector.isEnabled()
        for selector in dialog.model_selectors.values()
    )


def test_lmstudio_refresh_empty_catalog_is_visible(qtbot, monkeypatch) -> None:
    patch_lmstudio_catalog(monkeypatch, ())
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
    )
    qtbot.addWidget(dialog)

    dialog.refresh()
    qtbot.waitUntil(
        lambda: dialog.lmstudio_catalog_status.text() == "3 compatible model choices",
        timeout=5000,
    )

    assert dialog.refresh_button.text() == "Refresh"
    assert dialog.refresh_button.isEnabled()
    assert dialog.lmstudio_status.text() == "Available"
    assert dialog.lmstudio_catalog_status.text() == "3 compatible model choices"


def test_gemini_refresh_does_not_use_lmstudio_pending_ui(qtbot) -> None:
    provider = DeferredRefreshProvider()
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        refresh_provider=provider,
    )
    qtbot.addWidget(dialog)
    dialog.provider_selector.setCurrentText("Gemini")

    dialog.refresh()

    assert dialog.refresh_button.text() == "Refreshing..."
    assert not dialog.refresh_button.isEnabled()
    assert not dialog.ok_button.isEnabled()
    assert dialog.lmstudio_status.text() == "Available"
    assert dialog.lmstudio_catalog_status.text() == "3 compatible model choices"
    assert dialog.lmstudio_refresh_detail.text() == (
        "Inference: llm-key\n"
        "Decision: decision-key\n"
        "Embedding: embedding-key"
    )
    assert dialog.lmstudio_refresh_progress.isHidden()

    gemini_report = lmstudio_report().model_copy(
        update={
            "provider": "gemini",
            "gemini": GeminiReadiness(
                available=True,
                key_configured=True,
            ),
        }
    )
    provider.complete(gemini_report)
    qtbot.wait(100)

    assert dialog.provider_selector.currentText() == "Gemini"
    assert dialog.gemini_readiness_status.text() == "Ready"
    assert dialog.refresh_button.text() == "Refresh"
    assert dialog.refresh_button.isEnabled()
    assert dialog.ok_button.isEnabled()


def test_switching_back_to_lmstudio_during_pending_refresh_keeps_save_disabled(
    qtbot,
) -> None:
    provider = DeferredRefreshProvider()
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        refresh_provider=provider,
    )
    qtbot.addWidget(dialog)

    dialog.refresh()
    dialog.provider_selector.setCurrentText("Gemini")
    assert dialog.ok_button.isEnabled()

    dialog.provider_selector.setCurrentText("LM Studio")
    assert dialog.ok_button.isEnabled()


def test_gemini_refresh_failure_restores_controls_and_readiness(qtbot) -> None:
    provider = FailingRefreshProvider()
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        refresh_provider=provider,
    )
    qtbot.addWidget(dialog)
    dialog.provider_selector.setCurrentText("Gemini")

    dialog.refresh()
    assert dialog.refresh_button.text() == "Refreshing..."
    assert not dialog.refresh_button.isEnabled()
    assert not dialog.ok_button.isEnabled()

    provider.fail(RuntimeError("connection refused"))
    qtbot.wait(100)

    assert dialog.gemini_readiness_status.text() == "Not ready"
    assert dialog.gemini_readiness_detail.text() == (
        "Refresh failed: connection refused"
    )
    assert "Gemini" in dialog.instructions.text()
    assert "connection refused" in dialog.instructions.text()
    assert dialog.refresh_button.text() == "Refresh"
    assert dialog.refresh_button.isEnabled()
    assert dialog.ok_button.isEnabled()
    assert dialog.lmstudio_refresh_progress.isHidden()


def test_stale_gemini_future_cannot_overwrite_newer_refresh(qtbot) -> None:
    provider = MultiDeferredRefreshProvider()
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        refresh_provider=provider,
    )
    qtbot.addWidget(dialog)
    dialog.provider_selector.setCurrentText("Gemini")

    dialog.refresh()
    assert len(provider.futures) == 1

    dialog.provider_selector.setCurrentText("LM Studio")
    dialog.provider_selector.setCurrentText("Gemini")
    dialog.refresh()
    assert len(provider.futures) == 2

    gemini_ready = lmstudio_report().model_copy(
        update={
            "provider": "gemini",
            "gemini": GeminiReadiness(
                available=True,
                key_configured=True,
            ),
        }
    )
    provider.complete(0, gemini_ready)
    qtbot.wait(100)
    assert dialog.gemini_readiness_status.text() == "Checking Gemini..."

    provider.complete(1, gemini_ready)
    qtbot.wait(100)
    assert dialog.gemini_readiness_status.text() == "Ready"


def test_late_lmstudio_success_preserves_gemini_selection(
    qtbot,
    monkeypatch,
) -> None:
    catalog_future: Future[ReadinessReport] = Future()

    class CatalogExecutor:
        def submit(self, function, *args):
            del function, args
            return catalog_future

    patch_lmstudio_catalog(monkeypatch, ())
    gemini_ready = lmstudio_report().model_copy(
        update={
            "provider": "gemini",
            "gemini": GeminiReadiness(
                available=True,
                key_configured=True,
            ),
        }
    )
    dialog = AIProviderSettingsDialog(
        gemini_ready,
    )
    dialog._lmstudio_catalog_executor = CatalogExecutor()
    qtbot.addWidget(dialog)

    dialog.provider_selector.setCurrentText("LM Studio")
    dialog.refresh()
    dialog.provider_selector.setCurrentText("Gemini")
    catalog_future.set_result(lmstudio_report())
    qtbot.wait(100)

    assert dialog.provider_selector.currentText() == "Gemini"
    assert dialog.gemini_readiness_status.text() == "Ready"
    assert dialog.gemini_readiness_detail.text() == ""
    assert dialog.gemini_key_status.text() == "Configured"


def test_late_lmstudio_failure_restores_refresh_controls(
    qtbot,
    monkeypatch,
) -> None:
    catalog_future: Future[ReadinessReport] = Future()

    class CatalogExecutor:
        def submit(self, function, *args):
            del function, args
            return catalog_future

    patch_lmstudio_catalog(monkeypatch, ())
    gemini_ready = lmstudio_report().model_copy(
        update={
            "provider": "gemini",
            "gemini": GeminiReadiness(
                available=True,
                key_configured=True,
            ),
        }
    )
    dialog = AIProviderSettingsDialog(
        gemini_ready,
    )
    dialog._lmstudio_catalog_executor = CatalogExecutor()
    qtbot.addWidget(dialog)

    dialog.provider_selector.setCurrentText("LM Studio")
    dialog.refresh()
    dialog.provider_selector.setCurrentText("Gemini")
    catalog_future.set_exception(RuntimeError("connection refused"))
    qtbot.wait(100)

    assert dialog.refresh_button.text() == "Refresh"
    assert dialog.refresh_button.isEnabled()
    assert dialog.lmstudio_refresh_progress.isHidden()
    assert dialog.gemini_readiness_status.text() == "Ready"
    assert dialog.gemini_readiness_detail.text() == ""
    assert "LM Studio refresh failed" not in dialog.instructions.text()


def test_lmstudio_refresh_without_provider_polls_catalog_and_restores_save(
    qtbot,
    monkeypatch,
) -> None:
    patch_lmstudio_catalog(monkeypatch, (
        LMStudioModel(
            key="llm-key",
            display_name="LLM",
            type="llm",
            max_context_length=32_768,
        ),
    ))
    dialog = AIProviderSettingsDialog(lmstudio_report())
    qtbot.addWidget(dialog)

    dialog.refresh()
    qtbot.waitUntil(
        lambda: dialog.lmstudio_catalog_status.text() == "3 compatible model choices",
        timeout=5000,
    )

    assert dialog.refresh_button.text() == "Refresh"
    assert dialog.refresh_button.isEnabled()
    assert dialog.ok_button.isEnabled()
    assert dialog.lmstudio_status.text() == "Available"
    assert "llm-key" in dialog.installed_models.text()

    dialog.lmstudio_base_url.setText("not a valid URL")
    dialog.refresh()

    assert not dialog.ok_button.isEnabled()


def test_lmstudio_catalog_failure_displays_error_and_clears_choices(
    qtbot,
    monkeypatch,
) -> None:
    async def fake_list_models(self) -> tuple[LMStudioModel, ...]:
        del self
        raise RuntimeError("LM Studio server is unreachable.")

    monkeypatch.setattr(LMStudioGateway, "list_models", fake_list_models)
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
    )
    qtbot.addWidget(dialog)

    dialog.refresh()
    qtbot.waitUntil(
        lambda: dialog.lmstudio_status.text() == "Unavailable",
        timeout=5000,
    )

    assert dialog.lmstudio_status.text() == "Unavailable"
    assert dialog.lmstudio_catalog_status.text() == "0 compatible model choices"
    assert "LM Studio server is unreachable" in dialog.lmstudio_refresh_detail.text()
    assert "http://127.0.0.1:1234" in dialog.instructions.text()
    for model in ("llm-key", "embedding-key", "decision-key"):
        assert model not in dialog.installed_models.text()
    assert all(
        selector.currentText() == "No compatible installed model"
        for selector in dialog.model_selectors.values()
    )


def test_switching_away_from_pending_lmstudio_refresh_restores_runtime_snapshot(
    qtbot,
    monkeypatch,
) -> None:
    catalog_future: Future[ReadinessReport] = Future()

    class CatalogExecutor:
        def submit(self, function, *args):
            del function, args
            return catalog_future

    config = Config()
    provider_applies: list[dict[str, object]] = []
    model_applies: list[dict[str, str | None]] = []

    def apply_provider(provider: str, **settings: object) -> None:
        provider_applies.append({"provider": provider, **settings})

    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        config=config,
        refresh_provider=DeferredRefreshProvider(),
        provider_applier=apply_provider,
        model_selection_applier=model_applies.append,
    )
    dialog._lmstudio_catalog_executor = CatalogExecutor()
    qtbot.addWidget(dialog)

    dialog.lmstudio_base_url.setText("http://localhost:2345")
    dialog.lmstudio_api_token.setText("draft-token")
    dialog.model_selectors["generation"].addItem("draft-generation")
    dialog.model_selectors["generation"].setCurrentText("draft-generation")
    dialog.refresh()
    old_generation = dialog._refresh_generation

    dialog.provider_selector.setCurrentText("Gemini")

    assert dialog._refresh_generation > old_generation
    assert dialog._refresh_future is None
    assert not dialog._refresh_timer.isActive()
    assert not dialog._refreshing
    assert dialog.provider_selector.currentText() == "Gemini"
    assert provider_applies[-1]["provider"] == "lmstudio"
    assert provider_applies[-1]["lmstudio_base_url"] == "http://127.0.0.1:1234"
    assert provider_applies[-1]["lmstudio_api_token"] == "stored-token"
    assert model_applies[-1] == config.lmstudio_models
    assert dialog.lmstudio_base_url.text() == "http://127.0.0.1:1234"
    assert dialog.lmstudio_api_token.text() == ""
    assert dialog.model_selectors["generation"].currentText() == "llm-key"


def test_restore_model_selection_ui_handles_none_model(qtbot) -> None:
    dialog = AIProviderSettingsDialog(lmstudio_report())
    qtbot.addWidget(dialog)

    dialog._restore_model_selection_ui(
        {
            "generation": None,
            "decision": "decision-key",
            "embedding": None,
        }
    )

    for role in ("generation", "embedding"):
        selector = dialog.model_selectors[role]
        assert selector.currentText() == "No compatible installed model"
        assert not selector.isEnabled()
        assert selector.count() == 1
    assert dialog.model_selectors["decision"].currentText() == "decision-key"


def test_complete_lmstudio_refresh_retains_missing_draft_selection(qtbot) -> None:
    dialog = AIProviderSettingsDialog(lmstudio_report())
    qtbot.addWidget(dialog)

    dialog.model_selectors["generation"].addItem("missing-draft")
    dialog.model_selectors["generation"].setCurrentText("missing-draft")
    dialog._lmstudio_draft_models = dialog.selected_models()
    dialog._refresh_origin_provider = "LM Studio"
    dialog._refresh_generation = 3

    dialog._complete_refresh(lmstudio_report(), generation=3)

    assert dialog.model_selectors["generation"].currentText() == "missing-draft (load required)"
    assert dialog._lmstudio_draft_models is None


def test_no_saved_model_snapshot_rolls_back_to_report_selection(qtbot) -> None:
    config = Config()
    config.lmstudio_models = {
        "generation": None,
        "decision": None,
        "embedding": None,
    }
    model_applies: list[dict[str, str | None]] = []

    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        config=config,
        model_selection_applier=model_applies.append,
    )
    qtbot.addWidget(dialog)

    dialog._runtime_draft_snapshot = dialog._capture_runtime_snapshot()
    dialog._rollback_runtime_draft()

    assert model_applies[-1] == {
        "generation": "llm-key",
        "decision": "decision-key",
        "embedding": "embedding-key",
    }


def test_accept_pending_refresh_succeeds_without_rollback(
    qtbot,
    monkeypatch,
) -> None:
    patch_lmstudio_catalog(monkeypatch, (
        LMStudioModel(
            key="llm-key",
            display_name="LLM",
            type="llm",
            max_context_length=32_768,
        ),
    ))
    config = Config()
    model_applies: list[dict[str, str | None]] = []

    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        config=config,
        model_selection_applier=model_applies.append,
    )
    qtbot.addWidget(dialog)
    dialog.model_selectors["generation"].addItem("draft-generation")
    dialog.model_selectors["generation"].setCurrentText("draft-generation")
    dialog.refresh()
    old_generation = dialog._refresh_generation

    assert dialog.accept()

    assert dialog._refresh_generation > old_generation
    assert dialog._refresh_future is None
    assert dialog._refresh_future_generation == 0
    assert not dialog._refresh_timer.isActive()
    assert dialog._refresh_origin_provider is None
    assert dialog._runtime_draft_snapshot is None
    assert not dialog._refreshing
    assert config.lmstudio_models["inference"] == "draft-generation"


def test_failed_accept_pending_refresh_cancels_and_rolls_back(
    qtbot,
    monkeypatch,
) -> None:
    config = Config()
    model_applies: list[dict[str, str | None]] = []
    warnings: list[tuple[object, str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *args: warnings.append((args[0], args[1], args[2])),
    )

    def apply_models(models: dict[str, str | None]) -> None:
        model_applies.append(dict(models))
        if models["generation"] == "draft-generation":
            raise RuntimeError("model application failed")

    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        config=config,
        model_selection_applier=apply_models,
    )
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.model_selectors["generation"].addItem("draft-generation")
    dialog.model_selectors["generation"].setCurrentText("draft-generation")
    dialog.refresh()
    old_generation = dialog._refresh_generation

    assert not dialog.accept()

    assert warnings[-1][1:] == (
        "LM Studio Models",
        "Could not apply the selected models: model application failed",
    )
    assert dialog._refresh_generation > old_generation
    assert dialog._refresh_future is None
    assert not dialog._refresh_timer.isActive()
    assert dialog._refresh_origin_provider is None
    assert dialog._runtime_draft_snapshot is None
    assert dialog.isVisible()
    assert model_applies[-1] == config.lmstudio_models


def openrouter_report(*, ready: bool) -> ReadinessReport:
    error = () if ready else ("OpenRouter API key is not configured.",)
    return ReadinessReport(
        ready=ready,
        provider="openrouter",
        errors=error,
        openrouter=OpenRouterReadiness(
            available=ready,
            key_configured=ready,
            missing_key=not ready,
            errors=error,
        ),
    )


def test_openrouter_provider_selection_persists_on_accept(qtbot) -> None:
    config = Config()
    applied: list[dict[str, object]] = []
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        config=config,
        provider_applier=lambda provider, **settings: applied.append(
            {"provider": provider, **settings}
        ),
    )
    qtbot.addWidget(dialog)

    dialog.provider_selector.setCurrentText("OpenRouter")

    assert dialog.accept()
    assert applied[-1]["provider"] == "openrouter"
    assert config.provider == "openrouter"


def test_openrouter_key_saves_through_config_without_echo(qtbot) -> None:
    config = Config()
    applied: list[dict[str, object]] = []
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        config=config,
        provider_applier=lambda provider, **settings: applied.append(
            {"provider": provider, **settings}
        ),
    )
    qtbot.addWidget(dialog)
    dialog.provider_selector.setCurrentText("OpenRouter")
    dialog.openrouter_api_key.setText("  sk-or-draft-key  ")

    assert dialog.openrouter_api_key.echoMode() == QLineEdit.EchoMode.Password
    assert dialog.accept()
    assert applied[-1]["persist"] is False
    assert applied[-1]["openrouter_api_key"] == "sk-or-draft-key"
    assert config.openrouter_api_key == "sk-or-draft-key"
    assert dialog.openrouter_key_status.text() == "Configured"


def test_openrouter_clear_action_clears_saved_key(qtbot) -> None:
    config = Config()
    config.openrouter_api_key = "stored-openrouter-key"
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        config=config,
        provider_applier=lambda provider, **settings: None,
    )
    qtbot.addWidget(dialog)
    dialog.provider_selector.setCurrentText("OpenRouter")

    dialog.clear_openrouter_key_button.click()

    assert dialog.openrouter_key_status.text() == "Not configured"
    assert dialog.accept()
    assert config.openrouter_api_key is None


def test_openrouter_readiness_shows_ready_and_blocked_states(qtbot) -> None:
    dialog = AIProviderSettingsDialog(openrouter_report(ready=True))
    qtbot.addWidget(dialog)

    assert dialog.provider_selector.currentText() == "OpenRouter"
    assert dialog.openrouter_readiness_status.text() == "Ready"

    dialog.set_report(openrouter_report(ready=False))

    assert dialog.openrouter_readiness_status.text() == "Not ready"
    assert dialog.openrouter_key_status.text() == "Not configured"
    assert (
        dialog.openrouter_readiness_detail.text()
        == "OpenRouter API key is not configured."
    )

