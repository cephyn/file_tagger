import threading

import pytest
from PySide6.QtCore import Qt

from file_tagger.domain.contracts import LMStudioReadiness
from file_tagger.domain.readiness import ReadinessReport
from file_tagger.modern_context import ReadinessState
from file_tagger.ui.ai_readiness_indicator import light_for_state
from file_tagger.ui.ai_readiness_status import AiReadinessLabel, ReadinessBridge


@pytest.mark.parametrize(
    ("state", "color", "text"),
    [
        (ReadinessState("checking", None, None), "yellow", "AI: checking…"),
        (
            ReadinessState("ready", ReadinessReport(ready=True, provider="lmstudio"), None),
            "green",
            "AI Ready",
        ),
        (ReadinessState("no_models", None, None), "red", "AI: no models configured"),
        (
            ReadinessState("not_ready", ReadinessReport(ready=False, provider="lmstudio"), None),
            "red",
            "AI: unavailable",
        ),
        (ReadinessState("error", None, "boom"), "red", "AI: unavailable — boom"),
    ],
)
def test_light_for_state(state, color, text):
    light = light_for_state(state)

    assert light.color == color
    assert light.text == text


def test_error_tooltip_carries_reason():
    light = light_for_state(ReadinessState("error", None, "boom"))

    assert light.tooltip == "boom"


def test_not_ready_reason_lists_blocked_roles():
    report = ReadinessReport(
        ready=False, provider="lmstudio", blocked_roles=("decision", "embedding")
    )

    light = light_for_state(ReadinessState("not_ready", report, None))

    assert light.text == "AI: unavailable — Blocked roles: decision, embedding."


def test_not_ready_reason_falls_back_to_first_report_error():
    report = ReadinessReport(ready=False, provider="lmstudio", errors=("model missing",))

    light = light_for_state(ReadinessState("not_ready", report, None))

    assert light.tooltip == "model missing"

    report = ReadinessReport(
        ready=False,
        provider="lmstudio",
        lm_studio=LMStudioReadiness(available=False, base_url="http://localhost:1235/v1"),
    )

    light = light_for_state(ReadinessState("not_ready", report, None))

    assert light.text == "AI: unavailable — LM Studio is not available."
    assert light.tooltip == "LM Studio is not available."


def test_status_label_shows_color_and_text_for_state(qtbot):
    label = AiReadinessLabel()
    qtbot.addWidget(label)

    label.set_state(ReadinessState("ready", ReadinessReport(ready=True, provider="lmstudio"), None))

    assert "AI Ready" in label.text()
    assert "#2e7d32" in label.styleSheet()


def test_status_label_click_emits_clicked(qtbot):
    label = AiReadinessLabel()
    qtbot.addWidget(label)

    with qtbot.waitSignal(label.clicked, timeout=1000):
        qtbot.mouseClick(label, Qt.MouseButton.LeftButton)


def test_bridge_delivers_state_from_worker_thread_to_label(qtbot):
    label = AiReadinessLabel()
    qtbot.addWidget(label)
    bridge = ReadinessBridge()
    bridge.state_changed.connect(label.set_state)

    worker = threading.Thread(
        target=bridge.publish,
        args=(ReadinessState("no_models", None, None),),
    )
    worker.start()
    worker.join()

    qtbot.waitUntil(lambda: "no models configured" in label.text(), timeout=2000)
