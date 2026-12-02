# AI Readiness Indicator Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Show a main-window AI readiness light (red, yellow, green) that reflects the startup and settings-driven readiness checks, and make Search wait for an in-flight check instead of reporting "unavailable".

**Architecture:** `ModernRuntime` publishes readiness state (checking / ready / not ready / no models / error) to registered listeners. The listeners run on the readiness worker thread. The main window forwards them to the UI thread through a `QObject` signal bridge. A pure helper maps state to light, text, and tooltip. Search waits for a live readiness thread before raising `ModernSearchUnavailable`.

**Tech Stack:** Python, PySide6, pytest, ruff, `uv`.

**Design doc:** `docs/plans/2026-12-03-ai-readiness-indicator-design.md`

No commit steps: commits happen only when the user asks.

---

### Task 1: Readiness state publication in the runtime

**Files:**
- Modify: `src/file_tagger/modern_context.py` (`start_readiness` ~L626–656, `_initialize_readiness` ~L1051–1283, `_notify_readiness_complete` ~L1285)
- Test: `tests/test_startup_modern_integration.py` (or the existing readiness test module; `grep -rn "start_readiness" tests/` to find it)

**Step 1: Write the failing test**

Add a test that registers a listener on a runtime whose session factory is `None`, then checks that `start_readiness()` publishes a terminal state (not "checking") and that a runtime with a real check publishes "checking" before the final state.

```python
def test_readiness_listener_receives_checking_then_final_state():
    runtime = make_runtime_with_fake_readiness(report=ready_report())  # use the existing fixture helper
    states = []
    runtime.add_readiness_listener(states.append)
    runtime.start_readiness().result(timeout=5)
    assert [s.status for s in states] == ["checking", "ready"]
```

**Step 2: Run it to confirm it fails**

Run: `uv run pytest tests/test_startup_modern_integration.py -k readiness_listener -v`
Expected: FAIL with `AttributeError: ... add_readiness_listener`

**Step 3: Implement**

- Add a frozen dataclass `ReadinessState` (`status: Literal["checking", "ready", "not_ready", "no_models", "error"]`, `report: ReadinessReport | None`, `reason: str | None`) next to `ReadinessCallback` (~L59).
- Add `self._readiness_listeners: list[Callable[[ReadinessState], None]] = []` in `__init__` and `add_readiness_listener(callback)` that appends under `self._lock`.
- Add `_publish_readiness_state(state)` that calls each listener and logs a warning on exceptions, like `_notify_readiness_complete`.
- In `start_readiness`, publish `"checking"` after the generation increments. When `session_factory is None`, publish `"error"` with a reason and return.
- At the end of `_initialize_readiness` (where `_notify_readiness_complete` is called ~L1282), publish:
  - `"no_models"` when all three persisted selections are empty,
  - `"ready"` when `report.ready` and no blocked roles and the LM Studio status is available,
  - `"not_ready"` when the report exists but is not ready,
  - `"error"` with `self._unavailable_reason` when the check raised.
  Only publish when `generation == self._readiness_generation`, so stale checks do not overwrite newer state.

**Step 4: Run the test**

Run: `uv run pytest tests/test_startup_modern_integration.py -k readiness_listener -v`
Expected: PASS

---

### Task 2: Pure light-mapping helper

**Files:**
- Create: `src/file_tagger/ui/ai_readiness_indicator.py`
- Test: `tests/ui/test_ai_readiness_indicator.py`

**Step 1: Write the failing tests**

```python
import pytest
from file_tagger.modern_context import ReadinessState
from file_tagger.ui.ai_readiness_indicator import light_for_state

@pytest.mark.parametrize(
    ("state", "color", "text_prefix"),
    [
        (ReadinessState("checking", None, None), "yellow", "AI: checking"),
        (ReadinessState("ready", ready_report(), None), "green", "AI Ready"),
        (ReadinessState("no_models", None, None), "red", "AI: no models configured"),
        (ReadinessState("not_ready", not_ready_report(), None), "red", "AI: unavailable"),
        (ReadinessState("error", None, "boom"), "red", "AI: unavailable"),
    ],
)
def test_light_for_state(state, color, text_prefix):
    light = light_for_state(state)
    assert light.color == color
    assert light.text.startswith(text_prefix)
```

**Step 2: Run to confirm failure**

Run: `uv run pytest tests/ui/test_ai_readiness_indicator.py -v`
Expected: FAIL with `ModuleNotFoundError`

**Step 3: Implement**

`AiReadinessLight(color: str, text: str, tooltip: str)` and `light_for_state(state) -> AiReadinessLight`. Colors are `"red"`, `"yellow"`, `"green"`. Text strings match the table in the design doc. The tooltip carries the reason. Do not import Qt here, so the helper stays pure.

**Step 4: Run the tests**

Run: `uv run pytest tests/ui/test_ai_readiness_indicator.py -v`
Expected: PASS

---

### Task 3: Search waits for an in-flight readiness check

**Files:**
- Modify: `src/file_tagger/modern_context.py` (`search_content` ~L1930–1950, before the `ModernSearchUnavailable` raise)
- Test: the existing module that tests `ModernSearchUnavailable` (`grep -rln "ModernSearchUnavailable" tests/`)

**Step 1: Write the failing test**

Simulate a runtime whose readiness thread is still alive and finishes ready shortly after. Search should succeed, not raise.

```python
async def test_search_waits_for_inflight_readiness():
    runtime = make_runtime_with_slow_readiness(delay=0.2, report=ready_report())
    runtime.start_readiness()
    chunks = [c async for c in runtime.search_content("query")]
    assert chunks  # does not raise ModernSearchUnavailable
```

**Step 2: Run to confirm failure**

Run: `uv run pytest <that test file> -k inflight -v`
Expected: FAIL with `ModernSearchUnavailable`

**Step 3: Implement**

Before the readiness gate, if `self.readiness` is `None` and a readiness thread is alive, wait off the event loop: `await asyncio.to_thread(self.wait_for_readiness, timeout_seconds=60.0)`. Then re-read `self.readiness` and continue the existing gate.

**Step 4: Run the test**

Expected: PASS. Then run the whole module to confirm no regressions.

**Investigate the "unavailable until refresh" symptom before finishing this task.** Write a test that: starts a check that fails, runs Search (expect unavailable), then re-reads `runtime.readiness` and `readiness_snapshot`. Find what clears the state. `start_readiness` sets `_readiness_snapshot = None` (~L640). Record the finding in the test name or a code comment only if it is non-obvious.

---

### Task 4: Main-window status bar indicator

**Files:**
- Modify: `src/file_tagger/file_tag_manager.py` (`FileTagManager.__init__` near the `modern_index_status_label` setup ~L664; `show_ai_provider_settings` ~L2073)
- Test: `tests/ui/test_ai_readiness_indicator.py` (add a bridge/wiring test) or the existing main-window test module

**Step 1: Write the failing test**

Using a fake runtime that supports `add_readiness_listener`, construct the indicator with `QApplication` (use the `qtbot` or existing fixture pattern in `tests/ui/`). Publish `checking`, then `ready` from a worker thread. Assert the label text is "AI Ready" after the event loop processes the queued signal, and that clicking the indicator calls `show_ai_provider_settings`.

**Step 2: Run to confirm failure**

Expected: FAIL, because there is no indicator yet.

**Step 3: Implement**

- `class ReadinessBridge(QObject)` with `state_changed = Signal(object)`. Keep it in `ai_readiness_indicator.py`, imported by the main window.
- In `FileTagManager.__init__`, after `main_layout`/tabs are built, create `self.statusBar()` (a `QStatusBar`) and a `QLabel` on its right with a colored dot (`●`, stylesheet color from `light_for_state`). Set its tooltip. Make it clickable: install a mouse-press handler (or `QPushButton` flat) that calls `self.show_ai_provider_settings`.
- Create the bridge, connect `state_changed` to a slot that updates the label. Register `bridge.state_changed.emit` as a runtime listener. Emit is thread-safe, and Qt queues the slot on the UI thread.
- If `modern_runtime` is `None`, show red "AI: unavailable" and skip the listener.
- Set the initial state to `checking` when the runtime has a readiness thread alive, otherwise use the current readiness state.

**Step 4: Run the tests**

Expected: PASS.

---

### Task 5: Verification

**Step 1: Targeted suites**

Run: `uv run pytest tests/ui/test_ai_readiness_indicator.py tests/test_startup_modern_integration.py -v`
Expected: all pass.

**Step 2: Broader suites affected by readiness changes**

Run: `uv run pytest tests/adapters/lmstudio tests/rag tests/ui -q`
Expected: all pass, except the three docling/rapidocr failures noted earlier as possibly pre-existing. Confirm they are the same ones.

**Step 3: Lint**

Run: `uv run ruff check src/file_tagger/modern_context.py src/file_tagger/file_tag_manager.py src/file_tagger/ui/ai_readiness_indicator.py tests/ui/test_ai_readiness_indicator.py`
Expected: clean, except the pre-existing unused import `OllamaSettingsDialog` at `file_tag_manager.py:59`.

**Step 4: Manual GUI check (user)**

1. Launch with `uv run file-tagger` from the checkout.
2. Watch the status bar: yellow while checking, then green "AI Ready" if the saved models are reachable.
3. Clear the models in AI Provider & Readiness, save: the light should go red "no models configured".
4. Click the light: the AI Provider & Readiness dialog opens.
5. Run a Content Search right after startup: it should wait for the check, not show "unavailable".

**Step 5: Docs**

Update `docs/plans/2026-12-03-ai-readiness-indicator-design.md` status to "Implemented" only after the above pass.
