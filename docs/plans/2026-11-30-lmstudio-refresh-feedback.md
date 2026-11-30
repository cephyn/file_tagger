# LM Studio Refresh Feedback Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make LM Studio refresh visibly report progress and return specific catalog/model outcomes.

**Architecture:** Reuse the provider settings dialog's existing background `Future` polling and add explicit refresh state fields. Keep refresh non-modal: an indeterminate progress bar, a status label, and role/catalog details will update while work runs, while Refresh and Save are disabled and Cancel remains available.

**Tech Stack:** PySide6, Python 3.13, pytest-qt, existing LM Studio readiness `ReadinessReport`.

---

### Task 1: Add failing refresh state tests

**Files:**
- Modify: `tests/ui/test_ai_provider_settings.py`

**Step 1: Write the failing test**

Add tests that prove:

```python
def test_refresh_shows_progress_and_catalog_result(qtbot):
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        refresh_provider=DeferredRefreshProvider(),
    )
    qtbot.addWidget(dialog)

    dialog.refresh()

    assert dialog.refresh_button.text() == "Refreshing..."
    assert dialog.lmstudio_status.text() == "Checking LM Studio..."
    assert dialog.lmstudio_catalog_status.text() == "Checking catalog..."
    assert dialog.lmstudio_refresh_progress.isVisibleTo(dialog)
    assert not dialog.refresh_button.isEnabled()
    assert not dialog.ok_button.isEnabled()

    provider.complete(lmstudio_report())
    qtbot.wait(100)

    assert dialog.refresh_button.text() == "Refresh"
    assert dialog.refresh_button.isEnabled()
    assert dialog.lmstudio_catalog_status.text() == "3 compatible model choices"
```

Add a failure test that proves an exception is shown without stale model choices:

```python
def test_refresh_error_is_visible(qtbot):
    dialog = AIProviderSettingsDialog(
        lmstudio_report(),
        refresh_provider=FailingRefreshProvider(),
    )
    qtbot.addWidget(dialog)

    dialog.refresh()
    qtbot.wait(100)

    assert dialog.lmstudio_status.text() == "Unavailable"
    assert "http://localhost:1235/v1" in dialog.instructions.text()
    assert "LM Studio" in dialog.instructions.text()
    assert dialog.refresh_button.isEnabled()
```

**Step 2: Run tests and verify they fail**

Run:

```powershell
& .\.venv\Scripts\python.exe -m pytest tests/ui/test_ai_provider_settings.py -k refresh -q
```

Expected: FAIL because refresh progress/status fields and state transitions do not exist yet.

**Step 3: Commit the test checkpoint only after the implementation is complete**

Commit tests together with the implementation as the feature commit.

### Task 2: Add the refresh progress UI

**Files:**
- Modify: `src/file_tagger/ui/ai_provider_settings.py`
- Import `QProgressBar`

**Step 1: Add widgets**

Add beneath the LM Studio catalog status:

- `lmstudio_refresh_progress`: `QProgressBar`
- `lmstudio_refresh_detail`: `QLabel`

The progress bar should initially be hidden, indeterminate while refreshing, and hidden again when refresh finishes.

**Step 2: Enter refreshing state**

In a new `_set_refreshing(refreshing: bool)` method:

- Set the Refresh button text to `Refreshing...` / `Refresh`.
- Disable Refresh and Save while refreshing.
- Disable LM Studio model selectors while refreshing.
- Set readiness to `Checking LM Studio...`.
- Set catalog to `Checking catalog...`.
- Set the refresh detail to `Connecting to <base URL>, loading catalog, probing compatible models...`.
- Start/stop the indeterminate progress bar.

**Step 3: Exit refreshing state**

After a report or error:

- Restore Refresh and Save appropriately.
- Restore model selectors for the returned catalog.
- Hide the progress bar.
- Show either:
  - success: catalog count and selected model names in the existing role/detail area
  - failure: exact LM Studio error text and the configured base URL

**Step 4: Run UI tests**

Run:

```powershell
& .\.venv\Scripts\python.exe -m pytest tests/ui/test_ai_provider_settings.py -q
```

Expected: PASS.

### Task 3: Harden refresh polling

**Files:**
- Modify: `src/file_tagger/ui/ai_provider_settings.py`

**Step 1: Update `refresh()`**

- Immediately call `_set_refreshing(True)`.
- Reject duplicate refresh calls.
- If a result is returned synchronously, call a completion method.
- If a `Future` is returned, start polling and retain the future.
- If no refresh operation exists, complete with a visible error rather than doing nothing.

**Step 2: Update `_poll_refresh()`**

- Stop polling and call completion exactly once when the future finishes.
- Convert exceptions to a visible refresh failure.
- Preserve the returned report even when `readiness` is unavailable.

**Step 3: Run UI tests**

Run:

```powershell
& .\.venv\Scripts\python.exe -m pytest tests/ui/test_ai_provider_settings.py -q
```

Expected: PASS.

### Task 4: Add model-detail feedback

**Files:**
- Modify: `src/file_tagger/ui/ai_provider_settings.py`

**Step 1: Define result summary**

When `set_report()` receives LM Studio data, set:

- Catalog: `N compatible model choices`
- Readiness: `Available` or `Unavailable`
- Refresh detail: one concise line summarizing each role:
  - `Inference: google/gemma-4-e4b`
  - `Decision: kev-4b`
  - `Embedding: text-embedding-nomic-embed-text-v1.5`

If no model exists for a role, show `Inference: No compatible installed model`.

**Step 2: Preserve error instructions**

Do not replace the exact server error with generic text. Keep instructions such as connection refusal or HTTP 500, and append the base URL when it is missing.

**Step 3: Run final provider tests**

Run:

```powershell
& .\.venv\Scripts\python.exe -m pytest tests/ui/test_ai_provider_settings.py tests/test_gemini_config.py tests/lmstudio/test_readiness.py tests/adapters/lmstudio/test_gateway.py -q
```

Expected: all selected provider tests pass.

### Task 5: Verification

**Files:**
- Verify only; no additional changes unless tests reveal a defect.

**Step 1: Run the complete provider/UI test set**

```powershell
& .\.venv\Scripts\python.exe -m pytest tests/ui/test_ai_provider_settings.py tests/test_gemini_config.py tests/adapters/lmstudio tests/lmstudio -q
```

Expected: zero failures.

**Step 2: Review the diff**

```powershell
git --no-pager diff --stat
git --no-pager diff -- src/file_tagger/ui/ai_provider_settings.py tests/ui/test_ai_provider_settings.py
```

**Step 3: Restart and manually verify**

Restart File Tagger, open AI Provider settings, change/click Refresh, and confirm:

- `Refreshing...` appears immediately
- an indeterminate progress bar appears
- model choices populate or exact failure details appear
- Refresh and Save restore after completion
