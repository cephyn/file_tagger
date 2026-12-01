# Local AI Readiness Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make tag suggestions return from cache without waiting for readiness and reduce repeated LM Studio load/unload cycles.

**Architecture:** Publish generation-qualified readiness snapshots, use the latest valid snapshot for cache identity and inference, and retain File Tagger-owned LM Studio instances through a short idle window while preserving the process-wide exclusive model lease.

**Tech Stack:** Python, asyncio, threading, SQLAlchemy, Pydantic, LM Studio's local HTTP API, pytest.

---

### Task 1: Add generation-qualified readiness snapshots

**Files:**
- Modify: `src/file_tagger/modern_context.py`
- Test: `tests/test_startup_modern_integration.py`

**Step 1: Write the failing snapshot tests**

Add tests in `tests/test_startup_modern_integration.py` that exercise:

```python
def test_runtime_publishes_readiness_snapshot_with_generations(tmp_path, monkeypatch):
    ...
    snapshot = runtime.tag_suggestion_snapshot
    assert snapshot.provider == "lmstudio"
    assert snapshot.provider_generation == runtime.provider_generation
    assert snapshot.selection_generation == runtime.selection_generation
    assert snapshot.report is runtime.readiness


def test_provider_change_invalidates_readiness_snapshot(tmp_path, monkeypatch):
    runtime.readiness = ReadinessReport(...)
    assert runtime.tag_suggestion_snapshot is not None
    runtime.apply_provider("gemini", ...)
    assert runtime.tag_suggestion_snapshot is None
```

Also cover model-selection invalidation.

**Step 2: Run the focused tests to verify they fail**

Run:

```bash
pytest tests/test_startup_modern_integration.py -q
```

Expected: FAIL because `tag_suggestion_snapshot` and generation accessors do not exist.

**Step 3: Implement the snapshot**

In `modern_context.py`:

- Add an immutable `ReadinessSnapshot` dataclass with:
  - `report: ReadinessReport`
  - `provider: Literal["lmstudio", "gemini"]`
  - `provider_generation: int`
  - `selection_generation: int`
- Add read-only runtime generation properties.
- Publish a snapshot in the same lock-protected critical section that publishes
  `self.readiness`, gateways, and indexing services.
- Return a snapshot only while its provider and selection generations match the
  active state.
- Clear/invalidate snapshots immediately in `apply_provider` and
  `apply_model_selections`.

Do not store mutable gateway objects in the snapshot.

**Step 4: Run the focused tests**

Run:

```bash
pytest tests/test_startup_modern_integration.py -q
```

Expected: PASS.

**Step 5: Commit**

```bash
git add src/file_tagger/modern_context.py tests/test_startup_modern_integration.py
git commit -m "Add generation-qualified readiness snapshots"
```

### Task 2: Make tag cache lookup non-blocking

**Files:**
- Modify: `src/file_tagger/tag_suggestion.py`
- Modify: `tests/tagging/test_candidate_service.py`

**Step 1: Write the failing cache-before-wait tests**

Add a test runtime whose background readiness thread is active but whose
published snapshot and service can return a cached recommendation. Assert:

```python
result = TagSuggester(...).recommend_tags_for_file(str(source))

assert result.decisions
assert runtime.wait_for_readiness_calls == []
assert gateway.inference_calls == 0
```

Add a cache-miss test with no snapshot. It should call
`wait_for_readiness(timeout_seconds=...)` once with a bounded timeout and fail
with a “still preparing” error if the snapshot remains absent. Replace the
existing 300-second expectations.

Add a test proving provider/model generation changes reject an old snapshot.

**Step 2: Run the focused tests to verify they fail**

Run:

```bash
pytest tests/tagging/test_candidate_service.py -q
```

Expected: FAIL because `TagSuggester` waits before constructing the service and
does not consume snapshots.

**Step 3: Build services from the snapshot**

In `tag_suggestion.py`:

- Replace `RUNTIME_READINESS_WAIT_SECONDS = 300.0` with a short named first-use
  timeout.
- Replace direct reads of `runtime.readiness`, `candidate_model`,
  `decision_model`, and `embedding_profile` with a single valid snapshot when
  available.
- Preserve compatibility with small injected runtimes that do not expose a
  snapshot yet, limited to tests and non-production fallback paths.
- Construct candidate/decision/embedding model identities from the snapshot.
- Perform the `CandidateService.recommend()` cache check before any foreground
  readiness wait.
- If the result misses and there is no snapshot, start readiness only when it
  is not already active and wait once for the bounded timeout.
- Re-read the snapshot after that wait and report an explicit initialization
  error if it is still absent or incomplete.
- Do not perform this first-use wait for an already valid cache result.

The service's existing cache remains the source of truth. Do not add a second
recommendation cache.

**Step 4: Run the focused tests**

Run:

```bash
pytest tests/tagging/test_candidate_service.py -q
```

Expected: PASS with cache hits reporting no readiness waits and active
readiness reporting a bounded initialization error.

**Step 5: Commit**

```bash
git add src/file_tagger/tag_suggestion.py tests/tagging/test_candidate_service.py
git commit -m "Avoid blocking tag cache on readiness"
```

### Task 3: Add File Tagger-owned LM Studio idle residency

**Files:**
- Modify: `src/file_tagger/adapters/lmstudio/gateway.py`
- Test: `tests/adapters/lmstudio/test_gateway.py`

**Step 1: Write the failing residency tests**

Add tests for:

```python
def test_role_batch_reuses_owned_model_during_idle_window(...):
    ...
    assert load_count == 1
    assert unload_count == 0


def test_role_batch_swaps_owned_model_before_different_role(...):
    ...
    assert events == [
        "load:embedding",
        "operation:embedding",
        "unload:embedding-instance",
        "load:decision",
    ]


def test_idle_timer_unloads_only_matching_owned_instance(...):
    ...


def test_idle_residency_preserves_preloaded_instance(...):
    ...
```

Retain and update the existing failure/cancellation tests so failure cleanup
remains explicit when idle residency is disabled in the test or an operation
is cancelled.

**Step 2: Run the gateway tests to verify failures**

Run:

```bash
pytest tests/adapters/lmstudio/test_gateway.py -q
```

Expected: FAIL because role batches currently unload immediately and no idle
owner registry exists.

**Step 3: Implement bounded ownership state**

In `gateway.py`:

- Add a named idle-timeout default and constructor parameter.
- Add process-wide, lock-protected owned-residency state containing:
  - model key
  - instance ID
  - ownership token/generation
  - last-used monotonic timestamp
  - idle timer handle
- When releasing a role/model lease after a successful operation:
  - Preserve the owned instance and schedule an idempotent idle expiry.
  - Release the process-wide operation lease immediately.
- When reacquiring the same model:
  - Cancel/reset the idle timer.
  - Reuse the owned instance without loading or listing it as a new model.
- When acquiring another model:
  - Unload the prior owned instance before loading the replacement.
- When an idle timer fires:
  - Acquire the model lifecycle lock.
  - Verify token, instance, and idle timestamp still match.
  - Unload through a fresh event loop/gateway safe for a timer thread.
- Preserve preloaded user instances: only instance IDs recorded in the owned
  registry may be idle-unloaded.
- Keep failure and cancellation cleanup immediate unless a completed operation
  has successfully released the model into idle state.
- Make `close()` synchronously/explicitly flush File Tagger-owned residency so
  provider/model changes cannot leave stale instances behind.

Do not broaden the process lock into a session-long lock. It continues to
serialize operations, while idle residency is tracked separately.

**Step 4: Run the gateway tests**

Run:

```bash
pytest tests/adapters/lmstudio/test_gateway.py -q
```

Expected: PASS, including same-model reuse, cross-model swap, idle expiry,
ownership safety, and cancellation/failure cleanup.

**Step 5: Commit**

```bash
git add src/file_tagger/adapters/lmstudio/gateway.py tests/adapters/lmstudio/test_gateway.py
git commit -m "Keep LM Studio roles resident during idle"
```

### Task 4: Integrate provider settings with residency cleanup

**Files:**
- Modify: `src/file_tagger/modern_context.py`
- Test: `tests/test_startup_modern_integration.py`
- Test: `tests/ui/test_ai_provider_settings.py`

**Step 1: Write failing cleanup tests**

Add tests verifying:

- Switching away from LM Studio closes the old gateways and flushes owned
  residency.
- Changing LM Studio model selections closes prior gateways before new
  readiness begins.
- The published snapshot remains unavailable during the transition.

**Step 2: Run the focused tests to verify failures**

Run:

```bash
pytest tests/test_startup_modern_integration.py tests/ui/test_ai_provider_settings.py -q
```

Expected: FAIL on assertions that owned residency is flushed.

**Step 3: Wire cleanup into existing invalidation**

Use existing gateway `close()` calls as the cleanup boundary. Ensure old
candidate, decision, generation, and embedding gateways are deduplicated and
closed after snapshots are invalidated and before final readiness publication.

Do not add new provider-settings UI controls.

**Step 4: Run focused integration tests**

Run:

```bash
pytest tests/test_startup_modern_integration.py tests/ui/test_ai_provider_settings.py -q
```

Expected: PASS.

**Step 5: Commit**

```bash
git add src/file_tagger/modern_context.py tests/test_startup_modern_integration.py tests/ui/test_ai_provider_settings.py
git commit -m "Flush local model residency on provider changes"
```

### Task 5: Verify the complete suggestion path

**Files:**
- Test: `tests/tagging/test_candidate_service.py`
- Test: `tests/tagging/test_decision_service.py`
- Test: `tests/adapters/lmstudio/test_gateway.py`
- Test: `tests/test_startup_modern_integration.py`

**Step 1: Run the combined targeted suite**

Run:

```bash
pytest tests/tagging/test_candidate_service.py tests/tagging/test_decision_service.py tests/adapters/lmstudio/test_gateway.py tests/test_startup_modern_integration.py tests/ui/test_ai_provider_settings.py -q
```

Expected: PASS.

**Step 2: Run lint/type validation used by the repository**

Inspect `pyproject.toml`, then run the existing lint or type-check command for
the touched modules. Do not add tooling.

**Step 3: Review the final diff**

Run:

```bash
git diff --check
git status --short
git --no-pager diff --stat
git --no-pager diff
```

Expected: no whitespace errors, no unrelated files, and only planned files
changed.

**Step 4: Update the approved design if implementation details changed**

If verification changes the residency contract or first-use timeout, amend only
the directly related design paragraphs in
`docs/plans/2026-12-01-local-ai-readiness-design.md`.

**Step 5: Commit any final documentation adjustment**

```bash
git add docs/plans/2026-12-01-local-ai-readiness-design.md
git commit -m "Update local AI readiness lifecycle design"
```
