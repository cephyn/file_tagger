# Directory Batch Gemini Confirmation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the directory tag-analysis popup plus every per-file indexing popup with one persisted Gemini batch cost confirmation for the complete directory operation.

**Architecture:** Add a pure aggregate batch-estimation model, persist one batch approval keyed by provider/profile/index/source identity, collect the local document and chunk signatures for every eligible file before the popup, then attach that approved batch identity to the queued indexing jobs so they resume without emitting per-file confirmation dialogs.

**Tech Stack:** Python 3.13, Pydantic/dataclasses, PySide6, SQLAlchemy/Alembic, existing indexing checkpoints, pytest/pytest-qt.

**Spec:** `docs/superpowers/specs/2026-11-29-directory-batch-gemini-cost-design.md`

## Global Constraints

- Gemini directory scans show exactly one cloud-cost confirmation before Gemini tag analysis or Gemini embedding calls begin.
- The one estimate covers the complete approved batch: tag analysis plus embedding for every eligible file.
- Ollama scans remain free and require no batch confirmation.
- Cancellation, app restart, provider/model/profile/index digest changes, and source changes invalidate or block the batch without cloud calls.
- Existing single-file indexing confirmation remains unchanged outside directory batch operations.
- RAG chat cost remains outside the batch estimate.
- The estimate must be locally prepared and must expose a pricing version and assumptions.
- Cached tag recommendations remain usable without another Gemini candidate/decision call.
- Unsupported or unreadable files remain reported/skipped and must not block other supported files.
- The batch approval must survive retries and app restarts through persistent SQLite state.

## Review Focus

- **A Gemini directory scan queues many files:** exactly one aggregate popup appears, not one tag popup plus one popup per indexing job.
- **A batch is canceled:** no tag candidate/decision call, no embedding call, and no approved checkpoint is persisted.
- **The app restarts after partial batch progress:** approved jobs resume, but stale or missing batch identity requires a fresh aggregate estimate.
- **Provider/profile/model/index changes after approval:** every queued job rejects the old batch approval and requires reapproval.
- **A source file changes during preflight or indexing:** its job rejects stale approval and the other unchanged jobs remain resumable.
- **One file is unsupported:** it is identified and skipped; supported files remain estimated and processed.

---

### Task 1: Add Aggregate Directory Batch Cost Estimation

**Files:**
- Modify: `src/file_tagger/cost_estimator.py`
- Modify: `src/file_tagger/tagging/directory_scan.py`
- Test: `tests/test_cost_estimator.py`
- Test: `tests/tagging/test_directory_scan.py`

**Interfaces:**

- Consumes:
  - `document_states: Sequence[str]`
  - `chunks_by_file: Sequence[Sequence[DocumentChunk]]`
  - provider name and optional pricing table
- Produces:
  - `estimate_directory_gemini_batch_cost(document_states, chunks_by_file, provider, *, pricing=None) -> CloudCostEstimate`
  - `DirectoryGeminiBatchEstimate.file_count`
  - `DirectoryGeminiBatchEstimate.approved_source_digest`
  - `DirectoryGeminiBatchEstimate` remains immutable

- [ ] **Step 1: Write failing aggregate batch-estimate tests**

Add tests that assert:

```python
def test_directory_batch_estimate_includes_embeddings_and_tag_analysis():
    estimate = estimate_directory_gemini_batch_cost(
        ("x" * 400, "y" * 800),
        (
            (chunk("x" * 400),),
            (chunk("y" * 400), chunk("y" * 400)),
        ),
        provider="gemini",
    )

    assert estimate.file_count == 2
    assert estimate.chunk_count == 3
    assert estimate.embedding_tokens == 300
    assert estimate.candidate_input_tokens == 332
    assert estimate.decision_input_tokens == 364
    assert estimate.expected_output_tokens == 1024
```

Also add:

- Ollama batch estimate has zero cost and no confirmation.
- unknown providers raise `ValueError`.
- source digest is deterministic for identical file paths, hashes, document states, and chunk hashes.
- changing one source hash changes `approved_source_digest`.

- [ ] **Step 2: Run focused tests and verify they fail**

Run:

`uv run pytest tests/test_cost_estimator.py tests/tagging/test_directory_scan.py -q`

Expected: missing aggregate estimate symbol/types.

- [ ] **Step 3: Implement `estimate_directory_gemini_batch_cost`**

Sum existing provider pricing:

- all chunk text tokens for `gemini-embedding-2`
- one candidate pass for each document state
- one decision pass for each document state
- `512` output tokens per file
- optional standalone-vision reserves only when the batch contains approved standalone Gemini image jobs

Expose `file_count`, `approved_source_digest`, and existing immutable cost fields.
Do not inspect or call SDK/gateway objects.

- [ ] **Step 4: Add batch identity to `DirectoryScanPreflight`**

Extend the preflight to carry:

- `estimate: CloudCostEstimate`
- `batch_source_digest: str`
- `chunks_by_file: Mapping[str, tuple[DocumentChunk, ...]]`
- `skipped_files`

The batch source digest must include every supported file path, file hash, document state digest, chunk hash, provider, and index identity.

- [ ] **Step 5: Run focused tests and verify they pass**

Run:

`uv run pytest tests/test_cost_estimator.py tests/tagging/test_directory_scan.py -q`

Expected: aggregate token/cost/source-digest tests pass.

---

### Task 2: Persist One Gemini Directory Batch Approval

**Files:**
- Create: `alembic/versions/0012_directory_gemini_batch_approval.py`
- Modify: `src/file_tagger/persistence/models.py`
- Modify: `src/file_tagger/indexing/repository.py`
- Modify: `src/file_tagger/indexing/service.py`
- Test: `tests/persistence/test_schema.py`
- Test: `tests/indexing/test_repository.py`
- Test: `tests/indexing/test_service.py`

**Interfaces:**

- Produces:
  - `GeminiDirectoryBatchApproval` Pydantic/domain record
  - `IndexingRepository.create_gemini_directory_batch_approval(...) -> GeminiDirectoryBatchApproval`
  - `IndexingRepository.load_gemini_directory_batch_approval(batch_id) -> GeminiDirectoryBatchApproval | None`
  - `IndexingService.prepare_gemini_directory_batch(file_paths) -> GeminiDirectoryBatchEstimate`
  - `IndexingService.approve_gemini_directory_batch(batch_id) -> bool`
  - `IndexingService.batch_approval_is_valid(job_id) -> bool`

- [ ] **Step 1: Write failing persistence and stale-approval tests**

Test that:

```python
def test_directory_batch_approval_defaults_to_unapproved():
    approval = repository.create_gemini_directory_batch_approval(...)
    assert approval.approved is False


def test_directory_batch_approval_is_stale_after_profile_change():
    assert service.approve_gemini_directory_batch(batch_id) is True
    profile = changed_profile
    assert service.batch_approval_is_valid(job_id) is False


def test_directory_batch_approval_is_stale_after_source_change():
    assert service.batch_approval_is_valid(job_id) is True
    source.write_text("changed")
    assert service.batch_approval_is_valid(job_id) is False
```

Add:

- app-restart approval load test
- cancel leaves approval unapproved
- exact batch file set cannot gain/remove a file after approval
- provider mismatch rejects approval

- [ ] **Step 2: Run focused persistence/index tests and verify they fail**

Run:

`uv run pytest tests/persistence/test_schema.py tests/indexing/test_repository.py tests/indexing/test_service.py -q`

Expected: missing approval model/migration/service methods.

- [ ] **Step 3: Add the batch approval migration/table**

Create SQLite table fields:

- `batch_id`
- `approved`
- `provider`
- `model_digest`
- `index_version`
- `source_digest`
- `file_count`
- `pricing_version`
- `estimate_usd_expected`
- `estimate_usd_minimum`
- `estimate_usd_maximum`
- timestamps

Add a unique constraint on `batch_id`.

- [ ] **Step 4: Implement repository approval operations**

Store approval atomically. Loading after app restart must validate JSON/checksum
and return `None` for missing/invalid records.

Create no cloud SDK objects during repository operations.

- [ ] **Step 5: Implement service batch validation**

`approve_gemini_directory_batch()` obtains the current profile/index identity,
requires exact batch source digest, and persists `approved=True`.
`batch_approval_is_valid(job_id)` checks provider, digest, index version,
source signature, and approved state.

- [ ] **Step 6: Run focused persistence/index tests and verify they pass**

Run:

`uv run pytest tests/persistence/test_schema.py tests/indexing/test_repository.py tests/indexing/test_service.py -q`

Expected: approval, restart, stale-profile, stale-source, and provider mismatch tests pass.

---

### Task 3: Reuse One Aggregate Popup for Directory Tagging and Embeddings

**Files:**
- Modify: `src/file_tagger/ui/directory_scan.py`
- Modify: `src/file_tagger/file_tag_manager.py`
- Modify: `src/file_tagger/ui/cost_confirmation.py`
- Modify: `src/file_tagger/ui/indexing_status.py`
- Test: `tests/test_directory_scanning.py`
- Test: `tests/ui/test_cost_confirmation.py`
- Test: `tests/ui/test_indexing_status.py`

**Interfaces:**

- Consumes:
  - persisted batch approval
  - aggregate batch estimate
  - changed file paths queued for modern indexing
- Produces:
  - exactly one `CloudCostConfirmationDialog` per Gemini directory operation
  - `IndexingStatus.start_many(paths, batch_id=...)`
  - no per-file `cost_confirmation_required` signal while a valid batch approval exists

- [ ] **Step 1: Write failing one-popup tests**

Test that:

```python
def test_gemini_directory_batch_shows_one_popup_and_starts_all_jobs():
    assert shown_cost_dialogs == 1
    assert queued_jobs == 3
    assert per_file_popups == 0


def test_cancel_directory_batch_shows_no_secondary_popup():
    assert shown_cost_dialogs == 1
    assert queued_jobs == ()
    assert no_gemini_calls


def test_stale_directory_batch_restart_requires_one_new_popup():
    assert shown_cost_dialogs == 1
```

Pin:

- directory aggregate estimate includes tag analysis and embeddings
- direct single-file indexing confirmation remains independent
- Ollama emits no confirmation
- unsupported files do not add estimated chunks or file count

- [ ] **Step 2: Run UI tests and verify they fail**

Run:

`uv run pytest tests/test_directory_scanning.py tests/ui/test_cost_confirmation.py tests/ui/test_indexing_status.py -q`

Expected: existing code emits individual indexing confirmations or no aggregate batch approval binding.

- [ ] **Step 3: Bind batch approval to directory job queue**

`_index_modern_files(changed_paths)` must pass the approved batch ID into
`IndexingStatus.start_many(paths, batch_id=...)`.
The status widget must call `batch_approval_is_valid(job_id)` before its existing
`awaiting_confirmation` logic. If valid, confirm the checkpoint without emitting
`cost_confirmation_required`.

Do not let `start_many()` queue jobs before the directory batch is accepted.

- [ ] **Step 4: Convert directory estimate to combined copy**

Update `CloudCostConfirmationDialog` to show batch-specific text:

- eligible file count
- chunks across batch
- candidate, decision, embedding, and output token totals
- `Includes tag analysis and embeddings for the complete directory batch`

Keep per-file dialog copy for direct single-file indexing.

- [ ] **Step 5: Run UI tests and verify they pass**

Run:

`uv run pytest tests/test_directory_scanning.py tests/ui/test_cost_confirmation.py tests/ui/test_indexing_status.py -q`

Expected: one popup in Gemini directory mode, no per-file popups for valid batch jobs,
and cancellation starts no jobs.

---

### Task 4: Documentation and Full Verification

**Files:**
- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-11-29-directory-batch-gemini-cost-design.md`
- Modify: `docs/superpowers/specs/2026-11-28-cloud-cost-estimation-design.md`
- Test: focused suites and full suite

- [ ] **Step 1: Update documentation**

Explain that Gemini directory scans show one aggregate cost confirmation covering:

- directory tag analysis
- embeddings for every eligible file
- one approval persisted across the batch

Explain that direct single-file indexing retains its own confirmation.

- [ ] **Step 2: Run focused verification**

Run:

`uv run pytest tests/test_cost_estimator.py tests/tagging/test_directory_scan.py tests/persistence/test_schema.py tests/indexing/test_repository.py tests/indexing/test_service.py tests/test_directory_scanning.py tests/ui/test_cost_confirmation.py tests/ui/test_indexing_status.py -q`

- [ ] **Step 3: Run lint and full suite**

Run:

`uv run ruff check src tests`

`uv run pytest -q`

- [ ] **Step 4: Review and commit**

Review for:

- exactly one Gemini popup per directory operation
- no stale batch approval
- no provider/profile/source mismatch bypass
- no per-file popup on valid batch approval
- unsupported-file reporting and supported-file continuation
