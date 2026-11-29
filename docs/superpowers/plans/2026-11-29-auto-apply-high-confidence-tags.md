# Directory Scan Auto-Tagging Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make directory scans automatically apply accepted tag recommendations with confidence 0.90 or higher after showing one aggregate cloud-cost estimate for the complete scan.

**Architecture:** Split directory scanning into a local preflight phase and an approved analysis phase. Preflight discovers eligible files, extracts local document state, and produces one provider-aware cost estimate without making provider calls; after explicit approval, typed recommendations are classified into auto-apply and manual-review sets, committed as one legacy/modern tag transaction, and followed by the existing resumable indexing flow.

**Tech Stack:** Python 3.13, PySide6 `QThread` and signals, Pydantic/domain records, SQLAlchemy, existing `estimate_cloud_cost()`, pytest/pytest-qt.

**Spec:** `docs/superpowers/specs/2026-11-28-cloud-cost-estimation-design.md`, extended by this requirement: directory scans aggregate one tag-analysis estimate and auto-apply only accepted recommendations whose confidence is greater than or equal to `0.90`.

## Global Constraints

- The auto-apply threshold is inclusive: `confidence >= 0.90`.
- A recommendation is auto-applicable only when `decision == "accept"` and `confidence >= 0.90`; review and reject decisions never auto-apply.
- Directory preflight performs local extraction and cost calculation only. It must not call Gemini readiness, embeddings, generation, vision, or decision APIs.
- Gemini directory analysis remains blocked until the user explicitly approves the aggregate estimate once for that scan.
- Canceling the estimate or closing the application starts no Gemini analysis for files in that scan.
- Ollama scans remain local, require no cost confirmation, and preserve their existing behavior.
- Cached Gemini recommendations remain usable without a new cloud call.
- Existing tags are resolved case/Unicode-normalized and are never duplicated.
- Auto-apply changes use one database commit for the scan and preserve the existing best-effort legacy-to-modern synchronization.
- High-confidence files may still have lower-confidence recommendations shown for manual review.
- The existing per-file indexing cost gate remains authoritative for any subsequent Gemini embedding calls; approval of the directory tag-analysis estimate must not approve indexing.
- RAG chat remains outside this scan estimate.

## Review Focus

- **A Gemini directory scan:** the aggregate estimate is shown before the first generation, embedding, or decision call.
- **Exactly `0.90` confidence:** an accepted decision auto-applies; `0.899999` does not.
- **A model chooses `review` at `0.95`:** it remains manual even though the numeric confidence exceeds the threshold.
- **A source file changes after preflight:** do not apply recommendations derived from stale local state; report that file as a resumable scan error.
- **A scan includes cached and uncached files:** the estimate remains conservative, no cache-only file requires a cloud call, and no cloud call bypasses approval.
- **An auto-created tag differs only by case or Unicode form:** reuse the existing tag instead of inserting a duplicate.

---

### Task 1: Add Batch Cost Estimation and Scan Domain Types

**Files:**
- Create: `src/file_tagger/tagging/directory_scan.py`
- Modify: `src/file_tagger/cost_estimator.py`
- Test: `tests/test_cost_estimator.py`
- Test: `tests/tagging/test_directory_scan.py`

**Interfaces:**

- Consumes: one or more local document-state strings, a provider, and optional `CloudPricingTable`.
- Produces:
  - `estimate_tag_analysis_cost(document_states: Sequence[str], provider: str, *, pricing: CloudPricingTable | None = None) -> CloudCostEstimate`
  - `AUTO_APPLY_CONFIDENCE_THRESHOLD = 0.90`
  - immutable `DirectoryScanFile(path: str, document_state: str, file_hash: str, size: int, modified_ns: int)`
  - immutable `DirectoryScanPreflight(files: tuple[DirectoryScanFile, ...], provider: CostProvider, estimate: CloudCostEstimate)`
  - immutable `DirectoryScanResult(file_decisions: dict[str, tuple[TagDecision, ...]])`
  - `partition_directory_decisions(result: DirectoryScanResult, *, threshold: float = AUTO_APPLY_CONFIDENCE_THRESHOLD) -> tuple[dict[str, tuple[TagDecision, ...]], dict[str, tuple[TagDecision, ...]]]`

- [ ] **Step 1: Write failing aggregate-estimate tests**

Add to `tests/test_cost_estimator.py`:

```python
def test_tag_analysis_estimate_sums_every_gemini_file() -> None:
    estimate = estimate_tag_analysis_cost(
        ("a" * 400, "b" * 800),
        provider="gemini",
    )

    assert estimate.chunk_count == 0
    assert estimate.candidate_input_tokens == 3 * 100 + 2 * 16
    assert estimate.decision_input_tokens == 3 * 100 + 2 * 32
    assert estimate.expected_output_tokens == 2 * 512


def test_tag_analysis_estimate_is_free_for_ollama() -> None:
    estimate = estimate_tag_analysis_cost(
        ("first", "second"),
        provider="ollama",
    )

    assert estimate.estimated_usd_expected == Decimal("0")
    assert estimate.requires_confirmation is False
```

- [ ] **Step 2: Write failing decision-partition tests**

Add focused tests in `tests/tagging/test_directory_scan.py`:

```python
def test_partition_auto_applies_accepted_tag_at_threshold() -> None:
    result = make_scan_result(
        "file.txt",
        TagDecision(tag="tax", decision="accept", confidence=0.90),
    )

    auto_apply, manual_review = partition_directory_decisions(result)

    assert [item.tag for item in auto_apply["file.txt"]] == ["tax"]
    assert manual_review == {}


def test_partition_keeps_review_decision_manual_even_above_threshold() -> None:
    result = make_scan_result(
        "file.txt",
        TagDecision(tag="tax", decision="review", confidence=0.95),
    )

    auto_apply, manual_review = partition_directory_decisions(result)

    assert auto_apply == {}
    assert [item.tag for item in manual_review["file.txt"]] == ["tax"]


def test_partition_never_auto_applies_below_threshold() -> None:
    result = make_scan_result(
        "file.txt",
        TagDecision(tag="tax", decision="accept", confidence=0.899999),
    )

    auto_apply, manual_review = partition_directory_decisions(result)

    assert auto_apply == {}
    assert [item.tag for item in manual_review["file.txt"]] == ["tax"]
```

- [ ] **Step 3: Run focused tests and verify they fail**

Run:

`uv run pytest tests/test_cost_estimator.py tests/tagging/test_directory_scan.py -q`

Expected: import errors for `estimate_tag_analysis_cost` and the directory-scan types.

- [ ] **Step 4: Implement aggregate tag-analysis estimation**

Implement `estimate_tag_analysis_cost()` in `src/file_tagger/cost_estimator.py` by reusing the existing Gemini pricing constants and token approximation. Sum one candidate pass, one decision pass, and one 512-token output reserve per document state. Do not include embedding or vision roles, do not inspect a gateway, and return the existing Ollama zero-cost shape for `provider="ollama"`.

- [ ] **Step 5: Implement immutable scan types and partitioning**

Add `DirectoryScanFile`, `DirectoryScanPreflight`, and `DirectoryScanResult` as frozen Pydantic/domain records or frozen dataclasses. Implement `partition_directory_decisions()` so only accepted decisions at or above the inclusive threshold enter `auto_apply`; accepted decisions below the threshold and all review decisions enter `manual_review`; reject decisions are omitted.

- [ ] **Step 6: Run focused tests and verify they pass**

Run:

`uv run pytest tests/test_cost_estimator.py tests/tagging/test_directory_scan.py -q`

Expected: all aggregate-estimate and exact-threshold tests pass.

---

### Task 2: Add a Local-Only Directory Preflight to `TagSuggester`

**Files:**
- Modify: `src/file_tagger/tag_suggestion.py`
- Test: `tests/test_modern_context.py`
- Test: `tests/tagging/test_directory_scan.py`

**Interfaces:**

- Consumes: eligible file paths, the active runtime provider, and the existing local cache/session dependencies.
- Produces:
  - `TagSuggester.prepare_directory_scan(file_paths: Sequence[str]) -> DirectoryScanPreflight`
  - `TagSuggester.recommend_preflight_tags(preflight: DirectoryScanPreflight, *, force_refresh: bool = False, cost_confirmed: bool = False) -> DirectoryScanResult`

- [ ] **Step 1: Add failing preflight tests**

Add tests proving:

```python
def test_prepare_gemini_directory_scan_makes_no_provider_calls(...) -> None:
    preflight = suggester.prepare_directory_scan([first, second])

    assert preflight.provider == "gemini"
    assert preflight.estimate.requires_confirmation is True
    assert gateway.calls == []


def test_gemini_preflight_rejects_unconfirmed_analysis(...) -> None:
    preflight = suggester.prepare_directory_scan([first])

    with pytest.raises(CloudCostConfirmationRequiredError):
        suggester.recommend_preflight_tags(
            preflight,
            cost_confirmed=False,
        )


def test_ollama_preflight_does_not_require_confirmation(...) -> None:
    preflight = suggester.prepare_directory_scan([first])

    assert preflight.provider == "ollama"
    assert preflight.estimate.requires_confirmation is False
```

- [ ] **Step 2: Add source-stability and cache-boundary tests**

Pin these cases in `tests/tagging/test_directory_scan.py`:

- changing `size` or `st_mtime_ns` after preflight raises a dedicated `DirectoryScanSourceChangedError` before a gateway call;
- a valid Gemini recommendation cache is returned without calling Gemini when `cost_confirmed` is false;
- a cache miss with Gemini raises `CloudCostConfirmationRequiredError` before any provider call.

- [ ] **Step 3: Run focused tests and verify they fail**

Run:

`uv run pytest tests/tagging/test_directory_scan.py tests/test_modern_context.py -q`

Expected: missing preflight methods and source-stability error.

- [ ] **Step 4: Implement local preflight preparation**

In `TagSuggester.prepare_directory_scan()`, resolve each canonical path, record source size and modification time, compute `_document_state()` and `_file_hash()`, and determine the active provider from existing runtime helpers. Build the aggregate estimate with `estimate_tag_analysis_cost()`. Do not instantiate or access a model gateway in this method.

- [ ] **Step 5: Implement approved batch recommendation**

Validate every preflight source signature before analysis. Resolve the typed `CandidateService` as the current single-file path does, but pass each saved document state, file hash, and `cost_confirmed`. Preserve the cache-first path. For Gemini, reject an unconfirmed cache miss with the preflight aggregate estimate; do not replace it with an individual estimate at this boundary.

- [ ] **Step 6: Run focused tests and verify they pass**

Run:

`uv run pytest tests/tagging/test_directory_scan.py tests/test_modern_context.py -q`

Expected: local preflight has zero provider calls, Gemini cache misses remain gated, cache hits remain available, and source changes are rejected.

---

### Task 3: Convert Directory Scanning to a Two-Phase UI Workflow

**Files:**
- Create: `src/file_tagger/ui/directory_scan.py`
- Modify: `src/file_tagger/file_tag_manager.py`
- Modify: `tests/test_directory_scanning.py`
- Test: `tests/ui/test_cost_confirmation.py`

**Interfaces:**

- Consumes: directory path, a dedicated SQLAlchemy session factory/bind, `DirectoryScanPreflight | None`, and `cost_confirmed`.
- Produces:
  - `DirectoryScanWorker.preflight_ready = Signal(object)`
  - `DirectoryScanWorker.scan_finished = Signal(object)`
  - `DirectoryScanWorker.scan_error = Signal(str)`
  - `FileTagManager.prepare_directory_scan(preflight: DirectoryScanPreflight) -> None`
  - `FileTagManager.continue_directory_scan(preflight: DirectoryScanPreflight) -> None`

- [ ] **Step 1: Add failing UI/workflow tests**

Extend `tests/test_directory_scanning.py` to assert:

```python
def test_gemini_directory_scan_requests_one_aggregate_estimate(
    ...,
) -> None:
    manager.scan_directory_for_untagged()

    assert shown_estimates == [preflight.estimate]
    assert recommendation_calls == []


def test_accepting_directory_estimate_starts_approved_analysis(...) -> None:
    manager.prepare_directory_scan(preflight)

    assert started_workers == [(preflight, True)]


def test_canceling_directory_estimate_does_not_start_analysis(...) -> None:
    manager.prepare_directory_scan(preflight)

    assert started_workers == []
```

Also preserve the existing tests for recursive hidden-file filtering, overlapping scans, worker cancellation, dedicated sessions, and result capture.

- [ ] **Step 2: Add dialog batch-copy test**

In `tests/ui/test_cost_confirmation.py`, pass an aggregate estimate with three document states and assert the dialog communicates that the estimate covers the directory scan, not a single file. Pin the title/copy without requiring screenshots.

- [ ] **Step 3: Run focused tests and verify they fail**

Run:

`uv run pytest tests/test_directory_scanning.py tests/ui/test_cost_confirmation.py -q`

Expected: missing worker/preflight APIs and no aggregate confirmation path.

- [ ] **Step 4: Extract the directory worker**

Move the current nested `ScanThread` into `src/file_tagger/ui/directory_scan.py`. The worker receives a preflight on phase two; phase one discovers untagged/untagged-database files, creates `TagSuggester.prepare_directory_scan(...)`, and emits `preflight_ready` if Gemini confirmation is required. For Ollama, proceed directly to approved analysis.

- [ ] **Step 5: Add the one-time manager confirmation path**

In `file_tag_manager.py`, connect `preflight_ready` to a handler that opens `CloudCostConfirmationDialog` exactly once for the directory estimate. Cancel leaves the scan stopped with a clear status. Accept starts a replacement worker with the same preflight and `cost_confirmed=True`. Do not reuse or persist this approval for other scans.

- [ ] **Step 6: Preserve progress, cancellation, and dedicated-session behavior**

Ensure preflight and analysis emit progress against the eligible file count, retain cancellation checks between files, close dedicated sessions in `finally`, and prevent a stale worker result from replacing a newer scan. Keep the existing overlap guard.

- [ ] **Step 7: Run focused tests and verify they pass**

Run:

`uv run pytest tests/test_directory_scanning.py tests/ui/test_cost_confirmation.py -q`

Expected: one aggregate Gemini prompt, zero analysis on cancel, and approved Ollama/Gemini scans continue without regressions.

---

### Task 4: Auto-Apply High-Confidence Decisions and Preserve Review

**Files:**
- Modify: `src/file_tagger/file_tag_manager.py`
- Modify: `tests/test_directory_scanning.py`
- Test: `tests/ui/test_modern_tag_ui.py`

**Interfaces:**

- Consumes: `DirectoryScanResult`, the scan directory path, and the main-window database session.
- Produces:
  - `FileTagManager.apply_directory_scan_result(result: DirectoryScanResult, directory_path: str) -> None`
  - normalized suggestion maps for the remaining manual-review dialog

- [ ] **Step 1: Add failing auto-application tests**

Add tests proving:

```python
def test_apply_scan_result_auto_applies_only_accepted_090(
    ...,
) -> None:
    result = scan_result(
        "file.txt",
        TagDecision(tag="tax", decision="accept", confidence=0.90),
        TagDecision(tag="finance", decision="accept", confidence=0.89),
        TagDecision(tag="receipt", decision="review", confidence=0.99),
    )

    manager.apply_directory_scan_result(result, directory)

    assert applied["file.txt"] == ("tax",)
    assert remaining["file.txt"] == {
        "finance": 0.89,
        "receipt": 0.99,
    }
```

Also test:

- an existing tag with equivalent normalized spelling is reused;
- duplicate recommendations do not create duplicate `FileTag` rows;
- all auto-applied tag/file changes are included in one `_commit_legacy_changes` call;
- only files that received an auto-applied tag are queued for the existing modern indexing gate;
- the remaining review dialog opens when there are no auto-applied changes but manual suggestions exist;
- a source changed after preflight is shown as an error and receives no tags.

- [ ] **Step 2: Run focused tests and verify they fail**

Run:

`uv run pytest tests/test_directory_scanning.py tests/ui/test_modern_tag_ui.py -q`

Expected: the manager lacks `apply_directory_scan_result` and current dialog payloads do not distinguish auto-applicable decisions.

- [ ] **Step 3: Implement atomic auto-application**

Connect `DirectoryScanWorker.scan_finished` to `apply_directory_scan_result()`. Partition through the Task 1 helper, apply all high-confidence tags through the existing `apply_tags_to_file()` path, commit once through `_commit_legacy_changes()`, and queue only changed file paths through `_index_modern_files()`. Do not call the commit/index path when no tags changed.

- [ ] **Step 4: Convert the remainder to the review dialog**

Convert accepted-below-threshold and review decisions to the current `{file_path: {tag: confidence}}` review shape. Auto-applied recommendations must not be shown as pending on the same scan. Keep a file in the dialog if it has any remaining manual decisions.

- [ ] **Step 5: Add a truthful completion summary**

Show one concise completion summary containing:

- eligible files scanned;
- files auto-tagged;
- distinct tags auto-applied;
- files remaining for review;
- Gemini cost-confirmation cancellation, if the user canceled.

Do not claim files were tagged when all recommendations were duplicates or rejected.

- [ ] **Step 6: Run focused tests and verify they pass**

Run:

`uv run pytest tests/test_directory_scanning.py tests/ui/test_modern_tag_ui.py -q`

Expected: only inclusive accepted `0.90+` decisions auto-apply, lower/review decisions remain visible, and synchronization/indexing happens only for changed files.

---

### Task 5: Document the Behavior and Verify the Feature

**Files:**
- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-11-28-cloud-cost-estimation-design.md`
- Test: the focused suites listed below

- [ ] **Step 1: Update user documentation**

Add a directory-scan section to `README.md` explaining:

- accepted tags at confidence `0.90` or higher are applied automatically;
- accepted tags below `0.90`, review decisions, and ambiguous results remain manual;
- Gemini shows one aggregate estimate before directory analysis;
- Cancel makes no Gemini calls for that scan;
- subsequent modern indexing uses its existing separate confirmation gate;
- Ollama scans remain local and free.

- [ ] **Step 2: Update the existing cost specification**

Add the directory-scan aggregate to the cost design's goal, selected design, and implementation notes. State explicitly that the directory approval covers tag analysis only and never grants approval for embeddings or RAG.

- [ ] **Step 3: Run the complete focused verification suite**

Run:

`uv run pytest tests/test_cost_estimator.py tests/tagging/test_directory_scan.py tests/tagging/test_candidate_service.py tests/test_modern_context.py tests/test_directory_scanning.py tests/ui/test_cost_confirmation.py tests/ui/test_modern_tag_ui.py -q`

Expected: all focused tests pass, including existing cache, Gemini confirmation, directory recursion, and modern synchronization coverage.

- [ ] **Step 4: Run lint and type checks**

Run:

`uv run ruff check src tests`

`uv run mypy src`

Expected: no new lint or type errors.

- [ ] **Step 5: Review the finished diff**

Review for:

- provider calls reachable before directory confirmation;
- threshold use inconsistent with inclusive `>= 0.90`;
- scan approval accidentally approving indexing or RAG;
- duplicate tag creation under concurrent/case-normalized suggestions;
- worker-thread use of the shared UI database session;
- stale-worker signals modifying the current scan.

- [ ] **Step 6: Commit the feature**

```bash
git add src/file_tagger/cost_estimator.py src/file_tagger/tagging/directory_scan.py src/file_tagger/tag_suggestion.py src/file_tagger/ui/directory_scan.py src/file_tagger/file_tag_manager.py tests/test_cost_estimator.py tests/tagging/test_directory_scan.py tests/test_modern_context.py tests/test_directory_scanning.py tests/ui/test_cost_confirmation.py tests/ui/test_modern_tag_ui.py README.md docs/superpowers/specs/2026-11-28-cloud-cost-estimation-design.md
git commit -m "feat: auto-apply high-confidence directory tags"
```

