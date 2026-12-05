# Cloud Cost Estimation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a local, pre-execution Gemini cost estimate and confirmation gate for embedding plus tag analysis.

**Architecture:** Add an immutable, pure cost-estimation module that consumes extracted pages/chunks and provider pricing. Pause resumable indexing after extraction and chunk creation, expose the estimate through the indexing service/status widget, and persist approval in the existing checkpoint before any Gemini embed or tag call can start.

**Tech Stack:** Python 3.13, Pydantic/dataclasses, PySide6, existing SQLite indexing checkpoints, pytest.

**Spec:** `docs/superpowers/specs/2026-11-28-cloud-cost-estimation-design.md`

## Global Constraints

- Python 3.13 and the existing Windows/PySide6 architecture remain unchanged.
- Estimate preparation must perform no Gemini SDK calls, including readiness and vision calls.
- Ollama indexing and tag analysis remain free/local and do not show cost confirmation.
- The confirmation gate must survive retries and app restarts through the indexing checkpoint.
- Canceling or closing the confirmation does not start embeddings or tag analysis.
- Pricing is configured and transparent; the estimate must label its pricing version.
- RAG chat cost is out of scope for this plan.

## Review Focus

- **A Gemini job resumes from an old checkpoint:** the estimate is recalculated and approval remains false unless an approved checkpoint is reopened.
- **Zero-text or failed extraction:** no estimate or cloud call is produced.
- **A batch queues many files:** each file is either estimated independently or the batch remains blocked until the aggregate is approved.
- **Checkpoint approval is stale after provider/profile changes:** provider and model digest changes invalidate prior confirmation.
- **The estimate dialog closes or the app restarts:** no embedding call occurs without a persisted explicit approval.
- Test these cases in the tasks below.

---

### Task 1: Add Pure Cost and Token Estimation

**Files:**
- Modify: `src/file_tagger/indexing/chunker.py`
- Create: `src/file_tagger/cost_estimator.py`
- Test: `tests/test_cost_estimator.py`
- Test: `tests/indexing/test_chunker.py`

**Interfaces:**
- Consumes: `Sequence[DocumentChunk]`, an extracted `document_state: str`, provider/model names, and a `CloudPricingTable`.
- Produces:
  - `estimate_token_count(text: str) -> int`
  - `CloudCostEstimate`
  - `CostBreakdown`
  - `CloudPricingTable.for_gemini() -> CloudPricingTable`
  - `estimate_cloud_cost(chunks, document_state, provider, *, pricing=None) -> CloudCostEstimate`

**Pricing contract**

Use exact model names already defined in the Gemini gateway:

- `gemini-embedding-2`
- `gemini-4-hydrogen`
- `gemini-decision-1`

The default Gemini table will use configurable USD-per-million-token constants.
The estimate must expose `pricing_version="gemini-config-v1"` and must not hide
rate assumptions in UI copy.

- [ ] **Step 1: Write failing tests for token and cost calculations**

Create `tests/test_cost_estimator.py` with tests that:

```python
def test_estimate_token_count_is_deterministic():
    assert estimate_token_count("x" * 400) == 100

def test_gemini_estimate_counts_every_chunk_and_tag_pass():
    estimate = estimate_cloud_cost(...)
    assert estimate.provider == "gemini"
    assert estimate.embedding_tokens == 200
    assert estimate.candidate_input_tokens == 100
    assert estimate.decision_input_tokens == 100
    assert estimate.expected_output_tokens == 512
    assert estimate.estimated_usd_expected > estimate.estimated_usd_minimum

def test_ollama_estimate_is_free():
    estimate = estimate_cloud_cost(..., provider="ollama")
    assert estimate.expected_usd == 0
    assert estimate.requires_confirmation is False
```

Add a failing test in `tests/indexing/test_chunker.py` for `estimate_token_count`.

- [ ] **Step 2: Run focused tests and verify they fail**

Run: `uv run pytest tests/test_cost_estimator.py tests/indexing/test_chunker.py -q`

Expected: import errors for missing cost-estimator symbols.

- [ ] **Step 3: Publish token estimation through `chunker.py`**

Rename the private `_estimate_tokens()` implementation to public
`estimate_token_count()` and replace its internal call sites. Preserve the
existing behavior: `max(1, math.ceil(len(text) / 4))`.

- [ ] **Step 4: Implement immutable cost types in `src/file_tagger/cost_estimator.py`**

Implement `CostBreakdown`, `CloudPricingTable`, and `CloudCostEstimate` as
Pydantic `DomainRecord` types or frozen dataclasses. Add:

- `estimated_usd_minimum`
- `estimated_usd_expected`
- `estimated_usd_maximum`
- `embedding_tokens`
- `candidate_input_tokens`
- `decision_input_tokens`
- `expected_output_tokens`
- `chunk_count`
- `pricing_version`
- `requires_confirmation`
- `assumptions`

Use decimal arithmetic internally and round displayed USD to six decimal places.
The range multiplier must be configurable; default lower is `0.5x` and upper is
`2.0x` expected cost.

- [ ] **Step 5: Implement provider-neutral estimation**

`estimate_cloud_cost()` returns a $0 result for `provider="ollama"`; for
`provider="gemini"` it adds:

- chunk text tokens from `estimate_token_count()` for embeddings
- 16 extra candidate instruction tokens plus `estimate_token_count(document_state)`
- 32 extra decision instruction tokens plus `estimate_token_count(document_state)`
- an output reserve of 512 tokens

Validate provider values and reject unknown providers. The estimate must not
inspect or call SDK/gateway objects.

- [ ] **Step 6: Run focused tests and verify they pass**

Run: `uv run pytest tests/test_cost_estimator.py tests/indexing/test_chunker.py -q`

Expected: all focused tests pass.

---

### Task 2: Persist Preflight Confirmation in Indexing Checkpoints

**Files:**
- Modify: `src/file_tagger/indexing/repository.py`
- Modify: `src/file_tagger/indexing/service.py`
- Test: `tests/indexing/test_repository.py`
- Test: `tests/indexing/test_service.py`

**Interfaces**

Consumes:

- existing `JobCheckpoint` data
- `CloudCostEstimate`
- `IndexingService._profile`

Produces:

- `JobCheckpoint.cloud_confirmed: bool`
- `JobCheckpoint.confirmed_model_digest: str | None`
- `JobCheckpoint.confirmed_index_version: str | None`
- `IndexingService.confirm_cloud_cost(job_id) -> bool`
- `IndexingService.cloud_cost_estimate(job_id) -> CloudCostEstimate | None`

- [ ] **Step 1: Add failing checkpoint confirmation tests**

Test that:

```python
def test_prepared_checkpoint_defaults_to_unconfirmed(...):
    assert checkpoint.cloud_confirmed is False
    assert checkpoint.confirmed_model_digest is None

def test_confirming_wrong_model_digest_does_not_approve(...):
    assert service.confirm_cloud_cost(job_id) is False

def test_confirmed_checkpoint_remains_resumable(...):
    assert service.confirm_cloud_cost(job_id) is True
    assert checkpoint_confirmed is True
```

Pin provider/profile mismatch and app-restart behavior in the test names.

- [ ] **Step 2: Run focused tests and verify they fail**

Run: `uv run pytest tests/indexing/test_repository.py tests/indexing/test_service.py -q`

Expected: missing confirmation fields/methods and a resume that bypasses confirmation.

- [ ] **Step 3: Extend checkpoint metadata**

Add `cloud_confirmed`, `confirmed_model_digest`, and
`confirmed_index_version` to checkpoint JSON and `JobCheckpoint`. Update the
checkpoint checksum and schema validation so missing/old fields do not inherit
approval.

- [ ] **Step 4: Implement `confirm_cloud_cost`**

The repository method requires the job lease and updates the existing checkpoint
only if `confirmed_model_digest` and `confirmed_index_version` match the current
profile. Return `False` for stale/missing profile identity.

`IndexingService.confirm_cloud_cost()` obtains a fresh repository lease, calls
the repository confirmation method, and releases the job without embedding.

- [ ] **Step 5: Pause Gemini resume after extraction/chunking**

After extraction and chunk creation, if the active provider is Gemini and
`cloud_confirmed` is false, store a resumable checkpoint and return
`IndexingResult(status="awaiting_confirmation", failure={"code":
"cloud_cost_confirmation_required", ...})`. Do not enter `_run_embedding`.

On Ollama, preserve the existing immediate embedding path.

- [ ] **Step 6: Expose `cloud_cost_estimate(job_id)`**

Load the checkpoint, derive chunks and `extracted.full_markdown` document state,
and call `estimate_cloud_cost()`. Return `None` for Ollama or missing/failed
checkpoints.

- [ ] **Step 7: Run focused tests and verify they pass**

Run: `uv run pytest tests/indexing/test_repository.py tests/indexing/test_service.py -q`

Expected: no Gemini embedding starts before confirmation and stale profiles require reapproval.

---

### Task 3: Add the Confirmation Dialog and Wire it to Indexing Status

**Files:**
- Create: `src/file_tagger/ui/cost_confirmation.py`
- Modify: `src/file_tagger/ui/indexing_status.py`
- Modify: `src/file_tagger/file_tag_manager.py`
- Test: `tests/ui/test_cost_confirmation.py`
- Test: `tests/ui/test_indexing_status.py`
- Test: `tests/ui/test_modern_tag_ui.py`

**Interfaces**

Consumes:

- `IndexingStatus.finished/result`
- `CloudCostEstimate`
- `IndexingService.confirm_cloud_cost(job_id)`
- `IndexingService.resume(job_id)`

Produces:

- `CloudCostConfirmationDialog`
- `IndexingStatus.cost_confirmation_required = Signal(object)`
- `IndexingStatus.confirm_cloud_cost(job_id) -> bool`

- [ ] **Step 1: Write failing dialog tests**

Test that the dialog:

- shows expected/minimum/maximum cost and chunk count
- names `gemini-embedding-2`, `gemini-4-hydrogen`, and `gemini-decision-1`
- approves only through the dialog's explicit accept action
- disables/cancels cleanly

- [ ] **Step 2: Run UI tests and verify they fail**

Run: `uv run pytest tests/ui/test_cost_confirmation.py tests/ui/test_indexing_status.py -q`

Expected: missing dialog and confirmation signal.

- [ ] **Step 3: Implement `CloudCostConfirmationDialog`**

Create a modal PySide6 dialog in `src/file_tagger/ui/cost_confirmation.py`.
Use label/copy no raw API keys or request payloads. Provide `Cancel` and
`Start Gemini Processing`; return `QDialog.Accepted` only for the explicit
start action.

- [ ] **Step 4: Wire `IndexingStatus`**

When `_complete()` receives `status="awaiting_confirmation"`, emit
`cost_confirmation_required` with `{job_id, estimate}` and set the phase to
`"Awaiting cost confirmation"`. Do not emit normal `"completed"` behavior.

Add `confirm_cloud_cost(job_id)` that calls the service confirmation method,
then resumes the job. If confirmation fails, show a resumable stale-profile
failure and do not proceed.

- [ ] **Step 5: Add main-window confirmation handling**

In `file_tag_manager.py`, connect `cost_confirmation_required` to a handler
that opens `CloudCostConfirmationDialog`, confirms with
`indexing_status.confirm_cloud_cost(job_id)` on accept, and leaves the job queued
on cancel.

- [ ] **Step 6: Verify UI tests**

Run:

`uv run pytest tests/ui/test_cost_confirmation.py tests/ui/test_indexing_status.py tests/ui/test_modern_tag_ui.py -q`

Expected: the estimate dialog appears after extraction and no embedded job starts
before explicit acceptance.

---

### Task 4: Add Tag-Analysis Confirmation for Direct Tag Suggestions

**Files:**
- Modify: `src/file_tagger/tag_suggestion.py`
- Modify: `src/file_tagger/tagging/candidate_service.py`
- Test: `tests/tagging/test_candidate_service.py`
- Test: `tests/test_modern_context.py`

**Interfaces**

Consumes:

- `CloudCostEstimate` for the extracted document state
- existing `CandidateService.recommend()`

Produces:

- `TagSuggestionPreflight` result or callback
- `CandidateService.recommend(..., cost_confirmed: bool=False)`

- [ ] **Step 1: Add failing tag-suggestion preflight tests**

Test that Gemini candidate/decision calls are blocked without confirmation,
that Ollama calls remain unchanged, and that a cached recommendation does not
require a new cloud call.

- [ ] **Step 2: Run focused tests and verify they fail**

Run: `uv run pytest tests/tagging/test_candidate_service.py tests/test_modern_context.py -q`

Expected: candidate/decision calls currently start without a confirmation flag.

- [ ] **Step 3: Gate Gemini tag analysis**

Before `_generate_candidates` or `decide_tags()`, if provider is Gemini and
`cost_confirmed` is false, raise a dedicated preflight error or return a
preflight result that contains `CloudCostEstimate`. The estimate must not call
the gateway.

Keep cached recommendations available without cloud calls.

- [ ] **Step 4: Add direct UI hook only if needed**

If tag suggestion can be invoked outside indexing, route the estimate through
`TagSuggester` and reuse `CloudCostConfirmationDialog`; otherwise leave the
indexing preflight as the one confirmation and document that tag suggestions
reuse the approved pass.

- [ ] **Step 5: Verify focused tests**

Run: `uv run pytest tests/tagging/test_candidate_service.py tests/test_modern_context.py -q`

Expected: Gemini tag analysis cannot run unconfirmed, and cached/Ollama behavior remains unchanged.

---

### Task 5: Documentation and Final Verification

**Files:**
- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-11-28-cloud-cost-estimation-design.md`
- Test: `tests/ui/test_cost_confirmation.py`
- Test: `tests/test_cost_estimator.py`
- Test: `tests/indexing/test_service.py`
- Test: `tests/tagging/test_candidate_service.py`

- [ ] **Step 1: Update README**

Add a short Gemini cost-preflight section explaining that estimates appear after
local extraction, cloud calls remain paused until approval, estimates are ranges,
Ollama is unchanged, and RAG is not included.

- [ ] **Step 2: Run the smallest complete verification suite**

Run:

`uv run pytest tests/test_cost_estimator.py tests/indexing/test_repository.py tests/indexing/test_service.py tests/ui/test_cost_confirmation.py tests/ui/test_indexing_status.py tests/tagging/test_candidate_service.py -q`

- [ ] **Step 3: Run lint/type checks**

Run:

`uv run ruff check src tests`

`uv run mypy src`

- [ ] **Step 4: Review and commit**

Review the diff for provider leakage, stale checkpoint approval, and any cloud call
in preflight code. Commit with a focused feature message and the required
Co-authored-by trailer.
