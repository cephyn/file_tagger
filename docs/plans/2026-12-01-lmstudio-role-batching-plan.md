# LM Studio Role-Batching Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make one-file LM Studio tag suggestions execute all operations for each model role before unloading that role.

**Architecture:** Add a reusable LM Studio role-batch context to the gateway. The candidate service will enter embedding, generation, and decision batches separately, while cache hits skip unneeded role batches. The existing process-wide lease lock and ownership rules remain authoritative, so only one role is loaded at a time.

**Tech Stack:** Python 3.13, asyncio, httpx, Pydantic, pytest, LM Studio native `/api/v1/models`, `/api/v1/models/load`, `/api/v1/models/unload`, `/v1/embeddings`, `/v1/chat/completions`, and `/v1/systemone`.

---

## Existing Behavior to Preserve

- Catalog refresh never loads a model.
- A model loaded before File Tagger began an operation is never unloaded.
- A model loaded by File Tagger is unloaded on success, failure, cancellation,
  and timeout.
- Gateway state that cannot be verified prevents unload.
- Generation and decision never overlap residency.
- Cache hits return without unneeded model operations.

## Task 1: Add Gateway Role-Batch Tests

**Files:**
- Modify: `tests/adapters/lmstudio/test_gateway.py`
- Modify: `src/file_tagger/adapters/lmstudio/gateway.py`

**Step 1: Write failing tests**

Add tests that verify:

1. Entering `role_batch("embedding-key")` loads the model once.
2. Multiple `embed(...)` calls inside the same batch use the same owned instance.
3. Exiting the batch unloads the one owned instance exactly once.
4. A nested `embed(...)` through `model_lease(...)` is not treated as a nested lease.
5. If the model was already loaded before the batch, no unload occurs.
6. Failure and cancellation inside the batch unload an instance owned by the batch.

A representative test shape is:

```python
async def exercise() -> None:
    gateway = LMStudioGateway(
        "http://127.0.0.1:1234",
        client=AsyncClient(transport=MockTransport(handler)),
    )
    async with gateway.role_batch("embedding-key") as leased:
        assert leased.key == "embedding-key"
        await gateway.embed("embedding-key", "first", dimensions=768)
        await gateway.embed("embedding-key", "second", dimensions=768)

asyncio.run(exercise())

assert load_count == 1
assert unload_count == 1
```

**Step 2: Run tests and verify they fail**

Run:

```powershell
f:/AppDevTwo/file_tagger/.venv/Scripts/python.exe -m pytest tests/adapters/lmstudio/test_gateway.py -k role_batch -q
```

Expected: failures because `role_batch` and batch-aware lease reuse do not exist.

**Step 3: Implement the minimal batch primitive**

Add an async role-batch context to `LMStudioGateway`:

- Read and validate the selected model catalog entry once.
- Acquire the shared role lease boundary once.
- Load once only if no suitable instance is already resident.
- Store the batch model and optional owned instance in task context.
- Make `model_lease(...)` recognize the current same-role batch and return the
  batch model without acquiring or releasing an additional lease.
- On context exit, unload the batch-owned instance once.
- Preserve the existing `_active_model_lease` and ownership safety checks.

Do not keep a grace timer in this task.

**Step 4: Run focused gateway tests**

Run:

```powershell
f:/AppDevTwo/file_tagger/.venv/Scripts/python.exe -m pytest tests/adapters/lmstudio/test_gateway.py -k role_batch -q
```

Expected: all role-batch tests pass.

**Step 5: Commit**

```powershell
git add src/file_tagger/adapters/lmstudio/gateway.py tests/adapters/lmstudio/test_gateway.py
git commit -m "feat: add LM Studio role batches"
```

## Task 2: Batch Embedding Operations

**Files:**
- Modify: `src/file_tagger/tag_suggestion.py`
- Modify: `src/file_tagger/tagging/candidate_service.py`
- Modify: `tests/tagging/test_candidate_service.py`

**Step 1: Write failing tests**

Add tests proving that a single embedding role batch covers:

1. The readiness embedding probe.
2. The real document-state embedding.
3. One load and one unload.
4. Cache hits do not create an embedding batch if a cache key can be
   resolved without a new embedding.

Because the cache lookup for semantic candidates still depends on the candidate
set, the embedding batch should be skipped when no embedding-dependent search
work is required.

**Step 2: Run tests and verify they fail**

Run:

```powershell
f:/AppDevTwo/file_tagger/.venv/Scripts/python.exe -m pytest tests/tagging/test_candidate_service.py -k 'embedding and batch' -q
```

**Step 3: Implement embedding batching**

- Add a helper that enters `role_batch(profile.model)` only for the LM Studio
  gateway.
- Keep readiness and real embedding calls on that gateway inside the same batch
  where the runtime and candidate service share a live gateway.
- If the runtime has not provided an LM Studio gateway, do not change Gemini or
  unrelated providers.
- On batch exit, release the role before any generation gateway is entered.

**Step 4: Run focused tests**

Run:

```powershell
f:/AppDevTwo/file_tagger/.venv/Scripts/python.exe -m pytest tests/tagging/test_candidate_service.py -k 'embedding and batch' -q
```

Expected: one embedding load/unload and no resident overlap.

**Step 5: Commit**

```powershell
git add src/file_tagger/tag_suggestion.py src/file_tagger/tagging/candidate_service.py tests/tagging/test_candidate_service.py
git commit -m "feat: batch LM Studio embedding operations"
```

## Task 3: Batch Generation Operations

**Files:**
- Modify: `src/file_tagger/tagging/candidate_service.py`
- Modify: `tests/tagging/test_candidate_service.py`
- Modify: `tests/adapters/lmstudio/test_gateway.py`

**Step 1: Write failing tests**

Add tests proving:

1. Generation readiness/benchmark and `_generate_candidates(...)` share one
   generation batch.
2. If the same call raises `GenerationContextRejectedError`, split follow-up
   calls remain in the same generation batch.
3. Cache hits never enter the generation batch.
4. The generation batch exits before a decision batch begins.

**Step 2: Run tests and verify they fail**

Run:

```powershell
f:/AppDevTwo/file_tagger/.venv/Scripts/python.exe -m pytest tests/tagging/test_candidate_service.py -k 'generation and batch' -q
```

**Step 3: Implement generation batching**

- Enter `role_batch(candidate_model)` around model profile/digest resolution,
  readiness benchmark reuse, and `_generate_candidates(...)`.
- Do not enter the batch for an exact Gemini generation model.
- Keep context-split generation calls inside the batch.
- Close the batch before decision candidate review starts.

**Step 4: Run focused tests**

Run:

```powershell
f:/AppDevTwo/file_tagger/.venv/Scripts/python.exe -m pytest tests/tagging/test_candidate_service.py -k 'generation and batch' -q
f:/AppDevTwo/file_tagger/.venv/Scripts/python.exe -m pytest tests/adapters/lmstudio/test_gateway.py -k role_batch -q
```

**Step 5: Commit**

```powershell
git add src/file_tagger/tagging/candidate_service.py tests/tagging/test_candidate_service.py tests/adapters/lmstudio/test_gateway.py
git commit -m "feat: batch LM Studio generation operations"
```

## Task 4: Batch Decision Operations

**Files:**
- Modify: `src/file_tagger/tagging/candidate_service.py`
- Modify: `src/file_tagger/tagging/decision_service.py`
- Modify: `tests/tagging/test_decision_service.py`
- Modify: `tests/tagging/test_candidate_service.py`

**Step 1: Write failing tests**

Add tests proving:

1. Readiness/benchmark and `decide_tags_async(...)` share one decision batch.
2. One batch covers all System One candidate questions.
3. No generation batch remains active when the decision batch starts.
4. A cache hit does not enter the decision batch.

**Step 2: Run tests and verify they fail**

Run:

```powershell
f:/AppDevTwo/file_tagger/.venv/Scripts/python.exe -m pytest tests/tagging/test_decision_service.py tests/tagging/test_candidate_service.py -k 'decision and batch' -q
```

**Step 3: Implement decision batching**

- Enter `role_batch(decision_model)` around model profile/digest resolution,
  readiness reuse, and `decide_tags_async(...)`.
- Keep all candidate questions in one System One request.
- Do not enter the batch for Gemini decisions.
- Release the decision role after the response is parsed and decisions are
  persisted.

**Step 4: Run focused tests**

Run:

```powershell
f:/AppDevTwo/file_tagger/.venv/Scripts/python.exe -m pytest tests/tagging/test_decision_service.py tests/tagging/test_candidate_service.py -k 'decision and batch' -q
```

**Step 5: Commit**

```powershell
git add src/file_tagger/tagging/candidate_service.py src/file_tagger/tagging/decision_service.py tests/tagging/test_decision_service.py tests/tagging/test_candidate_service.py
git commit -m "feat: batch LM Studio decision operations"
```

## Task 5: Make Readiness Reuse Batch Results

**Files:**
- Modify: `src/file_tagger/lmstudio/readiness.py`
- Modify: `src/file_tagger/lmstudio/benchmarks.py`
- Modify: `src/file_tagger/modern_context.py`
- Modify: `tests/lmstudio/test_readiness.py`
- Modify: `tests/test_startup_modern_integration.py`

**Step 1: Write failing tests**

Add tests that prove:

1. A recent successful embedding readiness result is reused for the first real
   embedding instead of probing again.
2. A generation benchmark success is reused for candidate generation.
3. A decision benchmark success is reused for System One review.
4. Reuse has a bounded lifetime and is not used after provider/model/selections
   change.
5. A stale or failed readiness probe is not reused.

**Step 2: Run tests and verify they fail**

Run:

```powershell
f:/AppDevTwo/file_tagger/.venv/Scripts/python.exe -m pytest tests/lmstudio/test_readiness.py tests/test_startup_modern_integration.py -k 'reuse or stale or readiness' -q
```

**Step 3: Implement bounded readiness reuse**

- Publish one successful probe record per role/model generation.
- Let candidate, generation, and decision services consume only matching,
  current records.
- Keep the record independent of idle resident state; it validates readiness,
  not whether LM Studio has loaded the model.
- Do not treat a cache hit as requiring generation or decision readiness reuse.

**Step 4: Run focused tests**

Run:

```powershell
f:/AppDevTwo/file_tagger/.venv/Scripts/python.exe -m pytest tests/lmstudio/test_readiness.py tests/test_startup_modern_integration.py -k 'reuse or stale or readiness' -q
```

**Step 5: Commit**

```powershell
git add src/file_tagger/lmstudio/readiness.py src/file_tagger/lmstudio/benchmarks.py src/file_tagger/modern_context.py tests/lmstudio/test_readiness.py tests/test_startup_modern_integration.py
git commit -m "feat: reuse LM Studio readiness results"
```

## Task 6: Add End-to-End Cycle Accounting

**Files:**
- Modify: `tests/tagging/test_candidate_service.py`
- Modify: `tests/adapters/lmstudio/test_gateway.py`
- Modify: `src/file_tagger/adapters/lmstudio/gateway.py`

**Step 1: Write failing integration-style test**

Create a test that exercises embedding, cache miss, generation, and decision
with a mock LM Studio server and asserts:

- Load count is exactly one for each role used.
- Unload count is exactly one for each role loaded by File Tagger.
- Embedding, generation, and decision loads never overlap.
- Cache hit still loads embedding once and loads no generation or decision.
- Existing resident models are not unloaded.

**Step 2: Run tests and verify they fail**

Run:

```powershell
f:/AppDevTwo/file_tagger/.venv/Scripts/python.exe -m pytest tests/tagging/test_candidate_service.py tests/adapters/lmstudio/test_gateway.py -k 'role_batch or model lifecycle or cache_hit' -q
```

**Step 3: Implement only remaining integration fixes**

Fix no more than the uncovered lifecycle or ordering defects found by this test.
Do not add idle retention or unrelated cache behavior.

**Step 4: Run affected suites**

Run:

```powershell
f:/AppDevTwo/file_tagger/.venv/Scripts/python.exe -m pytest tests/adapters/lmstudio/test_gateway.py tests/lmstudio/test_readiness.py tests/tagging/test_candidate_service.py tests/tagging/test_decision_service.py tests/test_startup_modern_integration.py -q
```

Expected: all affected suites pass.

**Step 5: Commit**

```powershell
git add tests/tagging/test_candidate_service.py tests/adapters/lmstudio/test_gateway.py src/file_tagger/adapters/lmstudio/gateway.py
git commit -m "test: verify LM Studio role batching lifecycle"
```

## Verification

After all tasks:

```powershell
f:/AppDevTwo/file_tagger/.venv/Scripts/python.exe -m pytest tests/adapters/lmstudio tests/lmstudio tests/tagging/test_candidate_service.py tests/tagging/test_decision_service.py tests/test_startup_modern_integration.py -q
```

Success criteria:

- At least three LM Studio role transitions are consolidated into single
  embedding, generation, and decision batches.
- No simultaneous selected roles are resident.
- Cache hits skip generation and decision.
- Existing loaded-before-analysis models are never unloaded.
- Existing provider settings, readiness, cache, fallback, and model-ownership
  behavior remains intact.
