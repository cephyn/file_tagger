# LM Studio Model Lifecycle Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make LM Studio analysis load and unload one model at a time without disturbing models that were already resident.

**Architecture:** Keep catalog refresh read-only, add an ownership-aware lease to the LM Studio gateway, and route chat, decision, and embedding calls through that shared serialized lease. Publish tagging gateways when generation and decision are ready even if semantic embedding is unavailable, and retry one stale readiness check before returning a tag-selection error.

**Tech Stack:** Python 3.13, PySide6, pytest, pytest-qt, httpx `MockTransport`, Pydantic, LM Studio REST API.

---

## Existing Task State

The current worktree already contains failing-to-green regression coverage for:

- Applying model choices before provider readiness on Save and Cancel.
- Retrying one uninitialized runtime before tag analysis fails.
- Publishing generation and decision gateways when only embedding is blocked.

Preserve these changes and integrate them into the lifecycle work rather than
recreating them.

### Task 1: Add Native Unload Support

**Files:**
- Modify: `src/file_tagger/adapters/lmstudio/gateway.py`
- Test: `tests/adapters/lmstudio/test_gateway.py`

**Step 1: Write the failing test**

Add a mock-transport test proving `unload_model("instance-a")`:

- Sends `POST /api/v1/models/unload`.
- Sends `{"instance_id": "instance-a"}`.
- Returns the unloaded instance identifier.
- Rejects a blank instance identifier before making a request.

**Step 2: Run the test to verify it fails**

Run:

```powershell
uv run pytest tests/adapters/lmstudio/test_gateway.py -k unload -q
```

Expected: FAIL because `LMStudioGateway.unload_model` does not exist.

**Step 3: Implement the minimal unload method**

Mirror `load_model` transport and HTTP error translation, but require only an
`instance_id` and send it to the native unload endpoint. Return the validated
JSON payload.

**Step 4: Verify the focused test**

Run the same command. Expected: PASS.

**Step 5: Commit**

```powershell
git add src/file_tagger/adapters/lmstudio/gateway.py tests/adapters/lmstudio/test_gateway.py
git commit -m "feat: add LM Studio model unload"
```

### Task 2: Add Ownership-Aware Model Leases

**Files:**
- Modify: `src/file_tagger/adapters/lmstudio/models.py`
- Modify: `src/file_tagger/adapters/lmstudio/gateway.py`
- Test: `tests/adapters/lmstudio/test_gateway.py`

**Step 1: Write failing tests**

Add gateway tests with catalog responses that prove:

1. A model with an existing loaded instance is used without calling load or
   unload.
2. An unloaded model is loaded, the operation runs, and the returned
   `instance_id` is unloaded in `finally`.
3. Unload is attempted even if the model operation raises.
4. A load response missing `instance_id` fails before claiming ownership.

**Step 2: Run tests to verify they fail**

Run:

```powershell
uv run pytest tests/adapters/lmstudio/test_gateway.py -k "lease or ownership or unload_on" -q
```

Expected: FAIL because no lease boundary exists.

**Step 3: Implement instance identity and a managed lease**

Add a normalized `loaded_instance_ids` property for `LMStudioModel`. Add a
process-wide `threading.Lock` to `LMStudioGateway` and an async context manager
that:

- Serializes access across all gateway instances.
- Resolves the selected catalog model and its existing loaded instances.
- Calls `load_model` only when no instance is resident.
- Yields the loaded state to the operation.
- Calls `unload_model` in `finally` only for a newly returned `instance_id`.

Do not unload any pre-existing instance.

**Step 4: Verify focused lease behavior**

Run:

```powershell
uv run pytest tests/adapters/lmstudio/test_gateway.py -k "lease or ownership or unload_on" -q
```

Expected: PASS.

**Step 5: Commit**

```powershell
git add src/file_tagger/adapters/lmstudio/models.py src/file_tagger/adapters/lmstudio/gateway.py tests/adapters/lmstudio/test_gateway.py
git commit -m "feat: add ownership-aware LM Studio leases"
```

### Task 3: Route Model Operations Through Leases

**Files:**
- Modify: `src/file_tagger/adapters/lmstudio/gateway.py`
- Test: `tests/adapters/lmstudio/test_gateway.py`

**Step 1: Write failing operation-lifecycle tests**

Add mock-transport or test gateway tests proving:

- `chat` loads the generation model, sends the request, then unloads.
- `system_one` loads the decision model, sends the request, then unloads.
- `embed` loads the embedding model, sends the request, then unloads.
- `list_models` and `model_profile` do not load models.

Record the request sequence and assert each operation is isolated by role.

**Step 2: Run tests to verify they fail**

Run:

```powershell
uv run pytest tests/adapters/lmstudio/test_gateway.py -k "operation_lifecycle or catalog_only" -q
```

Expected: FAIL with load or unload requests missing from the sequence.

**Step 3: Implement operation routing**

Wrap only model-executing gateway operations (`chat`, `system_one`, `embed`) in
the managed lease. Keep catalog and profile metadata lookups outside the lease.
Preserve current timeouts, schema handling, context splitting, and transport
error translations.

**Step 4: Verify operation routing**

Run:

```powershell
uv run pytest tests/adapters/lmstudio/test_gateway.py -q
```

Expected: PASS.

**Step 5: Commit**

```powershell
git add src/file_tagger/adapters/lmstudio/gateway.py tests/adapters/lmstudio/test_gateway.py
git commit -m "feat: serialize LM Studio role operations"
```

### Task 4: Integrate Sequential Tagging and Readiness

**Files:**
- Modify: `src/file_tagger/tag_suggestion.py`
- Modify: `src/file_tagger/modern_context.py`
- Modify: `src/file_tagger/lmstudio/readiness.py`
- Test: `tests/tagging/test_candidate_service.py`
- Test: `tests/test_startup_modern_integration.py`
- Test: `tests/lmstudio/test_readiness.py`

**Step 1: Preserve the new failing regressions**

Keep the tests for one on-demand readiness retry and partial gateway
publication. Add one test that a tagging run invokes model operations in role
order `embedding, generation, decision` when embedding is available, and never
has two operation leases active simultaneously.

Add a readiness test for an embedding model whose catalog lacks dimensions:

- `embed` returns a supported vector.
- The resulting embedding profile stores the observed dimensions.
- The model is owned and unloaded by the managed lease.

**Step 2: Run focused tests to verify failures**

Run:

```powershell
uv run pytest tests/tagging/test_candidate_service.py::test_production_tag_suggester_retries_runtime_readiness_once tests/test_startup_modern_integration.py::test_modern_runtime_routes_tagging_gateways_when_embedding_is_blocked tests/lmstudio/test_readiness.py -q
```

Expected: New dimension/lifecycle coverage fails until readiness is updated;
the two existing regressions remain green.

**Step 3: Implement integration behavior**

- Keep the one-shot tag readiness retry.
- Publish generation and decision gateways independently of embedding.
- Probe only the selected embedding role through the managed lease when its
  dimensions are unknown.
- Preserve catalog-only refresh in the settings dialog.
- Return a partial readiness report that blocks indexing/search when embedding
  is unusable while allowing tagging generation and decisions.

**Step 4: Verify focused integration**

Run:

```powershell
uv run pytest tests/tagging/test_candidate_service.py tests/test_startup_modern_integration.py tests/lmstudio/test_readiness.py -q
```

Expected: PASS.

**Step 5: Commit**

```powershell
git add src/file_tagger/tag_suggestion.py src/file_tagger/modern_context.py src/file_tagger/lmstudio/readiness.py tests/tagging/test_candidate_service.py tests/test_startup_modern_integration.py tests/lmstudio/test_readiness.py
git commit -m "fix: integrate sequential LM Studio tagging readiness"
```

### Task 5: Preserve Safe Provider Save Ordering

**Files:**
- Modify: `src/file_tagger/ui/ai_provider_settings.py`
- Modify: `src/file_tagger/modern_context.py`
- Test: `tests/ui/test_ai_provider_settings.py`
- Test: `tests/test_startup_modern_integration.py`

**Step 1: Run the focused ordering suite**

Run:

```powershell
uv run pytest tests/ui/test_ai_provider_settings.py -k "before_starting_provider_readiness or before_restarting_provider_readiness" -q
```

Expected: The existing regression tests pass.

**Step 2: Align the runtime selection contract**

Update the stale
`test_runtime_persists_model_selections_and_refreshes` assertion to the current
contract: selecting models persists and updates the in-memory report but does
not itself start full readiness. Provider application, not model selection,
starts the final readiness pass.

**Step 3: Verify provider settings behavior**

Run:

```powershell
uv run pytest tests/ui/test_ai_provider_settings.py tests/test_startup_modern_integration.py -q
```

Expected: PASS.

**Step 4: Commit**

```powershell
git add src/file_tagger/ui/ai_provider_settings.py src/file_tagger/modern_context.py tests/ui/test_ai_provider_settings.py tests/test_startup_modern_integration.py
git commit -m "fix: preserve LM Studio readiness generation"
```

### Task 6: Verify the Real LM Studio Lifecycle

**Files:**
- Test: `tests/adapters/lmstudio/test_gateway.py`
- Test: `tests/lmstudio/test_readiness.py`
- Test: `tests/tagging/test_candidate_service.py`
- Test: `tests/ui/test_ai_provider_settings.py`
- Test: `tests/test_startup_modern_integration.py`

**Step 1: Run the complete focused suite**

Run:

```powershell
uv run pytest tests/adapters/lmstudio/test_gateway.py tests/lmstudio/test_readiness.py tests/tagging/test_candidate_service.py tests/ui/test_ai_provider_settings.py tests/test_startup_modern_integration.py -q
```

Expected: zero failures.

**Step 2: Run manual lifecycle verification**

Start File Tagger and:

1. Open AI Provider & Readiness.
2. Click Refresh and confirm the catalog contains LM Studio's installed
   generation, decision, and embedding models without loading them.
3. Save the provider selections.
4. Run Suggest Tags on a local text file.
5. Inspect LM Studio loaded instances after the run and confirm only models
   owned by the user before the run remain loaded.
6. Retry with the LM Studio server stopped, start it, and run Suggest Tags again
   without restarting File Tagger.

**Step 3: Record completion**

Do not claim completion until the focused suite and manual lifecycle
verification both pass.
