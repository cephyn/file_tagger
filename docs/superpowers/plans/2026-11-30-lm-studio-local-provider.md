# LM Studio Local Provider Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace Ollama with LM Studio as the local provider and allow independent local model selection for inference, decision, and embedding, with decisions calling LM Studio's native Jev-compatible System One endpoint directly.

**Architecture:** Add an LM Studio REST adapter and local readiness/catalog service behind the existing gateway interfaces, persist provider and role selections in encrypted configuration, then rewire runtime and Settings surfaces while preserving Gemini and embedding-index safety.

**Tech Stack:** Python 3.13, PySide6, Pydantic, SQLAlchemy, SQLite, `httpx`, pytest, Ruff, mypy.

**Spec:** `docs/superpowers/specs/2026-11-30-lm-studio-local-provider-design.md`

## Global Constraints

- Use provider values `lmstudio` and `gemini`; normalize legacy provider `ollama` to `lmstudio`.
- Require LM Studio 0.4.0 or newer at a loopback-only HTTP origin whose default is `http://127.0.0.1:1234`.
- Use model `key` values from `GET /api/v1/models`; never hard-code a local model catalog.
- Keep `generation` as the internal role name and show it as `Inference` to users.
- Use `POST /v1/chat/completions` for structured inference, `POST /v1/embeddings` for embeddings, and Jev-compatible `POST /v1/systemone` for decisions.
- Do not fall back from a native decision model to a chat model.
- Do not create a separate Jev wrapper, proxy, or wrapper service; add only the gateway operation required by the existing decision contract.
- Support only embedding profiles with 256, 512, or 768 dimensions.
- Keep optional LM Studio tokens and Gemini keys encrypted and out of logs/errors/UI text.
- Do not migrate, import, or reuse Ollama model override IDs.
- Do not download, load, or unload models automatically.
- Preserve runtime generation checks and queue reindexing for embedding-profile changes.

## Review Focus

- Missing or wrong role model: the affected feature is blocked and no other role is silently selected or used.
- LM Studio authentication failures: the report says authentication is unavailable without exposing the token or request body.
- Embedding identity or dimensions change: the new profile gets a new digest and semantic search waits for reindexing.
- Jev response shape is incomplete or malformed: decision parsing fails explicitly; no free-form chat fallback occurs.
- Provider/model switching during active work: stale gateways and RAG services retire under the existing generation guards.
- Each condition is pinned in the gateway, readiness, runtime, tagging, and UI tasks below.

---

### Task 1: Establish provider-neutral configuration and LM Studio contracts

**Files:**
- Modify: `src/file_tagger/config.py`
- Modify: `src/file_tagger/domain/contracts.py`
- Modify: `src/file_tagger/domain/errors.py`
- Create: `src/file_tagger/domain/readiness.py`
- Create: `src/file_tagger/adapters/lmstudio/__init__.py`
- Create: `src/file_tagger/adapters/lmstudio/urls.py`
- Modify: `src/file_tagger/ollama/readiness.py`
- Modify: `src/file_tagger/gemini/readiness.py`
- Test: `tests/test_gemini_config.py`
- Test: `tests/domain/test_contracts.py`

**Interfaces:**
- Consumes: existing encrypted `Config.config_data`, `DomainRecord`, and `ModelProfile`.
- Produces:
  - `LocalModelSelections`
  - `LocalModelChoice`
  - `LMStudioReadiness`
  - `LMStudioUnavailableError`
  - `LMStudioTimeoutError`
  - `LMStudioAuthenticationError`
  - `Config.get_lmstudio_base_url() -> str`
  - `Config.set_lmstudio_base_url(base_url: str) -> None`
  - `Config.get_lmstudio_api_token() -> str | None`
  - `Config.set_lmstudio_api_token(api_token: str | None) -> None`
  - `Config.get_lmstudio_models() -> dict[str, str]`
  - `Config.set_lmstudio_models(models: Mapping[str, str | None]) -> None`
  - `validate_lmstudio_base_url(base_url: str) -> str`
  - provider-neutral `RequiredModels` and `ReadinessReport`

- [ ] **Step 1: Write failing configuration migration and LM Studio contract tests**

Add tests named:

- `test_config_defaults_to_lmstudio_provider`
- `test_config_normalizes_legacy_ollama_provider`
- `test_lmstudio_settings_round_trip_only_through_encrypted_config`
- `test_lmstudio_model_selections_validate_three_known_roles`
- `test_invalid_lmstudio_base_url_is_rejected`
- `test_lmstudio_readiness_tracks_available_catalog`

Assert the encrypted file contains neither a test API token nor plaintext model selection JSON, legacy `ollama` reads as `lmstudio`, persisted configuration uses `lmstudio_models.inference` while helper mappings use internal role `generation`, and unsupported provider/role values are rejected.

- [ ] **Step 2: Run focused tests and verify they fail**

Run: `uv run pytest tests/test_gemini_config.py tests/domain/test_contracts.py -q`

Expected: failures for missing LM Studio config methods/contracts and provider default mismatches.

- [ ] **Step 3: Move `RequiredModels` and `ReadinessReport` into `domain/readiness.py`**

Keep their public fields stable where possible, add provider literal `lmstudio`, add `lm_studio: LMStudioReadiness | None`, add `available_models: tuple[LocalModelChoice, ...]`, and keep `selected_profile(role)` behavior. `LocalModelChoice` contains `role`, `model`, `display_name`, and `loaded`. Update Gemini and legacy Ollama import sites to use/re-export the provider-neutral definitions.

- [ ] **Step 4: Implement the LM Studio readiness contract and error taxonomy**

Use `LMStudioReadiness(available, base_url, missing_roles, incompatible_models, errors)` and sanitize errors at construction boundaries. All new exceptions inherit `FileTaggerError`; the timeout error inherits the unavailable error.

- [ ] **Step 5: Extend encrypted configuration and legacy normalization**

Create `adapters/lmstudio/urls.py`, rejecting remote hosts, HTTPS, paths, queries, credentials, and invalid ports. Default `ai_provider` to `lmstudio`; map persisted `ollama` to `lmstudio`; reject providers other than `lmstudio` and `gemini`; validate base URL through that helper; trim nonblank tokens; persist role selections under `lmstudio_models`; translate internal `generation` to persisted key `inference`.

- [ ] **Step 6: Run focused tests and verify they pass**

Run: `uv run pytest tests/test_gemini_config.py tests/domain/test_contracts.py -q`

Expected: all focused tests pass.

- [ ] **Step 7: Commit**

Run:

```powershell
git add src/file_tagger/config.py src/file_tagger/domain tests/test_gemini_config.py tests/domain/test_contracts.py
git commit -m "refactor: add LM Studio provider contracts"
```

### Task 2: Implement LM Studio model discovery and core gateway operations

**Files:**
- Create: `src/file_tagger/adapters/lmstudio/__init__.py`
- Create: `src/file_tagger/adapters/lmstudio/models.py`
- Create: `src/file_tagger/adapters/lmstudio/gateway.py`
- Modify: `pyproject.toml`
- Modify: `uv.lock`
- Test: `tests/adapters/lmstudio/test_gateway.py`

**Interfaces:**
- Consumes: `httpx.AsyncClient`, `LMStudioReadiness`, `ModelProfile`, LM Studio errors, and validated configuration.
- Produces:
  - `DEFAULT_LM_STUDIO_BASE_URL = "http://127.0.0.1:1234"`
  - `validate_lmstudio_base_url(base_url: str) -> str`
  - `LMStudioModel`
  - `LMStudioGateway(base_url=..., api_token=None, *, client=None, timeout_seconds=300.0)`
  - `list_models() -> tuple[LMStudioModel, ...]`
  - `model_profile(role, model) -> ModelProfile`
  - `embed(model, text, *, dimensions=None, truncate=False)`
  - `chat(...)`
  - `chat_stream(...)`
  - `close()`

- [ ] **Step 1: Write failing catalog and transport tests with a mocked `httpx` transport**

Cover:

- default and custom loopback origins
- remote host, path, query, credentials, invalid port, and HTTPS rejection
- `GET /api/v1/models` parsing for `llm`, `embedding`, and `decision`
- exact model `key` use in all request paths
- optional bearer header when a token exists and no header otherwise
- timeout, connection, 401/403, 404, and malformed JSON translation
- client close behavior

- [ ] **Step 2: Write failing inference and embedding tests**

Assert:

- `chat()` posts messages to `/v1/chat/completions`, returns `choices[0].message.content`, rejects empty output, and sends `response_format.json_schema` when a schema is supplied without exposing request bodies
- `chat_stream()` consumes OpenAI-compatible SSE chunks and yields `choices[].delta.content` in order
- `embed()` posts a batch to `/v1/embeddings`, rejects `truncate=True`, returns one tuple per input, validates numeric vectors, and validates expected dimensions

- [ ] **Step 3: Run the adapter tests and verify they fail**

Run: `uv run pytest tests/adapters/lmstudio/test_gateway.py -q`

Expected: LM Studio module imports fail.

- [ ] **Step 4: Add `httpx` as a direct pinned runtime dependency**

Run `uv lock` after updating `pyproject.toml`. Retain the Ollama dependency until Task 7 deletes the old adapter so intermediate task test environments remain installable.

- [ ] **Step 5: Implement catalog parsing**

Import `validate_lmstudio_base_url` from `adapters/lmstudio/urls.py`. Parse only documented fields needed for model identity, role compatibility, context length, capabilities, loaded state, and stable profile hashing. Unknown optional fields must not reject a valid LM Studio catalog.

- [ ] **Step 6: Implement chat, streaming, embedding, and lifecycle methods**

Use `GET /api/v1/models`, `POST /v1/chat/completions`, and `POST /v1/embeddings`. Convert existing message image bytes into OpenAI-compatible image data URLs, set `stream` explicitly, and map structured-output requests to `response_format.json_schema`. Configure `follow_redirects=False`, retain the 300-second default timeout, and map failures through LM Studio domain exceptions.

- [ ] **Step 7: Run adapter tests and verify they pass**

Run: `uv run pytest tests/adapters/lmstudio/test_gateway.py -q`

Expected: all gateway tests pass.

- [ ] **Step 8: Commit**

Run:

```powershell
git add pyproject.toml uv.lock src/file_tagger/adapters/lmstudio tests/adapters/lmstudio/test_gateway.py
git commit -m "feat: add LM Studio gateway"
```

### Task 3: Integrate LM Studio's native System One decision endpoint

**Files:**
- Modify: `src/file_tagger/adapters/lmstudio/gateway.py`
- Modify: `src/file_tagger/tagging/decision_service.py`
- Test: `tests/adapters/lmstudio/test_decision.py`
- Test: `tests/tagging/test_decision_service.py`

**Interfaces:**
- Consumes: the existing `DecisionGateway` protocol and `_parse_decisions()` contract.
- Produces:
  - `LMStudioGateway.system_one(model, *, state, questions) -> Mapping[str, Any]`

- [ ] **Step 1: Write failing native System One endpoint tests**

Assert `system_one()`:

- posts to exactly `/v1/systemone`
- sends exactly `model`, `state`, and `questions`
- does not send `messages`, `temperature`, token limits, stream flags, or a JSON schema
- accepts `noul`, `choice`, and `score` response answers
- rejects missing `answers`, unknown answer fields needed by the parser, invalid probabilities, and non-JSON responses
- translates timeout, authentication, and decision-model-not-found failures without echoing state

- [ ] **Step 2: Write a failing tagging integration test**

Call `decide_tags_async()` with an `LMStudioGateway`-shaped fake and assert three candidate tags are mapped through the Jev choice response. Add a test proving an inference model is never selected as a decision-model fallback.

- [ ] **Step 3: Run focused tests and verify they fail**

Run: `uv run pytest tests/adapters/lmstudio/test_decision.py tests/tagging/test_decision_service.py -q`

Expected: missing LM Studio gateway method.

- [ ] **Step 4: Implement `LMStudioGateway.system_one()`**

Serialize `model`, `state`, and `questions` directly as documented, post to `/v1/systemone`, require a JSON object response with an `answers` mapping, and return that mapping to the existing decision parser. Do not add standalone wrapper models, a new service class, a local proxy server, or chat-based emulation.

- [ ] **Step 5: Update `decision_service` defaults and provider guards**

Remove Ollama-specific default/fallback construction. Require an injected LM Studio decision gateway for the runtime path and reserve default construction behavior only where direct public API tests explicitly require a local provider.

- [ ] **Step 6: Run focused tests and verify they pass**

Run: `uv run pytest tests/adapters/lmstudio/test_decision.py tests/tagging/test_decision_service.py -q`

Expected: all native System One and tagging decision tests pass.

- [ ] **Step 7: Commit**

Run:

```powershell
git add src/file_tagger/adapters/lmstudio/gateway.py src/file_tagger/tagging/decision_service.py tests/adapters/lmstudio/test_decision.py tests/tagging/test_decision_service.py
git commit -m "feat: call LM Studio decision endpoint"
```

### Task 4: Add LM Studio role readiness and deterministic selection

**Files:**
- Create: `src/file_tagger/lmstudio/__init__.py`
- Create: `src/file_tagger/lmstudio/readiness.py`
- Create: `src/file_tagger/lmstudio/benchmarks.py`
- Test: `tests/lmstudio/test_readiness.py`

**Interfaces:**
- Consumes: `LMStudioGateway.list_models()`, `model_profile()`, `embed()`, `system_one()`, and encrypted role selections.
- Produces:
  - `LMStudioReadinessService(gateway, session=None)`
  - `check(selections: Mapping[str, str | None]) -> ReadinessReport`
  - role-specific blocked feature reporting
  - selected and available `ModelProfile` values
    - `available_models: tuple[LocalModelChoice, ...]`

- [ ] **Step 1: Write failing role-discovery tests**

Use one catalog containing two LLMs, two embeddings, and two decision models. Assert:

- each model appears only for its compatible role
- saved selections are preserved
- missing saved selections remain missing rather than being silently replaced
- a role with no saved selection uses the first sorted compatible model key
- no compatible role model blocks only that role's features
- server unavailability blocks all roles
- `report.available_models` contains every compatible catalog model even when only the saved selection has a profile
- a downloaded decision model with no `loaded_instances` remains selectable but blocks decision readiness with a manual load instruction

- [ ] **Step 2: Write failing embedding-profile and benchmark tests**

Assert the selected embedding model is probed once, unsupported dimensions block indexing, malformed vectors fail readiness, profile digests change when quantization/model identity/dimensions change, and model probes do not download models.

- [ ] **Step 3: Write failing partial-readiness tests**

Cover inference+embedding ready while decision is missing, decision ready while embedding is missing, and a saved missing model that remains in `missing_models` with an actionable Settings instruction.

- [ ] **Step 4: Run focused readiness tests and verify they fail**

Run: `uv run pytest tests/lmstudio/test_readiness.py -q`

Expected: LM Studio readiness module is missing and old imports still reference `ollama`.

- [ ] **Step 5: Implement model catalog conversion and role selection**

Convert discovered `type` values directly to model roles. Populate `ReadinessReport.available_models` for all compatible models and build selected `ModelProfile` values with deterministic digests. Only probe the selected embedding model for dimensions; keep other compatible embedding models selectable through catalog metadata. Treat an unloaded selected decision model as a blocked decision role because File Tagger does not issue model-load requests.

- [ ] **Step 6: Implement readiness probes and persistence**

Probe selected models, record benchmarks, validate embedding dimensions, persist profiles through `ModelProfileRecord`, and report role-owned features from `ROLE_FEATURES`.

- [ ] **Step 7: Run focused tests and verify they pass**

Run: `uv run pytest tests/lmstudio/test_readiness.py -q`

Expected: all readiness tests pass.

- [ ] **Step 8: Commit**

Run:

```powershell
git add src/file_tagger/lmstudio tests/lmstudio
git commit -m "feat: add LM Studio readiness catalog"
```

### Task 5: Rewire runtime and persist independent model selections

**Files:**
- Modify: `src/file_tagger/modern_context.py`
- Modify: `src/file_tagger/indexing/service.py`
- Modify: `src/file_tagger/tagging/candidate_service.py`
- Modify: `src/file_tagger/rag/service.py`
- Modify: `src/file_tagger/search/chat.py`
- Delete legacy model override use from `src/file_tagger/modern_context.py`
- Test: `tests/test_startup_modern_integration.py`
- Test: `tests/indexing/test_service.py`
- Test: `tests/tagging/test_candidate_service.py`
- Test: `tests/rag/test_rag_service.py`
- Test: `tests/search/test_chat.py`

**Interfaces:**
- Consumes: `LMStudioGateway`, `LMStudioReadinessService`, encrypted config helpers, and existing indexing/tagging/RAG services.
- Produces:
  - `ModernRuntime.apply_provider(provider, *, lmstudio_base_url=None, lmstudio_api_token=None, gemini_api_key=None)`
  - `ModernRuntime.apply_model_selections(selections)`
  - provider-specific `embedding_gateway`, `candidate_gateway`, `decision_gateway`, and `generation_gateway`
  - `readiness.provider == "lmstudio"` or `"gemini"`

- [ ] **Step 1: Write failing runtime routing tests**

Assert:

- first-run LM Studio readiness uses catalog selections
- each role receives its configured model
- LM Studio chat, decision, and embedding gateways are distinct and close cleanly
- switching to Gemini closes LM Studio gateways and no stale local gateways remain
- switching selected embedding models increments provider/indexing generations
- `_require_indexing_service()` remains unavailable until a ready embedding profile exists

- [ ] **Step 2: Write failing index invalidation and cache identity tests**

Change an embedding model selection with the same dimensions and assert the profile digest changes, vector readiness becomes incomplete, and files are queued for reindexing. Change only decision or inference selection and assert vector identities are preserved.

- [ ] **Step 3: Run focused runtime tests and verify they fail**

Run: `uv run pytest tests/test_startup_modern_integration.py tests/indexing/test_service.py tests/tagging/test_candidate_service.py tests/rag/test_rag_service.py tests/search/test_chat.py -q`

Expected: existing runtime still constructs Ollama gateways and loads Ollama-specific overrides.

- [ ] **Step 4: Replace Ollama runtime readiness and gateway construction**

For local provider `lmstudio`, construct one readiness client, `LMStudioReadinessService`, and role gateways using encrypted base URL/token settings. Use `_FreshLMStudioEmbeddingGateway` for event-loop-safe indexing.

- [ ] **Step 5: Persist and validate model selections through `Config`**

Stop reading and writing `ollama-models.json`. Validate each selection against the latest role catalog; preserve `None` only as "no saved choice," not as a cross-role fallback.

- [ ] **Step 6: Remove provider-class checks and Ollama fallbacks from consumers**

Use capability/provider strings and the injected gateway instances instead of `isinstance(..., OllamaGateway)`. Preserve Gemini cloud-cost gates and cache digests.

- [ ] **Step 7: Publish services atomically and retire old gateways**

Keep the existing readiness and provider-generation conditions. Close retired LM Studio, Gemini, RAG, and indexing references without publishing partially rebuilt services.

- [ ] **Step 8: Run focused tests and verify they pass**

Run: `uv run pytest tests/test_startup_modern_integration.py tests/indexing/test_service.py tests/tagging/test_candidate_service.py tests/rag/test_rag_service.py tests/search/test_chat.py -q`

Expected: all focused runtime and service tests pass.

- [ ] **Step 9: Commit**

Run:

```powershell
git add src/file_tagger/modern_context.py src/file_tagger/indexing src/file_tagger/tagging src/file_tagger/rag src/file_tagger/search tests/test_startup_modern_integration.py tests/indexing/test_service.py tests/tagging/test_candidate_service.py tests/rag/test_rag_service.py tests/search/test_chat.py
git commit -m "feat: route runtime through LM Studio"
```

### Task 6: Update Settings for local model discovery and role selection

**Files:**
- Move and rename: `src/file_tagger/ui/ollama_settings.py` to `src/file_tagger/ui/ai_provider_settings.py`
- Modify: `src/file_tagger/file_tag_manager.py`
- Move and rename: `tests/ui/test_ollama_settings.py` to `tests/ui/test_ai_provider_settings.py`

**Interfaces:**
- Consumes: `ReadinessReport`, runtime refresh/model selection callbacks, and encrypted config helpers.
- Produces:
  - `AIProviderSettingsDialog`
  - provider selector entries `LM Studio`, `Gemini`
  - independent selectors named by `generation`, `decision`, and `embedding`
  - masked optional LM Studio token handling

- [ ] **Step 1: Write failing Settings UI tests**

Assert:

- provider selector has exactly `LM Studio` and `Gemini`
- LM Studio is initial provider for a missing or legacy config
- base URL, optional token status, and three role selectors are visible only for LM Studio
- labels are `Inference`, `Decision`, and `Embedding`
- catalog options come from compatible report models, not hard-coded names
- a missing decision catalog disables only Decision and still enables save for other roles
- an unloaded selected decision model shows a manual load instruction and remains unavailable
- token blank preserves an existing token; clear-token action removes it
- applying provider and model changes triggers one readiness refresh

- [ ] **Step 2: Run UI tests and verify they fail**

Run: `uv run pytest tests/ui/test_ai_provider_settings.py -q`

Expected: renamed module/symbols are missing.

- [ ] **Step 3: Rename the dialog and remove Ollama-specific sections/copy**

Replace host/version/Ollama recommendation UI with LM Studio base URL, reachability, optional token, catalog count, and role readiness. Retain generic hardware display only if it does not imply a model recommendation.

- [ ] **Step 4: Populate selectors from `ReadinessReport.available_models`**

Each selector uses exact compatible model keys, preserves dirty selections during refresh, restores saved selections when still valid, and shows `No compatible installed model` when a role has no choices.

- [ ] **Step 5: Persist and apply Settings atomically enough to avoid stale UI state**

Save provider/base URL/token first, then selections, then apply runtime readiness. If validation fails, keep the dialog open and show the role-specific failure. Never populate the token status with token text.

- [ ] **Step 6: Update the main-window entry point**

Instantiate `AIProviderSettingsDialog` and retain the Settings menu label `AI Provider & Readiness`.

- [ ] **Step 7: Run UI tests and verify they pass**

Run: `uv run pytest tests/ui/test_ai_provider_settings.py -q`

Expected: all provider/model selection UI tests pass.

- [ ] **Step 8: Commit**

Run:

```powershell
git add src/file_tagger/ui/ai_provider_settings.py src/file_tagger/file_tag_manager.py tests/ui/test_ai_provider_settings.py
git commit -m "feat: select LM Studio models in settings"
```

### Task 7: Remove Ollama implementation, copy, and dependency surfaces

**Files:**
- Delete: `src/file_tagger/adapters/ollama/`
- Delete: `src/file_tagger/ollama/`
- Delete: `tests/adapters/ollama/`
- Delete: `tests/ollama/`
- Move and rename: `tests/integration_ollama/` to `tests/integration_lmstudio/`
- Move and rename: `src/file_tagger/ollama/hardware.py` to `src/file_tagger/infrastructure/hardware.py`
- Move and rename: `tests/ollama/test_hardware.py` to `tests/infrastructure/test_hardware.py`
- Delete: `src/file_tagger/ollama/model_recommender.py`
- Delete: `src/file_tagger/ollama/benchmarks.py`
- Modify: `tests/acceptance/test_full_upgrade.py`
- Modify: `tests/test_source_audit.py`
- Modify: `tests/test_local_only_dependencies.py`
- Modify: `tests/test_project_metadata.py`
- Modify: `tests/test_startup_modern_integration.py`
- Modify: `README.md`
- Modify: `packaging/`
- Modify: `.github/workflows/ci.yml`

**Interfaces:**
- Consumes: completed LM Studio adapter, readiness, runtime, and UI.
- Produces: one supported local provider, an updated source/dependency audit, opt-in LM Studio integration tests, and user-facing LM Studio documentation.

- [ ] **Step 1: Write failing removal and migration audit tests**

Add assertions that:

- the source tree contains no runtime import of `file_tagger.ollama` or `adapters.ollama`
- `pyproject.toml` contains no `ollama` dependency or Ollama pytest marker
- the README identifies LM Studio as the default local provider
- packaging includes the LM Studio adapter modules
- legacy encrypted `ai_provider="ollama"` starts with `lmstudio` and does not import an Ollama runtime

- [ ] **Step 2: Run cleanup audit tests and verify they fail**

Run: `uv run pytest tests/test_source_audit.py tests/test_local_only_dependencies.py tests/test_project_metadata.py -q`

Expected: failures for retained Ollama package/dependency/documentation references.

- [ ] **Step 3: Remove obsolete Ollama code and tests**

Delete the adapter, recommendation/readiness package, and unit-test trees only after all consumers have moved. Move provider-neutral hardware discovery to `infrastructure/hardware.py`. Move opt-in integration coverage to the LM Studio server, retaining opt-in behavior through an explicit environment variable and pytest marker.

- [ ] **Step 4: Update acceptance and provider-switching tests**

Replace `FakeOllama` with `FakeLMStudio`; assert exact LLM/decision/embedding catalog roles, provider migration, Jev decisions, and reindex behavior.

- [ ] **Step 5: Update dependency, packaging, source audit, and CI metadata**

Remove the `ollama` runtime dependency, run `uv lock`, update the source audit to permit `httpx` only for the LM Studio adapter and provider-neutral transport boundaries, reject Ollama packages/imports, and make LM Studio integration tests opt-in.

- [ ] **Step 6: Update README and setup copy**

Document LM Studio 0.4.0+, starting the API server, independent role selection, direct calls to the native Jev-compatible decision endpoint with no separate wrapper, optional token authentication, no automatic model downloads, and reindexing on embedding-profile changes.

- [ ] **Step 7: Run cleanup audit tests and verify they pass**

Run: `uv run pytest tests/test_source_audit.py tests/test_local_only_dependencies.py tests/test_project_metadata.py tests/acceptance/test_full_upgrade.py -q`

Expected: all cleanup, packaging, and upgrade acceptance tests pass.

- [ ] **Step 8: Commit**

Run:

```powershell
git add src tests packaging README.md pyproject.toml uv.lock .github/workflows/ci.yml
git commit -m "refactor: remove Ollama local provider"
```

### Task 8: Verify the complete migration

**Files:**
- Modify only files identified by failures; do not add unrelated scope.

- [ ] **Step 1: Run all focused provider and role tests**

Run:

```powershell
uv run pytest tests/adapters/lmstudio tests/lmstudio tests/test_gemini_config.py tests/test_startup_modern_integration.py tests/tagging tests/indexing tests/rag tests/search tests/ui/test_ai_provider_settings.py -q
```

Expected: all focused tests pass.

- [ ] **Step 2: Run the full test suite**

Run: `uv run pytest -q`

Expected: all tests pass, with opt-in LM Studio integration tests skipped unless explicitly enabled.

- [ ] **Step 3: Run lint and type checking**

Run:

```powershell
uv run ruff check .
uv run mypy src
```

Expected: no Ruff violations and no mypy errors introduced by the migration.

- [ ] **Step 4: Run packaging tests and an unlocked build check**

Run:

```powershell
uv run pytest tests/packaging -q
uv build
```

Expected: wheel and sdist build successfully and contain the LM Studio package.

- [ ] **Step 5: Perform a manual local smoke test**

Start LM Studio 0.4.0+ with one downloaded LLM, one decision model, and one embedding model. Verify catalog refresh, independent selections, one tag decision, one embedding/index operation, one cited RAG answer, and one provider switch to Gemini and back without restarting File Tagger.

- [ ] **Step 6: Review the final diff**

Run: `git --no-pager diff --check` and `git --no-pager status --short`.

Expected: no whitespace errors, no untracked temporary files, and only intentional migration files changed.

- [ ] **Step 7: Commit**

Run:

```powershell
git add .
git commit -m "test: verify LM Studio provider migration"
```
