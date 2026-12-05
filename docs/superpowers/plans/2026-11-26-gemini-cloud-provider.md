# Gemini Cloud Provider Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add Gemini as an encrypted, selectable provider for inference, decisions, embeddings, and cited RAG while preserving Ollama as the default.

**Architecture:** Add a Gemini SDK adapter behind the existing async gateway protocols, extend the provider-aware runtime/readiness/UI configuration, and route Gemini service instances through the existing indexing, tagging, and RAG code.

**Tech Stack:** Python 3.13, PySide6, Pydantic, SQLAlchemy, SQLite, `google-genai`, pytest, Ruff, mypy.

**Spec:** `docs/superpowers/specs/2026-11-26-gemini-cloud-provider-design.md`

## Global Constraints

- Use provider `ollama` as the default and provider `gemini` only when explicitly selected.
- Use exact generation model `gemini-4-neon`.
- Use exact decision model `gemini-decision-1`.
- Use exact embedding model `gemini-embedding-2`.
- Store the Gemini API key only inside the encrypted `Config.config_data`.
- Never log, persist outside the encrypted config, or expose the API key in UI text.
- Keep Ollama loopback and cloud-model rejection behavior unchanged.
- Gemini switching must invalidate embeddings and queue reindexing; never mix providers.
- No legacy migration of old cloud credentials or provider fields.
- Use the official `google-genai` SDK dependency.

## Review Focus

- Missing or empty Gemini API key: provider remains unavailable and no SDK call is made.
- Invalid SDK response or malformed structured JSON: raise structured/response errors, not raw credential-bearing exceptions.
- Mixed providers or stale embedding dimensions: provider/profile digest changes and reindexes the vector index.
- Provider switching from Ollama to Gemini and back: runtime services close and rebuild, no old gateway remains cached.
- API-key replacement/clearing: UI shows key status only, and future calls use the newly stored key.
- The tests that pin these conditions belong to the Gemini gateway/config/runtime/UI tasks below.

---

### Task 1: Add Gemini configuration and provider contracts

**Files:**
- Modify: `src/file_tagger/config.py`
- Modify: `src/file_tagger/domain/contracts.py`
- Modify: `src/file_tagger/domain/errors.py`
- Test: `tests/test_gemini_config.py`
- Test: `tests/domain/test_contracts.py`

**Interfaces:**
- Consumes: existing `Config._load_config()`, `Config.save()`, and Pydantic `DomainRecord`.
- Produces:
  - `Config.set_ai_provider(provider: str) -> bool`
  - `Config.get_ai_provider() -> str`
  - `Config.set_gemini_api_key(api_key: str) -> None`
  - `Config.get_gemini_api_key() -> str | None`
  - `Config.clear_gemini_api_key() -> None`
  - `GeminiUnavailableError`
  - `GeminiTimeoutError`
  - `GeminiAuthenticationError`
  - `GeminiStructuredOutputError`

- [ ] **Step 1: Write failing tests for provider defaults and encrypted key storage**

```python
def test_gemini_config_defaults_to_ollama_without_a_key(tmp_path, monkeypatch) -> None:
    ...
    assert config.get_ai_provider() == "ollama"
    assert config.get_gemini_api_key() is None

def test_gemini_key_round_trips_in_encrypted_config(tmp_path, monkeypatch) -> None:
    ...
    assert config.get_ai_provider() == "gemini"
    assert config.get_gemini_api_key() == "test-secret"
    assert "test-secret" not in config.paths.config_file.read_bytes().decode(errors="ignore")
```

- [ ] **Step 2: Run the test file and verify it fails**

Run: `uv run pytest tests/test_gemini_config.py tests/domain/test_contracts.py -q`

Expected: failures for missing provider/config methods and provider contract changes.

- [ ] **Step 3: Extend `Config._default_config()` with `ai_provider` and `gemini_api_key`**

Use the exact default values `{"ai_provider": "ollama", "gemini_api_key": None}` and preserve existing keys through `config.setdefault()`.

- [ ] **Step 4: Implement provider validation and encrypted key helpers in `src/file_tagger/config.py`**

Reject provider values other than `ollama` and `gemini`; trim and reject blank API keys in `set_gemini_api_key`; clear the key as `None`; call `save()` for every mutation.

- [ ] **Step 5: Remove the cloud-model rejection validator from `ModelProfile` and add Gemini-specific provider errors**

Keep Ollama's own cloud-model validator in `adapters/ollama/gateway.py`.

- [ ] **Step 6: Run focused tests and verify they pass**

Run: `uv run pytest tests/test_gemini_config.py tests/domain/test_contracts.py -q`

Expected: all focused tests pass.

- [ ] **Step 7: Commit**

```bash
git add src/file_tagger/config.py src/file_tagger/domain/contracts.py src/file_tagger/domain/errors.py tests/test_gemini_config.py tests/domain/test_contracts.py
git commit -m "feat: add Gemini provider configuration"
```

### Task 2: Implement the Gemini gateway and exact model profiles

**Files:**
- Create: `src/file_tagger/adapters/gemini/__init__.py`
- Create: `src/file_tagger/adapters/gemini/gateway.py`
- Test: `tests/adapters/gemini/test_gateway.py`
- Modify: `pyproject.toml`
- Modify: `uv.lock`

**Interfaces:**
- Consumes: `google.genai.Client`, `google.genai.types`, and existing Pydantic contracts/errors.
- Produces:
  - `GeminiGateway(api_key: str, *, client: Any | None = None, timeout_seconds: float = 300.0)`
  - `GEMINI_GENERATION_MODEL = "gemini-4-neon"`
  - `GEMINI_DECISION_MODEL = "gemini-decision-1"`
  - `GEMINI_EMBEDDING_MODEL = "gemini-embedding-2"`
  - `GeminiGateway.model_profile(role, model) -> ModelProfile`
  - `GeminiGateway.embed(model, text, *, dimensions=None, truncate=False) -> tuple[tuple[float, ...], ...]`
  - `GeminiGateway.chat(model, *, messages, schema=None) -> str`
  - `GeminiGateway.chat_stream(model, *, messages, schema=None) -> AsyncIterator[str]`
  - `GeminiGateway.system_one(model, *, state, questions) -> Mapping[str, Any]`
  - `GeminiGateway.close() -> None`

- [ ] **Step 1: Write failing gateway tests with a mock SDK client**

Test exact model constants, 768 embedding dimensions, single/batch embed response conversion,
structured chat JSON, streamed chat fragments, decision response mapping, missing key, timeout,
authentication, malformed JSON, and close behavior.

- [ ] **Step 2: Run the gateway tests and verify they fail**

Run: `uv run pytest tests/adapters/gemini/test_gateway.py -q`

Expected: module and symbols are missing.

- [ ] **Step 3: Add `google-genai` to project dependencies**

Add `google-genai` to `pyproject.toml` using the project-pinned dependency style, then run
`uv lock` and confirm `uv.lock` contains the SDK.

- [ ] **Step 4: Implement `src/file_tagger/adapters/gemini/gateway.py`**

Create SDK client instances for injected clients or `genai.Client(api_key=api_key)`, convert SDK
failures to domain errors, derive stable profile digests, and never include API-key text in errors.

- [ ] **Step 5: Implement exact role/profile behavior**

Generation and decision profiles get deterministic context lengths and capability tuples.
The embedding profile uses 768 dimensions and requests `output_dimensionality=768` for Gemini embedding calls.
`truncate=False` must raise `EmbeddingContextRejectedError`; SDK embedding response vectors must
match the requested dimensions exactly.

- [ ] **Step 6: Implement structured chat and streaming**

Convert existing `messages` mappings to Gemini SDK contents; pass `response_mime_type="application/json"` and
`response_json_schema` when `schema` is supplied; return `response.text`; reject empty/malformed JSON as
`GeminiStructuredOutputError` or `StructuredOutputError`.

- [ ] **Step 7: Implement `system_one()`**

Translate `state` and `questions` into a JSON-only prompt, return an answer mapping shaped for
`decision_service._parse_decisions()`, and preserve the existing accept/reject/review choice contract.

- [ ] **Step 8: Run gateway tests and verify they pass**

Run: `uv run pytest tests/adapters/gemini/test_gateway.py -q`

Expected: all mocked gateway tests pass.

- [ ] **Step 9: Commit**

```bash
git add pyproject.toml uv.lock src/file_tagger/adapters/gemini tests/adapters/gemini/test_gateway.py
git commit -m "feat: add Gemini SDK gateway"
```

### Task 3: Add Gemini provider readiness and runtime routing

**Files:**
- Modify: `src/file_tagger/ollama/readiness.py`
- Create: `src/file_tagger/gemini/readiness.py`
- Modify: `src/file_tagger/modern_context.py`
- Test: `tests/gemini/test_readiness.py`
- Test: `tests/test_startup_modern_integration.py`

**Interfaces:**
- Consumes: `GeminiGateway`, existing `ReadinessReport`, `RequiredModels`, `IndexingService`,
  and `RagService`.
- Produces:
  - `GeminiReadinessService(gateway, api_key)`.
  - `GeminiReadinessService.check(required) -> ReadinessReport`.
  - `_FreshGeminiEmbeddingGateway`.
  - `ModernRuntime.active_provider`, `candidate_gateway`, `decision_gateway`,
    `generation_gateway`, and `embedding_gateway` properties.

- [ ] **Step 1: Add failing readiness and runtime routing tests**

Verify missing Gemini key is blocked; exact three Gemini model profiles are published;
`ModernRuntime` uses Gemini gateways for Gemini provider; switching provider queues/rebuilds
services and does not reuse Ollama clients.

- [ ] **Step 2: Run focused tests and verify they fail**

Run: `uv run pytest tests/gemini/test_readiness.py tests/test_startup_modern_integration.py -q`

Expected: Gemini readiness/runtime symbols are missing.

- [ ] **Step 3: Add Gemini readiness to `src/file_tagger/gemini/readiness.py`**

Return provider `gemini`, exact role profiles, no Ollama host/version fields, and blocked roles
for missing key or SDK readiness failure.

- [ ] **Step 4: Route `ModernRuntime._initialize_readiness()` by `active_provider`**

When provider `ollama`, retain the existing Ollama check. When provider `gemini`, load the key
from `Config` and use `GeminiReadinessService`.

- [ ] **Step 5: Create provider-specific fresh embedding gateways**

Keep `_FreshOllamaEmbeddingGateway`; add `_FreshGeminiEmbeddingGateway` that creates and closes
a Gemini gateway per event loop invocation.

- [ ] **Step 6: Rebuild RAG and indexing services for provider changes**

Gemini embeddings use the 768-dimension Gemini profile and queue reindexing. Gemini RAG uses
`gemini-4-neon` and the Gemini embedding gateway.

- [ ] **Step 7: Run focused tests and verify they pass**

Run: `uv run pytest tests/gemini/test_readiness.py tests/test_startup_modern_integration.py -q`

Expected: provider readiness and routing tests pass.

- [ ] **Step 8: Commit**

```bash
git add src/file_tagger/ollama/readiness.py src/file_tagger/gemini/readiness.py src/file_tagger/modern_context.py tests/gemini/test_readiness.py tests/test_startup_modern_integration.py
git commit -m "feat: route runtime services through Gemini"
```

### Task 4: Wire Gemini into tag decisions, candidate generation, and RAG

**Files:**
- Modify: `src/file_tagger/tag_suggestion.py`
- Modify: `src/file_tagger/tagging/candidate_service.py`
- Modify: `src/file_tagger/tagging/decision_service.py`
- Modify: `src/file_tagger/rag/planner.py`
- Modify: `src/file_tagger/rag/service.py`
- Test: `tests/tagging/test_candidate_service.py`
- Test: `tests/tagging/test_decision_service.py`
- Test: `tests/rag/test_planner.py`
- Test: `tests/rag/test_rag_service.py`

**Interfaces:**
- Consumes: runtime `candidate_gateway`, `decision_gateway`, `generation_gateway`,
  and `embedding_gateway`.
- Produces: no public signature changes; Gemini-compatible injected gateways satisfy
  the existing protocols.

- [ ] **Step 1: Add failing provider-routing tests**

Tag candidate tests inject Gemini gateways and assert candidate chat and decision `system_one`
calls use exact Gemini model names. RAG tests assert Gemini generation/embedding gateways are used.

- [ ] **Step 2: Run focused tests and verify they fail**

Run: `uv run pytest tests/tagging/test_candidate_service.py tests/tagging/test_decision_service.py tests/rag/test_planner.py tests/rag/test_rag_service.py -q`

Expected: provider injection or exact model routing is missing.

- [ ] **Step 3: Update runtime gateway selection in `tag_suggestion.py`**

When a modern runtime is present, use its provider-specific candidate and decision gateways.
Preserve explicit test-injected gateway arguments.

- [ ] **Step 4: Remove default Ollama-only model assumptions from provider-neutral call paths**

Keep existing Ollama defaults for direct function calls, but accept injected Gemini gateways
and exact Gemini model strings without cloud-model rejection.

- [ ] **Step 5: Route RAG planner and generation through runtime Gemini gateways**

Use the runtime generation gateway for planning/answers and Gemini embedding gateway for query
embeddings.

- [ ] **Step 6: Run focused tests and verify they pass**

Run: `uv run pytest tests/tagging/test_candidate_service.py tests/tagging/test_decision_service.py tests/rag/test_planner.py tests/rag/test_rag_service.py -q`

Expected: candidate, decision, planning, and RAG tests pass with injected/mock gateways.

- [ ] **Step 7: Commit**

```bash
git add src/file_tagger/tag_suggestion.py src/file_tagger/tagging/candidate_service.py src/file_tagger/tagging/decision_service.py src/file_tagger/rag/planner.py src/file_tagger/rag/service.py tests/tagging/test_candidate_service.py tests/tagging/test_decision_service.py tests/rag/test_planner.py tests/rag/test_rag_service.py
git commit -m "feat: route tagging and RAG through Gemini"
```

### Task 5: Add Gemini Settings controls

**Files:**
- Rename or modify: `src/file_tagger/ui/ollama_settings.py`
- Modify: `src/file_tagger/file_tag_manager.py`
- Test: `tests/ui/test_ollama_settings.py`
- Test: `tests/ui/test_modern_tag_ui.py`

**Interfaces:**
- Consumes: existing `OllamaSettingsDialog` report/applier and `Config` provider/key helpers.
- Produces: one provider-aware settings dialog with provider selector and Gemini key controls.

- [ ] **Step 1: Add failing UI tests**

Verify provider selector has Ollama/Gemini choices, Gemini key field masks input and reports
configured/unconfigured status, saving provider/key calls runtime refresh, clearing key blocks
Gemini readiness, and switching back to Ollama restores the existing controls.

- [ ] **Step 2: Run focused UI tests and verify they fail**

Run: `uv run pytest tests/ui/test_ollama_settings.py tests/ui/test_modern_tag_ui.py -q`

Expected: provider/key controls do not exist.

- [ ] **Step 3: Add provider and API-key controls to the settings dialog**

Add `QComboBox` named `provider_selector`, a masked `QLineEdit` named `gemini_api_key`, and
read-only Gemini model labels for the exact generation/decision/embedding names.

- [ ] **Step 4: Add save behavior for provider/key mutations**

On OK, persist the provider selection and supplied key, then call existing runtime
refresh for readiness verification. A blank key field preserves the existing key;
provide a separate clear-key action. Readiness failure does not automatically fall
back to Ollama. Do not put the key in dialog labels, status text, logs, or exception text.

- [ ] **Step 5: Update menu/help copy from Ollama-only to provider-aware**

Rename the visible settings action to `AI Provider` or `AI Provider & Readiness`; preserve
backward-compatible Python method names where tests or integrations import them.

- [ ] **Step 6: Run focused UI tests and verify they pass**

Run: `uv run pytest tests/ui/test_ollama_settings.py tests/ui/test_modern_tag_ui.py -q`

Expected: provider/key UI tests pass.

- [ ] **Step 7: Commit**

```bash
git add src/file_tagger/ui/ollama_settings.py src/file_tagger/file_tag_manager.py tests/ui/test_ollama_settings.py tests/ui/test_modern_tag_ui.py
git commit -m "feat: add Gemini provider settings"
```

### Task 6: Update audits and documentation

**Files:**
- Modify: `tests/test_local_only_dependencies.py`
- Modify: `tests/test_source_audit.py`
- Modify: `tests/search/test_chat.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: all implemented Gemini modules and dependency metadata.
- Produces: audits that permit `google-genai` while still rejecting legacy cloud stacks,
  and README setup instructions.

- [ ] **Step 1: Add failing audit/documentation assertions**

Assert `google-genai` is a runtime dependency, `gemini-4-neon`, `gemini-decision-1`, and
`gemini-embedding-2` are documented, and legacy provider source checks do not falsely forbid
the Gemini adapter boundary.

- [ ] **Step 2: Run audits and verify they fail**

Run: `uv run pytest tests/test_local_only_dependencies.py tests/test_source_audit.py tests/search/test_chat.py -q`

Expected: Gemini dependency/docs/audit expectations fail before audit updates.

- [ ] **Step 3: Update dependency/source audits surgically**

Allow `google-genai` and the Gemini adapter package. Continue forbidding `google-generativeai`,
`openai`, `anthropic`, `chromadb`, direct model stacks, and legacy provider dispatch outside
the Gemini adapter boundary.

- [ ] **Step 4: Update README**

Replace local-only claims with "Ollama default; optional Gemini cloud provider" and document
API-key setup, exact model IDs, encryption, reindexing impact, and Ollama default behavior.

- [ ] **Step 5: Run full verification**

Run:
- `uv run pytest -q`
- `uv run ruff check src tests`
- `uv run mypy src`

Expected: tests pass, Ruff reports no violations, mypy reports no errors.

- [ ] **Step 6: Commit**

```bash
git add tests/test_local_only_dependencies.py tests/test_source_audit.py tests/search/test_chat.py README.md
git commit -m "docs: document Gemini cloud provider"
```
