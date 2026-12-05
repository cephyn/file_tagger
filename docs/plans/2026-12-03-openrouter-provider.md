# OpenRouter Provider Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add OpenRouter as a third AI provider (`openrouter`) alongside `lmstudio` and `gemini`, using `openrouter/free` for generation, `perplexity/pplx-decider-v1.3` for tag decisions via the alpha Decisions API, and `nvidia/nemotron-3.5-embed-8b` for embeddings.

**Architecture:** One adapter at `src/file_tagger/adapters/openrouter/gateway.py` built on `httpx` (already a dependency), mirroring the public surface of `GeminiGateway`. Readiness, config, runtime wiring, cost, and UI follow the Gemini pattern. Provider checks that are currently `== "gemini"` move to a shared `CLOUD_PROVIDERS` set so Gemini and OpenRouter share the cloud-consent gate (confirmed by the user). Free-model roles cost $0 but still require the same confirmation before file content leaves the machine.

**Tech Stack:** Python 3.x, `httpx`, PySide6 (UI), `pytest`, existing encrypted `PasswordVault` config.

**Design:** `docs/superpowers/specs/2026-12-03-openrouter-provider-design.md` (the source of truth for behavior; this plan implements it).

**Branch:** `feature/openrouter-provider` (per user preference: branches, not worktrees).

---

## Conventions and verification commands

- Run tests from the repo root: `pytest <path> -v`.
- Full suite: `pytest -q`.
- Existing Gemini tests are the templates: `tests/adapters/gemini/test_gateway.py`, `tests/gemini/test_readiness.py`, `tests/test_gemini_config.py`.
- Add tests only to these existing files (no new test files unless a file does not exist). Each behavior is tested once.
- Comments: only where logic needs clarification.
- Commit after each task with the Co-authored-by trailer:
  `Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>`

---

### Task 1: Shared provider sets

Replaces scattered `"gemini"` literals with one source of truth. Later tasks depend on it.

**Files:**
- Create: `src/file_tagger/provider_ids.py`
- Test: `tests/test_gemini_config.py` (exercised through Task 2; no separate test)

**Step 1: Create the module**

```python
"""Provider identifiers shared across config, runtime, and UI."""

from __future__ import annotations

LOCAL_PROVIDERS: tuple[str, ...] = ("ollama", "lmstudio")
CLOUD_PROVIDERS: tuple[str, ...] = ("gemini", "openrouter")
AI_PROVIDERS: tuple[str, ...] = ("lmstudio", "gemini", "openrouter")
```

`ollama` stays in `LOCAL_PROVIDERS` because cost and indexing code still accepts it. `AI_PROVIDERS` is the set `config.py` accepts for the selected provider.

**Step 2: Verify import**

Run: `python -c "from file_tagger.provider_ids import CLOUD_PROVIDERS; print(CLOUD_PROVIDERS)"`
Expected: `('gemini', 'openrouter')`

**Step 3: Commit**

```bash
git add src/file_tagger/provider_ids.py
git commit -m "Add shared provider id sets"
```

---

### Task 2: Config accepts openrouter and stores its key encrypted

**Files:**
- Modify: `src/file_tagger/config.py:182-186` (provider coercion), `:293-305` (set/get provider), `:307-322` (Gemini key helpers)
- Test: `tests/test_gemini_config.py`

**Step 1: Write failing tests** (append to `tests/test_gemini_config.py`, following `test_gemini_key_round_trips_in_encrypted_config` at line 130)

```python
def test_openrouter_provider_is_accepted(tmp_path, monkeypatch) -> None:
    config = _make_config(tmp_path, monkeypatch)  # reuse the fixture helper used by line 148
    config.set_ai_provider("openrouter")
    assert config.get_ai_provider() == "openrouter"


def test_openrouter_key_round_trips_in_encrypted_config(tmp_path, monkeypatch) -> None:
    config = _make_config(tmp_path, monkeypatch)
    config.set_openrouter_api_key("sk-or-test-key")
    assert config.get_openrouter_api_key() == "sk-or-test-key"
    raw = (tmp_path / "config.json").read_text(encoding="utf-8")  # adjust to the real path used by the Gemini test
    assert "sk-or-test-key" not in raw


def test_clear_openrouter_api_key_round_trips(tmp_path, monkeypatch) -> None:
    config = _make_config(tmp_path, monkeypatch)
    config.set_openrouter_api_key("sk-or-test-key")
    config.clear_openrouter_api_key()
    assert config.get_openrouter_api_key() is None
```

Before writing these, open `tests/test_gemini_config.py` lines 130-175 and copy the exact setup pattern (the fixture or the `Config(...)` construction and the file path). Replace `_make_config` with that pattern.

**Step 2: Run to verify failure**

Run: `pytest tests/test_gemini_config.py -k openrouter -v`
Expected: FAIL (`AttributeError` or `ValueError` for unknown provider).

**Step 3: Implement**

In `config.py`:
- Line 185 and 294: replace `("lmstudio", "gemini")` with `AI_PROVIDERS`.
- Line 305: `return provider if provider in AI_PROVIDERS else "lmstudio"`.
- Add `set_openrouter_api_key`, `get_openrouter_api_key`, and `clear_openrouter_api_key` by copying the three Gemini helpers at `:307-322`. Use a separate encrypted field name, `openrouter_api_key`. Do not log the key.
- Add `from .provider_ids import AI_PROVIDERS` at the top.

**Step 4: Run to verify pass**

Run: `pytest tests/test_gemini_config.py -v`
Expected: all PASS, including the existing Gemini and LM Studio tests.

**Step 5: Commit**

```bash
git add src/file_tagger/config.py tests/test_gemini_config.py
git commit -m "Accept openrouter provider and encrypted API key"
```

---

### Task 3: Domain contracts and readiness types

**Files:**
- Modify: `src/file_tagger/domain/readiness.py:38` (`ReadinessReport`), `:42` (provider Literal), `:53` (add sub-report field)
- Modify: `src/file_tagger/domain/contracts.py:109` (`GeminiReadiness`); add `OpenRouterReadiness` after it
- Modify: `src/file_tagger/domain/errors.py:36-56` (Gemini errors); add OpenRouter errors after them
- Test: none directly. Covered by Tasks 4 and 5.

**Step 1: Add the readiness Literal and field**

`domain/readiness.py:42`:
```python
provider: Literal["ollama", "lmstudio", "gemini", "openrouter"] = "lmstudio"
```
Add next to line 53:
```python
openrouter: OpenRouterReadiness | None = None
```
Import `OpenRouterReadiness` from `.contracts` alongside the existing `GeminiReadiness` import.

**Step 2: Add `OpenRouterReadiness` in `contracts.py`** (copy the shape of `GeminiReadiness` at line 109, with the same fields: `ready`, `message`, per-role state, `checked_at`, and an optional probe error). Keep the same field names so UI code can read either report.

**Step 3: Add error types in `errors.py`**

Copy the Gemini error classes at lines 36-56 and add:
- `OpenRouterUnavailableError`
- `OpenRouterAuthenticationError` (401)
- `OpenRouterInsufficientCreditsError` (402)
- `OpenRouterAccessDeniedError` (403)
- `OpenRouterModelNotFoundError` (404)
- `OpenRouterRateLimitError` (429, after retries exhausted; keeps `retry_after` seconds)
- `OpenRouterProviderUnavailableError` (502, after retries exhausted)
- `OpenRouterBadRequestError` (400)
- `OpenRouterDecisionError` (malformed or refused decision answers; mirrors `GeminiStructuredOutputError` at line 114)

Each class takes a sanitized message. None includes the key.

**Step 4: Verify imports**

Run: `python -c "from file_tagger.domain.readiness import ReadinessReport; from file_tagger.domain.errors import OpenRouterRateLimitError; print('ok')"`
Expected: `ok`

**Step 5: Commit**

```bash
git add src/file_tagger/domain/readiness.py src/file_tagger/domain/contracts.py src/file_tagger/domain/errors.py
git commit -m "Add OpenRouter readiness contracts and errors"
```

---

### Task 4: OpenRouter adapter (chat, streaming, embeddings probe, decisions, errors, retries)

This is the largest task. Split into sub-steps with a failing test each. All tests go into `tests/adapters/openrouter/test_gateway.py` (new file; the directory mirrors `tests/adapters/gemini/`). Use `httpx.MockTransport` so no network calls happen.

**Files:**
- Create: `src/file_tagger/adapters/openrouter/__init__.py` (empty)
- Create: `src/file_tagger/adapters/openrouter/gateway.py`
- Create: `tests/adapters/openrouter/__init__.py` if `tests/adapters/gemini/` has one (check first); otherwise match its layout
- Create: `tests/adapters/openrouter/test_gateway.py`

**Step 1: Constants and digest. Write the failing test**

```python
from file_tagger.adapters.openrouter.gateway import (
    OPENROUTER_DECISION_MODEL,
    OPENROUTER_EMBEDDING_MODEL,
    OPENROUTER_GENERATION_MODEL,
    OpenRouterGateway,
)


def test_exact_model_names_are_stable() -> None:
    assert OPENROUTER_GENERATION_MODEL == "openrouter/free"
    assert OPENROUTER_DECISION_MODEL == "perplexity/pplx-decider-v1.3"
    assert OPENROUTER_EMBEDDING_MODEL == "nvidia/nemotron-3.5-embed-8b"
    assert OpenRouterGateway(api_key="k").provider == "openrouter"
```

Run: `pytest tests/adapters/openrouter/test_gateway.py -v`. Expected: FAIL (`ModuleNotFoundError`).

**Step 2: Implement constants, the class skeleton, and the digest**

```python
from hashlib import sha256
import httpx

OPENROUTER_BASE_URL = "https://openrouter.ai"
OPENROUTER_GENERATION_MODEL = "openrouter/free"
OPENROUTER_DECISION_MODEL = "perplexity/pplx-decider-v1.3"
OPENROUTER_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-8b"
_MAX_ATTEMPTS = 3
_RETRY_STATUSES = frozenset({429, 502})


def _profile_digest(provider: str, model: str, profile: str) -> str:
    return sha256(f"{provider}|{model}|{profile}".encode("utf-8")).hexdigest()


class OpenRouterGateway:
    provider = "openrouter"

    def __init__(self, *, api_key: str, client: httpx.Client | None = None,
                 app_title: str = "file_tagger", app_url: str | None = None) -> None:
        if not api_key or not api_key.strip():
            raise OpenRouterAuthenticationError("OpenRouter API key is missing.")
        self._api_key = api_key.strip()
        self._client = client or httpx.Client(base_url=OPENROUTER_BASE_URL, timeout=60.0)
        self._owns_client = client is None
        self._headers = {
            "Authorization": f"Bearer {self._api_key}",
            "X-OpenRouter-Title": app_title,
        }
        if app_url:
            self._headers["HTTP-Referer"] = app_url
```

Import the error classes from `file_tagger.domain.errors`. Use `OpenRouterAuthenticationError` for the missing-key check.

**Step 3: Add the shared request helper with retry and error mapping. Write failing tests first**

Tests (one per behavior):
- `test_429_retries_then_succeeds` (MockTransport returns 429 with `Retry-After: 0`, then 200). Assert two calls.
- `test_502_retries_then_raises_provider_unavailable` (always 502). Assert `_MAX_ATTEMPTS` calls and `OpenRouterProviderUnavailableError`.
- `test_http_status_errors_are_mapped` (parametrized over 400, 401, 402, 403, 404). Each maps to its specific error, and no response body echoes the key.
- Retries never fall back to another provider. Assert no request goes to any host other than `openrouter.ai`.

Implement `_request(method, path, json)`:
- Loop up to `_MAX_ATTEMPTS`.
- On 429 or 502, sleep `min(Retry-After or 2**attempt, 10)` seconds. Use an injectable `sleep` so tests do not wait.
- On other non-2xx, map the status to its error and raise.
- Return the decoded JSON.

**Step 4: Chat (non-streaming) with request-shape test**

Test `test_chat_sends_bearer_and_model_and_reads_content`: assert the request has `Authorization: Bearer <key>`, `model == "openrouter/free"`, and `messages`. Mock response `{"choices":[{"message":{"content":"hi"}}],"usage":{...}, "model": "some/routed-model"}`. Assert the return value contains `"hi"`. Assert the routed `model` is logged at debug level only.

Implement `chat(messages, *, structured: bool = False)` with `POST /api/v1/chat/completions`. Add `response_format={"type":"json_object"}` when `structured=True`.

Test `test_malformed_or_empty_chat_json_is_rejected`: empty `choices` raises `OpenRouterDecisionError`.

**Step 5: Streaming**

Test `test_chat_stream_reads_sse_until_done`: body lines `data: {"choices":[{"delta":{"content":"a"}}]}`, `data: {"choices":[{"delta":{"content":"b"}}]}`, `data: [DONE]`. Assert yields `"a"`, `"b"`.

Implement `chat_stream(messages)` with `client.stream("POST", "/api/v1/chat/completions", json={..., "stream": True})`. Parse `data:` lines, stop at `[DONE]`.

**Step 6: Embeddings and dimension probe**

Test `test_embed_returns_vectors_in_input_order`: request `input` list, response `data` with `index` fields out of order. Assert output matches input order.

Test `test_probe_pins_dimension_from_first_response`: `probe_embedding_dimension()` embeds `"dimension probe"` and returns `len(vector)`. Mock returns 1024 floats. Assert it returns 1024.

Test `test_embed_rejects_dimension_mismatch_with_pinned_size`: after pinning 1024, a response with 768 values raises `OpenRouterUnavailableError` with a sanitized message.

Implement `embed(texts, *, pinned_dimensions: int | None = None)` with `POST /api/v1/embeddings`. Pass `dimensions` only when `pinned_dimensions` is set. Validate lengths.

**Step 7: Decisions (`system_one`)**

Read `GeminiGateway.system_one` at `src/file_tagger/adapters/gemini/gateway.py:647` first. Match its input and output contract exactly so `tag_suggestion.py` can reuse the parser.

Tests (copy the names from `tests/adapters/gemini/test_gateway.py` lines 306-640, and add OpenRouter-specific checks):
- `test_system_one_uses_decisions_endpoint`: POST to `/api/alpha/decisions`, body has `model == "perplexity/pplx-decider-v1.3"`, `state`, and `questions` keyed by ID. Each question has `type`, `instructions`, and `criteria`.
- `test_system_one_maps_choice_answers_for_decision_parser`: a `choice` answer maps to `accept`, `reject`, or `review`.
- `test_system_one_fails_closed_on_missing_answer`: a missing answer raises `OpenRouterDecisionError`. It must not default to accept.
- `test_system_one_fails_closed_on_refusal`: a `refusal` answer raises `OpenRouterDecisionError`.
- `test_system_one_rejects_unknown_choice` and `test_system_one_rejects_unknown_answer_id`.

Implement `system_one(...)` by reusing the Gemini contract's answer mapping. Keep the Decisions-specific parsing in one private function `_parse_decision_answers` so a change to the alpha shape touches one place.

**Step 8: Readiness probe and close**

- `readiness()` returns a `OpenRouterReadiness` with per-role results. It does not make an authentication probe. It checks only a missing key.
- `test_close_closes_owned_client_only`: a client passed in is not closed. An internally created client is closed.

**Step 9: Run the full adapter test file**

Run: `pytest tests/adapters/openrouter/test_gateway.py -v`
Expected: all PASS.

**Step 10: Commit**

```bash
git add src/file_tagger/adapters/openrouter tests/adapters/openrouter
git commit -m "Add OpenRouter gateway adapter"
```

---

### Task 5: OpenRouter readiness service

**Files:**
- Create: `src/file_tagger/openrouter/__init__.py` (empty), `src/file_tagger/openrouter/readiness.py` (mirror `src/file_tagger/gemini/readiness.py`)
- Create: `tests/openrouter/test_readiness.py` (mirror `tests/gemini/test_readiness.py`)

**Step 1: Failing tests** (copy the structure of `tests/gemini/test_readiness.py` lines 35-120):
- `test_missing_key_blocks_every_role_without_exposing_key`: all three roles blocked. The message contains "settings" and not the key.
- `test_embedding_probe_failure_blocks_only_embedding_role`: a probe error blocks the embedding role with the probe error text.
- `test_decision_endpoint_failure_blocks_only_decision_role`: a 404 on decisions blocks the decision role and shows the status code.
- `test_ready_report_publishes_three_role_profiles`: each role has a profile with the exact model name and a digest from `_profile_digest("openrouter", model, profile)`.

**Step 2: Implement**

`OpenRouterReadinessService` takes the same injected dependencies as `GeminiReadinessService` (`__init__` at lines 52-60). Use the same `ROLE_FEATURES` map (`src/file_tagger/gemini/readiness.py:26`), imported rather than duplicated. Build the report like `check()` at line 62.

On the embedding role, call `gateway.probe_embedding_dimension()` and store the pinned size in the `ModelProfile`. Persist via `_persist_profiles` at the same pattern as Gemini (`:245`).

**Step 3: Run**

Run: `pytest tests/openrouter/test_readiness.py -v`
Expected: all PASS.

**Step 4: Commit**

```bash
git add src/file_tagger/openrouter tests/openrouter
git commit -m "Add OpenRouter readiness service"
```

---

### Task 6: Shared cloud gates replace Gemini-only checks

Replace the `== "gemini"` checks with `in CLOUD_PROVIDERS` where the behavior is "cloud consent" or "cloud cost". Keep `== "gemini"` only where the code uses Gemini-specific objects (`GeminiDirectoryBatchApproval`, Gemini readiness reports). For those, add an OpenRouter branch that uses the same approval object.

**Files and sites:**
- `src/file_tagger/indexing/service.py:97` (accept `CLOUD_PROVIDERS` plus `lmstudio`, `ollama`)
- `indexing/service.py:144, 256, 280, 292, 344, 572, 637` (`self._cloud_provider != "gemini"` becomes `not in CLOUD_PROVIDERS`; the approval check at 256 and 292 compares `approval.provider` to the configured cloud provider)
- `indexing/service.py:197, 213, 395, 428, 964, 1027` (the approval records carry `provider="gemini"` literal. Change to `provider=self._cloud_provider`. Keep the approval type name.)
- `src/file_tagger/cost_estimator.py:15` (`CostProvider = Literal["ollama", "gemini", "openrouter"]`)
- `cost_estimator.py:107, 267, 374, 444` (`provider not in ("ollama", "gemini")` becomes `not in ("ollama", "gemini", "openrouter")`)
- `cost_estimator.py:240, 348, 602` (`provider="gemini"` estimates): add an `openrouter` branch that returns $0 for free roles, with a note that `openrouter/free` bills at the routed model's price when a paid model is routed. Test: `tests/test_cost_estimator.py`, `test_openrouter_free_roles_estimate_zero`.
- `src/file_tagger/rag/service.py:187` and `src/file_tagger/tagging/candidate_service.py:214`: the check `getattr(embedding_gateway, "provider", None) != "gemini"` becomes `not in CLOUD_PROVIDERS`. Keep the exact-model guard tied to `GEMINI_EMBEDDING_MODEL` but make it provider-aware, so an OpenRouter embedding gateway is accepted.
- `src/file_tagger/extraction/docling_adapter.py:591`: vision remains Gemini-only (spec non-goal). Leave unchanged.
- `src/file_tagger/ui/cost_confirmation.py:33` and `src/file_tagger/ui/directory_scan.py:183`: `== "gemini"` becomes `in CLOUD_PROVIDERS`.
- `src/file_tagger/tagging/directory_scan.py:33`: `provider: Literal["ollama", "gemini", "openrouter"]`.

**Embedding dimension gate (important):** `indexing/service.py:94` rejects any profile dimension not in `{256, 512, 768}`. The OpenRouter embedding dimension is probed at runtime and is not in this set. Change the gate to:

```python
allowed_dimensions = {256, 512, 768}
if cloud_provider != "openrouter" and selected_profile.dimensions not in allowed_dimensions:
    raise ValueError("The embedding profile must use 256, 512, or 768 dimensions.")
if selected_profile.dimensions is not None and selected_profile.dimensions <= 0:
    raise ValueError("The embedding profile dimensions must be positive.")
```

Comment this with one short line: the OpenRouter dimension is pinned at runtime, not fixed.

**Tests:** add one focused test per changed behavior to the existing file for each module:
- `tests/indexing/test_service.py`: `test_openrouter_profile_accepts_probed_dimension` (1024 accepted) and `test_openrouter_directory_batch_requires_confirmation` (same gate as Gemini).
- `tests/rag/test_rag_service.py`: `test_openrouter_embedding_gateway_is_accepted`.
- `tests/tagging/test_candidate_service.py`: same as above for candidates.
- `tests/ui/test_cost_confirmation.py`: `test_openrouter_estimate_requires_confirmation`.

**Run:** `pytest tests/indexing tests/rag tests/tagging tests/ui/test_cost_confirmation.py tests/test_cost_estimator.py -v`
Expected: all PASS.

**Commit:**
```bash
git add src/file_tagger/indexing src/file_tagger/cost_estimator.py src/file_tagger/rag src/file_tagger/tagging src/file_tagger/ui/cost_confirmation.py src/file_tagger/ui/directory_scan.py src/file_tagger/extraction tests
git commit -m "Share cloud consent gate with OpenRouter"
```

---

### Task 7: Runtime wiring in `modern_context.py`

**Files:**
- Modify: `src/file_tagger/modern_context.py:298` (`_FreshGeminiGateway`), `:373` (provider branch in `ModernRuntime.__init__`), `:842` (provider normalization), `:1118-1240` (readiness dispatch and gateway selection), `:1826-1845` (gateway selection)

**Step 1: Add a fresh OpenRouter gateway factory** mirroring `_FreshGeminiGateway` at `:298`:

```python
class _FreshOpenRouterGateway:
    provider = "openrouter"
    # Creates an OpenRouterGateway per call so a changed key takes effect immediately,
    # the same way _FreshGeminiGateway works.
```

**Step 2: Update `:373` and `:842`** to accept `openrouter`. Read the stored key with `get_openrouter_api_key()`.

**Step 3: Update the dispatch at `:1118-1240` and `:1826-1845`.** Each `if provider == "gemini":` becomes a branch that selects the OpenRouter gateway when `provider == "openrouter"`. Keep the existing Gemini branch as is. Do not reuse the Gemini objects.

**Step 4: Failing test first.** Add to `tests/test_startup_modern_integration.py`:
- `test_openrouter_provider_builds_openrouter_gateways`: with provider set to `openrouter` and a key, the runtime's generation, decision, and embedding gateways have `provider == "openrouter"`.
- `test_openrouter_provider_without_key_reports_blocked_roles`: no key yields a readiness report whose roles are blocked.

Run first and confirm they fail: `pytest tests/test_startup_modern_integration.py -k openrouter -v`.

**Step 5: Implement, run, and commit**

Run: `pytest tests/test_startup_modern_integration.py -v`
Expected: all PASS.

```bash
git add src/file_tagger/modern_context.py tests/test_startup_modern_integration.py
git commit -m "Wire OpenRouter gateways into modern runtime"
```

---

### Task 8: Decision wiring in `tag_suggestion.py`

**Files:**
- Modify: `src/file_tagger/tag_suggestion.py:462, 474` (Gemini checks), `:551-565` (`DirectoryScanPreflight` provider typing and assignment), `:625`, `:664-666` (provider allowlist), `:699` (cost confirmation), `:1033`, `:1369-1379` (readiness lookup)

**Step 1: Failing test** in `tests/tagging/test_decision_service.py`:
- `test_openrouter_decision_failure_routes_to_review`: a `OpenRouterDecisionError` from `system_one` produces a `review` outcome, never `accept`.

**Step 2: Implement**
- Line 551: `provider: Literal["ollama", "gemini", "openrouter"]`.
- Lines 552-565: map `runtime_provider` and `configured_provider` for `openrouter` the same way as `gemini`.
- Lines 664-666: allow `openrouter`.
- Line 699: `if preflight.provider in CLOUD_PROVIDERS and not cost_confirmed:` raises `CloudCostConfirmationRequiredError`. This keeps the consent gate (decision A).
- Lines 1369-1379: select `report.openrouter` when the provider is `openrouter`, with the same fallback shape as the Gemini branch.

**Step 3: Run**

Run: `pytest tests/tagging tests/test_directory_scanning.py -v`
Expected: all PASS.

**Step 4: Commit**

```bash
git add src/file_tagger/tag_suggestion.py tests/tagging/test_decision_service.py
git commit -m "Route OpenRouter decisions through tagging with consent gate"
```

---

### Task 9: Settings UI

**Files:**
- Modify: `src/file_tagger/ui/ai_provider_settings.py:265-291` (selector and labels), `:487`, `:724` (key field), `:865`, `:1040`, `:1519`, `:1664`, `:1689`
- Modify: `src/file_tagger/ui/ollama_settings.py:216, 266, 271, 302-303, 343, 399, 414-424, 890-935` (Gemini branches; OpenRouter follows the same paths)
- Test: `tests/ui/test_ai_provider_settings.py`, `tests/ui/test_ollama_settings.py`

**Step 1: Failing tests**
- `test_provider_selector_offers_openrouter`: the combo box contains `OpenRouter`.
- `test_openrouter_key_field_saves_through_config`: entering a key calls `set_openrouter_api_key`.
- `test_openrouter_clear_action_clears_key`: the clear action calls `clear_openrouter_api_key`.

Run and confirm failures: `pytest tests/ui/test_ai_provider_settings.py -k openrouter -v`.

**Step 2: Implement.** For each Gemini branch, add an OpenRouter branch that reads and writes the OpenRouter key. Use the same widget layout as the Gemini group (`gemini_group`). Label readiness per role using the `report.openrouter` sub-report. Use the same status text pattern as Gemini.

**Step 3: Run**

Run: `pytest tests/ui -v`
Expected: all PASS.

**Step 4: Commit**

```bash
git add src/file_tagger/ui tests/ui
git commit -m "Add OpenRouter option to AI provider settings"
```

---

### Task 10: Source audit and dependency guard

**Files:**
- Read and verify: `tests/test_source_audit.py`
- Test: `tests/test_local_only_dependencies.py`

The adapter uses `httpx` directly and must not import the `google` SDK, so `test_gemini_sdk_imports_are_confined_to_the_gemini_adapter` should still pass without changes. Confirm that the audit does not reject `httpx` or the new adapter path. Update only if the audit rejects the new location.

**Run:** `pytest tests/test_source_audit.py tests/test_local_only_dependencies.py -v`
Expected: PASS. If it fails, change only the audit allowlist. Do not weaken the check.

**Commit only if changed:**
```bash
git add tests/test_source_audit.py
git commit -m "Allow OpenRouter adapter in source audit"
```

---

### Task 11: README

**Files:**
- Modify: `README.md`

Add a short section describing OpenRouter setup:
- Where to create a key (https://openrouter.ai/keys).
- Enter it in AI provider settings. The key is stored encrypted, like the Gemini key.
- The three models: `openrouter/free` (generation), `perplexity/pplx-decider-v1.3` (tag decisions, alpha API), `nvidia/nemotron-3.5-embed-8b` (embeddings).
- Free-tier rate limits return 429. The app retries with backoff and then reports the error. It does not switch providers.
- Content is sent to OpenRouter, so the same cloud-confirmation step as Gemini applies.

**Commit:**
```bash
git add README.md
git commit -m "Document OpenRouter provider setup"
```

---

### Task 12: Full verification and live check

**Step 1: Full suite**

Run: `pytest -q`
Expected: all PASS. Compare against the baseline on `modernization` if anything else fails. Do not fix unrelated failures.

**Step 2: Live verification (requires the user's API key, entered in app settings, never committed)**

Confirm each endpoint with a real key:
- Decisions: POST `https://openrouter.ai/api/alpha/decisions` with `perplexity/pplx-decider-v1.3`. Record the response shape. If it differs from the adapter's assumption, update `_parse_decision_answers` only.
- Embeddings: POST `/api/v1/embeddings` with `nvidia/nemotron-3.5-embed-8b`. Record the vector length, which pins the dimension.
- Chat: POST `/api/v1/chat/completions` with `openrouter/free`. Confirm non-streaming and streaming both work and that JSON mode is accepted.

Report results to the user. If any endpoint shows no live provider, the readiness check must report that role as blocked. Do not hide it.

**Step 3: Clean up**

Remove any probe scripts and temporary files. Do not commit them.

---

## Self-review checklist (for the executor)

- Every Gemini-only check is either replaced with `CLOUD_PROVIDERS` or intentionally left (vision in `docling_adapter.py:591`).
- The embedding dimension gate accepts the probed size for `openrouter` only.
- The consent gate applies to OpenRouter (decision A).
- No key appears in logs, errors, or committed files.
- Retries cover only 429 and 502, and never fall back to another provider.

---

## Execution handoff

Plan complete and saved to `docs/plans/2026-12-03-openrouter-provider.md`. Two execution options:

1. **Subagent-Driven (this session):** a fresh subagent per task, with review between tasks. Fast iteration.
2. **Parallel Session (separate):** open a new session on `feature/openrouter-provider` and use `superpowers:executing-plans` with checkpoints.

Which approach would you like?
