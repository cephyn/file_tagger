# Relevance Filter Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** After vector/FTS retrieval, score each candidate chunk with the readiness-selected decision model and drop files that clearly do not answer the question before the generation model runs.

**Architecture:** Each candidate chunk is judged by one System One `score` question (legend 0-3) using the decision gateway. The file-level score is the best chunk score. Files whose best score is below 2 are removed. Scoring is sequential, one call per chunk, because System One takes one shared state per call. Failures fail open (the chunk is kept). The filter runs in `RagService` right after `execute_search_plan_async`, so it covers vector and FTS fallback results and stores filtered evidence in session state.

**Tech Stack:** Python 3.12, asyncio, pytest. Decision gateways: `OllamaGateway`, `LMStudioGateway`, `GeminiGateway` (System One `system_one`).

Design: [2026-12-01-relevance-filter-design.md](./2026-12-01-relevance-filter-design.md)

Run tests with `$env:PYTHONPATH="src"; python -m pytest <paths> -q`.

---

### Task 1: Expose the numeric score from the score parser

**Files:**
- Modify: `src/file_tagger/tagging/decision_service.py:373-425`
- Test: existing `tests/tagging/test_decision_service.py` (behavior must not change)

**Step 1:** Run the existing score tests as a baseline.
Run: `$env:PYTHONPATH="src"; python -m pytest tests/tagging/test_decision_service.py -q`
Expected: all pass.

**Step 2:** Add a `ScoreAnswer` dataclass and `parse_score_answer(answer) -> ScoreAnswer(score, maximum, confidence)` that holds the validation body of `_parse_score`. `_parse_score` calls it and derives the accept/review/reject outcome from `score / maximum`.

**Step 3:** Re-run the baseline. Expected: all pass, no behavior change.

### Task 2: Relevance scoring and filtering module

**Files:**
- Create: `src/file_tagger/rag/relevance.py`
- Test: `tests/rag/test_rag_service.py` (append focused tests)

**Step 1: Write failing tests** (module-level, using a fake decision gateway whose `system_one` returns a score answer keyed on `state`):
- drops a file whose only chunk scores 0 or 1, keeps a file scoring 2 or 3, preserves order.
- a file with two chunks is kept if either chunk scores at or above the threshold.
- a malformed score answer keeps the chunk.
- an unavailable decision gateway keeps all remaining candidates and makes no further calls.
- candidates beyond `top_k` are not scored and are kept.

**Step 2:** Run them and confirm they fail (`ModuleNotFoundError`).

**Step 3: Implement** `relevance.py`:
- `DEFAULT_RELEVANCE_TOP_K = 12`, `RELEVANCE_DROP_THRESHOLD = 2.0`, `RELEVANCE_QUESTION = "relevance"`, `RELEVANCE_LEGEND`.
- `async def filter_relevant_evidence_async(query, candidates, *, gateway, model, top_k, cancellation_check) -> tuple[SearchResult, ...]`.
- Per chunk: `gateway.system_one(model, state=chunk_text, questions={...}, keep_alive="5m")`, then `parse_score_answer` on the `relevance` answer.
- Errors: `OllamaUnavailableError`, `LMStudioUnavailableError`, `GeminiUnavailableError` stop scoring and keep the rest. `ValueError` keeps that chunk and logs a warning.
- Wrap in `role_batch` when the gateway is LM Studio, mirroring `decide_tags_async`.

**Step 4:** Run the tests and confirm they pass.

### Task 3: Wire the filter into RagService

**Files:**
- Modify: `src/file_tagger/rag/service.py` (constructor around L137; fresh retrieval branches around L405-435 and L584-600)
- Test: `tests/rag/test_rag_service.py`

**Step 1: Write failing tests:**
- all candidates dropped returns NOT_FOUND and the generation model receives no chat call.
- no decision model configured passes evidence through unchanged and makes no decision calls.
- the filter applies to FTS fallback results (`embedding_gateway` raising `OllamaUnavailableError`).

**Step 2:** Run and confirm they fail.

**Step 3: Implement:** add `decision_gateway`, `decision_model`, and `relevance_top_k` to `RagService.__init__`. Add `_apply_relevance_filter_async(question, selected, cancellation_check)`, which returns `selected` unchanged with a logged warning when the model or gateway is missing. Call it right after `execute_search_plan_async` in both `answer_question_async` and `answer_question_stream_async`, using `original_question`.

**Step 4:** Run the tests and confirm they pass.

### Task 4: Pass the readiness decision model from ModernContext

**Files:**
- Modify: `src/file_tagger/modern_context.py:1736-1741`
- Test: existing `tests/` modern context tests (run the suite, no new test unless a gap appears)

**Step 1:** Pass `decision_gateway=self._decision_gateway` and `decision_model=self.decision_model` to `RagService` in the construction site. Read both under `self._lock`, as the generation gateway already is.

**Step 2:** Run the modern context and RAG tests.

### Task 5: Verify and update docs

**Files:**
- Modify: `docs/plans/2026-12-01-relevance-filter-design.md` (correct the batching wording to one call per chunk, note the generation rerank is off by default, mark implemented items)

**Step 1:** Run `$env:PYTHONPATH="src"; python -m pytest tests/rag tests/tagging tests/ollama/test_readiness.py tests/adapters -q`.

**Step 2:** Run the broader suite if the targeted run is green, and fix any regressions.
