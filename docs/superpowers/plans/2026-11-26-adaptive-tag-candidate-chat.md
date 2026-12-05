# Adaptive Tag-Candidate Chat Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prevent local tag-candidate chat requests from failing when the document state exceeds the selected generation model context.

**Architecture:** Keep candidate generation structured and local, but add a recursive context-rejection retry around `_generate_candidates(...)`. The Ollama gateway will classify chat HTTP 413 and context-window 400 responses as `GenerationContextRejectedError`; the candidate service will split the document state, retry each fragment, and merge unique candidates.

**Tech Stack:** Python, asyncio, Ollama AsyncClient, Pydantic, pytest

**Spec:** `docs/superpowers/specs/2026-11-26-adaptive-tag-candidate-chat-design.md`

## Global Constraints

- Candidate generation must remain local and typed; no cloud or free-form fallback.
- Generation chat retries must preserve document text and never request provider-side truncation.
- A context rejection must recursively split at Unicode-safe boundaries and retry.
- Unsplittable document-state text must raise `GenerationContextRejectedError` explicitly.
- Existing tag decision behavior and cache identities remain unchanged.

## Review Focus

- Oversized document state: `test_candidate_chat_splits_context_rejections` exercises the full state followed by split fragments and asserts unique candidate merging.
- Payload-too-large chat response: `test_chat_payload_too_large_is_context_rejection` owns HTTP 413 classification.
- Unsplittable state: `test_candidate_chat_rejects_unsplittable_text` asserts no success-shaped fallback.
- Unicode boundaries: the existing candidate split tests cover grapheme safety; chat splitting reuses `_split_document_state_text(...)` rather than a separate unsafe algorithm.
- Retry budget and partial success: the implementation must raise when no split exists; it must not return a partial candidate set after an unsplittable rejection.

---

### Task 1: Add Failing Chat Context Regression Tests

**Files:**
- Modify: `tests/tagging/test_candidate_service.py`
- Modify: `tests/adapters/ollama/test_gateway.py`
- Modify: `src/file_tagger/tagging/candidate_service.py`
- Modify: `src/file_tagger/adapters/ollama/gateway.py`

**Interfaces:**
- Consumes: `_generate_candidates(...)`, `_split_document_state_text(...)`, `GenerationContextRejectedError`
- Produces: one merged candidate tuple for split chat fragments

- [ ] **Step 1: Import `GenerationContextRejectedError` and `_generate_candidates` in the candidate test**

Update `tests/tagging/test_candidate_service.py` imports.

- [ ] **Step 2: Add the oversized candidate-chat regression test**

Add `test_candidate_chat_splits_context_rejections` to `tests/tagging/test_candidate_service.py`.

The test must use a gateway whose `chat(...)` method records calls and raises `GenerationContextRejectedError` when the user content contains the exact full `document_state`. On fragment calls, return JSON candidate lists that include `"shared"` and fragment-specific names. Call `_generate_candidates(...)` directly with `limit=4`, `existing=("existing",)`, and assert:
- at least three chat calls occur
- the first call contains the full document state
- every later call contains only a valid fragment of the full document state
- the returned tuple contains unique candidates and has no more than four entries
- `"shared"` appears once

- [ ] **Step 3: Add the unsplittable candidate-chat test**

Add `test_candidate_chat_rejects_unsplittable_text` to `tests/tagging/test_candidate_service.py`.

The gateway must always raise `GenerationContextRejectedError`; call `_generate_candidates(...)` directly with document state `"x"`. Assert `GenerationContextRejectedError` is raised and the message contains `"unsplittable"`.

- [ ] **Step 4: Add the Ollama chat 413 test**

Add `test_chat_payload_too_large_is_context_rejection` to `tests/adapters/ollama/test_gateway.py`.

Use a fake chat client that raises `ResponseError("request body too large", status_code=413)`. Assert `OllamaGateway.chat(...)` raises `GenerationContextRejectedError`.

- [ ] **Step 5: Run the three tests and verify they fail**

Run:

`& c:\AppDev\file_tagger\.venv\Scripts\python.exe -m pytest tests\tagging\test_candidate_service.py::test_candidate_chat_splits_context_rejections tests\tagging\test_candidate_service.py::test_candidate_chat_rejects_unsplittable_text tests\adapters\ollama\test_gateway.py::test_chat_payload_too_large_is_context_rejection -v`

Expected: FAIL because `_generate_candidates` does not retry context rejections and the gateway does not classify chat 413 responses.

### Task 2: Classify Chat Payload Overflow in the Gateway

**Files:**
- Modify: `src/file_tagger/adapters/ollama/gateway.py`
- Test: `tests/adapters/ollama/test_gateway.py`

**Interfaces:**
- Produces: `GenerationContextRejectedError` for chat HTTP 413 and existing context-window 400 responses

- [ ] **Step 1: Update `OllamaGateway.chat`**

In `src/file_tagger/adapters/ollama/gateway.py`, update the `ResponseError` branch to classify `exc.status_code == 413` as `GenerationContextRejectedError` before generic unavailable handling.

- [ ] **Step 2: Run the gateway test**

Run:

`& c:\AppDev\file_tagger\.venv\Scripts\python.exe -m pytest tests\adapters\ollama\test_gateway.py::test_chat_payload_too_large_is_context_rejection tests\adapters\ollama\test_gateway.py::test_local_chat_context_failure_is_explicit -v`

Expected: PASS for both 413 and existing 400 context rejection behavior.

### Task 3: Implement Recursive Candidate Chat Splitting

**Files:**
- Modify: `src/file_tagger/tagging/candidate_service.py`
- Test: `tests/tagging/test_candidate_service.py`

**Interfaces:**
- Consumes: `_split_document_state_text(...)`, `GenerationContextRejectedError`
- Produces: `_generate_candidates(...) -> tuple[str, ...]`

- [ ] **Step 1: Import `GenerationContextRejectedError`**

Add the typed generation error to `src/file_tagger/tagging/candidate_service.py`.

- [ ] **Step 2: Wrap the candidate chat call**

Update `_generate_candidates(...)` so the `gateway.chat(...)` call catches `GenerationContextRejectedError`.

- [ ] **Step 3: Split and recursively retry**

On rejection:
1. call `_split_document_state_text(document_state)`;
2. if the result is `None`, raise `GenerationContextRejectedError("Document-state candidate-generation text is unsplittable after context rejection.")`;
3. recursively call `_generate_candidates(...)` for the left and right fragments with the same `limit`;
4. merge the left and right generated tuples using `_tag_key`/`_display_tag` identity and preserve the first generated spelling.
5. never increase the requested candidate limit.

- [ ] **Step 4: Preserve structured parsing for successful fragments**

Keep `_CANDIDATE_ENVELOPE` validation and existing-tag exclusions after every successful fragment. Reuse `_merge_candidates(existing, generated, max_candidates=limit)` only as a local merge-and-deduplicate operation; do not alter cache or decision code.

- [ ] **Step 5: Run focused candidate tests**

Run:

`& c:\AppDev\file_tagger\.venv\Scripts\python.exe -m pytest tests\tagging\test_candidate_service.py::test_candidate_chat_splits_context_rejections tests\tagging\test_candidate_service.py::test_candidate_chat_rejects_unsplittable_text tests\tagging\test_candidate_service.py::test_tag_query_embedding_splits_context_rejections tests\tagging\test_candidate_service.py::test_generation_is_bounded_before_decision -v`

Expected: PASS, including existing adaptive embedding and candidate quota behavior.

### Task 4: Run Broader Verification

**Files:**
- No new files

- [ ] **Step 1: Run focused tagging and gateway suites**

Run:

`& c:\AppDev\file_tagger\.venv\Scripts\python.exe -m pytest tests\tagging tests\adapters\ollama\test_gateway.py -v`

Expected: PASS.

- [ ] **Step 2: Run the project suite**

Run:

`& c:\AppDev\file_tagger\.venv\Scripts\python.exe -m pytest -v`

Expected: PASS; if unrelated baseline failures appear, stop and report them by name rather than claiming a clean suite.
