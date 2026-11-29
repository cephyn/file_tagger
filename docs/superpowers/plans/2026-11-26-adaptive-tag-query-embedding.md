# Adaptive Tag-Query Embedding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make local tag suggestions survive embedding context rejection without requesting truncation or silently omitting document text.

**Architecture:** Keep the existing bounded document-state representation, but make its embedding boundary adaptive. The candidate tag service will call Ollama with `truncate=False`, recursively split only rejected text at a safe boundary, embed each part, and combine the part vectors into one query vector. An unsplittable rejected state remains a typed explicit error.

**Tech Stack:** Python, asyncio, Ollama AsyncClient, Pydantic domain records, pytest

**Spec:** `docs/plans/2026-11-24-modernization-design.md`, especially “Full-Coverage Chunking and Embedding” and “Error Handling and Observability”

## Global Constraints

- Ollama embedding calls must use `truncate=False`; never request provider-side truncation.
- Context rejection must recursively split and retry rather than silently discard content.
- Unsplittable chunks/states must raise an explicit typed error.
- Tag decisions remain typed, local, and validated; cloud or free-form fallback remains prohibited.
- Keep prior valid index revisions intact; this plan changes tag-query embedding only, not index transaction behavior.

## Review Focus

- Oversized but split-capable document state: full text must be attempted first, then split and retried, covered by `test_tag_query_embedding_splits_context_rejections`.
- Unsplittable document state: no infinite retry or replacement by a zero vector; `test_tag_query_embedding_rejects_unsplittable_text` owns this behavior.
- Vector contract: split vectors must have the selected dimensions and combine to a valid single query vector; the split test asserts dimensions and a hand-derived average.
- Safe text boundaries: splitting must not break Unicode or source text into invalid fragments; `test_tag_query_embedding_splits_context_rejections` uses boundary characters and all gateway inputs must remain valid text.
- Provider-side truncation: no gateway call may set `truncate=True`; both tests assert the gateway received `truncate=False`.

---

### Task 1: Add Adaptive Tag-Query Embedding

**Files:**
- Modify: `src/file_tagger/tagging/candidate_service.py`
- Test: `tests/tagging/test_candidate_service.py`

**Interfaces:**
- Consumes: `EmbeddingContextRejectedError`, `OllamaGateway.embed(...)`, `ModelProfile.dimensions`
- Produces: `_embed_document_query(gateway, document_state, profile) -> tuple[float, ...]`

- [ ] **Step 1: Write the failing rejection-split test**

Add `test_tag_query_embedding_splits_context_rejections` to `tests/tagging/test_candidate_service.py`.

The test must use a real `recommend_tags(...)` call with a fake embedding gateway that:
- rejects text longer than 12 characters by raising `EmbeddingContextRejectedError`
- accepts text of 12 characters or fewer
- returns `(1.0, 0.0)` for the left half and `(0.0, 1.0)` for the right half
- records `truncate=False` for every embedding call

The document state is `("left paragraph\n\n" + "right paragraph")` with a profile of 2 dimensions. Assert:
- the search receives the hand-derived query vector `(0.5, 0.5)`
- at least three embedding calls occur
- every call uses `truncate=False`
- every call has text exactly one of the full state or valid left/right fragments

- [ ] **Step 2: Run the test and verify it fails**

Run: `pytest tests/tagging/test_candidate_service.py::test_tag_query_embedding_splits_context_rejections -v`

Expected: FAIL because `_embed_document_query` currently does not catch `EmbeddingContextRejectedError` and does not split the document state.

- [ ] **Step 3: Write the failing unsplittable test**

Add `test_tag_query_embedding_rejects_unsplittable_text` to `tests/tagging/test_candidate_service.py`.

The test must call `_embed_document_query` directly or through `recommend_tags(...)` with a one-character state and a gateway that always raises `EmbeddingContextRejectedError`.

Assert that `EmbeddingContextRejectedError` is raised and the message contains `unsplittable`.

- [ ] **Step 4: Run the unsplittable test and verify it fails**

Run: `pytest tests/tagging/test_candidate_service.py::test_tag_query_embedding_rejects_unsplittable_text -v`

Expected: FAIL because the current helper propagates the provider rejection without identifying it as unsplittable.

- [ ] **Step 5: Implement `_embed_document_query` adaptive retry**

Update `src/file_tagger/tagging/candidate_service.py`.

The helper must:
- call `gateway.embed(profile.model, text, dimensions=profile.dimensions, truncate=False)`
- recursively catch `EmbeddingContextRejectedError`
- split text at the safest available character boundary, with paragraph, heading, sentence, newline, and midpoint fallbacks
- refuse to split if the text has no interior boundary or is a single character
- embed left and right fragments recursively
- return a dimension-preserving arithmetic mean of the fragment vectors
- preserve explicit `ValueError`/`ModelIncompatible`-style validation for invalid gateway results

- [ ] **Step 6: Run focused tag-candidate tests**

Run: `pytest tests/tagging/test_candidate_service.py tests/tagging/test_decision_service.py -v`

Expected: both adaptive-context tests pass and existing candidate/decision tests remain green.

- [ ] **Step 7: Run the smallest broader verification**

Run: `pytest tests/tagging tests/indexing/test_embedder.py tests/adapters/ollama/test_gateway.py -v`

Expected: PASS, confirming the tag-query fix does not alter typed decision behavior or the existing full-index embedding split contract.

- [ ] **Step 8: Run the project suite**

Run: `pytest -v`

Expected: PASS; if unrelated baseline failures appear, stop and report them by name rather than claiming a clean suite.
