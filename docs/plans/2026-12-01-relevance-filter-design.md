# Relevance Filter Design (Decision Model Before Answer Generation)

## Problem

Contextual RAG chat sends every retrieved evidence candidate straight to the
generation model for the cited answer, so weak hits add noise and cost. The
generation-model rerank (`_rerank_evidence_async` in `src/file_tagger/rag/service.py`)
exists but is dormant: `rerank` defaults to `False` and no production caller passes
`True`. It is also expensive, since it uses the largest model in the pipeline.

## Goal

Use a smaller decision model to score each candidate for how well it fits and
answers the query. Drop candidates that are clearly not relevant before the
generation model runs. This is a new stage. It does not replace the dormant
generation-model rerank, which stays behind the `rerank` flag.

## Scope

- In scope: the contextual RAG path in `execute_search_plan_async` and its callers
  (`rag/service.py`), including the lexical-only (FTS) fallback path.
- Out of scope: the Content Search panel (`search_content` in
  `modern_context.py`). It makes no LLM call today and stays that way.

## Decisions

| Topic | Decision |
| --- | --- |
| Scoring unit | Per chunk. A file's score is the maximum score of its chunks. |
| Question type | System One `score` with a 0..3 legend (see below). |
| Where it runs | Between retrieval and answer generation. `_rerank_evidence_async` is left in place. |
| FTS-only fallback | Filtered the same way as vector results. |
| Model | The `decision` model chosen in AI readiness settings, read through `ModernContext.decision_model`. Generation model is used only for the final answer. |

### Score legend

| Level | Meaning |
| --- | --- |
| 0 | Unrelated to the query |
| 1 | Mentions the topic but does not help answer it |
| 2 | Partly answers the query |
| 3 | Directly answers the query |

A chunk-level score is the expected value from `_parse_score`
(`tagging/decision_service.py`). A file's score is the max over its chunks.

### Threshold

- Keep a file when its best chunk scores at least 2 of 3 (`RELEVANCE_KEEP_FRACTION`
  = 2/3 of the maximum). Drop it otherwise.
- Kept files keep their original recall order. The filter does not reorder them.
- The threshold is a constant in `rag/relevance.py`, tuned during measurement. It is
  not user-facing.

## Pipeline

1. Recall (unchanged): query embedding, FTS5 BM25 top-50, sqlite-vec top-50, RRF.
   If embeddings are unavailable, recall is FTS-only.
2. Score (new): score the first `DEFAULT_RELEVANCE_TOP_K` (12) candidates, one
   System One `score` call per chunk, sent sequentially through the existing gateway
   (`system_one`). Candidates past the top 12 are kept unscored.
3. Filter (new): aggregate chunk scores to files, drop files below the threshold,
   and keep all other results in recall order.
4. Answer (unchanged): cited answer from the generation model over the survivors.

If no file survives step 3, return the existing `NOT_FOUND_ANSWER` without calling
the generation model.

## Interfaces (proposed)

- New module `rag/relevance.py` with one async entry point,
  `filter_relevant_evidence_async(gateway, model, *, query, evidence, top_k)`. It
  returns the kept results and does not expose per-chunk scores.
- `RagService` takes `decision_gateway`, `decision_model`, and `relevance_top_k`. It
  calls the filter right after `execute_search_plan_async` in both answer paths.
  Caller-supplied evidence skips the filter. `rerank` keeps its existing meaning.
- `ModernRuntime` passes its decision gateway and model into `RagService`, and the
  cached contextual RAG service is keyed on the decision model so a readiness change
  rebuilds it.
- Added `"rag"` to the decision role's features in `ROLE_FEATURES`
  (`domain/readiness.py`, and `gemini/readiness.py`, which has its own copy).
  Before this change the decision role was `("tagging",)` only, so a missing
  decision model did not block RAG.
- Reuse `parse_score_answer` (extracted from `_parse_score`) and the System One
  gateway call. Do not reuse
  `_build_questions` from `tagging/decision_service.py`, since it is written for
  tag accept/review/reject questions. The filter needs its own question text.

## Failure behavior

- Decision model not configured: evidence passes through unfiltered, with a log
  warning.
- Decision model unavailable (`OllamaUnavailableError`, `LMStudioUnavailableError`,
  `GeminiUnavailableError`, including timeouts): scoring stops, and the remaining
  candidates are kept unjudged, with a log warning.
- Malformed score answer (`ValueError`): treat that chunk as unscored and keep it, so
  a parsing failure never drops a file.
- Timeouts are treated as unavailability. There is no split-and-retry.
- None of these warnings reach the UI yet (see open questions).

## Known issue (not addressed in this change)

`execute_search_plan_async` silently returns FTS-only results when embeddings are
unavailable. The filter runs on those results too, but the fallback still has no
user-visible signal. The design doc `2026-11-24-modernization-design.md` says "AI
unavailable" must not look like a valid result, so track this separately.

## Risks

- False negatives: a wrong "no" removes a relevant file before the answer model
  sees it. Mitigation: keep the threshold low (drop only clear 0/1 results) and
  measure recall before removing the old rerank.
- Latency: each fresh question makes up to 12 sequential decision calls, one per
  chunk, before the answer call. Measure this on the target hardware before tuning
  `DEFAULT_RELEVANCE_TOP_K`.
- Design doc rule: generation models should not be the sole recall mechanism. This
  change keeps recall as-is and adds a filter after recall, so it does not violate
  that rule.

## Validation plan

1. Build a small labeled set: 10-20 real queries over the user's own indexed files,
   with the expected relevant files marked by hand.
2. Run both pipelines on the set: the current generation-model rerank and the new
   filter. Compare recall of relevant files in the final survivors, number of
   model calls, and total latency.
3. The old rerank is already behind the `rerank` flag, so the comparison needs no new
   flag. Remove the old rerank once the filter meets the recall target.

Tests (in existing test files, no mirrored copies):
- Filter unit tests: a file is dropped when its best chunk is a "no"; a file is kept
  when any chunk passes; malformed answers keep the chunk; unavailability stops
  scoring and keeps the rest; candidates past top-k stay unscored.
- Service tests: rejected files never reach the chat prompt; all-rejected returns
  `NOT_FOUND_ANSWER` with no chat call; no decision model skips scoring; follow-ups
  reuse filtered evidence without rescoring; the streaming path filters.
- Not covered yet: the FTS-only fallback path and the `ModernRuntime` wiring.

## Open questions

- Threshold: 2 of 3 is set. It still needs measurement against labeled queries.
- Warnings for the unfiltered pass-through, the unavailable-model fallback, and the
  existing silent FTS fallback are log-only. Deciding where a user-visible message
  appears is still open.
- A missing decision model currently skips filtering. The earlier proposal was to
  block with a readiness message instead. Still open. The filter never falls back to
  `DEFAULT_DECISION_MODEL` (`decision-key`), which is only a tagging default.
