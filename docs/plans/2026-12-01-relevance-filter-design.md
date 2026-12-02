# Relevance Filter Design (Decision Model Before Answer Generation)

## Problem

Contextual RAG chat currently sends up to `DEFAULT_RERANK_TOP_K` (12) evidence
candidates to the generation model for a rerank call
(`_rerank_evidence_async` in `src/file_tagger/rag/service.py`), then sends the
survivors to the generation model again for the cited answer. The rerank call is
expensive because it uses the largest model in the pipeline, and it is only needed
to decide which candidates are relevant.

## Goal

Use a smaller decision model to score each candidate for how well it fits and
answers the query. Drop candidates that are clearly not relevant before the
generation model runs. The decision model replaces the generation-model rerank.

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
| Where it runs | Replaces `_rerank_evidence_async`. Runs before answer generation. |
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

- Drop a file when its score is below `2` (i.e., max chunk score `< 2`).
- Keep the rest, ordered by score (ties keep the original recall order).
- Threshold is a constant, tuned during measurement. It is not user-facing.

## Pipeline

1. Recall (unchanged): query embedding, FTS5 BM25 top-50, sqlite-vec top-50, RRF.
   If embeddings are unavailable, recall is FTS-only.
2. Score (new): group candidate chunks into batches that fit the decision-model
   context. Send one System One `score` question per chunk through the existing
   gateway (`system_one`), with the same batch cap and timeout split as
   `_request_system_one_with_timeout_split`.
3. Filter (new): aggregate chunk scores to files, drop files below the threshold,
   and keep at most `DEFAULT_RERANK_TOP_K` survivors in score order.
4. Answer (unchanged): cited answer from the generation model over the survivors.

If no file survives step 3, return the existing `NOT_FOUND_ANSWER` without calling
the generation model.

## Interfaces (proposed)

- New module `rag/relevance.py` with one async entry point, roughly:
  `score_evidence_async(question, evidence, *, gateway, model) -> tuple[ScoredEvidence, ...]`
  where `ScoredEvidence` holds the chunk, its score, and the file-level max.
- `execute_search_plan_async` and the answer path call the filter in place of
  `_rerank_evidence_async`. The `rerank` flag is kept but now means "run the
  relevance filter", so callers do not change.
- Added `"rag"` to the decision role's features in `ROLE_FEATURES`
  (`domain/readiness.py`, and `gemini/readiness.py`, which has its own copy).
  Before this change the decision role was `("tagging",)` only, so a missing
  decision model did not block RAG.
- Reuse `_parse_score` and the System One gateway call. Do not reuse
  `_build_questions` from `tagging/decision_service.py`, since it is written for
  tag accept/review/reject questions. The filter needs its own question text.

## Failure behavior

- Decision model missing or unavailable (`ModelMissingError`,
  `OllamaUnavailableError`): pass evidence through unfiltered and surface a
  visible warning to the user. This must not look like a valid, filtered result.
- Malformed score answer (`ValueError` from `_parse_score`): treat that chunk as
  unscored and keep it, so a parsing failure never drops a file.
- Timeout: split the batch in half and retry, as the tagging path does.

## Known issue to address with this change

`execute_search_plan_async` currently catches embedding-unavailable errors and
silently returns FTS-only results with no user-visible signal. The design doc
(`2026-11-24-modernization-design.md`) says "AI unavailable" must not look like a
valid result. The fallback path is now filtered, so the warning from the
failure-behavior section should also cover that silent fallback. Treat this as part
of this change.

## Risks

- False negatives: a wrong "no" removes a relevant file before the answer model
  sees it. Mitigation: keep the threshold low (drop only clear 0/1 results) and
  measure recall before removing the old rerank.
- Latency: one decision call per batch of chunks may be slower than one rerank call
  over 12 candidates. Measure this on the target hardware.
- Design doc rule: generation models should not be the sole recall mechanism. This
  change keeps recall as-is and only moves the rerank step to a decision model, so
  it does not violate that rule. It does reverse the earlier choice to rerank with
  the generation model.

## Validation plan

1. Build a small labeled set: 10-20 real queries over the user's own indexed files,
   with the expected relevant files marked by hand.
2. Run both pipelines on the set: the current generation-model rerank and the new
   filter. Compare recall of relevant files in the final survivors, number of
   model calls, and total latency.
3. Keep the old rerank behind a config flag until the comparison is done. Remove it
   once the filter meets the recall target.

Tests (in existing test files, no mirrored copies):
- Scoring: a file's score is the max of its chunks; a file below the threshold is
  dropped; order is preserved for ties.
- Unavailable decision model: evidence passes through unfiltered with a warning.
- Malformed score answer: the chunk is kept.
- FTS-only fallback: the filter runs on lexical results.

## Open questions

- Threshold value (`2` proposed). Set during measurement.
- Warning UI for the unfiltered pass-through and for the existing silent FTS
  fallback. Needs a decision on where the message appears.
- Whether the decision model may be unset when RAG runs. The filter should block
  with a readiness message, not fall back to `DEFAULT_DECISION_MODEL`
  (`decision-key`), which is only a tagging default.
