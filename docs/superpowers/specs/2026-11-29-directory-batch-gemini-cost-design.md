# Directory Batch Gemini Cost Confirmation Design

## Intent

A Gemini directory scan should require one explicit cloud-cost confirmation for
the complete batch instead of showing separate confirmations for directory tag
analysis and then again for each file's embedding job.

## Goals

- Prepare one immutable local estimate after extracting and chunking every
  eligible file in the selected directory scan.
- Include Gemini tag analysis and all Gemini embeddings in the one estimate.
- Show file count, chunk count, token totals, expected/minimum/maximum USD,
  model IDs, pricing version, and assumptions.
- Require one explicit acceptance for the complete Gemini batch.
- Persist batch approval for retries and app restarts.
- Preserve resumability and provider/profile invalidation.
- Keep Ollama directory scans free and unchanged.
- Keep RAG chat cost outside the batch estimate.

## Non-goals

- Exact provider billing predictions.
- Estimating interactive RAG conversations.
- Reusing a batch approval after provider, model, profile, or index changes.
- Making provider calls while preparing or displaying the estimate.

## Anti-goals

- A second indexing popup for each file after the directory estimate is accepted.
- Reusing tag-analysis approval as implicit embedding approval.
- Starting Gemini work for only part of a directory after one file fails.
- Showing estimates as exact invoices.

## Approaches Considered

1. **Keep separate confirmations.**
   This is accurate for independent jobs but creates one popup per file for
   embedding plus a separate directory tag-analysis popup.
2. **Reuse directory approval for embeddings.**
   This removes duplicate popups but collapses two different operations and
   can approve future stale or changed indexing work.
3. **One aggregate batch confirmation (selected).**
   Extract and chunk all eligible files locally, estimate tag analysis plus all
   embeddings, show one popup, persist the approval, and process the complete
   batch without per-file prompts.

## Selected Design

When a directory scan starts under the Gemini provider, the worker first
discovers the eligible files and performs local extraction/chunking only.
It produces one `DirectoryGeminiBatchEstimate` containing:

- eligible file count
- total chunk count
- aggregate embedding input tokens
- aggregate candidate input tokens
- aggregate decision input tokens
- aggregate expected output reserve
- minimum, expected, and maximum USD
- Gemini model IDs
- pricing version
- assumptions

The UI opens `CloudCostConfirmationDialog` once with batch-specific copy.
Accepting it creates one resumable batch checkpoint or equivalent persisted
approval keyed to the provider, model digest, index digest/version, and exact
source signatures for the files in the batch.

After acceptance, tag analysis and embeddings may begin for the approved batch.
The indexing status queue does not emit another `awaiting_confirmation` dialog
while the batch checkpoint remains valid. Cancel or close leaves every job
unapproved and makes no Gemini calls.

If a provider/model/profile/index digest changes, source files change, or the
app restarts, the persisted approval is revalidated before Gemini calls. A stale
or missing batch approval requires a new aggregate popup.

## Handoff

Implementation should reuse the existing cost-estimation primitives, directory
preflight, resumable indexing checkpoints, and Qt confirmation dialog. The plan
must isolate batch identity/approval from ordinary single-file indexing and
define exact test cases for popup count, stale approval, cancellation, and
retry/resume behavior.
