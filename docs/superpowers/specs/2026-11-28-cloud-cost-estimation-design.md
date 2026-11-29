# Cloud Cost Estimation Design

## Intent

Prevent File Tagger from starting an unexpectedly expensive Gemini operation.
After local text extraction and chunking, the application will show a preflight
estimate and require explicit confirmation before any cloud embedding or tag-
analysis call is made.

## Goals

- Produce estimates locally from extracted text; no cloud call is made to prepare
  or measure the estimate.
- For directory scans, aggregate one tag-analysis estimate across every eligible
  file and show it once before any Gemini candidate or decision call begins.
- For directory scans, aggregate one batch estimate that includes tag analysis
  and embeddings across every eligible file. That batch approval suppresses
  later per-file embedding confirmations for valid batch jobs.
- Directory batch approval never approves RAG chat. Chat retains its own
  confirmation boundary.
- Cover Gemini embeddings and one tag-analysis pass:
  - all document chunks for `gemini-embedding-2`
  - candidate generation for `gemini-4-hydrogen`
  - one decision batch for `gemini-decision-1`
- Show expected cost, a conservative range, input/output token estimates, and
  the assumptions behind the estimate.
- Add an explicit confirmation gate before cloud calls begin.
- Preserve Ollama behavior with no cloud confirmation or charge.
- Keep RAG chat outside this preflight; chat/query cost is estimated separately
  when a question is submitted.

## Non-goals

- Accurate billing predictions for a future provider change or for API retries.
- Free-tier, cached-context, prompt-caching, tax, or billing-account discounts.
- Pre-estimating interactive RAG conversations.
- Changing provider model IDs or adding providers.

## Anti-goals

- Calling Gemini readiness or vision generation during preflight.
- Starting embeddings before the user approves the estimate.
- Requiring estimates for local Ollama processing.
- Presenting a range as an exact invoice or hiding the assumptions.

## Constraints

- Extraction is local-only for preflight purposes.
- Token estimates use the existing 400-character-to-token approximation and the
  existing 400-token/24-token chunk settings.
- Pricing is provider-specific and versioned in code rather than guessed from
  SDK responses. The UI names the configured rates and provider as assumptions.
- The estimate may be lower or higher than actual usage because provider
  tokenization and output length vary.
- The existing resumable indexing checkpoint must preserve that cloud approval
  was not granted across retries or app restarts.
- No API key or request payload is stored in the estimate or displayed in the UI.

## Approaches Considered

1. **Estimate embeddings only.**
   It is the smallest change, but omits the tag-analysis calls that motivated
   the request.
2. **Estimate embeddings, tag analysis, and RAG together.**
   It could cover too many optional future calls and would have to guess the
   question, evidence, and answer length.
3. **Two-stage estimate (approved).**
   Indexing and tag analysis are estimated after extraction and confirmed as
   one preflight for that file. RAG gets its own estimate when a query is
   submitted.

## Selected Design

After local extraction and chunking, the indexing service creates a checkpoint
and exposes a `CloudCostEstimate` without invoking Gemini. The UI shows:

```text
Estimated Gemini cost: $0.0042
Range: $0.0021 - $0.0084

Embedding input:  2,048 tokens
Candidate input:  4,096 tokens
Decision input:   1,024 tokens
Estimated output:   512 tokens

Includes one embedding pass and one tag-analysis pass.
Actual provider billing may differ.
[Cancel] [Start Gemini Processing]
```

The estimate result is immutable and contains:

- provider and model IDs
- role-specific input/output token estimates
- expected, minimum, and maximum USD values
- chunk count
- output reserve assumptions
- a provider-pricing label/version

Directory scans use the same immutable estimate shape for a batch of local
document states. The aggregate contains one candidate pass and one decision pass
per file, plus a 512-token output reserve per file. It excludes embeddings and
vision work, and Ollama remains a zero-cost, no-confirmation local result.

The confirmation is persisted with the job checkpoint. A queued or resumed job
cannot cross the embedding boundary until it has explicit approval. Cancel leaves
the job resumable and does not make any Gemini calls.

## Handoff

The implementation plan will isolate estimation in a pure cost module, add
resumable checkpoint confirmation, and add a small Qt confirmation dialog.

## Implementation Notes

- Cost estimates are local-only and use `pricing_version="gemini-config-v1"`.
- Gemini indexing checkpoints preserve explicit approval and reject stale
  provider/model digests.
- Cached tag recommendations remain available without issuing cloud calls.
