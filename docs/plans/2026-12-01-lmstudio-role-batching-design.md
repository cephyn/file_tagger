# LM Studio Role-Batching Design

## Goal

Reduce LM Studio model load/unload cycles for single-file tag suggestions without
keeping multiple selected models resident at the same time.

## Approved Behavior

Each suggestion run groups operations by model role and performs one role at a
time:

1. Embedding readiness/probe and real embedding/search work share one lease.
2. Generation readiness/benchmark and candidate generation share one lease.
3. Decision readiness/benchmark and System One candidate review share one lease.
4. A role is unloaded when its leased batch is complete before the next role
   starts.

No idle grace period is added. A model is not kept resident after a completed
role batch merely to avoid its next repeated use.

## Architecture

### Readiness and operation coordination

Readiness remains responsible for publishing available model profiles and
validating roles. When a readiness result is immediately consumed by a tag
suggestion, successful role probes should satisfy their corresponding real
operations instead of repeating the same request.

The existing process-wide model lease remains the serialization boundary. It
will gain an operation-batch context that can preserve ownership across more
than one operation for the same role.

### Per-role batching

Each role batch will:

1. Acquire the shared LM Studio lease.
2. Resolve the selected model catalog entry.
3. Load the model once if needed and record ownership.
4. Run all readiness and real operations that belong to that role.
5. Release ownership and unload only the instance created by the batch.

Embedding, generation, and decision batches must execute in separate contexts
and must not overlap model residency.

### Cache behavior

A recommendation cache hit ends the flow before generation and decision.
Readiness and operation orchestration must not force role operations that the
cache result already makes unnecessary.

### Fallback behavior

Existing lexical tag suggestions remain available when embedding readiness or
embedding search is unavailable. Generation and decision continue normally
under their own leases.

Context rejection fallback remains unchanged except that split embedding or
generation calls stay within the appropriate role batch.

## Error Handling

- A failed role probe prevents only the corresponding role unless the design
  already defines a lexical fallback.
- A loaded-but-unready role is not reported as loaded successfully until its
  actual operation succeeds.
- Unload is attempted only for an instance created by the batch.
- Gateway state that cannot be verified does not authorize unload.
- Timeout, cancellation, load, operation, and unload failures retain the
  affected role in the error.

## Concurrency

The process-wide lease lock prevents readiness, indexing, search, tagging, and
role batches from overlapping model residency.

An operation batch is nested in the existing lease, not a second independent
model-load mechanism.

## Testing

Focused tests must cover:

- One embedding model load for embedding readiness plus real embedding within
  a batched run.
- One generation model load for readiness/benchmark plus candidate generation.
- One decision model load for readiness/benchmark plus System One review.
- Embedding, generation, and decision residency never overlap.
- Cache hits skip generation and decision loads.
- Models loaded by File Tagger unload before the next role starts.
- Models loaded before the batch remains owned by LM Studio and are never
  unloaded.
- Failure and cancellation inside a role batch still unload owned instances.
- Existing stale-readiness retry behavior remains one retry only.

## Non-goals

- Keeping idle models resident for a configurable grace period.
- Allowing more than one selected model role to remain resident simultaneously.
- Changing Gemini or Ollama lifecycle behavior.
