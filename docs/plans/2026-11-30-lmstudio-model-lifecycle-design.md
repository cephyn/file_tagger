# LM Studio Model Lifecycle Design

## Goal

Allow File Tagger to use multiple LM Studio model roles on a home PC without
keeping every model resident in memory. Catalog refreshes must not load models,
and analysis must serialize model use while preserving models that were loaded
before File Tagger began an operation.

## Scope

This applies to LM Studio generation, decision, and embedding roles used by tag
suggestions, indexing, contextual search, and readiness checks. Gemini model
lifecycle is unchanged.

## Approaches

### Gateway-managed role leases

Recommended. A shared LM Studio gateway lease records loaded instances, loads
the selected role only when needed, runs one operation, and unloads only an
instance that File Tagger created. A process-wide lock serializes role
transitions. The shared boundary keeps behavior consistent across features.

### Feature-level orchestration

Each feature could explicitly load and unload its models. This is easier to
implement locally but duplicates lifecycle and concurrency rules across tagging,
indexing, search, and readiness.

### LM Studio JIT only

File Tagger could rely on LM Studio to swap models automatically. This reduces
code but does not guarantee sequential residency or ownership-safe unloads.

## Architecture

### Catalog refresh

`/api/v1/models` remains a catalog-only operation. It returns installed role
choices and loaded-state metadata without loading or unloading a model.

### Runtime readiness

Readiness validates the selected installed model for each required role. Model
probes run sequentially under the same LM Studio lease used by normal
operations. A successful embedding probe records its actual supported
dimensions. Readiness never requires all three roles to remain resident.

### Managed role lease

Before an operation, the gateway:

1. Acquires the shared LM Studio lease lock.
2. Re-reads loaded instances for the selected model.
3. Loads the model when no suitable instance is resident.
4. Records the returned instance as owned by this operation.
5. Performs the role operation.
6. Unloads the owned instance in `finally`.

If the model was already loaded, File Tagger uses it without taking ownership
and does not unload it. Repeated operations on a model preserve this
ownership-only behavior.

### Tag suggestion flow

Tag suggestion uses the roles in this order:

1. Embedding, when the selected embedding role has a supported profile.
2. Generation, to create candidate tags.
3. Decision, to review candidate tags.

Each role is unloaded, when owned by File Tagger, before the next role begins.
If embedding readiness is unavailable, lexical tag analysis may continue with
generation and decision; semantic indexing and search remain blocked.

## Error handling

- Loading, operation, and unload failures are reported with the affected role.
- Unload is attempted from a `finally` block.
- Cancellation and timeouts never silently claim success.
- A stale or incomplete startup report triggers one on-demand readiness retry
  before tag analysis returns a selection error.
- Gateway state that cannot be verified does not authorize unloading a model.

## Concurrency

The lease lock is shared by all LM Studio gateway instances in the process.
This prevents overlapping readiness, indexing, search, and tagging operations
from loading multiple File Tagger-owned models simultaneously.

## Testing

Focused tests must cover:

- Catalog refresh does not load models.
- A loaded-before-analysis model is used but never unloaded.
- A model loaded by File Tagger is unloaded after success, failure, and
  cancellation.
- Generation and decision never overlap residency.
- Embedding dimensions are learned from the selected model's actual response.
- Partial embedding failure still permits lexical tag suggestions.
- Startup failures are retried once by tag analysis.
- Provider settings save model selections before starting final readiness.

## Non-goals

- Managing Gemini model residency.
- Changing the selected model catalog format.
- Persisting loaded-instance ownership across application restarts.
- Unloading unrelated models merely because File Tagger did not select them.
