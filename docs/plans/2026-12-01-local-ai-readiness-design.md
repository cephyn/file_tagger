# Local AI Readiness and Residency Design

## Goal

Make `Suggest Tags (AI)` return cached recommendations immediately and avoid
repeating slow LM Studio readiness work and model reloads. Local inference
should use a validated model snapshot when one exists, refresh readiness in
the background, and keep File Tagger-owned model instances resident only for a
short idle window.

## Scope

This design applies to local LM Studio models used by single-file tag
suggestions. Gemini keeps its existing readiness and cloud-cost confirmation
flow. The shared residency mechanism may also benefit other LM Studio features,
but broader UI changes are not required.

## Approaches

### Snapshot and idle residency

Recommended. Publish immutable readiness snapshots containing the selected
provider, model identities, and model digests. Tag suggestions use a valid
snapshot for cache lookup without joining an active readiness thread. LM Studio
retains File Tagger-owned model instances during a short idle window, while the
process-wide lease still prevents overlapping role loads.

This removes repeated readiness waits and avoids immediate model reloads without
keeping every model resident for the application lifetime.

### Direct configured-model inference

Tag suggestions could skip readiness entirely and use configured models
directly. This is simpler but loses compatibility validation, safe cache
identity, and useful startup/configuration errors. Failed readiness would move
to less predictable inference-time failures.

### Session-long residency

File Tagger could retain every model it loads until application exit. This
would minimize reloads but could exhaust RAM and would conflict with the
existing design of supporting multiple roles on home systems.

## Architecture

### Readiness snapshots

`ModernRuntime` exposes the last completed readiness snapshot. Provider,
model-selection, and provider-credential changes invalidate it. Readiness
refreshes continue in the background after invalidation.

A snapshot is eligible for tag suggestions only when:

- The provider generation matches the active provider state.
- The selected model generation matches the active model selections.
- Generation, decision, and embedding profiles are complete enough for the
  current operation.
- No model-role or provider configuration changed after publication.

The snapshot contains model names and digests; inference gateways are not part
of its identity.

### Tag suggestion data flow

1. Build the bounded document state and file hash.
2. Obtain a valid readiness snapshot without waiting for an active thread.
3. Look up persistent recommendations using the snapshot's model digests.
4. Return a cache hit immediately, including while readiness is refreshing.
5. On a miss, run only the required embedding, generation, and decision role
   operations.
6. If no valid snapshot exists, allow one first-time readiness wait bounded by a
   short non-UI-blocking timeout or report that local models are still being
   prepared.
7. Store completed recommendations with the same model identities.

`Force Refresh` bypasses recommendation reuse but not first-time validation.
Gemini cache misses still require cost confirmation before remote inference.

### LM Studio idle residency

The process-wide LM Studio lease remains the serialization boundary. For a
model loaded by File Tagger:

1. Mark its instance as owned and associate it with a lease generation.
2. At role completion, release the operation lease but retain the owned model
   for a short idle timeout.
3. Reuse that instance for the same model during the idle window.
4. Before loading a different File Tagger-owned model, unload the retained
   instance.
5. After the idle timeout, asynchronously unload the retained instance if it is
   still owned, unchanged, and not actively leased.
6. Never unload an instance that was loaded before File Tagger acquired it.

Only one File Tagger-owned model can remain resident at a time. User-preloaded
instances remain outside File Tagger ownership. Timer, swap, and application
shutdown unload attempts are idempotent.

The idle duration should be a named constant so it can be tuned and tested.

## Error handling

- A missing first-time snapshot produces a readiness-preparing message or a
  bounded wait, not a 300-second foreground wait.
- Configuration changes never authorize reuse of an older model snapshot.
- Model load, inference, or unload failures remain visible for the affected
  role.
- A stale instance token cannot unload a newer instance of the same model.
- Timer cancellation, application shutdown, inference failure, and task
  cancellation all leave ownership state consistent.
- Readiness and residency never claim success after an explicit provider
  failure.

## Testing

Focused tests must cover:

- A cache hit returns while readiness is active without joining the thread.
- A stale snapshot is rejected after provider or model-selection changes.
- A cache miss with no snapshot performs bounded first-time readiness once.
- Force refresh still uses the validated snapshot and model identities.
- Gemini retains cloud confirmation behavior.
- The same LM Studio model is reused during its idle window.
- A different LM Studio role unloads the prior owned model before loading.
- Idle expiry unloads an owned model.
- Preloaded user instances are never unloaded.
- Failure, cancellation, stale timers, and shutdown cannot double-unload or
  corrupt lease state.
