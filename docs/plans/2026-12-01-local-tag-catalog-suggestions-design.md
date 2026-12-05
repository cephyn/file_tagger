# Local Tag Catalog Suggestions Design

## Problem

The local recommendation pipeline only sends semantically retrieved existing tags
to the generation prompt. The full tag catalog is used as spelling metadata, but
not as a complete source of candidate names. As a result, a local model can omit
an existing tag even though that tag is present in the catalog.

## Approved Approach

Use the prompt-only approach:

- Pass the complete existing-tag catalog to the local candidate generator.
- Ask the generator to prefer relevant existing tags and return only useful new
  tags.
- Preserve case-insensitive tag spelling and mark catalog matches as existing.
- Keep the existing System One decision step and confidence gating.
- Include the complete candidate catalog in the recommendation cache identity,
  so adding, removing, or renaming a tag invalidates stale suggestions.

## Architecture

The change stays inside `CandidateService` and `TagSuggester`. `_generate_candidates`
must stop treating catalog entries as exclusions; they become an available
candidate set. `_merge_candidates` continues to normalize spelling and classify
generated names as existing or new.

The semantic search result set remains a useful prior for candidate ordering,
but it is no longer the only route that can produce existing tags.

## Cache Behavior

The `candidate_set_digest` will represent the candidate catalog used by the
request, including semantic matches and the full existing-tag catalog. Digest
generation must sort normalized keys independently of database or search order.

## Testing

Add focused candidate-service tests for:

- Full catalog names appearing in the local generation prompt.
- A model-returned catalog name being classified as existing and not new.
- Cache invalidation when the existing catalog changes.
- Preservation of existing case-insensitive spelling behavior.
