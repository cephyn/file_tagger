# Task 2 Fix Evidence

## Scoped fixes

- Persisted Gemini directory approvals are now explicitly bound to indexing jobs and revalidated against provider, profile/model digest, index identity, approved state, source digest, pricing version, exact estimate values, cancellation state, and exact canonical file set.
- Approval recreation invalidates stale state when file-set or pricing identity changes; overlapping gained or removed batch preparations invalidate earlier approvals.
- A stale or cancelled batch cannot begin embedding work and resumes require fresh aggregate reapproval rather than silently falling through to a per-file confirmation.
- Existing repository and migration APIs remain compatible; `batch_id` and batch estimate fields are additive and queue APIs accept optional batch identifiers.

## Verification

- `python -m ruff check src tests`: passed.
- Focused Task 2 suite: 146 passed.
- Full suite: 676 passed, 62 skipped (opt-in Ollama tests); 2 Docling/Pydantic deprecation warnings.
- Added regression coverage for cancellation after approval, source/profile/index/provider changes, pricing and estimate changes, and exact gained/removed batch file sets.

## Batch membership gap closure

- RED: `test_directory_batch_rejects_unrelated_file_with_valid_batch_id` failed before the fix because the unrelated job inherited the valid batch approval.
- RED: `test_directory_batch_rejects_unknown_batch_id_for_member` also failed before the fix because an unknown batch ID could fall back to a path-matched approval.
- Added canonical job-path membership as a prerequisite for batch approval validity.
- Jobs carrying a batch ID now resolve only that exact approval; an unknown or unrelated job cannot fall back to another batch.
- Existing gain/removal and source/profile/index/provider/estimate checks remain in force.

## Final verification

- Membership RED check: 2 failed before implementation, then 2 passed after implementation.
- Focused Task 2 suite: 148 passed.
- Ruff: `All checks passed!`
- Full suite: 678 passed, 62 skipped (opt-in Ollama tests), 2 Docling/Pydantic deprecation warnings.
