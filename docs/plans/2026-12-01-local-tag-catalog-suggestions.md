# Local Tag Catalog Suggestions Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task.

**Goal:** Make local AI suggestions reliably consider every existing tag in the catalog.

**Architecture:** Extend the local candidate-generation prompt with the complete existing-tag catalog, allow catalog names to be returned as candidates, and include the catalog in the recommendation cache key. Keep typed System One decisions and confidence review unchanged.

**Tech Stack:** Python, Pydantic, SQLAlchemy, PySide6, pytest

---

### Task 1: Add catalog-aware prompt tests

**Files:**
- Modify: `tests/tagging/test_candidate_service.py:584-644`
- Modify: `src/file_tagger/tagging/candidate_service.py:900-970`

**Step 1: Write the failing test**

Add a test beside `test_recommendations_use_existing_tag_spelling_case_insensitively`:

```python
def test_generation_prompt_contains_the_full_existing_tag_catalog() -> None:
    search = FakeSearch([])
    gateway = FakeGateway(["Adventure", "new tag"])
    cache = InMemoryTagRecommendationCache()

    recommend_tags(
        "A fantasy adventure.",
        file_hash="catalog-prompt",
        extraction_version="docling-v1",
        search=search,
        gateway=gateway,
        cache=cache,
        existing_tags=("Adventure", "Shadowdark", "Treasure Table"),
        max_candidates=4,
        confirmation_threshold=0.7,
    )

    prompt = gateway.chat_calls[0]["messages"][1]["content"]
    assert "Adventure" in prompt
    assert "Shadowdark" in prompt
    assert "Treasure Table" in prompt
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/tagging/test_candidate_service.py::test_generation_prompt_contains_the_full_existing_tag_catalog -v`

Expected: FAIL because the local generation prompt currently contains only semantically retrieved existing tags, not the full catalog.

**Step 3: Write minimal implementation**

Change `_generate_candidates` to receive catalog names separately from semantic candidates:

- Candidate generation user text must contain `Existing tag catalog: ...`.
- The system instruction must say to prefer relevant existing catalog tags and generate only useful new tags.
- The existing catalog must no longer be used as a set that rejects matching candidates.

Use the full `existing_tags` sequence at the call site in `recommend_tags_async`, while retaining `bounded_existing` for semantic ordering and candidate output priority.

**Step 4: Run test to verify it passes**

Run: `pytest tests/tagging/test_candidate_service.py::test_generation_prompt_contains_the_full_existing_tag_catalog -v`

Expected: PASS.

### Task 2: Classify catalog matches correctly

**Files:**
- Modify: `tests/tagging/test_candidate_service.py:620-644`
- Modify: `src/file_tagger/tagging/candidate_service.py:930-1011`

**Step 1: Add a catalog classification assertion**

Update `test_recommendations_use_existing_tag_spelling_case_insensitively` to make the generation gateway return a catalog name absent from semantic search:

```python
gateway = FakeGateway(["shadowdark", "new tag"])
existing_tags=("Adventure", "Shadowdark")
```

Expected result:

```python
assert [item.tag for item in result.decisions] == ["Shadowdark", "new tag"]
assert result.decisions[0].decision == "accept"
assert result.decisions[0].is_new is False
assert result.decisions[1].is_new is True
```

**Step 2: Run test to verify it fails or passes**

Run: `pytest tests/tagging/test_candidate_service.py::test_recommendations_use_existing_tag_spelling_case_insensitively -v`

It may already pass for returned catalog names if spelling metadata is complete, but the test must verify the end-to-end catalog prompt and absent-semantic-match path. Keep it as a regression test.

**Step 3: Implement merge behavior if needed**

Ensure `_merge_candidates` uses `existing_spelling` built from both semantic matches and the complete `existing_tags` catalog. A generated key present in this map must be normalized to canonical catalog spelling and marked `is_new=False`.

**Step 4: Run focused tests**

Run: `pytest tests/tagging/test_candidate_service.py::test_recommendations_use_existing_tag_spelling_case_insensitively tests/tagging/test_candidate_service.py::test_generation_prompt_contains_the_full_existing_tag_catalog -v`

Expected: PASS.

### Task 3: Include the catalog in cache identity

**Files:**
- Modify: `tests/tagging/test_candidate_service.py:736-757`
- Modify: `src/file_tagger/tagging/candidate_service.py:330-365`
- Modify: `src/file_tagger/tagging/candidate_service.py:854-858`

**Step 1: Write the failing cache test**

Add a test that performs the same file recommendation once with `existing_tags=("Adventure",)` and again with `existing_tags=("Shadowdark",)`:

```python
def test_existing_tag_catalog_change_invalidates_cache() -> None:
    search = FakeSearch([])
    gateway = FakeGateway(["invoice"])
    cache = InMemoryTagRecommendationCache()
    kwargs = {
        "file_hash": "catalog-cache",
        "extraction_version": "docling-v1",
        "search": search,
        "gateway": gateway,
        "cache": cache,
    }

    recommend_tags("a fantasy adventure", existing_tags=("Adventure",), **kwargs)
    recommend_tags("a fantasy adventure", existing_tags=("Shadowdark",), **kwargs)

    assert len(gateway.chat_calls) == 2
    assert len(gateway.decision_calls) == 2
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/tagging/test_candidate_service.py::test_existing_tag_catalog_change_invalidates_cache -v`

Expected: FAIL if the cache key only contains semantic candidates.

**Step 3: Implement catalog-aware cache identity**

- Build normalized catalog keys from both bounded semantic tags and `existing_tags`.
- Sort keys in `_candidate_set_digest` so database/search ordering does not alter the digest.
- Use the catalog-aware digest in cache lookup and persisted recommendations.

**Step 4: Run cache tests**

Run: `pytest tests/tagging/test_candidate_service.py::test_existing_tag_catalog_change_invalidates_cache tests/tagging/test_candidate_service.py::test_candidate_digest_preserves_bounded_order_and_refreshes_exact_spelling -v`

Expected: PASS.

### Task 4: Run focused validation

**Files:**
- Validate: `tests/tagging/test_candidate_service.py`
- Validate: `tests/tagging/test_decision_service.py`

**Step 1: Run candidate and decision suites**

Run: `pytest tests/tagging/test_candidate_service.py tests/tagging/test_decision_service.py -v`

Expected: PASS.

**Step 2: Run the smallest UI integration coverage**

Run: `pytest tests/ui/test_modern_tag_ui.py tests/test_startup_modern_integration.py -v`

Expected: PASS without changes to the existing UI layout or button behavior.

### Task 5: Commit implementation

**Step 1: Review the diff**

Run: `git --no-pager diff --stat; git --no-pager diff -- docs/plans/2026-12-01-local-tag-catalog-suggestions-design.md docs/plans/2026-12-01-local-tag-catalog-suggestions.md src/file_tagger/tagging/candidate_service.py tests/tagging/test_candidate_service.py`

**Step 2: Commit only implementation files**

```bash
git add src/file_tagger/tagging/candidate_service.py tests/tagging/test_candidate_service.py
git commit -m "Fix local existing tag suggestions"
```
