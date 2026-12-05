from dataclasses import fields as dataclass_fields, replace
from types import SimpleNamespace

import pytest

from file_tagger.cost_estimator import (
    DirectoryGeminiBatchEstimate,
    estimate_cloud_cost,
    estimate_directory_gemini_batch_cost,
)
from file_tagger.domain.contracts import TagDecision
from file_tagger.domain.errors import (
    CloudCostConfirmationRequiredError,
    DirectoryScanCancelledError,
    DirectoryScanProviderChangedError,
    DirectoryScanSourceChangedError,
)
from file_tagger.tag_suggestion import TagSuggester
from file_tagger import tag_suggestion
from file_tagger.tagging.cache import CachedTagRecommendations
from file_tagger.tagging.directory_scan import (
    DirectoryScanFile,
    DirectoryScanResult,
    DirectoryScanPreflight,
    partition_directory_decisions,
)
from file_tagger.indexing.chunker import DocumentChunk
from file_tagger.indexing.service import GeminiDirectoryBatchEstimate


def make_scan_result(
    file_path: str,
    *decisions: TagDecision,
) -> DirectoryScanResult:
    return DirectoryScanResult(file_decisions={file_path: tuple(decisions)})


def test_partition_auto_applies_accepted_tag_at_threshold() -> None:
    result = make_scan_result(
        "file.txt",
        TagDecision(tag="tax", decision="accept", confidence=0.90),
    )

    auto_apply, manual_review = partition_directory_decisions(result)

    assert [item.tag for item in auto_apply["file.txt"]] == ["tax"]
    assert manual_review == {}


def test_partition_keeps_review_decision_manual_even_above_threshold() -> None:
    result = make_scan_result(
        "file.txt",
        TagDecision(tag="tax", decision="review", confidence=0.95),
    )

    auto_apply, manual_review = partition_directory_decisions(result)

    assert auto_apply == {}
    assert [item.tag for item in manual_review["file.txt"]] == ["tax"]


def test_partition_never_auto_applies_below_threshold() -> None:
    result = make_scan_result(
        "file.txt",
        TagDecision(tag="tax", decision="accept", confidence=0.899999),
    )

    auto_apply, manual_review = partition_directory_decisions(result)

    assert auto_apply == {}
    assert [item.tag for item in manual_review["file.txt"]] == ["tax"]


def test_directory_preflight_carries_batch_identity_and_chunks() -> None:
    chunk = DocumentChunk(
        stable_id="chunk-0",
        ordinal=0,
        page_number=1,
        text="document",
        source_span=(0, 8),
        content_hash="chunk-hash",
    )
    scan_file = DirectoryScanFile(
        path="/tmp/source.txt",
        document_state="document",
        file_hash="file-hash",
        size=8,
        modified_ns=1,
    )
    estimate = estimate_directory_gemini_batch_cost(
        ("document",),
        ((chunk,),),
        provider="gemini",
        file_paths=("/tmp/source.txt",),
        file_hashes=("file-hash",),
    )

    preflight = DirectoryScanPreflight(
        files=(scan_file,),
        provider="gemini",
        estimate=estimate,
        chunks_by_file={"/tmp/source.txt": (chunk,)},
    )

    assert preflight.chunks_by_file["/tmp/source.txt"] == (chunk,)
    assert len(preflight.batch_source_digest) == 64


def test_directory_preflight_source_hash_change_changes_batch_digest() -> None:
    chunk = DocumentChunk(
        stable_id="chunk-0",
        ordinal=0,
        page_number=1,
        text="document",
        source_span=(0, 8),
        content_hash="chunk-hash",
    )
    scan_file = DirectoryScanFile(
        path="/tmp/source.txt",
        document_state="document",
        file_hash="file-hash",
        size=8,
        modified_ns=1,
    )
    estimate = estimate_directory_gemini_batch_cost(
        ("document",),
        ((chunk,),),
        provider="gemini",
        file_paths=("/tmp/source.txt",),
        file_hashes=("file-hash",),
    )
    original = DirectoryScanPreflight(
        files=(scan_file,),
        provider="gemini",
        estimate=estimate,
        chunks_by_file={"/tmp/source.txt": (chunk,)},
    )
    changed_file = scan_file.model_copy(update={"file_hash": "changed-file-hash"})
    changed_estimate = estimate_directory_gemini_batch_cost(
        ("document",),
        ((chunk,),),
        provider="gemini",
        file_paths=("/tmp/source.txt",),
        file_hashes=("changed-file-hash",),
    )
    changed = DirectoryScanPreflight(
        files=(changed_file,),
        provider="gemini",
        estimate=changed_estimate,
        chunks_by_file={"/tmp/source.txt": (chunk,)},
    )

    assert original.batch_source_digest != changed.batch_source_digest


def test_directory_preflight_recomputes_caller_supplied_stale_batch_digest() -> None:
    chunk = DocumentChunk(
        stable_id="chunk-0",
        ordinal=0,
        page_number=1,
        text="document",
        source_span=(0, 8),
        content_hash="chunk-hash",
    )
    scan_file = DirectoryScanFile(
        path="/tmp/source.txt",
        document_state="document",
        file_hash="file-hash",
        size=8,
        modified_ns=1,
    )
    estimate = estimate_directory_gemini_batch_cost(
        ("document",),
        ((chunk,),),
        provider="gemini",
        file_paths=("/tmp/source.txt",),
        file_hashes=("file-hash",),
    )

    preflight = DirectoryScanPreflight(
        files=(scan_file,),
        provider="gemini",
        estimate=estimate,
        batch_source_digest="caller-supplied-stale-digest",
        chunks_by_file={"/tmp/source.txt": (chunk,)},
    )

    assert preflight.batch_source_digest != "caller-supplied-stale-digest"
    assert len(preflight.batch_source_digest) == 64


def test_directory_preflight_does_not_compare_indexing_and_preflight_digest_representations(
    tmp_path,
) -> None:
    source = tmp_path / "source.txt"
    source.write_text("source document", encoding="utf-8")
    chunk = DocumentChunk(
        stable_id="chunk-0",
        ordinal=0,
        page_number=1,
        text="source document",
        source_span=(0, 15),
        content_hash="chunk-hash",
    )
    scan_file = DirectoryScanFile(
        path=str(source.resolve()),
        document_state="source document",
        file_hash="file-hash",
        size=source.stat().st_size,
        modified_ns=source.stat().st_mtime_ns,
    )
    base_estimate = estimate_directory_gemini_batch_cost(
        ("source document",),
        ((chunk,),),
        provider="gemini",
        file_paths=(str(source.resolve()),),
        file_hashes=("file-hash",),
        index_identity="gemini-index-v1",
    )
    estimate_values = {
        field.name: getattr(base_estimate, field.name)
        for field in dataclass_fields(base_estimate)
    }
    estimate = GeminiDirectoryBatchEstimate(
        batch_id="batch-modern-index",
        **estimate_values,
    )
    estimate = replace(
        estimate,
        approved_source_digest="indexing-route-digest",
    )

    preflight = DirectoryScanPreflight(
        files=(scan_file,),
        provider="gemini",
        estimate=estimate,
        chunks_by_file={str(source.resolve()): (chunk,)},
    )

    assert preflight.batch_source_digest != estimate.approved_source_digest


class FakeCandidateService:
    def __init__(self, *, cache_hit: bool) -> None:
        self.cache_hit = cache_hit
        self.calls: list[dict[str, object]] = []

    def recommend(
        self,
        document_state: str,
        **kwargs: object,
    ) -> CachedTagRecommendations:
        self.calls.append({"document_state": document_state, **kwargs})
        if self.cache_hit:
            return CachedTagRecommendations(
                file_path=str(kwargs.get("file_path")),
                file_hash=str(kwargs.get("file_hash")),
                document_state_digest="state",
                candidate_model_digest="candidate",
                decision_model_digest="decision",
                decisions=(
                    TagDecision(tag="tax", decision="accept", confidence=0.95),
                ),
            )
        raise CloudCostConfirmationRequiredError(
            estimate_cloud_cost((), document_state, provider="gemini")
        )


def test_prepare_gemini_directory_scan_makes_no_provider_calls(tmp_path) -> None:
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("first document", encoding="utf-8")
    second.write_text("second document", encoding="utf-8")
    candidate_service = FakeCandidateService(cache_hit=False)
    suggester = TagSuggester(
        SimpleNamespace(),
        modern_runtime=SimpleNamespace(active_provider="gemini"),
        candidate_service=candidate_service,
    )

    preflight = suggester.prepare_directory_scan((str(first), str(second)))

    assert preflight.provider == "gemini"
    assert preflight.estimate.requires_confirmation is True
    assert candidate_service.calls == []


def test_prepare_gemini_directory_scan_estimates_real_supported_document_chunks(
    tmp_path,
) -> None:
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("first document", encoding="utf-8")
    second.write_text("second document", encoding="utf-8")
    suggester = TagSuggester(
        SimpleNamespace(),
        modern_runtime=SimpleNamespace(active_provider="gemini"),
    )

    preflight = suggester.prepare_directory_scan((str(first), str(second)))

    assert isinstance(preflight.estimate, DirectoryGeminiBatchEstimate)
    assert preflight.estimate.file_count == 2
    assert preflight.estimate.chunk_count == 2
    assert preflight.estimate.embedding_tokens > 0
    assert set(preflight.chunks_by_file) == {
        str(first.resolve()),
        str(second.resolve()),
    }
    assert all(preflight.chunks_by_file[path] for path in preflight.chunks_by_file)


def test_large_plain_text_preflight_chunks_full_file_not_state_sample(tmp_path) -> None:
    source = tmp_path / "large.txt"
    content = ("full plain-text line " * 3000).strip()
    source.write_text(content, encoding="utf-8")
    suggester = TagSuggester(
        SimpleNamespace(),
        modern_runtime=SimpleNamespace(active_provider="gemini"),
    )

    preflight = suggester.prepare_directory_scan((str(source),))
    chunks = preflight.chunks_by_file[str(source.resolve())]
    chunk_text = "".join(
        chunk.text
        for chunk in chunks
    )

    assert len(content) > tag_suggestion.MAX_DOCUMENT_STATE_SAMPLE_BYTES
    assert len(chunk_text) > tag_suggestion.MAX_DOCUMENT_STATE_SAMPLE_BYTES
    assert len(chunk_text) >= len(content)
    assert len(preflight.files[0].document_state.encode("utf-8")) <= (
        tag_suggestion.MAX_DOCUMENT_STATE_SAMPLE_BYTES
    )


def test_gemini_preflight_rejects_unconfirmed_cache_miss(tmp_path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("source document", encoding="utf-8")
    candidate_service = FakeCandidateService(cache_hit=False)
    suggester = TagSuggester(
        SimpleNamespace(),
        modern_runtime=SimpleNamespace(active_provider="gemini"),
        candidate_service=candidate_service,
    )
    preflight = suggester.prepare_directory_scan((str(source),))

    with pytest.raises(CloudCostConfirmationRequiredError) as exc_info:
        suggester.recommend_preflight_tags(
            preflight,
            cost_confirmed=False,
        )

    assert exc_info.value.estimate is preflight.estimate
    assert candidate_service.calls


def test_openrouter_preflight_rejects_unconfirmed_cache_miss(tmp_path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("source document", encoding="utf-8")
    candidate_service = FakeCandidateService(cache_hit=False)
    suggester = TagSuggester(
        SimpleNamespace(),
        modern_runtime=SimpleNamespace(active_provider="openrouter"),
        candidate_service=candidate_service,
    )
    preflight = suggester.prepare_directory_scan((str(source),))

    assert preflight.provider == "openrouter"
    assert preflight.estimate.requires_confirmation is True
    with pytest.raises(CloudCostConfirmationRequiredError) as exc_info:
        suggester.recommend_preflight_tags(
            preflight,
            cost_confirmed=False,
        )

    assert exc_info.value.estimate is preflight.estimate
    assert candidate_service.calls


def test_gemini_preflight_uses_cached_recommendations_without_cloud_confirmation(
    tmp_path,
) -> None:
    source = tmp_path / "source.txt"
    source.write_text("source document", encoding="utf-8")
    candidate_service = FakeCandidateService(cache_hit=True)
    suggester = TagSuggester(
        SimpleNamespace(),
        modern_runtime=SimpleNamespace(active_provider="gemini"),
        candidate_service=candidate_service,
    )
    preflight = suggester.prepare_directory_scan((str(source),))

    result = suggester.recommend_preflight_tags(
        preflight,
        cost_confirmed=False,
    )

    assert [item.tag for item in result.file_decisions[str(source.resolve())]] == ["tax"]
    assert candidate_service.calls


def test_ollama_preflight_does_not_require_confirmation(tmp_path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("source document", encoding="utf-8")
    suggester = TagSuggester(
        SimpleNamespace(),
        modern_runtime=SimpleNamespace(active_provider="ollama"),
    )

    preflight = suggester.prepare_directory_scan((str(source),))

    assert preflight.provider == "ollama"
    assert preflight.estimate.requires_confirmation is False


def test_directory_preflight_rejects_changed_source_before_analysis(tmp_path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("source document", encoding="utf-8")
    candidate_service = FakeCandidateService(cache_hit=True)
    suggester = TagSuggester(
        SimpleNamespace(),
        modern_runtime=SimpleNamespace(active_provider="gemini"),
        candidate_service=candidate_service,
    )
    preflight = suggester.prepare_directory_scan((str(source),))
    source.write_text("source document changed", encoding="utf-8")

    with pytest.raises(DirectoryScanSourceChangedError):
        suggester.recommend_preflight_tags(
            preflight,
            cost_confirmed=True,
        )

    assert candidate_service.calls == []


def test_directory_preflight_skips_unsupported_file_and_continues(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unsupported = tmp_path / "table.weird"
    supported = tmp_path / "notes.txt"
    unsupported.write_bytes(b"unsupported")
    supported.write_text("supported document", encoding="utf-8")
    candidate_service = FakeCandidateService(cache_hit=True)
    suggester = TagSuggester(
        SimpleNamespace(),
        modern_runtime=SimpleNamespace(active_provider="gemini"),
        candidate_service=candidate_service,
    )

    def fake_extract(file_path: str):
        if str(file_path).endswith(".weird"):
            return SimpleNamespace(
                status="failed",
                failure="unsupported",
                full_markdown="",
                diagnostics=(),
            )
        return SimpleNamespace(full_markdown="supported document")

    monkeypatch.setattr(tag_suggestion, "extract_document", fake_extract)

    preflight = suggester.prepare_directory_scan(
        (str(unsupported), str(supported))
    )

    assert [item.path for item in preflight.files] == [str(supported.resolve())]
    assert [item.path for item in preflight.skipped_files] == [
        str(unsupported.resolve())
    ]
    assert preflight.skipped_files[0].file_type == ".weird"

    result = suggester.recommend_preflight_tags(
        preflight,
        cost_confirmed=True,
    )

    assert str(supported.resolve()) in result.file_decisions
    assert [item.path for item in result.skipped_files] == [
        str(unsupported.resolve())
    ]


def test_directory_preflight_rejects_provider_change(tmp_path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("source document", encoding="utf-8")
    runtime = SimpleNamespace(active_provider="gemini")
    candidate_service = FakeCandidateService(cache_hit=True)
    suggester = TagSuggester(
        SimpleNamespace(),
        modern_runtime=runtime,
        candidate_service=candidate_service,
    )
    preflight = suggester.prepare_directory_scan((str(source),))
    runtime.active_provider = "ollama"

    with pytest.raises(DirectoryScanProviderChangedError):
        suggester.recommend_preflight_tags(
            preflight,
            cost_confirmed=True,
        )

    assert candidate_service.calls == []


def test_directory_preflight_honors_cancellation(tmp_path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("source document", encoding="utf-8")
    cancelled = {"value": False}
    suggester = TagSuggester(
        SimpleNamespace(),
        modern_runtime=SimpleNamespace(active_provider="ollama"),
    )
    preflight = suggester.prepare_directory_scan(
        (str(source),),
        cancellation_check=lambda: cancelled["value"],
    )
    cancelled["value"] = True

    with pytest.raises(DirectoryScanCancelledError):
        suggester.recommend_preflight_tags(
            preflight,
            cost_confirmed=True,
            cancellation_check=lambda: cancelled["value"],
        )


def test_directory_preflight_rechecks_source_before_candidate_call(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.txt"
    source.write_text("source document", encoding="utf-8")
    candidate_service = FakeCandidateService(cache_hit=True)
    suggester = TagSuggester(
        SimpleNamespace(),
        modern_runtime=SimpleNamespace(active_provider="gemini"),
        candidate_service=candidate_service,
    )
    preflight = suggester.prepare_directory_scan((str(source),))
    original_recommend = suggester.recommend_tags_for_file

    def mutate_then_recommend(
        file_path: str,
        *,
        force_refresh: bool = False,
        cost_confirmed: bool = False,
        document_state_override: str | None = None,
        file_hash_override: str | None = None,
    ) -> CachedTagRecommendations:
        del force_refresh
        source.write_text("source document changed", encoding="utf-8")
        return original_recommend(
            file_path,
            force_refresh=False,
            cost_confirmed=cost_confirmed,
            document_state_override=document_state_override,
            file_hash_override=file_hash_override,
        )

    monkeypatch.setattr(
        suggester,
        "recommend_tags_for_file",
        mutate_then_recommend,
    )

    with pytest.raises(DirectoryScanSourceChangedError):
        suggester.recommend_preflight_tags(
            preflight,
            cost_confirmed=True,
        )

    assert candidate_service.calls == []
