from decimal import Decimal

from file_tagger.cost_estimator import (
    DirectoryGeminiBatchEstimate,
    estimate_cloud_cost,
    estimate_directory_gemini_batch_cost,
    estimate_tag_analysis_cost,
)
from file_tagger.indexing.chunker import DocumentChunk


def _chunk(text: str, ordinal: int) -> DocumentChunk:
    return DocumentChunk(
        stable_id=f"chunk-{ordinal}",
        ordinal=ordinal,
        page_number=1,
        text=text,
        source_span=(0, len(text)),
        content_hash=f"hash-{ordinal}",
    )


def test_gemini_estimate_counts_every_chunk_and_tag_pass() -> None:
    estimate = estimate_cloud_cost(
        [_chunk("x" * 400, 0), _chunk("y" * 400, 1)],
        document_state="z" * 400,
        provider="gemini",
    )

    assert estimate.provider == "gemini"
    assert estimate.embedding_tokens == 200
    assert estimate.candidate_input_tokens == 116
    assert estimate.decision_input_tokens == 132
    assert estimate.expected_output_tokens == 512
    assert estimate.estimated_usd_expected > estimate.estimated_usd_minimum
    assert estimate.estimated_usd_maximum > estimate.estimated_usd_expected
    assert estimate.pricing_version == "gemini-config-v1"
    assert estimate.requires_confirmation is True


def test_gemini_estimate_empty_chunks_uses_document_tokens() -> None:
    estimate = estimate_cloud_cost(
        (),
        document_state="x" * 400,
        provider="gemini",
    )

    assert estimate.embedding_tokens == 100


def test_ollama_estimate_is_free() -> None:
    estimate = estimate_cloud_cost(
        [_chunk("x" * 400, 0)],
        document_state="local document",
        provider="ollama",
    )

    assert estimate.expected_usd == 0
    assert estimate.estimated_usd_expected == 0
    assert estimate.requires_confirmation is False


def test_unknown_provider_is_rejected() -> None:
    try:
        estimate_cloud_cost(
            [_chunk("x" * 400, 0)],
            document_state="document",
            provider="openai",
        )
    except ValueError as exc:
        assert "Provider" in str(exc)
    else:
        raise AssertionError("Unknown providers must be rejected")


def test_tag_analysis_estimate_sums_every_gemini_file() -> None:
    estimate = estimate_tag_analysis_cost(
        ("a" * 400, "b" * 800),
        provider="gemini",
    )

    assert estimate.chunk_count == 0
    assert estimate.candidate_input_tokens == 332
    assert estimate.decision_input_tokens == 364
    assert estimate.expected_output_tokens == 1024


def test_tag_analysis_estimate_is_free_for_ollama() -> None:
    estimate = estimate_tag_analysis_cost(
        ("first", "second"),
        provider="ollama",
    )

    assert estimate.estimated_usd_expected == Decimal("0")
    assert estimate.requires_confirmation is False


def test_directory_batch_estimate_includes_embeddings_and_tag_analysis() -> None:
    estimate = estimate_directory_gemini_batch_cost(
        ("x" * 400, "y" * 800),
        (
            (_chunk("x" * 400, 0),),
            (_chunk("y" * 400, 1), _chunk("y" * 400, 2)),
        ),
        provider="gemini",
    )

    assert isinstance(estimate, DirectoryGeminiBatchEstimate)
    assert estimate.file_count == 2
    assert estimate.chunk_count == 3
    assert estimate.embedding_tokens == 300
    assert estimate.candidate_input_tokens == 332
    assert estimate.decision_input_tokens == 364
    assert estimate.expected_output_tokens == 1024


def test_directory_batch_ollama_estimate_is_free() -> None:
    estimate = estimate_directory_gemini_batch_cost(
        ("first", "second"),
        (
            (_chunk("first", 0),),
            (_chunk("second", 1),),
        ),
        provider="ollama",
    )

    assert estimate.file_count == 2
    assert estimate.chunk_count == 2
    assert estimate.estimated_usd_expected == Decimal("0")
    assert estimate.requires_confirmation is False


def test_directory_batch_unknown_provider_is_rejected() -> None:
    try:
        estimate_directory_gemini_batch_cost(
            ("document",),
            ((_chunk("document", 0),),),
            provider="openai",
        )
    except ValueError as exc:
        assert "Provider" in str(exc)
    else:
        raise AssertionError("Unknown providers must be rejected")


def test_directory_batch_source_digest_is_deterministic() -> None:
    chunks = (
        (_chunk("x" * 400, 0),),
        (_chunk("y" * 400, 1), _chunk("y" * 400, 2)),
    )
    first = estimate_directory_gemini_batch_cost(
        ("x" * 400, "y" * 800),
        chunks,
        provider="gemini",
    )
    second = estimate_directory_gemini_batch_cost(
        ("x" * 400, "y" * 800),
        tuple(tuple(chunk.model_copy(deep=True) for chunk in file_chunks) for file_chunks in chunks),
        provider="gemini",
    )

    assert first.approved_source_digest == second.approved_source_digest


def test_directory_batch_source_hash_change_changes_digest() -> None:
    original = estimate_directory_gemini_batch_cost(
        ("x" * 400,),
        ((_chunk("x" * 400, 0),),),
        provider="gemini",
    )
    changed_chunk = _chunk("x" * 400, 0).model_copy(
        update={"content_hash": "changed-source-hash"}
    )
    changed = estimate_directory_gemini_batch_cost(
        ("x" * 400,),
        ((changed_chunk,),),
        provider="gemini",
    )

    assert original.approved_source_digest != changed.approved_source_digest


def test_directory_batch_vision_reserve_does_not_double_count_legacy_flag() -> None:
    estimate = estimate_directory_gemini_batch_cost(
        ("image",),
        ((_chunk("image", 0),),
        ),
        provider="gemini",
        include_vision=True,
        standalone_vision_jobs=1,
    )

    assert estimate.vision_input_tokens == 1024
    assert estimate.vision_output_tokens == 512
    assert estimate.expected_output_tokens == 1024


def test_directory_batch_source_digest_includes_file_path_and_hash() -> None:
    chunks = ((_chunk("x" * 400, 0),),)
    original = estimate_directory_gemini_batch_cost(
        ("x" * 400,),
        chunks,
        provider="gemini",
        file_paths=("C:/source.txt",),
        file_hashes=("file-hash",),
    )
    changed = estimate_directory_gemini_batch_cost(
        ("x" * 400,),
        chunks,
        provider="gemini",
        file_paths=("C:/source.txt",),
        file_hashes=("changed-file-hash",),
    )

    assert original.approved_source_digest != changed.approved_source_digest


def test_openrouter_free_roles_estimate_zero() -> None:
    estimate = estimate_directory_gemini_batch_cost(
        ("x" * 400,),
        ((_chunk("x" * 400, 0),),),
        provider="openrouter",
    )

    assert estimate.provider == "openrouter"
    assert estimate.requires_confirmation is True
    assert estimate.embedding_tokens == 100
    assert estimate.estimated_usd_minimum == Decimal("0")
    assert estimate.estimated_usd_expected == Decimal("0")
    assert estimate.estimated_usd_maximum == Decimal("0")
    assert all(item.usd == Decimal("0") for item in estimate.breakdown)
    assert "openrouter/free" in estimate.model_ids
    assert any("routed model" in note for note in estimate.assumptions)
