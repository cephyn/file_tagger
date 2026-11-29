from decimal import Decimal

from file_tagger.cost_estimator import (
    estimate_cloud_cost,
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
