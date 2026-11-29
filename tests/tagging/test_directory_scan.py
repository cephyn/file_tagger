from file_tagger.domain.contracts import TagDecision
from file_tagger.tagging.directory_scan import (
    DirectoryScanResult,
    partition_directory_decisions,
)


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
