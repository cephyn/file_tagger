from typing import Literal

from pydantic import Field

from ..cost_estimator import CloudCostEstimate
from ..domain.contracts import DomainRecord, TagDecision


AUTO_APPLY_CONFIDENCE_THRESHOLD = 0.90


class DirectoryScanFile(DomainRecord):
    path: str = Field(min_length=1)
    document_state: str = Field(min_length=1)
    file_hash: str = Field(min_length=1)
    size: int = Field(ge=0)
    modified_ns: int = Field(ge=0)


class DirectoryScanSkippedFile(DomainRecord):
    path: str = Field(min_length=1)
    file_type: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class DirectoryScanPreflight(DomainRecord):
    files: tuple[DirectoryScanFile, ...] = ()
    provider: Literal["ollama", "gemini"]
    estimate: CloudCostEstimate
    skipped_files: tuple[DirectoryScanSkippedFile, ...] = ()


class DirectoryScanResult(DomainRecord):
    file_decisions: dict[str, tuple[TagDecision, ...]] = Field(default_factory=dict)
    skipped_files: tuple[DirectoryScanSkippedFile, ...] = ()


def partition_directory_decisions(
    result: DirectoryScanResult,
    *,
    threshold: float = AUTO_APPLY_CONFIDENCE_THRESHOLD,
) -> tuple[dict[str, tuple[TagDecision, ...]], dict[str, tuple[TagDecision, ...]]]:
    if threshold < 0 or threshold > 1:
        raise ValueError("The auto-apply threshold must be between 0 and 1.")

    auto_apply: dict[str, tuple[TagDecision, ...]] = {}
    manual_review: dict[str, tuple[TagDecision, ...]] = {}
    for file_path, decisions in result.file_decisions.items():
        auto: list[TagDecision] = []
        review: list[TagDecision] = []
        for decision in decisions:
            if decision.decision == "accept" and decision.confidence >= threshold:
                auto.append(decision)
            elif decision.decision != "reject":
                review.append(decision)
        if auto:
            auto_apply[file_path] = tuple(auto)
        if review:
            manual_review[file_path] = tuple(review)
    return auto_apply, manual_review
