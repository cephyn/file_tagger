from collections.abc import Mapping
from typing import Literal

from pydantic import Field, model_validator

from ..cost_estimator import (
    CloudCostEstimate,
    DirectoryGeminiBatchEstimate,
    compute_directory_batch_source_digest,
)
from ..domain.contracts import DomainRecord, TagDecision
from ..indexing.chunker import DocumentChunk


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
    batch_source_digest: str = ""
    chunks_by_file: Mapping[str, tuple[DocumentChunk, ...]] = Field(default_factory=dict)
    skipped_files: tuple[DirectoryScanSkippedFile, ...] = ()

    @model_validator(mode="after")
    def populate_batch_source_identity(self) -> "DirectoryScanPreflight":
        ordered_files = tuple(sorted(self.files, key=lambda item: item.path))
        chunks_by_file = tuple(
            tuple(self.chunks_by_file.get(scan_file.path, ()))
            for scan_file in ordered_files
        )
        digest = compute_directory_batch_source_digest(
            tuple(scan_file.document_state for scan_file in ordered_files),
            chunks_by_file,
            self.provider,
            file_paths=tuple(scan_file.path for scan_file in ordered_files),
            file_hashes=tuple(scan_file.file_hash for scan_file in ordered_files),
            index_identity="directory-index-v1",
        )
        approved_source_digest = getattr(
            self.estimate,
            "approved_source_digest",
            "",
        )
        if (
            isinstance(self.estimate, DirectoryGeminiBatchEstimate)
            and approved_source_digest
            and approved_source_digest != digest
        ):
            raise ValueError(
                "Directory scan batch estimate was approved for stale or "
                "different source data."
            )
        object.__setattr__(self, "batch_source_digest", digest)
        return self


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
