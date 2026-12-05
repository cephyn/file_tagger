"""Typed local-model tagging services."""

from .cache import (
    CachedTagRecommendations,
    DatabaseTagRecommendationCache,
    InMemoryTagRecommendationCache,
    StoredTagRecommendations,
)
from .candidate_service import (
    DEFAULT_CANDIDATE_MODEL,
    CandidateService,
    recommend_tags,
    recommend_tags_async,
)
from .decision_service import (
    DEFAULT_DECISION_MODEL,
    TagDecisionResult,
    decide_tags,
    decide_tags_async,
)
from .directory_scan import (
    AUTO_APPLY_CONFIDENCE_THRESHOLD,
    DirectoryScanFile,
    DirectoryScanPreflight,
    DirectoryScanResult,
    DirectoryScanSkippedFile,
    partition_directory_decisions,
)

__all__ = (
    "CachedTagRecommendations",
    "CandidateService",
    "DEFAULT_CANDIDATE_MODEL",
    "DEFAULT_DECISION_MODEL",
    "DatabaseTagRecommendationCache",
    "InMemoryTagRecommendationCache",
    "StoredTagRecommendations",
    "TagDecisionResult",
    "AUTO_APPLY_CONFIDENCE_THRESHOLD",
    "DirectoryScanFile",
    "DirectoryScanPreflight",
    "DirectoryScanResult",
    "DirectoryScanSkippedFile",
    "decide_tags",
    "decide_tags_async",
    "recommend_tags",
    "recommend_tags_async",
    "partition_directory_decisions",
)
