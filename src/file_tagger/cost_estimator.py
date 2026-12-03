from dataclasses import dataclass, replace
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from typing import Literal, Sequence

from .adapters.gemini.gateway import (
    GEMINI_DECISION_MODEL,
    GEMINI_EMBEDDING_MODEL,
    GEMINI_GENERATION_MODEL,
)
from .adapters.openrouter.gateway import (
    OPENROUTER_DECISION_MODEL,
    OPENROUTER_EMBEDDING_MODEL,
    OPENROUTER_GENERATION_MODEL,
)
from .indexing.chunker import DocumentChunk, estimate_token_count


CostProvider = Literal["ollama", "gemini", "openrouter"]
_COST_PROVIDERS = ("ollama", "gemini", "openrouter")
SIX_PLACES = Decimal("0.000001")
MILLION = Decimal("1000000")


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    role: Literal["embedding", "candidate", "decision", "vision", "output"]
    model: str
    input_tokens: int
    output_tokens: int
    usd: Decimal


@dataclass(frozen=True, slots=True)
class CloudPricingTable:
    embedding_usd_per_million: Decimal
    generation_input_usd_per_million: Decimal
    generation_output_usd_per_million: Decimal
    decision_input_usd_per_million: Decimal
    decision_output_usd_per_million: Decimal
    minimum_multiplier: Decimal = Decimal("0.5")
    maximum_multiplier: Decimal = Decimal("2.0")

    def __post_init__(self) -> None:
        values = (
            self.embedding_usd_per_million,
            self.generation_input_usd_per_million,
            self.generation_output_usd_per_million,
            self.decision_input_usd_per_million,
            self.decision_output_usd_per_million,
            self.minimum_multiplier,
            self.maximum_multiplier,
        )
        if any(value < 0 for value in values):
            raise ValueError("Cloud pricing values and range multipliers cannot be negative.")
        if self.minimum_multiplier > self.maximum_multiplier:
            raise ValueError("The minimum cost multiplier cannot exceed the maximum.")

    @classmethod
    def for_gemini(cls) -> "CloudPricingTable":
        return cls(
            embedding_usd_per_million=Decimal("0.20"),
            generation_input_usd_per_million=Decimal("3.00"),
            generation_output_usd_per_million=Decimal("12.00"),
            decision_input_usd_per_million=Decimal("3.00"),
            decision_output_usd_per_million=Decimal("12.00"),
        )


# OpenRouter roles use `:free` models, so every role is priced at zero.
_OPENROUTER_FREE_PRICING = CloudPricingTable(
    embedding_usd_per_million=Decimal("0"),
    generation_input_usd_per_million=Decimal("0"),
    generation_output_usd_per_million=Decimal("0"),
    decision_input_usd_per_million=Decimal("0"),
    decision_output_usd_per_million=Decimal("0"),
)
_OPENROUTER_ROLE_MODELS = {
    "embedding": OPENROUTER_EMBEDDING_MODEL,
    "candidate": OPENROUTER_GENERATION_MODEL,
    "decision": OPENROUTER_DECISION_MODEL,
    "vision": OPENROUTER_GENERATION_MODEL,
    "output": OPENROUTER_GENERATION_MODEL,
}
_OPENROUTER_FREE_ASSUMPTIONS = (
    "Token counts use 1 token per 4 characters.",
    "OpenRouter free-model roles are estimated at $0.",
    "openrouter/free bills at the routed model's price when a paid model is routed.",
    "Provider rate limits, retries, and actual output length may change usage.",
)


@dataclass(frozen=True, slots=True)
class CloudCostEstimate:
    provider: CostProvider
    model_ids: tuple[str, ...]
    embedding_tokens: int
    candidate_input_tokens: int
    decision_input_tokens: int
    expected_output_tokens: int
    chunk_count: int
    estimated_usd_minimum: Decimal
    estimated_usd_expected: Decimal
    estimated_usd_maximum: Decimal
    pricing_version: str
    requires_confirmation: bool
    assumptions: tuple[str, ...]
    breakdown: tuple[CostBreakdown, ...]
    vision_input_tokens: int = 0
    vision_output_tokens: int = 0

    @property
    def expected_usd(self) -> Decimal:
        return self.estimated_usd_expected


@dataclass(frozen=True, slots=True)
class DirectoryGeminiBatchEstimate(CloudCostEstimate):
    file_count: int = 0
    approved_source_digest: str = ""


def _rounded_usd(value: Decimal) -> Decimal:
    return value.quantize(SIX_PLACES, rounding=ROUND_HALF_UP)


def _as_openrouter_free(estimate: CloudCostEstimate) -> CloudCostEstimate:
    """Relabel a token-count estimate computed with zero pricing as OpenRouter."""
    breakdown = tuple(
        replace(item, model=_OPENROUTER_ROLE_MODELS[item.role]) for item in estimate.breakdown
    )
    return replace(
        estimate,
        provider="openrouter",
        model_ids=tuple(dict.fromkeys(item.model for item in breakdown)),
        breakdown=breakdown,
        pricing_version="openrouter-free-v1",
        assumptions=_OPENROUTER_FREE_ASSUMPTIONS,
    )


def estimate_cloud_cost(
    chunks: Sequence[DocumentChunk],
    document_state: str,
    provider: str,
    *,
    pricing: CloudPricingTable | None = None,
    include_vision: bool = False,
) -> CloudCostEstimate:
    if provider not in _COST_PROVIDERS:
        raise ValueError("Provider must be 'ollama', 'gemini', or 'openrouter'.")
    if not isinstance(document_state, str):
        raise ValueError("Document state must be a string.")

    if provider == "openrouter":
        return _as_openrouter_free(
            estimate_cloud_cost(
                chunks,
                document_state,
                "gemini",
                pricing=_OPENROUTER_FREE_PRICING,
            )
        )

    chunk_count = len(chunks)
    if provider == "ollama":
        return CloudCostEstimate(
            provider="ollama",
            model_ids=(),
            embedding_tokens=0,
            candidate_input_tokens=0,
            decision_input_tokens=0,
            expected_output_tokens=0,
            chunk_count=chunk_count,
            estimated_usd_minimum=Decimal("0"),
            estimated_usd_expected=Decimal("0"),
            estimated_usd_maximum=Decimal("0"),
            pricing_version="local-free",
            requires_confirmation=False,
            assumptions=("Ollama is local and is not billed through a cloud provider.",),
            breakdown=(),
        )

    selected_pricing = pricing or CloudPricingTable.for_gemini()
    document_tokens = estimate_token_count(document_state) if document_state else 0
    embedding_tokens = (
        sum(estimate_token_count(chunk.text) for chunk in chunks)
        if chunks
        else document_tokens
    )
    candidate_input_tokens = document_tokens + 16
    decision_input_tokens = document_tokens + 32
    tag_output_tokens = 512
    vision_input_tokens = 1024 if include_vision else 0
    vision_output_tokens = 512 if include_vision else 0
    expected_output_tokens = tag_output_tokens + vision_output_tokens

    embedding_usd = (
        Decimal(embedding_tokens) / MILLION
        * selected_pricing.embedding_usd_per_million
    )
    candidate_usd = (
        Decimal(candidate_input_tokens) / MILLION
        * selected_pricing.generation_input_usd_per_million
    )
    decision_usd = (
        Decimal(decision_input_tokens) / MILLION
        * selected_pricing.decision_input_usd_per_million
    )
    tag_output_usd = (
        Decimal(tag_output_tokens) / MILLION
        * selected_pricing.generation_output_usd_per_million
    )
    vision_input_usd = (
        Decimal(vision_input_tokens) / MILLION
        * selected_pricing.generation_input_usd_per_million
    )
    vision_output_usd = (
        Decimal(vision_output_tokens) / MILLION
        * selected_pricing.generation_output_usd_per_million
    )
    expected = _rounded_usd(
        embedding_usd
        + candidate_usd
        + decision_usd
        + tag_output_usd
        + vision_input_usd
        + vision_output_usd
    )
    minimum = _rounded_usd(
        expected * selected_pricing.minimum_multiplier
    )
    maximum = _rounded_usd(
        expected * selected_pricing.maximum_multiplier
    )

    breakdown = (
        CostBreakdown(
            role="embedding",
            model=GEMINI_EMBEDDING_MODEL,
            input_tokens=embedding_tokens,
            output_tokens=0,
            usd=_rounded_usd(embedding_usd),
        ),
        CostBreakdown(
            role="candidate",
            model=GEMINI_GENERATION_MODEL,
            input_tokens=candidate_input_tokens,
            output_tokens=0,
            usd=_rounded_usd(candidate_usd),
        ),
        CostBreakdown(
            role="decision",
            model=GEMINI_DECISION_MODEL,
            input_tokens=decision_input_tokens,
            output_tokens=0,
            usd=_rounded_usd(decision_usd),
        ),
        *(
            (
                CostBreakdown(
                    role="vision",
                    model=GEMINI_GENERATION_MODEL,
                    input_tokens=vision_input_tokens,
                    output_tokens=vision_output_tokens,
                    usd=_rounded_usd(vision_input_usd + vision_output_usd),
                ),
            )
            if include_vision
            else ()
        ),
        CostBreakdown(
            role="output",
            model=GEMINI_GENERATION_MODEL,
            input_tokens=0,
            output_tokens=tag_output_tokens,
            usd=_rounded_usd(tag_output_usd),
        ),
    )

    assumptions = (
        "Token counts use 1 token per 4 characters.",
        "The estimate includes 16 candidate instructions and 32 decision instructions.",
        "The output reserve is 512 tokens.",
        *(
            ("Standalone Gemini vision is estimated with 1,024 input and 512 output reserve tokens.",)
            if include_vision
            else ()
        ),
        "Provider tokenization, retries, free tier, caching, tax, and actual output length may change the bill.",
    )
    return CloudCostEstimate(
        provider="gemini",
        model_ids=(
            GEMINI_EMBEDDING_MODEL,
            GEMINI_GENERATION_MODEL,
            GEMINI_DECISION_MODEL,
        ),
        embedding_tokens=embedding_tokens,
        candidate_input_tokens=candidate_input_tokens,
        decision_input_tokens=decision_input_tokens,
        expected_output_tokens=expected_output_tokens,
        chunk_count=chunk_count,
        estimated_usd_minimum=minimum,
        estimated_usd_expected=expected,
        estimated_usd_maximum=maximum,
        pricing_version="gemini-config-v1",
        requires_confirmation=True,
        assumptions=assumptions,
        breakdown=breakdown,
    )


def estimate_tag_analysis_cost(
    document_states: Sequence[str],
    provider: str,
    *,
    pricing: CloudPricingTable | None = None,
) -> CloudCostEstimate:
    if provider not in _COST_PROVIDERS:
        raise ValueError("Provider must be 'ollama', 'gemini', or 'openrouter'.")
    if any(not isinstance(document_state, str) for document_state in document_states):
        raise ValueError("Document states must be strings.")

    if provider == "openrouter":
        return _as_openrouter_free(
            estimate_tag_analysis_cost(
                document_states,
                "gemini",
                pricing=_OPENROUTER_FREE_PRICING,
            )
        )

    if provider == "ollama":
        return CloudCostEstimate(
            provider="ollama",
            model_ids=(),
            embedding_tokens=0,
            candidate_input_tokens=0,
            decision_input_tokens=0,
            expected_output_tokens=0,
            chunk_count=0,
            estimated_usd_minimum=Decimal("0"),
            estimated_usd_expected=Decimal("0"),
            estimated_usd_maximum=Decimal("0"),
            pricing_version="local-free",
            requires_confirmation=False,
            assumptions=("Ollama is local and is not billed through a cloud provider.",),
            breakdown=(),
        )

    selected_pricing = pricing or CloudPricingTable.for_gemini()
    candidate_input_tokens = sum(
        estimate_token_count(document_state) + 16
        for document_state in document_states
    )
    decision_input_tokens = sum(
        estimate_token_count(document_state) + 32
        for document_state in document_states
    )
    expected_output_tokens = len(document_states) * 512

    candidate_usd = (
        Decimal(candidate_input_tokens) / MILLION
        * selected_pricing.generation_input_usd_per_million
    )
    decision_usd = (
        Decimal(decision_input_tokens) / MILLION
        * selected_pricing.decision_input_usd_per_million
    )
    output_usd = (
        Decimal(expected_output_tokens) / MILLION
        * selected_pricing.generation_output_usd_per_million
    )
    expected = _rounded_usd(candidate_usd + decision_usd + output_usd)
    minimum = _rounded_usd(expected * selected_pricing.minimum_multiplier)
    maximum = _rounded_usd(expected * selected_pricing.maximum_multiplier)

    breakdown = (
        CostBreakdown(
            role="candidate",
            model=GEMINI_GENERATION_MODEL,
            input_tokens=candidate_input_tokens,
            output_tokens=0,
            usd=_rounded_usd(candidate_usd),
        ),
        CostBreakdown(
            role="decision",
            model=GEMINI_DECISION_MODEL,
            input_tokens=decision_input_tokens,
            output_tokens=0,
            usd=_rounded_usd(decision_usd),
        ),
        CostBreakdown(
            role="output",
            model=GEMINI_GENERATION_MODEL,
            input_tokens=0,
            output_tokens=expected_output_tokens,
            usd=_rounded_usd(output_usd),
        ),
    )
    assumptions = (
        "Token counts use 1 token per 4 characters.",
        "The estimate includes one candidate pass and one decision pass per file.",
        "The estimate includes 16 candidate instructions and 32 decision instructions per file.",
        "The output reserve is 512 tokens per file.",
        "Provider tokenization, retries, free tier, caching, tax, and actual output length may change the bill.",
    )
    return CloudCostEstimate(
        provider="gemini",
        model_ids=(GEMINI_GENERATION_MODEL, GEMINI_DECISION_MODEL),
        embedding_tokens=0,
        candidate_input_tokens=candidate_input_tokens,
        decision_input_tokens=decision_input_tokens,
        expected_output_tokens=expected_output_tokens,
        chunk_count=0,
        estimated_usd_minimum=minimum,
        estimated_usd_expected=expected,
        estimated_usd_maximum=maximum,
        pricing_version="gemini-config-v1",
        requires_confirmation=True,
        assumptions=assumptions,
        breakdown=breakdown,
    )


def compute_directory_batch_source_digest(
    document_states: Sequence[str],
    chunks_by_file: Sequence[Sequence[DocumentChunk]],
    provider: str,
    *,
    file_paths: Sequence[str] | None = None,
    file_hashes: Sequence[str] | None = None,
    index_identity: str = "directory-index-v1",
) -> str:
    if provider not in _COST_PROVIDERS:
        raise ValueError("Provider must be 'ollama', 'gemini', or 'openrouter'.")
    if len(document_states) != len(chunks_by_file):
        raise ValueError("chunks_by_file length must match document_states.")
    if file_paths is not None and len(file_paths) != len(document_states):
        raise ValueError("file_paths length must match document_states.")
    if file_hashes is not None and len(file_hashes) != len(document_states):
        raise ValueError("file_hashes length must match document_states.")

    indexed_files = list(enumerate(zip(document_states, chunks_by_file)))
    if file_paths is not None:
        indexed_files.sort(
            key=lambda indexed: (
                file_paths[indexed[0]],
                indexed[0],
            )
        )

    files: list[dict[str, object]] = []
    for file_index, (source_index, (document_state, chunks)) in enumerate(indexed_files):
        if not isinstance(document_state, str):
            raise ValueError("Document states must be strings.")
        file_payload: dict[str, object] = {
            "file_index": file_index,
            "document_state_sha256": sha256(document_state.encode("utf-8")).hexdigest(),
            "chunks": [],
        }
        if file_paths is not None:
            file_payload["file_path"] = file_paths[source_index]
        if file_hashes is not None:
            file_payload["file_hash"] = file_hashes[source_index]

        chunk_payload: list[dict[str, object]] = []
        for chunk_index, chunk in enumerate(chunks):
            chunk_payload.append(
                {
                    "chunk_index": chunk_index,
                    "stable_id": chunk.stable_id,
                    "ordinal": chunk.ordinal,
                    "page_number": chunk.page_number,
                    "source_span": list(chunk.source_span),
                    "content_hash": chunk.content_hash,
                    "text_sha256": sha256(chunk.text.encode("utf-8")).hexdigest(),
                }
            )
        file_payload["chunks"] = chunk_payload
        files.append(file_payload)

    payload = {
        "kind": "directory-gemini-batch-v1",
        "provider": provider,
        "index_identity": index_identity,
        "files": files,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(canonical.encode("utf-8")).hexdigest()


def estimate_directory_gemini_batch_cost(
    document_states: Sequence[str],
    chunks_by_file: Sequence[Sequence[DocumentChunk]],
    provider: str,
    *,
    pricing: CloudPricingTable | None = None,
    include_vision: bool = False,
    standalone_vision_jobs: int = 0,
    file_paths: Sequence[str] | None = None,
    file_hashes: Sequence[str] | None = None,
    index_identity: str = "directory-index-v1",
) -> DirectoryGeminiBatchEstimate:
    if provider not in _COST_PROVIDERS:
        raise ValueError("Provider must be 'ollama', 'gemini', or 'openrouter'.")
    if len(document_states) != len(chunks_by_file):
        raise ValueError("chunks_by_file length must match document_states.")
    if any(not isinstance(document_state, str) for document_state in document_states):
        raise ValueError("Document states must be strings.")
    if standalone_vision_jobs < 0:
        raise ValueError("Standalone vision job count cannot be negative.")

    if provider == "openrouter":
        gemini_shaped = estimate_directory_gemini_batch_cost(
            document_states,
            chunks_by_file,
            "gemini",
            pricing=_OPENROUTER_FREE_PRICING,
            include_vision=include_vision,
            standalone_vision_jobs=standalone_vision_jobs,
            file_paths=file_paths,
            file_hashes=file_hashes,
            index_identity=index_identity,
        )
        return replace(
            _as_openrouter_free(gemini_shaped),
            approved_source_digest=compute_directory_batch_source_digest(
                document_states,
                chunks_by_file,
                "openrouter",
                file_paths=file_paths,
                file_hashes=file_hashes,
                index_identity=index_identity,
            ),
        )

    file_count = len(document_states)
    chunk_count = sum(len(chunks) for chunks in chunks_by_file)
    approved_source_digest = compute_directory_batch_source_digest(
        document_states,
        chunks_by_file,
        provider,
        file_paths=file_paths,
        file_hashes=file_hashes,
        index_identity=index_identity,
    )

    if provider == "ollama":
        return DirectoryGeminiBatchEstimate(
            provider="ollama",
            model_ids=(),
            embedding_tokens=0,
            candidate_input_tokens=0,
            decision_input_tokens=0,
            expected_output_tokens=0,
            chunk_count=chunk_count,
            estimated_usd_minimum=Decimal("0"),
            estimated_usd_expected=Decimal("0"),
            estimated_usd_maximum=Decimal("0"),
            pricing_version="local-free",
            requires_confirmation=False,
            assumptions=("Ollama is local and is not billed through a cloud provider.",),
            breakdown=(),
            file_count=file_count,
            approved_source_digest=approved_source_digest,
        )

    selected_pricing = pricing or CloudPricingTable.for_gemini()
    embedding_tokens = sum(
        estimate_token_count(chunk.text)
        for chunks in chunks_by_file
        for chunk in chunks
    )
    candidate_input_tokens = sum(
        estimate_token_count(document_state) + 16
        for document_state in document_states
    )
    decision_input_tokens = sum(
        estimate_token_count(document_state) + 32
        for document_state in document_states
    )
    tag_output_tokens = file_count * 512
    vision_job_count = (
        standalone_vision_jobs
        if standalone_vision_jobs > 0
        else (1 if include_vision else 0)
    )
    vision_input_tokens = vision_job_count * 1024
    vision_output_tokens = vision_job_count * 512
    expected_output_tokens = tag_output_tokens + vision_output_tokens

    embedding_usd = (
        Decimal(embedding_tokens) / MILLION
        * selected_pricing.embedding_usd_per_million
    )
    candidate_usd = (
        Decimal(candidate_input_tokens) / MILLION
        * selected_pricing.generation_input_usd_per_million
    )
    decision_usd = (
        Decimal(decision_input_tokens) / MILLION
        * selected_pricing.decision_input_usd_per_million
    )
    tag_output_usd = (
        Decimal(tag_output_tokens) / MILLION
        * selected_pricing.generation_output_usd_per_million
    )
    vision_input_usd = (
        Decimal(vision_input_tokens) / MILLION
        * selected_pricing.generation_input_usd_per_million
    )
    vision_output_usd = (
        Decimal(vision_output_tokens) / MILLION
        * selected_pricing.generation_output_usd_per_million
    )
    expected = _rounded_usd(
        embedding_usd
        + candidate_usd
        + decision_usd
        + tag_output_usd
        + vision_input_usd
        + vision_output_usd
    )
    minimum = _rounded_usd(expected * selected_pricing.minimum_multiplier)
    maximum = _rounded_usd(expected * selected_pricing.maximum_multiplier)

    breakdown = (
        CostBreakdown(
            role="embedding",
            model=GEMINI_EMBEDDING_MODEL,
            input_tokens=embedding_tokens,
            output_tokens=0,
            usd=_rounded_usd(embedding_usd),
        ),
        CostBreakdown(
            role="candidate",
            model=GEMINI_GENERATION_MODEL,
            input_tokens=candidate_input_tokens,
            output_tokens=0,
            usd=_rounded_usd(candidate_usd),
        ),
        CostBreakdown(
            role="decision",
            model=GEMINI_DECISION_MODEL,
            input_tokens=decision_input_tokens,
            output_tokens=0,
            usd=_rounded_usd(decision_usd),
        ),
        *(
            (
                CostBreakdown(
                    role="vision",
                    model=GEMINI_GENERATION_MODEL,
                    input_tokens=vision_input_tokens,
                    output_tokens=vision_output_tokens,
                    usd=_rounded_usd(vision_input_usd + vision_output_usd),
                ),
            )
            if vision_job_count > 0
            else ()
        ),
        CostBreakdown(
            role="output",
            model=GEMINI_GENERATION_MODEL,
            input_tokens=0,
            output_tokens=tag_output_tokens,
            usd=_rounded_usd(tag_output_usd),
        ),
    )
    assumptions = (
        "Token counts use 1 token per 4 characters.",
        "The estimate includes all document chunks for Gemini embeddings.",
        "The estimate includes one candidate pass and one decision pass per file.",
        "The estimate includes 16 candidate instructions and 32 decision instructions per file.",
        "The output reserve is 512 tokens per file.",
        *(
            (
                "Approved standalone Gemini vision jobs add 1,024 input and 512 output reserve tokens per job.",
            )
            if vision_job_count > 0
            else ()
        ),
        "Provider tokenization, retries, free tier, caching, tax, and actual output length may change the bill.",
    )
    return DirectoryGeminiBatchEstimate(
        provider="gemini",
        model_ids=(
            GEMINI_EMBEDDING_MODEL,
            GEMINI_GENERATION_MODEL,
            GEMINI_DECISION_MODEL,
        ),
        embedding_tokens=embedding_tokens,
        candidate_input_tokens=candidate_input_tokens,
        decision_input_tokens=decision_input_tokens,
        expected_output_tokens=expected_output_tokens,
        chunk_count=chunk_count,
        estimated_usd_minimum=minimum,
        estimated_usd_expected=expected,
        estimated_usd_maximum=maximum,
        pricing_version="gemini-config-v1",
        requires_confirmation=True,
        assumptions=assumptions,
        breakdown=breakdown,
        vision_input_tokens=vision_input_tokens,
        vision_output_tokens=vision_output_tokens,
        file_count=file_count,
        approved_source_digest=approved_source_digest,
    )
