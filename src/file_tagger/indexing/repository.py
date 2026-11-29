from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
import json
import mimetypes
from pathlib import Path
import struct
from typing import Any, cast
from uuid import uuid4

from sqlalchemy import and_, bindparam, case, delete, func, or_, select, text, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.orm import Session, sessionmaker

from ..domain.contracts import ModelProfile
from ..domain.errors import IndexTransactionError
from ..extraction.docling_adapter import ExtractedDocument
from ..persistence.models import (
    Chunk,
    Document,
    File,
    GeminiDirectoryBatchApproval,
    GeminiDirectoryBatchApprovalRecord,
    IndexJob,
    IndexJobCheckpointChunk,
    Page,
)
from ..persistence.vector_cleanup import (
    VECTOR_DIMENSIONS,
    delete_document_embeddings,
)
from .chunker import DocumentChunk
from .embedder import EmbeddedChunk

DEFAULT_LEASE_DURATION = timedelta(minutes=5)


@dataclass(frozen=True)
class JobState:
    id: int
    lease_token: str | None
    lease_expires_at: datetime | None
    file_path: str
    status: str
    total_count: int
    processed_count: int
    failed_count: int
    retry_count: int
    revision: int | None
    failure: dict[str, Any] | None
    batch_id: str | None = None


@dataclass(frozen=True)
class JobCheckpoint:
    extracted: ExtractedDocument
    chunks: tuple[DocumentChunk, ...]
    embedded_chunks: tuple[EmbeddedChunk, ...]
    processed_count: int
    total_count: int
    extraction_version: str
    model_digest: str
    index_version: str
    dimensions: int
    source_size: int
    source_mtime_ns: int
    source_hash: str
    cloud_confirmed: bool = False
    confirmed_model_digest: str | None = None
    confirmed_index_version: str | None = None


@dataclass(frozen=True)
class VectorIndexReadiness:
    ready: bool
    total_files: int
    ready_files: int
    pending_files: int
    model_digest: str
    index_version: str


class IndexingRepository:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        lease_duration: timedelta = DEFAULT_LEASE_DURATION,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if lease_duration <= timedelta(0):
            raise ValueError("The indexing lease duration must be positive.")
        self._session_factory = session_factory
        self._lease_duration = lease_duration
        self._clock: Callable[[], datetime] = clock or (
            lambda: datetime.now(UTC)
        )
        self._fail_next_vector = False

    @property
    def heartbeat_interval(self) -> float:
        return min(30.0, max(0.01, self._lease_duration.total_seconds() / 3))

    def queue(
        self,
        file_path: str | Path,
        *,
        job_type: str = "index",
        batch_id: str | None = None,
    ) -> int:
        return self.queue_many(
            (file_path,),
            job_type=job_type,
            batch_id=batch_id,
        )[0]

    def queue_many(
        self,
        file_paths: Iterable[str | Path],
        *,
        job_type: str = "index",
        batch_id: str | None = None,
    ) -> tuple[int, ...]:
        with self._session_factory.begin() as session:
            job_ids: list[int] = []
            for file_path in file_paths:
                canonical_path = self._canonical_path(file_path)
                file = session.scalar(
                    select(File).where(File.canonical_path == canonical_path)
                )
                if file is None:
                    file = File(
                        canonical_path=canonical_path,
                        mime_type=self._mime_type(canonical_path),
                        indexing_state="not_indexed",
                    )
                    session.add(file)
                    session.flush()
                else:
                    file.mime_type = self._mime_type(canonical_path)
                job = IndexJob(
                    file_id=file.id,
                    batch_id=batch_id,
                    job_type=job_type,
                    status="queued",
                    total_count=0,
                    processed_count=0,
                    failed_count=0,
                    retry_count=0,
                )
                session.add(job)
                session.flush()
                job_ids.append(int(job.id))
            return tuple(job_ids)

    def begin(self, job_id: int) -> JobState:
        lease_token = uuid4().hex
        claimed_at = self._clock()
        lease_expires_at = claimed_at + self._lease_duration
        with self._session_factory.begin() as session:
            result = cast(
                CursorResult[Any],
                session.execute(
                    update(IndexJob)
                    .where(
                        IndexJob.id == job_id,
                        or_(
                            and_(
                                IndexJob.status.in_(
                                    ("queued", "failed", "pending")
                                ),
                                IndexJob.lease_token.is_(None),
                            ),
                            and_(
                                IndexJob.status == "running",
                                IndexJob.lease_expires_at.is_not(None),
                                IndexJob.lease_expires_at <= claimed_at,
                            ),
                        ),
                    )
                    .values(
                        status="running",
                        lease_token=lease_token,
                        lease_expires_at=lease_expires_at,
                        retry_count=IndexJob.retry_count
                        + case(
                            (IndexJob.started_at.is_not(None), 1),
                            else_=0,
                        ),
                        started_at=func.coalesce(IndexJob.started_at, claimed_at),
                        completed_at=None,
                        updated_at=claimed_at,
                    )
                )
            )
            if result.rowcount != 1:
                job = self._job(session, job_id)
                if job.status == "completed":
                    raise IndexTransactionError(
                        "A completed indexing job cannot be resumed."
                    )
                raise IndexTransactionError("The indexing job is already claimed.")
            job = self._job(session, job_id)
            if not (
                job.failure and job.failure.get("code") == "cancel_requested"
            ):
                job.failure = None
            session.expire_all()
            job = self._job(session, job_id)
            return self._state(session, job)

    def checkpoint(
        self,
        job_id: int,
        *,
        lease_token: str,
        processed_count: int,
        total_count: int,
        extracted: ExtractedDocument | None = None,
        chunks: Sequence[DocumentChunk] = (),
        embedded_chunks: Sequence[EmbeddedChunk] = (),
        extraction_version: str | None = None,
        model_digest: str | None = None,
        index_version: str | None = None,
        dimensions: int | None = None,
        source_size: int | None = None,
        source_mtime_ns: int | None = None,
        source_hash: str | None = None,
        source_ordinal: int | None = None,
        cloud_confirmed: bool = False,
        confirmed_model_digest: str | None = None,
        confirmed_index_version: str | None = None,
    ) -> JobState:
        with self._session_factory.begin() as session:
            job = self._owned_job(session, job_id, lease_token)
            job.processed_count = max(0, processed_count)
            job.total_count = max(0, total_count)
            if extracted is not None:
                metadata = (
                    extraction_version,
                    model_digest,
                    index_version,
                    dimensions,
                    source_size,
                    source_mtime_ns,
                    source_hash,
                )
                if any(value is None for value in metadata):
                    raise IndexTransactionError(
                        "Incomplete indexing checkpoint metadata."
                    )
                session.execute(
                    delete(IndexJobCheckpointChunk).where(
                        IndexJobCheckpointChunk.job_id == job.id
                    )
                )
                checkpoint_data = {
                    "schema_version": 1,
                    "extracted": extracted.model_dump(mode="json"),
                    "chunks": [chunk.model_dump(mode="json") for chunk in chunks],
                    "extraction_version": extraction_version,
                    "model_digest": model_digest,
                    "index_version": index_version,
                    "dimensions": dimensions,
                    "source_size": source_size,
                    "source_mtime_ns": source_mtime_ns,
                    "source_hash": source_hash,
                    "cloud_confirmed": bool(cloud_confirmed),
                    "confirmed_model_digest": confirmed_model_digest,
                    "confirmed_index_version": confirmed_index_version,
                }
                job.checkpoint = {
                    **checkpoint_data,
                    "checksum": self._checkpoint_checksum(checkpoint_data),
                }
            if embedded_chunks:
                if source_ordinal is None:
                    raise IndexTransactionError(
                        "Embedded checkpoint chunks need a source ordinal."
                    )
                session.add(
                    IndexJobCheckpointChunk(
                        job_id=job.id,
                        source_ordinal=source_ordinal,
                        embedded_chunks=[
                            chunk.model_dump(mode="json")
                            for chunk in embedded_chunks
                        ],
                    )
                )
            session.flush()
            return self._state(session, job)

    def expired_job_ids(self) -> tuple[int, ...]:
        now = self._clock()
        with self._session_factory() as session:
            return tuple(
                session.scalars(
                    select(IndexJob.id)
                    .where(
                        IndexJob.status == "running",
                        IndexJob.lease_expires_at.is_not(None),
                        IndexJob.lease_expires_at <= now,
                    )
                    .order_by(IndexJob.id)
                )
            )

    def seconds_until_next_lease_expiry(self) -> float | None:
        with self._session_factory() as session:
            expires_at = session.scalar(
                select(func.min(IndexJob.lease_expires_at)).where(
                    IndexJob.status == "running",
                    IndexJob.lease_expires_at.is_not(None),
                )
            )
        if expires_at is None:
            return None
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        now = self._clock()
        if now.tzinfo is None:
            now = now.replace(tzinfo=UTC)
        return max(0.0, (expires_at - now).total_seconds())

    def latest_resumable_job(self) -> JobState | None:
        with self._session_factory() as session:
            jobs = session.scalars(
                select(IndexJob)
                .where(
                    IndexJob.file_id.is_not(None),
                    IndexJob.status.in_(("queued", "failed", "pending", "running")),
                )
                .order_by(IndexJob.updated_at.desc(), IndexJob.id.desc())
            )
            for job in jobs:
                if job.status != "running" or (
                    job.failure
                    and job.failure.get("code") == "cancel_requested"
                ):
                    return self._state(session, job)
        return None

    def resumable_jobs(self) -> tuple[JobState, ...]:
        with self._session_factory() as session:
            jobs = session.scalars(
                select(IndexJob)
                .where(
                    IndexJob.file_id.is_not(None),
                    IndexJob.status.in_(("queued", "failed", "pending", "running")),
                )
                .order_by(IndexJob.id)
            )
            return tuple(
                self._state(session, job)
                for job in jobs
                if job.status != "running"
                or (
                    job.failure is not None
                    and job.failure.get("code") == "cancel_requested"
                )
            )

    def heartbeat(self, job_id: int, *, lease_token: str) -> JobState:
        with self._session_factory.begin() as session:
            job = self._owned_job(session, job_id, lease_token)
            session.flush()
            return self._state(session, job)

    def load_checkpoint(self, job_id: int) -> JobCheckpoint | None:
        with self._session_factory() as session:
            payload = self._job(session, job_id).checkpoint
            if not isinstance(payload, dict) or payload.get("schema_version") != 1:
                return None
            checkpoint_data = dict(payload)
            embedded_rows = list(
                session.execute(
                    select(
                        IndexJobCheckpointChunk.source_ordinal,
                        IndexJobCheckpointChunk.embedded_chunks,
                    )
                    .where(IndexJobCheckpointChunk.job_id == job_id)
                    .order_by(IndexJobCheckpointChunk.source_ordinal)
                )
            )
            embedded_payloads = [row[1] for row in embedded_rows]
            try:
                checksum = checkpoint_data.pop("checksum")
                if checksum != self._checkpoint_checksum(checkpoint_data):
                    return None
                checkpoint = JobCheckpoint(
                    extracted=ExtractedDocument.model_validate(
                        checkpoint_data["extracted"]
                    ),
                    chunks=tuple(
                        DocumentChunk.model_validate(item)
                        for item in checkpoint_data["chunks"]
                    ),
                    embedded_chunks=tuple(
                        EmbeddedChunk.model_validate(item)
                        for embedded_group in embedded_payloads
                        for item in embedded_group
                    ),
                    processed_count=len(embedded_payloads),
                    total_count=len(checkpoint_data["chunks"]),
                    extraction_version=str(checkpoint_data["extraction_version"]),
                    model_digest=str(checkpoint_data["model_digest"]),
                    index_version=str(checkpoint_data["index_version"]),
                    dimensions=int(checkpoint_data["dimensions"]),
                    source_size=int(checkpoint_data["source_size"]),
                    source_mtime_ns=int(checkpoint_data["source_mtime_ns"]),
                    source_hash=str(checkpoint_data["source_hash"]),
                    cloud_confirmed=(
                        bool(checkpoint_data.get("cloud_confirmed", False))
                        and checkpoint_data.get("confirmed_model_digest")
                        == checkpoint_data["model_digest"]
                        and checkpoint_data.get("confirmed_index_version")
                        == checkpoint_data["index_version"]
                    ),
                    confirmed_model_digest=(
                        str(checkpoint_data["confirmed_model_digest"])
                        if isinstance(
                            checkpoint_data.get("confirmed_model_digest"),
                            str,
                        )
                        else None
                    ),
                    confirmed_index_version=(
                        str(checkpoint_data["confirmed_index_version"])
                        if isinstance(
                            checkpoint_data.get("confirmed_index_version"),
                            str,
                        )
                        else None
                    ),
                )
            except (KeyError, TypeError, ValueError):
                return None
            if (
                checkpoint_data.get("schema_version") != 1
                or [row[0] for row in embedded_rows]
                != list(range(len(embedded_rows)))
                or len(embedded_payloads) > len(checkpoint_data["chunks"])
                or [chunk.ordinal for chunk in checkpoint.chunks]
                != list(range(checkpoint.total_count))
                or any(
                    chunk.content_hash != self._content_hash(chunk.text)
                    for chunk in checkpoint.chunks
                )
                or [chunk.chunk.ordinal for chunk in checkpoint.embedded_chunks]
                != list(range(len(checkpoint.embedded_chunks)))
                or any(
                    len(chunk.vector) != checkpoint.dimensions
                    for chunk in checkpoint.embedded_chunks
                )
                or _merged_spans(chunk.source_span for chunk in checkpoint.chunks[
                    : checkpoint.processed_count
                ])
                != _merged_spans(
                    chunk.chunk.source_span for chunk in checkpoint.embedded_chunks
                )
                or any(
                    embedded.chunk.content_hash != self._content_hash(
                        embedded.chunk.text
                    )
                    for embedded in checkpoint.embedded_chunks
                )
            ):
                return None
            return checkpoint

    def request_cancellation(self, job_id: int) -> JobState:
        with self._session_factory.begin() as session:
            job = self._job(session, job_id)
            if job.status == "completed":
                raise IndexTransactionError(
                    "A completed indexing job cannot be cancelled."
                )
            job.failure = {
                "code": "cancel_requested",
                "summary": "Cancellation was requested; resume to continue this job.",
            }
            session.flush()
            return self._state(session, job)

    def requeue_cancelled(self, job_id: int) -> JobState:
        with self._session_factory.begin() as session:
            job = self._job(session, job_id)
            if (
                job.status != "running"
                or not job.failure
                or job.failure.get("code") != "cancel_requested"
            ):
                raise IndexTransactionError(
                    "The indexing job does not have a cancellable lease."
                )
            job.status = "queued"
            job.lease_token = None
            job.lease_expires_at = None
            job.failure = None
            job.completed_at = None
            session.flush()
            return self._state(session, job)

    def cancellation_requested(self, job_id: int) -> bool:
        with self._session_factory() as session:
            failure = self._job(session, job_id).failure
            return bool(failure and failure.get("code") == "cancel_requested")

    def pause(self, job_id: int, *, lease_token: str) -> JobState:
        with self._session_factory.begin() as session:
            job = self._owned_job(session, job_id, lease_token)
            job.status = "queued"
            job.lease_token = None
            job.lease_expires_at = None
            job.failure = None
            job.completed_at = None
            session.flush()
            return self._state(session, job)

    def pause_for_cloud_confirmation(
        self,
        job_id: int,
        *,
        lease_token: str,
    ) -> JobState:
        with self._session_factory.begin() as session:
            job = self._owned_job(session, job_id, lease_token)
            job.status = "queued"
            job.lease_token = None
            job.lease_expires_at = None
            job.failure = {
                "code": "cloud_cost_confirmation_required",
                "summary": (
                    "Gemini processing is paused until the local cost estimate "
                    "is approved."
                ),
            }
            job.completed_at = None
            session.flush()
            return self._state(session, job)

    def confirm_cloud_cost(
        self,
        job_id: int,
        *,
        lease_token: str,
        model_digest: str,
        index_version: str,
    ) -> bool:
        with self._session_factory.begin() as session:
            job = self._owned_job(session, job_id, lease_token)
            if not isinstance(job.checkpoint, dict):
                return False
            checkpoint_data = dict(job.checkpoint)
            if (
                checkpoint_data.get("model_digest") != model_digest
                or checkpoint_data.get("index_version") != index_version
            ):
                return False
            checkpoint_data["cloud_confirmed"] = True
            checkpoint_data["confirmed_model_digest"] = model_digest
            checkpoint_data["confirmed_index_version"] = index_version
            checkpoint_data["checksum"] = self._checkpoint_checksum(
                {key: value for key, value in checkpoint_data.items() if key != "checksum"}
            )
            job.checkpoint = checkpoint_data
            job.status = "queued"
            job.lease_token = None
            job.lease_expires_at = None
            job.failure = None
            job.completed_at = None
            session.flush()
            return True

    def create_gemini_directory_batch_approval(
        self,
        batch_id: str,
        *,
        provider: str,
        model_digest: str,
        index_version: str,
        source_digest: str,
        file_count: int,
        pricing_version: str,
        estimate_usd_expected: Decimal | float | str,
        estimate_usd_minimum: Decimal | float | str,
        estimate_usd_maximum: Decimal | float | str,
        approved: bool = False,
        file_paths: Sequence[str] | None = None,
        file_set: Sequence[str] | None = None,
        embedding_tokens: int = 0,
        candidate_input_tokens: int = 0,
        decision_input_tokens: int = 0,
        expected_output_tokens: int = 0,
        chunk_count: int = 0,
        vision_input_tokens: int = 0,
        vision_output_tokens: int = 0,
    ) -> GeminiDirectoryBatchApproval:
        canonical_paths = tuple(
            sorted(
                {
                    self._canonical_path(path)
                    for path in (file_paths if file_paths is not None else file_set or ())
                }
            )
        )
        now = self._clock()
        with self._session_factory.begin() as session:
            existing = session.scalar(
                select(GeminiDirectoryBatchApprovalRecord).where(
                    GeminiDirectoryBatchApprovalRecord.batch_id == batch_id
                )
            )
            existing_identity = None
            if existing is not None:
                existing_payload: dict[str, Any] = {}
                try:
                    parsed_payload = json.loads(existing.record_json)
                    if isinstance(parsed_payload, dict):
                        existing_payload = parsed_payload
                except (json.JSONDecodeError, TypeError):
                    existing_payload = {}
                existing_identity = (
                    existing.provider,
                    existing.model_digest,
                    existing.index_version,
                    existing.source_digest,
                    existing.file_count,
                    existing.pricing_version,
                    Decimal(str(existing.estimate_usd_expected)).quantize(
                        Decimal("0.000001")
                    ),
                    Decimal(str(existing.estimate_usd_minimum)).quantize(
                        Decimal("0.000001")
                    ),
                    Decimal(str(existing.estimate_usd_maximum)).quantize(
                        Decimal("0.000001")
                    ),
                    tuple(existing.file_paths),
                    int(existing_payload.get("embedding_tokens", 0)),
                    int(existing_payload.get("candidate_input_tokens", 0)),
                    int(existing_payload.get("decision_input_tokens", 0)),
                    int(existing_payload.get("expected_output_tokens", 0)),
                    int(existing_payload.get("chunk_count", 0)),
                    int(existing_payload.get("vision_input_tokens", 0)),
                    int(existing_payload.get("vision_output_tokens", 0)),
                )
            identity = (
                provider,
                model_digest,
                index_version,
                source_digest,
                file_count,
                pricing_version,
                Decimal(str(estimate_usd_expected)).quantize(Decimal("0.000001")),
                Decimal(str(estimate_usd_minimum)).quantize(Decimal("0.000001")),
                Decimal(str(estimate_usd_maximum)).quantize(Decimal("0.000001")),
                canonical_paths,
                embedding_tokens,
                candidate_input_tokens,
                decision_input_tokens,
                expected_output_tokens,
                chunk_count,
                vision_input_tokens,
                vision_output_tokens,
            )
            approved_value = bool(approved) if existing_identity == identity else False
            created_at = existing.created_at if existing is not None else now
            payload = {
                "batch_id": batch_id,
                "approved": approved_value,
                "provider": provider,
                "model_digest": model_digest,
                "index_version": index_version,
                "source_digest": source_digest,
                "file_count": file_count,
                "pricing_version": pricing_version,
                "estimate_usd_expected": str(
                    Decimal(str(estimate_usd_expected)).quantize(
                        Decimal("0.000001")
                    )
                ),
                "estimate_usd_minimum": str(
                    Decimal(str(estimate_usd_minimum)).quantize(
                        Decimal("0.000001")
                    )
                ),
                "estimate_usd_maximum": str(
                    Decimal(str(estimate_usd_maximum)).quantize(
                        Decimal("0.000001")
                    )
                ),
                "embedding_tokens": embedding_tokens,
                "candidate_input_tokens": candidate_input_tokens,
                "decision_input_tokens": decision_input_tokens,
                "expected_output_tokens": expected_output_tokens,
                "chunk_count": chunk_count,
                "vision_input_tokens": vision_input_tokens,
                "vision_output_tokens": vision_output_tokens,
                "file_paths": list(canonical_paths),
                "approved_at": (
                    now.isoformat()
                    if approved_value
                    else None
                ),
                "created_at": created_at.isoformat(),
                "updated_at": now.isoformat(),
            }
            record = GeminiDirectoryBatchApproval.model_validate(payload)
            record_payload = record.model_dump(mode="json")
            record_json = json.dumps(
                record_payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            checksum = self._approval_checksum(record_payload)

            values = {
                "approved": record.approved,
                "provider": record.provider,
                "model_digest": record.model_digest,
                "index_version": record.index_version,
                "source_digest": record.source_digest,
                "file_count": record.file_count,
                "pricing_version": record.pricing_version,
                "estimate_usd_expected": float(record.estimate_usd_expected),
                "estimate_usd_minimum": float(record.estimate_usd_minimum),
                "estimate_usd_maximum": float(record.estimate_usd_maximum),
                "file_paths": list(record.file_paths),
                "record_json": record_json,
                "checksum": checksum,
                "approved_at": record.approved_at,
                "created_at": created_at,
                "updated_at": now,
            }
            if existing is None:
                session.add(
                    GeminiDirectoryBatchApprovalRecord(
                        batch_id=batch_id,
                        **values,
                    )
                )
            else:
                for key, value in values.items():
                    setattr(existing, key, value)
            session.flush()
            return record

    def load_gemini_directory_batch_approval(
        self,
        batch_id: str,
    ) -> GeminiDirectoryBatchApproval | None:
        with self._session_factory() as session:
            row = session.scalar(
                select(GeminiDirectoryBatchApprovalRecord).where(
                    GeminiDirectoryBatchApprovalRecord.batch_id == batch_id
                )
            )
            if row is None:
                return None
            try:
                payload = json.loads(row.record_json)
                if not isinstance(payload, dict):
                    return None
                if row.checksum != self._approval_checksum(payload):
                    return None
                record = GeminiDirectoryBatchApproval.model_validate(payload)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                return None
            if (
                record.batch_id != row.batch_id
                or record.approved != row.approved
                or record.provider != row.provider
                or record.model_digest != row.model_digest
                or record.index_version != row.index_version
                or record.source_digest != row.source_digest
                or record.file_count != row.file_count
                or record.pricing_version != row.pricing_version
                or tuple(record.file_paths) != tuple(row.file_paths)
                or abs(record.estimate_usd_expected - Decimal(str(row.estimate_usd_expected)))
                > Decimal("0.000001")
                or abs(record.estimate_usd_minimum - Decimal(str(row.estimate_usd_minimum)))
                > Decimal("0.000001")
                or abs(record.estimate_usd_maximum - Decimal(str(row.estimate_usd_maximum)))
                > Decimal("0.000001")
            ):
                return None
            return record

    def set_gemini_directory_batch_approval(
        self,
        batch_id: str,
        *,
        approved: bool,
    ) -> GeminiDirectoryBatchApproval | None:
        record = self.load_gemini_directory_batch_approval(batch_id)
        if record is None:
            return None
        now = self._clock()
        updated = record.model_copy(
            update={
                "approved": approved,
                "approved_at": now if approved else None,
                "updated_at": now,
            }
        )
        payload = updated.model_dump(mode="json")
        record_json = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        checksum = self._approval_checksum(payload)
        with self._session_factory.begin() as session:
            row = session.scalar(
                select(GeminiDirectoryBatchApprovalRecord).where(
                    GeminiDirectoryBatchApprovalRecord.batch_id == batch_id
                )
            )
            if row is None:
                return None
            row.approved = approved
            row.approved_at = now if approved else None
            row.updated_at = now
            row.record_json = record_json
            row.checksum = checksum
            session.flush()
        return updated

    def list_gemini_directory_batch_approvals(
        self,
    ) -> tuple[GeminiDirectoryBatchApproval, ...]:
        with self._session_factory() as session:
            batch_ids = tuple(
                session.scalars(
                    select(GeminiDirectoryBatchApprovalRecord.batch_id).order_by(
                        GeminiDirectoryBatchApprovalRecord.batch_id
                    )
                )
            )
        return tuple(
            record
            for batch_id in batch_ids
            if (record := self.load_gemini_directory_batch_approval(batch_id))
            is not None
        )

    def fail(
        self,
        job_id: int,
        failure: dict[str, str],
        *,
        lease_token: str,
    ) -> JobState:
        with self._session_factory.begin() as session:
            job = self._owned_job(session, job_id, lease_token)
            job.status = "failed"
            job.lease_token = None
            job.lease_expires_at = None
            job.failure = dict(failure)
            job.failed_count += 1
            job.completed_at = datetime.now(UTC)
            session.flush()
            return self._state(session, job)

    def state(self, job_id: int) -> JobState:
        with self._session_factory() as session:
            return self._state(session, self._job(session, job_id))

    def current_revision(self, file_path: str | Path) -> int | None:
        canonical_path = self._canonical_path(file_path)
        with self._session_factory() as session:
            return session.scalar(
                select(func.max(Document.revision))
                .join(File, Document.file_id == File.id)
                .where(File.canonical_path == canonical_path)
            )

    def vector_readiness(
        self,
        profile: ModelProfile,
    ) -> VectorIndexReadiness:
        dimensions = profile.dimensions
        index_version = profile.default_index_version
        if (
            profile.role != "embedding"
            or dimensions not in VECTOR_DIMENSIONS
            or index_version is None
        ):
            raise ValueError("A dimensioned embedding profile is required.")
        with self._session_factory() as session:
            files = tuple(session.scalars(select(File).order_by(File.id)))
            ready_files = sum(
                self._file_vector_ready(
                    session,
                    file,
                    model_digest=profile.digest,
                    index_version=index_version,
                    dimensions=dimensions,
                )
                for file in files
            )
        total_files = len(files)
        return VectorIndexReadiness(
            ready=ready_files == total_files,
            total_files=total_files,
            ready_files=ready_files,
            pending_files=total_files - ready_files,
            model_digest=profile.digest,
            index_version=index_version,
        )

    def queue_vector_reindex(
        self,
        profile: ModelProfile,
    ) -> tuple[int, ...]:
        dimensions = profile.dimensions
        index_version = profile.default_index_version
        if (
            profile.role != "embedding"
            or dimensions not in VECTOR_DIMENSIONS
            or index_version is None
        ):
            raise ValueError("A dimensioned embedding profile is required.")
        with self._session_factory.begin() as session:
            pending_paths: list[str] = []
            for file in session.scalars(select(File).order_by(File.id)):
                if self._file_vector_ready(
                    session,
                    file,
                    model_digest=profile.digest,
                    index_version=index_version,
                    dimensions=dimensions,
                ):
                    continue
                outstanding = session.scalar(
                    select(IndexJob.id)
                    .where(
                        IndexJob.file_id == file.id,
                        IndexJob.status.in_(
                            ("pending", "queued", "running", "failed")
                        ),
                    )
                    .order_by(IndexJob.updated_at.desc(), IndexJob.id.desc())
                    .limit(1)
                )
                if outstanding is None:
                    pending_paths.append(file.canonical_path)
        if not pending_paths:
            return ()
        return self.queue_many(pending_paths)

    @staticmethod
    def _file_vector_ready(
        session: Session,
        file: File,
        *,
        model_digest: str,
        index_version: str,
        dimensions: int,
    ) -> bool:
        document = session.scalar(
            select(Document)
            .where(Document.file_id == file.id)
            .order_by(Document.revision.desc(), Document.id.desc())
            .limit(1)
        )
        if (
            document is None
            or document.extraction_status == "failed"
            or file.content_hash != document.file_hash
            or file.indexing_state
            in {"corrupt", "missing", "not_indexed", "stale", "superseded"}
        ):
            return False
        chunk_rows = tuple(
            session.execute(
                select(
                    Chunk.id,
                    Chunk.model_digest,
                    Chunk.index_version,
                ).where(Chunk.document_id == document.id)
            )
        )
        if not chunk_rows:
            return document.page_count >= 0
        if any(
            str(row.model_digest) != model_digest
            or str(row.index_version) != index_version
            for row in chunk_rows
        ):
            return False
        chunk_ids = tuple(int(row.id) for row in chunk_rows)
        vector_count = session.scalar(
            text(
                f"SELECT count(*) FROM chunk_embeddings_{dimensions} "
                "WHERE chunk_id IN :chunk_ids"
            ).bindparams(bindparam("chunk_ids", expanding=True)),
            {"chunk_ids": chunk_ids},
        )
        fts_count = session.scalar(
            text("SELECT count(*) FROM chunks_fts WHERE rowid IN :chunk_ids").bindparams(
                bindparam("chunk_ids", expanding=True)
            ),
            {"chunk_ids": chunk_ids},
        )
        return bool(
            vector_count == len(chunk_ids) and fts_count == len(chunk_ids)
        )

    def fail_next_vector_insert(self) -> None:
        self._fail_next_vector = True

    def replace_revision(
        self,
        job_id: int,
        extracted: ExtractedDocument,
        embedded_chunks: Sequence[EmbeddedChunk],
        *,
        lease_token: str,
        extraction_version: str,
        model_digest: str,
        index_version: str,
        dimensions: int,
        source_size: int,
        source_mtime_ns: int,
        source_hash: str,
    ) -> JobState:
        if dimensions not in VECTOR_DIMENSIONS:
            raise IndexTransactionError(
                f"Unsupported vector dimension: {dimensions}."
            )

        with self._session_factory.begin() as session:
            job = self._owned_job(session, job_id, lease_token)
            if job.file_id is None:
                raise IndexTransactionError("The indexing job has no file.")
            file = session.get(File, job.file_id)
            if file is None:
                raise IndexTransactionError("The indexing job file no longer exists.")

            canonical_path = self._canonical_path(extracted.file_path)
            if file.canonical_path != canonical_path:
                raise IndexTransactionError(
                    "The extracted path does not match the queued file."
                )
            if extracted.file_hash != source_hash:
                raise IndexTransactionError(
                    "The extracted source hash does not match the verified source."
                )

            previous_revision = session.scalar(
                select(func.max(Document.revision)).where(
                    Document.file_id == file.id
                )
            )
            revision = int(previous_revision or 0) + 1

            old_document_ids = list(
                session.scalars(
                    select(Document.id).where(Document.file_id == file.id)
                )
            )
            delete_document_embeddings(session, old_document_ids)
            if old_document_ids:
                session.execute(
                    delete(Document).where(Document.file_id == file.id)
                )

            document = Document(
                file_id=file.id,
                revision=revision,
                file_hash=source_hash,
                extraction_version=extraction_version,
                parser=extracted.parser,
                parser_version=extracted.parser_version,
                page_count=extracted.page_count,
                extraction_status=extracted.status,
                diagnostics=[
                    diagnostic.model_dump(mode="json")
                    for diagnostic in extracted.diagnostics
                ],
            )
            session.add(document)
            session.flush()

            page_ids: dict[int, int] = {}
            for extracted_page in extracted.pages:
                page = Page(
                    document_id=document.id,
                    page_number=extracted_page.number,
                    ordinal=extracted_page.ordinal,
                    text=extracted_page.text,
                    markdown=extracted_page.markdown,
                    headings=list(extracted_page.headings),
                    quality=extracted_page.quality,
                )
                session.add(page)
                session.flush()
                page_ids[extracted_page.number] = int(page.id)

            vector_rows: list[tuple[int, bytes]] = []
            for embedded in embedded_chunks:
                page_id = page_ids.get(embedded.chunk.page_number)
                if page_id is None:
                    raise IndexTransactionError(
                        "A chunk refers to an extracted page that is unavailable."
                    )
                chunk = Chunk(
                    stable_id=self._file_chunk_id(
                        int(file.id),
                        embedded.chunk.stable_id,
                    ),
                    document_id=document.id,
                    page_id=page_id,
                    ordinal=embedded.chunk.ordinal,
                    text=embedded.chunk.text,
                    heading=embedded.chunk.heading,
                    section=embedded.chunk.section,
                    content_hash=embedded.chunk.content_hash,
                    model_digest=model_digest,
                    index_version=index_version,
                )
                session.add(chunk)
                session.flush()
                vector_rows.append((int(chunk.id), self._vector_bytes(embedded.vector)))

            for chunk_id, vector in vector_rows:
                if self._fail_next_vector:
                    self._fail_next_vector = False
                    raise IndexTransactionError("Simulated vector insert failure.")
                session.execute(
                    text(
                        f"INSERT INTO chunk_embeddings_{dimensions} "
                        "(chunk_id, embedding) VALUES (:chunk_id, :embedding)"
                    ),
                    {"chunk_id": chunk_id, "embedding": vector},
                )

            if self._source_signature(extracted.file_path) != (
                source_size,
                source_mtime_ns,
                source_hash,
            ):
                raise IndexTransactionError(
                    "The source file changed before the revision swap."
                )

            file.content_hash = source_hash
            file.indexing_state = "indexed"
            file.size_bytes = source_size
            file.mtime_ns = source_mtime_ns
            file.mime_type = self._mime_type(canonical_path)

            job.status = "completed"
            job.lease_token = None
            job.lease_expires_at = None
            job.failure = None
            job.processed_count = job.total_count
            job.checkpoint = None
            session.execute(
                delete(IndexJobCheckpointChunk).where(
                    IndexJobCheckpointChunk.job_id == job.id
                )
            )
            job.completed_at = datetime.now(UTC)
            session.flush()
            return self._state(session, job)

    @staticmethod
    def _canonical_path(file_path: str | Path) -> str:
        return str(Path(file_path).expanduser().resolve())

    @staticmethod
    def _mime_type(file_path: str) -> str | None:
        return mimetypes.guess_type(file_path, strict=False)[0]

    @staticmethod
    def _vector_bytes(vector: Sequence[float]) -> bytes:
        return struct.pack(f"<{len(vector)}f", *vector)

    @staticmethod
    def _file_chunk_id(file_id: int, stable_id: str) -> str:
        return sha256(f"{file_id}:{stable_id}".encode()).hexdigest()

    @staticmethod
    def _source_signature(file_path: str) -> tuple[int, int, str]:
        source = Path(file_path)
        before = source.stat()
        digest = sha256()
        with source.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        after = source.stat()
        signature = (after.st_size, after.st_mtime_ns)
        if signature != (before.st_size, before.st_mtime_ns):
            raise IndexTransactionError("The source file changed while being read.")
        return *signature, digest.hexdigest()

    @staticmethod
    def _job(session: Session, job_id: int) -> IndexJob:
        job = session.get(IndexJob, job_id)
        if job is None:
            raise IndexTransactionError("The requested indexing job was not found.")
        return job

    def _owned_job(
        self,
        session: Session,
        job_id: int,
        lease_token: str,
    ) -> IndexJob:
        now = self._clock()
        result = cast(
            CursorResult[Any],
            session.execute(
                update(IndexJob)
                .where(
                    IndexJob.id == job_id,
                    IndexJob.status == "running",
                    IndexJob.lease_token == lease_token,
                    IndexJob.lease_expires_at.is_not(None),
                    IndexJob.lease_expires_at > now,
                )
                .values(
                    updated_at=now,
                    lease_expires_at=now + self._lease_duration,
                )
            )
        )
        if result.rowcount != 1:
            raise IndexTransactionError(
                "The worker does not own the indexing job lease."
            )
        session.expire_all()
        return self._job(session, job_id)

    def _state(self, session: Session, job: IndexJob) -> JobState:
        revision = None
        if job.file_id is not None:
            revision = session.scalar(
                select(func.max(Document.revision)).where(
                    Document.file_id == job.file_id
                )
            )
        file_path = str(job.file.canonical_path) if job.file is not None else ""
        return JobState(
            id=int(job.id),
            lease_token=job.lease_token,
            lease_expires_at=job.lease_expires_at,
            file_path=file_path,
            status=job.status,
            total_count=job.total_count,
            processed_count=job.processed_count,
            failed_count=job.failed_count,
            retry_count=job.retry_count,
            revision=revision,
            failure=dict(job.failure) if job.failure else None,
            batch_id=job.batch_id,
        )

    @staticmethod
    def _checkpoint_checksum(payload: dict[str, Any]) -> str:
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
        return sha256(encoded).hexdigest()

    @staticmethod
    def _approval_checksum(payload: dict[str, Any]) -> str:
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
        return sha256(encoded).hexdigest()

    @staticmethod
    def _content_hash(text: str) -> str:
        return sha256(text.encode()).hexdigest()


IndexRepository = IndexingRepository


def _merged_spans(
    spans: Iterable[tuple[int, int]],
) -> list[tuple[int, int]]:
    merged: list[list[int]] = []
    for start, end in sorted(spans):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]
