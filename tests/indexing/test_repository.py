from hashlib import sha256
from pathlib import Path

from file_tagger.extraction.docling_adapter import ExtractedDocument, ExtractedPage
from file_tagger.indexing.chunker import DocumentChunk
from file_tagger.indexing.repository import IndexingRepository
from file_tagger.infrastructure.database import create_session_factory, upgrade_database


def test_prepared_checkpoint_defaults_to_unconfirmed(tmp_path: Path) -> None:
    database = tmp_path / "preflight.sqlite3"
    source = tmp_path / "guide.md"
    source.write_text("source", encoding="utf-8")
    upgrade_database(database)
    repository = IndexingRepository(create_session_factory(database))

    job_id = repository.queue(source)
    owner = repository.begin(job_id)
    assert owner.lease_token is not None
    extracted = ExtractedDocument(
        file_path=str(source),
        file_hash=sha256(source.read_bytes()).hexdigest(),
        parser="test",
        parser_version="1",
        status="complete",
        pages=(
            ExtractedPage(
                number=1,
                ordinal=0,
                text="source",
                markdown="# Guide\n\nsource",
                headings=("# Guide",),
            ),
        ),
        full_markdown="# Guide\n\nsource",
    )
    chunk = DocumentChunk(
        stable_id="chunk-source",
        ordinal=0,
        page_number=1,
        heading="Guide",
        section="Guide",
        text="# Guide\n\nsource",
        source_span=(0, 17),
        content_hash=sha256("# Guide\n\nsource".encode("utf-8")).hexdigest(),
    )
    repository.checkpoint(
        job_id,
        lease_token=owner.lease_token,
        processed_count=0,
        total_count=1,
        extracted=extracted,
        chunks=(chunk,),
        extraction_version="test-v1",
        model_digest="sha256:gemini",
        index_version="gemini@sha256:gemini:768",
        dimensions=768,
        source_size=source.stat().st_size,
        source_mtime_ns=source.stat().st_mtime_ns,
        source_hash=sha256(source.read_bytes()).hexdigest(),
    )

    checkpoint = repository.load_checkpoint(job_id)

    assert checkpoint is not None
    assert checkpoint.cloud_confirmed is False
    assert checkpoint.confirmed_model_digest is None
    assert checkpoint.confirmed_index_version is None


def test_confirming_wrong_model_digest_does_not_approve(tmp_path: Path) -> None:
    database = tmp_path / "preflight-stale.sqlite3"
    source = tmp_path / "guide.md"
    source.write_text("source", encoding="utf-8")
    upgrade_database(database)
    repository = IndexingRepository(create_session_factory(database))
    job_id = repository.queue(source)
    owner = repository.begin(job_id)
    assert owner.lease_token is not None

    confirmed = repository.confirm_cloud_cost(
        job_id,
        lease_token=owner.lease_token,
        model_digest="sha256:new",
        index_version="gemini@sha256:new:768",
    )

    assert confirmed is False
