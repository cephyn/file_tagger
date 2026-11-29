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


def test_directory_batch_approval_defaults_to_unapproved(tmp_path: Path) -> None:
    database = tmp_path / "approval.sqlite3"
    upgrade_database(database)
    repository = IndexingRepository(create_session_factory(database))

    approval = repository.create_gemini_directory_batch_approval(
        batch_id="batch-one",
        provider="gemini",
        model_digest="sha256:model",
        index_version="embeddinggemma@sha256:model:768",
        source_digest="sha256:source",
        file_count=2,
        pricing_version="gemini-config-v1",
        estimate_usd_expected="0.010000",
        estimate_usd_minimum="0.005000",
        estimate_usd_maximum="0.020000",
        file_paths=(r"C:\docs\one.md", r"C:\docs\two.md"),
    )

    assert approval.approved is False


def test_directory_batch_approval_load_survives_repository_restart(tmp_path: Path) -> None:
    database = tmp_path / "approval-restart.sqlite3"
    upgrade_database(database)
    first = IndexingRepository(create_session_factory(database))
    created = first.create_gemini_directory_batch_approval(
        batch_id="batch-restart",
        provider="gemini",
        model_digest="sha256:model",
        index_version="embeddinggemma@sha256:model:768",
        source_digest="sha256:source",
        file_count=1,
        pricing_version="gemini-config-v1",
        estimate_usd_expected="0.010000",
        estimate_usd_minimum="0.005000",
        estimate_usd_maximum="0.020000",
        file_paths=(r"C:\docs\guide.md",),
    )

    restarted = IndexingRepository(create_session_factory(database))
    loaded = restarted.load_gemini_directory_batch_approval(created.batch_id)

    assert loaded is not None
    assert loaded.batch_id == "batch-restart"
    assert loaded.approved is False


def test_directory_batch_approval_recreate_resets_old_approval(tmp_path: Path) -> None:
    database = tmp_path / "approval-file-set.sqlite3"
    upgrade_database(database)
    repository = IndexingRepository(create_session_factory(database))
    first = repository.create_gemini_directory_batch_approval(
        batch_id="batch-file-set",
        provider="gemini",
        model_digest="sha256:model",
        index_version="embeddinggemma@sha256:model:768",
        source_digest="sha256:one",
        file_count=1,
        pricing_version="gemini-config-v1",
        estimate_usd_expected="0.010000",
        estimate_usd_minimum="0.005000",
        estimate_usd_maximum="0.020000",
        file_paths=(r"C:\docs\one.md",),
    )
    changed = repository.create_gemini_directory_batch_approval(
        batch_id=first.batch_id,
        provider="gemini",
        model_digest="sha256:model",
        index_version="embeddinggemma@sha256:model:768",
        source_digest="sha256:two",
        file_count=2,
        pricing_version="gemini-config-v1",
        estimate_usd_expected="0.020000",
        estimate_usd_minimum="0.010000",
        estimate_usd_maximum="0.040000",
        file_paths=(r"C:\docs\one.md", r"C:\docs\two.md"),
    )

    assert changed.approved is False


def test_directory_batch_approval_recreate_with_removed_file_resets_approval(
    tmp_path: Path,
) -> None:
    database = tmp_path / "approval-file-removal.sqlite3"
    upgrade_database(database)
    repository = IndexingRepository(create_session_factory(database))
    first = repository.create_gemini_directory_batch_approval(
        batch_id="batch-removed",
        provider="gemini",
        model_digest="sha256:model",
        index_version="embeddinggemma@sha256:model:768",
        source_digest="sha256:one",
        file_count=2,
        pricing_version="gemini-config-v1",
        estimate_usd_expected="0.020000",
        estimate_usd_minimum="0.010000",
        estimate_usd_maximum="0.040000",
        file_paths=(r"C:\docs\one.md", r"C:\docs\two.md"),
    )
    approved = repository.set_gemini_directory_batch_approval(
        first.batch_id,
        approved=True,
    )
    assert approved is not None
    assert approved.approved is True

    removed = repository.create_gemini_directory_batch_approval(
        batch_id=first.batch_id,
        provider="gemini",
        model_digest="sha256:model",
        index_version="embeddinggemma@sha256:model:768",
        source_digest="sha256:one",
        file_count=1,
        pricing_version="gemini-config-v1",
        estimate_usd_expected="0.010000",
        estimate_usd_minimum="0.005000",
        estimate_usd_maximum="0.020000",
        file_paths=(r"C:\docs\one.md",),
    )

    assert removed.approved is False


def test_directory_batch_approval_recreate_with_changed_pricing_resets_approval(
    tmp_path: Path,
) -> None:
    database = tmp_path / "approval-pricing.sqlite3"
    upgrade_database(database)
    repository = IndexingRepository(create_session_factory(database))
    first = repository.create_gemini_directory_batch_approval(
        batch_id="batch-pricing",
        provider="gemini",
        model_digest="sha256:model",
        index_version="embeddinggemma@sha256:model:768",
        source_digest="sha256:one",
        file_count=1,
        pricing_version="gemini-config-v1",
        estimate_usd_expected="0.010000",
        estimate_usd_minimum="0.005000",
        estimate_usd_maximum="0.020000",
        file_paths=(r"C:\docs\one.md",),
    )
    approved = repository.set_gemini_directory_batch_approval(
        first.batch_id,
        approved=True,
    )
    assert approved is not None

    changed = repository.create_gemini_directory_batch_approval(
        batch_id=first.batch_id,
        provider="gemini",
        model_digest="sha256:model",
        index_version="embeddinggemma@sha256:model:768",
        source_digest="sha256:one",
        file_count=1,
        pricing_version="gemini-config-v1",
        estimate_usd_expected="0.012345",
        estimate_usd_minimum="0.006173",
        estimate_usd_maximum="0.024690",
        file_paths=(r"C:\docs\one.md",),
    )

    assert changed.approved is False
