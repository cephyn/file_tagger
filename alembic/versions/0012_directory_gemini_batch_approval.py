"""Persist Gemini directory batch approvals.

Revision ID: 0012_directory_gemini_batch_approval
Revises: 0011_case_duplicate_tags
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "0012_directory_gemini_batch_approval"
down_revision: str | None = "0011_case_duplicate_tags"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "directory_gemini_batch_approvals",
        sa.Column("batch_id", sa.String(length=64), primary_key=True),
        sa.Column("approved", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("provider", sa.String(length=32), nullable=False),
        sa.Column("model_digest", sa.String(length=255), nullable=False),
        sa.Column("index_version", sa.String(length=64), nullable=False),
        sa.Column("source_digest", sa.String(length=64), nullable=False),
        sa.Column("file_count", sa.Integer(), nullable=False),
        sa.Column("pricing_version", sa.String(length=64), nullable=False),
        sa.Column("estimate_usd_expected", sa.Float(), nullable=False),
        sa.Column("estimate_usd_minimum", sa.Float(), nullable=False),
        sa.Column("estimate_usd_maximum", sa.Float(), nullable=False),
        sa.Column("file_paths", sa.JSON(), nullable=False),
        sa.Column("record_json", sa.Text(), nullable=False),
        sa.Column("checksum", sa.String(length=64), nullable=False),
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "batch_id",
            name="uq_directory_gemini_batch_approval_batch_id",
        ),
    )
    op.create_index(
        "uq_directory_gemini_batch_approval_batch_id_index",
        "directory_gemini_batch_approvals",
        ["batch_id"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index(
        "uq_directory_gemini_batch_approval_batch_id_index",
        table_name="directory_gemini_batch_approvals",
    )
    op.drop_table("directory_gemini_batch_approvals")
