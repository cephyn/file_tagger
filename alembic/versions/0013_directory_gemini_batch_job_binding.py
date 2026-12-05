"""Bind directory Gemini batch approvals to indexing jobs.

Revision ID: 0013_directory_gemini_batch_job_binding
Revises: 0012_directory_gemini_batch_approval
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "0013_directory_gemini_batch_job_binding"
down_revision: str | None = "0012_directory_gemini_batch_approval"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "index_jobs",
        sa.Column("batch_id", sa.String(length=64), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("index_jobs", "batch_id")
