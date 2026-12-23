"""Jobs: a chart is the result of at most one job (JOB PRODUCES CHART is 1 : 1).

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-09

Every job builds its own chart (executor and the upload cache path), so ``result_chart_id`` is
made unique. NULLs stay distinct: any number of queued, processing or failed jobs have no chart.
The unique index also serves the ON DELETE SET NULL lookup when a chart is deleted.

Hand-written and frozen. Compatible with PostgreSQL 16 and 18.
"""

from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

S = "app"


def upgrade() -> None:
    op.create_unique_constraint("uq_jobs_result_chart_id", "jobs", ["result_chart_id"], schema=S)


def downgrade() -> None:
    op.drop_constraint("uq_jobs_result_chart_id", "jobs", type_="unique", schema=S)
