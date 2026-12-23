"""Charts: the person's rhythm edits (meter, tempo scale, bar shift, sections).

Revision ID: 0003
Revises: 0002
Create Date: 2026-10-28

Hand-written and frozen. Compatible with PostgreSQL 16 and 18.
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

S = "app"


def upgrade() -> None:
    op.add_column("charts", sa.Column("rhythm_edits", pg.JSONB()), schema=S)


def downgrade() -> None:
    op.drop_column("charts", "rhythm_edits", schema=S)
