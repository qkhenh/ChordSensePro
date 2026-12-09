"""Chord dictionary: who added an entry (USER CREATES CHORD_DICTIONARY).

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-09

``created_by`` is optional: entries seeded from a file have no creator, and deleting the
person who curated an entry keeps the entry (ON DELETE SET NULL). The index serves that
delete and the "entries I added" list of the curation screen (UC-26).

Hand-written and frozen. Compatible with PostgreSQL 16 and 18.
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

S = "app"


def upgrade() -> None:
    op.add_column(
        "chord_dictionary",
        sa.Column(
            "created_by",
            pg.UUID(as_uuid=True),
            sa.ForeignKey(
                f"{S}.users.id", ondelete="SET NULL", name="fk_chord_dictionary_created_by_users"
            ),
        ),
        schema=S,
    )
    op.create_index("ix_chord_dictionary_created_by", "chord_dictionary", ["created_by"], schema=S)


def downgrade() -> None:
    op.drop_index("ix_chord_dictionary_created_by", "chord_dictionary", schema=S)
    op.drop_column("chord_dictionary", "created_by", schema=S)
