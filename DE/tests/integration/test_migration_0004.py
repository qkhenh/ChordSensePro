"""Migration 0004 rewrites stored pre-1.2 chord labels (TEST_DATABASE_URL, database *_test)."""

import asyncio
import json
import os
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

pytestmark = pytest.mark.integration

DE_DIR = Path(__file__).parents[2]
HASH = "b" * 64
LEGACY_HASH = "c" * 64


@pytest.fixture(scope="module")
def url() -> str:
    value = os.environ["TEST_DATABASE_URL"]
    assert value.rsplit("/", 1)[-1].endswith("_test"), "refusing to migrate a non-test database"
    return value


@pytest.fixture
def alembic_cfg(url) -> Config:
    cfg = Config(str(DE_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(DE_DIR / "migrations"))
    cfg.set_main_option("sqlalchemy.url", url)
    return cfg


@pytest.fixture
def db(url, alembic_cfg):
    """Schema at 0003 (before the vocabulary change); returns a statement runner."""
    command.downgrade(alembic_cfg, "base")
    command.upgrade(alembic_cfg, "0003")

    def run(sql: str, params: dict | None = None):
        async def go():
            engine = create_async_engine(url, poolclass=NullPool)
            try:
                async with engine.begin() as conn:
                    result = await conn.execute(text(sql), params or {})
                    return result.fetchall() if result.returns_rows else []
            finally:
                await engine.dispose()

        return asyncio.run(go())

    yield run
    command.upgrade(alembic_cfg, "head")


def event(event_id, start, end, root, quality, extension, symbol, bass=None):
    return {
        "event_id": event_id,
        "start_ms": start,
        "end_ms": end,
        "symbol": symbol,
        "chord": {"root": root, "quality": quality, "extension": extension, "bass": bass},
        "confidence": None,
        "is_user_edited": False,
    }


LEGACY_EVENTS = [
    event("e1", 0, 2000, "C", "suspended", "dom7", "Csus7"),
    event("e2", 2000, 4000, "F", "major", "min7", "F[major+min7]", bass="A"),
    event("e3", 4000, 6000, "A", "minor", "maj7", "Ammaj7"),
]
LEGACY_OVERRIDES = [
    {
        "event_id": "e1",
        "op": "set",
        "event": event("e1", 0, 2000, "D", "suspended", "none", "Dsus"),
    },
    {"event_id": "e3", "op": "delete", "event": None},
]
CURRENT_EVENTS = [event("e1", 0, 2000, "G", "dominant", "dom7", "G7")]


def insert_chart(db, owner, ai_events, overrides) -> str:
    chart_id = str(uuid4())
    db(
        """insert into app.charts (id, owner_id, title, source, metadata, ai_events, overrides, content_hash)
           values (:id, :o, 't', '{}', '{}', cast(:a as jsonb), cast(:ov as jsonb), :h)""",
        {
            "id": chart_id,
            "o": owner,
            "a": json.dumps(ai_events),
            "ov": json.dumps(overrides),
            "h": HASH,
        },
    )
    return chart_id


def seed(db) -> tuple[str, str]:
    owner = str(uuid4())
    db(
        "insert into app.users (id, email, password_hash) values (:id, 'm@example.com', 'x')",
        {"id": owner},
    )
    legacy = insert_chart(db, owner, LEGACY_EVENTS, LEGACY_OVERRIDES)
    current = insert_chart(db, owner, CURRENT_EVENTS, [])
    db(
        "insert into app.analyses (content_hash, result, model_version, pipeline_version) "
        "values (:h, cast(:r as jsonb), 'm', 'p')",
        {
            "h": LEGACY_HASH,
            "r": json.dumps({"schema_version": "1.1", "chord_events": LEGACY_EVENTS}),
        },
    )
    return legacy, current


def chart(db, chart_id):
    (row,) = db(
        "select ai_events, overrides, xmin::text from app.charts where id = :id", {"id": chart_id}
    )
    return row


def result(db):
    (row,) = db(
        "select result, xmin::text from app.analyses where content_hash = :h", {"h": LEGACY_HASH}
    )
    return row


def test_upgrade_rewrites_legacy_labels_and_symbols(db, alembic_cfg):
    legacy, _ = seed(db)
    command.upgrade(alembic_cfg, "0004")

    ai_events, overrides, _ = chart(db, legacy)
    assert ai_events[0]["chord"]["quality"] == "sus4"
    assert ai_events[0]["symbol"] == "C7sus4"
    assert ai_events[1]["chord"] == {
        "root": "F",
        "quality": "dominant",
        "extension": "dom7",
        "bass": "A",
    }
    assert ai_events[1]["symbol"] == "F7/A"
    assert ai_events[2]["symbol"] == "Am(maj7)"
    assert overrides[0]["event"]["chord"]["quality"] == "sus4"
    assert overrides[0]["event"]["symbol"] == "Dsus4"
    assert overrides[1] == LEGACY_OVERRIDES[1]

    stored, _ = result(db)
    assert [e["symbol"] for e in stored["chord_events"]] == ["C7sus4", "F7/A", "Am(maj7)"]
    assert stored["schema_version"] == "1.1"


def test_rows_already_in_1_2_form_are_not_rewritten(db, alembic_cfg):
    _, current = seed(db)
    before = chart(db, current)
    command.upgrade(alembic_cfg, "0004")
    assert chart(db, current) == before


def test_running_it_twice_changes_nothing(db, alembic_cfg):
    legacy, _ = seed(db)
    command.upgrade(alembic_cfg, "0004")
    first_chart, first_result = chart(db, legacy), result(db)
    command.downgrade(alembic_cfg, "0003")  # a no-op: 0004 has nothing to undo
    command.upgrade(alembic_cfg, "0004")
    assert chart(db, legacy) == first_chart
    assert result(db) == first_result
