"""Charts and cached analyses: rewrite stored chord labels to the schema 1.2 vocabulary.

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-24

Before 1.2 a chord could be ``suspended`` and any quality could take any extension (``Csus7``,
major+min7). 1.2 has six qualities (sus2/sus4) and only real chords. This rewrites
``app.charts.ai_events``, ``app.charts.overrides[].event`` and ``app.analyses.result.chord_events``
with one rule: ``suspended`` -> sus4; a pair that is not a real chord -> the nearest one
(dominant + any -> dom7, major + min7 -> dominant + dom7, minor + dom7 -> minor + min7, otherwise
extension none); the symbol is recomputed. Only rows that change are updated; chart ``version``
and ``updated_at`` are left alone (this is not an edit by the person).

Deliberate duplicate: this is a frozen copy of ``src/analysis_contract/legacy.py`` and of the
``CHORD_SUFFIX`` table, because a migration must not import ``src`` (the code moves on, the
migration must not). Readers also run ``legacy.py``, so rows this missed still load.

Hand-written and frozen. Compatible with PostgreSQL 16 and 18.
"""

import json

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

S = "app"

_SUFFIX = {
    ("major", "none"): "",
    ("major", "b5"): "b5",
    ("major", "#5"): "aug",
    ("major", "maj7"): "maj7",
    ("major", "add9"): "add9",
    ("major", "nat9"): "maj9",
    ("major", "nat11"): "maj11",
    ("major", "#11"): "maj7#11",
    ("major", "nat13"): "maj13",
    ("minor", "none"): "m",
    ("minor", "maj7"): "m(maj7)",
    ("minor", "min7"): "m7",
    ("minor", "add9"): "madd9",
    ("minor", "b9"): "m7b9",
    ("minor", "nat9"): "m9",
    ("minor", "nat11"): "m11",
    ("minor", "#11"): "m7#11",
    ("minor", "nat13"): "m13",
    ("minor", "b13"): "m7b13",
    ("dominant", "b5"): "7b5",
    ("dominant", "#5"): "7#5",
    ("dominant", "dom7"): "7",
    ("dominant", "b9"): "7b9",
    ("dominant", "nat9"): "9",
    ("dominant", "#9"): "7#9",
    ("dominant", "nat11"): "11",
    ("dominant", "#11"): "7#11",
    ("dominant", "nat13"): "13",
    ("dominant", "b13"): "7b13",
    ("dominant", "alt"): "7alt",
    ("diminished", "none"): "dim",
    ("diminished", "min7"): "m7b5",
    ("diminished", "dom7"): "dim7",
    ("sus2", "none"): "sus2",
    ("sus2", "maj7"): "maj7sus2",
    ("sus2", "dom7"): "7sus2",
    ("sus4", "none"): "sus4",
    ("sus4", "maj7"): "maj7sus4",
    ("sus4", "dom7"): "7sus4",
    ("sus4", "nat9"): "9sus4",
    ("sus4", "nat13"): "13sus4",
}
_QUALITIES = {"major", "minor", "dominant", "diminished", "sus2", "sus4"}
_EXTENSIONS = {
    "none", "b5", "#5", "maj7", "min7", "dom7", "add9", "b9",
    "nat9", "#9", "nat11", "#11", "nat13", "b13", "alt",
}  # fmt: skip


def _nearest(quality: str, extension: str) -> tuple[str, str]:
    if (quality, extension) in _SUFFIX:
        return quality, extension
    if quality == "dominant":
        return quality, "dom7"
    if quality == "major" and extension == "min7":
        return "dominant", "dom7"
    if quality == "minor" and extension == "dom7":
        return quality, "min7"
    return quality, "none"


def _event(raw):
    chord = raw.get("chord") if isinstance(raw, dict) else None
    if not isinstance(chord, dict):
        return raw
    quality = "sus4" if chord.get("quality") == "suspended" else chord.get("quality")
    extension = chord.get("extension", "none")
    if quality not in _QUALITIES or extension not in _EXTENSIONS:
        return raw
    quality, extension = _nearest(quality, extension)
    new_chord = {**chord, "quality": quality}
    if "extension" in chord or extension != "none":
        new_chord["extension"] = extension
    symbol = f"{chord.get('root')}{_SUFFIX[(quality, extension)]}"
    if chord.get("bass") is not None:
        symbol = f"{symbol}/{chord['bass']}"
    if new_chord == chord and raw.get("symbol") == symbol:
        return raw
    return {**raw, "chord": new_chord, "symbol": symbol}


def _events(events):
    return [_event(e) for e in events] if isinstance(events, list) else events


def _overrides(overrides):
    if not isinstance(overrides, list):
        return overrides
    return [
        {**o, "event": _event(o["event"])}
        if isinstance(o, dict) and isinstance(o.get("event"), dict)
        else o
        for o in overrides
    ]


def _json(value):
    return json.loads(value) if isinstance(value, str) else value


def upgrade() -> None:
    bind = op.get_bind()
    jsonb = pg.JSONB()

    charts = sa.text("SELECT id, ai_events, overrides FROM app.charts").columns(
        sa.column("id"), sa.column("ai_events", jsonb), sa.column("overrides", jsonb)
    )
    update_chart = sa.text(
        "UPDATE app.charts SET ai_events = :ai_events, overrides = :overrides WHERE id = :id"
    ).bindparams(sa.bindparam("ai_events", type_=jsonb), sa.bindparam("overrides", type_=jsonb))
    for chart_id, ai_events, overrides in bind.execute(charts).all():
        ai_events, overrides = _json(ai_events), _json(overrides)
        new_events, new_overrides = _events(ai_events), _overrides(overrides)
        if new_events != ai_events or new_overrides != overrides:
            bind.execute(
                update_chart,
                {"id": chart_id, "ai_events": new_events, "overrides": new_overrides},
            )

    analyses = sa.text("SELECT content_hash, result FROM app.analyses").columns(
        sa.column("content_hash"), sa.column("result", jsonb)
    )
    update_analysis = sa.text(
        "UPDATE app.analyses SET result = :result WHERE content_hash = :content_hash"
    ).bindparams(sa.bindparam("result", type_=jsonb))
    for content_hash, result in bind.execute(analyses).all():
        result = _json(result)
        if not isinstance(result, dict) or "chord_events" not in result:
            continue
        events = _events(result["chord_events"])
        if events != result["chord_events"]:
            bind.execute(
                update_analysis,
                {"content_hash": content_hash, "result": {**result, "chord_events": events}},
            )


def downgrade() -> None:
    """Does nothing: the rewrite is one-way. The nearest-chord mapping is not invertible (the
    original pair is not kept) and no schema object was added, so there is nothing to drop.
    Rows stay in 1.2 form; code older than schema 1.2 cannot read sus2/sus4 labels."""
