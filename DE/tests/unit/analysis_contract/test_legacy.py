"""Stored data written before schema 1.2 (``suspended``, ``Csus7``, major+min7...) still loads."""

import importlib.util
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from src.analysis_contract.legacy import (
    nearest_valid,
    upgrade_chart_row,
    upgrade_event,
    upgrade_result,
)
from src.analysis_contract.models import AnalysisResult, Chart, ChordEvent
from src.shared.domain.value_objects import (
    CHORD_SUFFIX,
    VALID_COMBOS,
    ChordExtension,
    ChordQuality,
)

HASH = "a" * 64


@pytest.mark.parametrize(
    ("q", "e", "want"),
    [
        ("dominant", "none", ("dominant", "dom7")),
        ("dominant", "maj7", ("dominant", "dom7")),
        ("major", "min7", ("dominant", "dom7")),
        ("minor", "dom7", ("minor", "min7")),
        ("sus4", "add9", ("sus4", "none")),
        ("diminished", "nat9", ("diminished", "none")),
        ("major", "nat9", ("major", "nat9")),
    ],
)
def test_nearest_valid(q, e, want):
    got = nearest_valid(ChordQuality(q), ChordExtension(e))
    assert (got[0].value, got[1].value) == want


def test_nearest_valid_always_lands_on_a_real_chord():
    for q in ChordQuality:
        for e in ChordExtension:
            assert nearest_valid(q, e) in VALID_COMBOS


def legacy_event(event_id, start, end, root, quality, extension, symbol, bass=None):
    return {
        "event_id": event_id,
        "start_ms": start,
        "end_ms": end,
        "symbol": symbol,
        "chord": {"root": root, "quality": quality, "extension": extension, "bass": bass},
    }


def test_upgrade_event_maps_suspended_and_recomputes_symbol():
    raw = legacy_event("e0001", 0, 1000, "C", "suspended", "dom7", "Csus7")
    up = upgrade_event(raw)
    assert up["chord"]["quality"] == "sus4"
    assert up["symbol"] == "C7sus4"
    ChordEvent.model_validate(up)


def test_upgrade_event_keeps_the_bass_and_other_fields():
    raw = legacy_event("e1", 0, 1000, "C", "major", "min7", "C[major+min7]", bass="E")
    raw["confidence"] = {"root": 0.9, "quality": 0.8, "extension": 0.7}
    raw["is_user_edited"] = True
    up = upgrade_event(raw)
    assert up["chord"] == {"root": "C", "quality": "dominant", "extension": "dom7", "bass": "E"}
    assert up["symbol"] == "C7/E"
    assert up["confidence"] == raw["confidence"]
    assert up["is_user_edited"] is True
    assert raw["chord"]["quality"] == "major", "the input must not be mutated"


def test_a_current_event_is_returned_unchanged():
    raw = legacy_event("e1", 0, 1000, "A", "minor", "min7", "Am7")
    assert upgrade_event(raw) == raw


def metadata():
    return {
        "duration_ms": 10_000,
        "key": {"tonic": "C", "mode": "major", "confidence": 0.8},
        "beat_grid": {
            "tempo_bpm": 120.0,
            "tempo_confidence": 0.9,
            "time_signature": {"numerator": 4, "denominator": 4},
            "beats_per_bar": 4,
            "first_beat_offset_ms": 0,
        },
        "model_version": "m",
        "pipeline_version": "p",
    }


def legacy_events():
    return [
        legacy_event("e1", 0, 2000, "C", "suspended", "dom7", "Csus7"),
        legacy_event("e2", 2000, 4000, "G", "suspended", "none", "Gsus"),
        legacy_event("e3", 4000, 6000, "F", "major", "min7", "F[major+min7]"),
    ]


def test_legacy_chart_row_loads():
    now = datetime.now(UTC)
    row = {
        "id": uuid4(),
        "owner_id": uuid4(),
        "title": "Old chart",
        "artist": None,
        "source": {
            "kind": "file",
            "content_hash": HASH,
            "playback": {"kind": "file", "audio_url": "/a.wav"},
        },
        "metadata": metadata(),
        "ai_events": legacy_events(),
        "overrides": [
            {
                "event_id": "e2",
                "op": "set",
                "event": legacy_event("e2", 2000, 4000, "D", "suspended", "nat9", "Dsus9"),
            },
            {"event_id": "e3", "op": "delete", "event": None},
            {
                "event_id": "n1",
                "op": "insert",
                "event": legacy_event("n1", 6000, 8000, "E", "minor", "dom7", "Em7"),
            },
        ],
        "rhythm_edits": None,
        "is_customized": True,
        "forked_from": None,
        "version": 3,
        "created_at": now,
        "updated_at": now,
    }
    chart = Chart.model_validate(upgrade_chart_row(row))
    assert [e.symbol for e in chart.ai_events] == ["C7sus4", "Gsus4", "F7"]
    assert chart.overrides[0].event.symbol == "D9sus4"
    assert chart.overrides[1].event is None
    assert chart.overrides[2].event.symbol == "Em7"


def test_legacy_result_loads():
    raw = {
        "schema_version": "1.1",
        "job_id": str(uuid4()),
        "content_hash": HASH,
        "metadata": metadata(),
        "chord_events": legacy_events(),
    }
    result = AnalysisResult.model_validate(upgrade_result(raw))
    assert [e.symbol for e in result.chord_events] == ["C7sus4", "Gsus4", "F7"]


def load_migration_0004():
    path = Path(__file__).parents[3] / "migrations" / "versions" / "0004_six_chord_qualities.py"
    spec = importlib.util.spec_from_file_location("migration_0004", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_frozen_copy_in_migration_0004_applies_the_same_rule():
    migration = load_migration_0004()
    assert migration._SUFFIX == {(q.value, e.value): s for (q, e), s in CHORD_SUFFIX.items()}
    qualities = [q.value for q in ChordQuality] + ["suspended"]
    for q in qualities:
        for e in ChordExtension:
            for bass in (None, "E"):
                raw = legacy_event("e1", 0, 1000, "C#", q, e.value, "?", bass=bass)
                assert migration._event(raw) == upgrade_event(raw), (q, e, bass)
