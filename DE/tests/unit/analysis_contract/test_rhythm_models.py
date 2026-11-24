"""Contract invariants for the rhythm analysis, song sections and the person's rhythm edits."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.analysis_contract import (
    SCHEMA_VERSION,
    AnalysisMetadata,
    AnalysisResult,
    BeatGrid,
    KeyEstimate,
    MeterChange,
    MeterSegment,
    RhythmAnalysis,
    RhythmEdits,
    SectionLabel,
    SongSection,
    TimeSignature,
)
from src.shared.domain.value_objects import RootNote

TS44 = TimeSignature(numerator=4, denominator=4)
TS68 = TimeSignature(numerator=6, denominator=8)
FIXTURES = Path(__file__).parents[4] / "contracts" / "fixtures"


def segment(**kw):
    base = {"start_bar": 0, "time_signature": TS44, "beats_per_bar": 4, "tempo_bpm": 120.0}
    return MeterSegment(**({"accents": (0,)} | base | kw))


def detected(**kw):
    base = {
        "status": "detected",
        "beats_ms": (0, 500, 1000, 1500, 2000, 2500, 3000, 3500),
        "downbeat_activation": (0.9, 0.1, 0.1, 0.1, 0.9, 0.1, 0.1, 0.1),
        "downbeats_ms": (0, 2000),
        "segments": (segment(),),
        "meter_confidence": 0.9,
        "detector": "test",
    }
    return RhythmAnalysis(**(base | kw))


def section(start, end, label=SectionLabel.VERSE, **kw):
    return SongSection(start_ms=start, end_ms=end, label=label, **kw)


def metadata(duration_ms=10_000, **kw):
    return AnalysisMetadata(
        duration_ms=duration_ms,
        key=KeyEstimate(tonic=RootNote.C, mode="major", confidence=0.8),
        beat_grid=BeatGrid(
            tempo_bpm=120.0,
            tempo_confidence=0.9,
            time_signature=TS44,
            beats_per_bar=4,
            first_beat_offset_ms=0,
        ),
        model_version="m",
        pipeline_version="p",
        **kw,
    )


def test_schema_version_is_1_2():
    assert SCHEMA_VERSION == "1.2"


def test_detected_validates():
    assert detected().status == "detected"


@pytest.mark.parametrize(
    "overrides",
    [
        {"downbeats_ms": (0,)},
        {"segments": ()},
        {"downbeat_activation": (0.9, 0.1)},
        {"downbeats_ms": (0, 2100)},
        {"beats_ms": (0, 500, 500, 1500, 2000, 2500, 3000, 3500)},
        {"downbeat_activation": (1.5, 0.1, 0.1, 0.1, 0.9, 0.1, 0.1, 0.1)},
    ],
)
def test_detected_requires_two_downbeats_segments_and_matching_activation(overrides):
    with pytest.raises(ValidationError):
        detected(**overrides)


def test_unknown_carries_no_beats():
    empty = {
        "status": "unknown",
        "beats_ms": (),
        "downbeat_activation": (),
        "downbeats_ms": (),
        "segments": (),
        "meter_confidence": 0.0,
        "detector": "test",
    }
    assert RhythmAnalysis(**empty).status == "unknown"
    for field, value in (
        ("beats_ms", (0, 500)),
        ("downbeats_ms", (0,)),
        ("segments", (segment(),)),
    ):
        with pytest.raises(ValidationError):
            RhythmAnalysis(**(empty | {field: value}))


@pytest.mark.parametrize(
    ("ts", "accents"),
    [(TS44, ()), (TS44, (1,)), (TS68, (0, 8)), (TS68, (0, 3, 3)), (TS68, (0, 6))],
)
def test_segment_accents_start_at_zero_and_fit_the_bar(ts, accents):
    with pytest.raises(ValidationError):
        segment(time_signature=ts, accents=accents)


def test_segment_accents_valid():
    assert segment(time_signature=TS68, accents=(0, 3), beats_per_bar=2).accents == (0, 3)


def test_segment_bounds():
    for kw in ({"beats_per_bar": 0}, {"beats_per_bar": 33}, {"tempo_bpm": 0}, {"tempo_bpm": 401}):
        with pytest.raises(ValidationError):
            segment(**kw)
    with pytest.raises(ValidationError):
        segment(start_bar=-1)


def test_first_segment_starts_at_bar_zero_and_segments_increase():
    with pytest.raises(ValidationError):
        detected(segments=(segment(start_bar=1),))
    with pytest.raises(ValidationError):
        detected(segments=(segment(), segment(start_bar=0)))
    with pytest.raises(ValidationError):
        detected(segments=(segment(), segment(start_bar=5)))  # only 2 bars exist
    ok = detected(segments=(segment(), segment(start_bar=1, time_signature=TS68, accents=(0, 3))))
    assert len(ok.segments) == 2


def test_sections_sorted_non_overlapping_inside_the_track():
    ok = (section(0, 1000, SectionLabel.INTRO), section(1000, 9000, number=1))
    assert metadata(sections=ok).sections == ok
    for bad in (
        (section(1000, 2000), section(0, 500)),  # unsorted
        (section(0, 1500), section(1000, 2000)),  # overlap
        (section(0, 11_000),),  # past duration_ms
    ):
        with pytest.raises(ValidationError):
            metadata(sections=bad)
    with pytest.raises(ValidationError):
        section(1000, 1000)
    with pytest.raises(ValidationError):
        section(0, 1000, number=0)
    # RhythmEdits checks shape only, not the duration
    assert RhythmEdits(sections=(section(0, 99_000),)).sections is not None
    with pytest.raises(ValidationError):
        RhythmEdits(sections=(section(0, 1500), section(1000, 2000)))
    assert RhythmEdits(sections=()).sections == ()
    assert RhythmEdits().sections is None


def test_meter_changes_unique_and_sorted_by_at_ms():
    a = MeterChange(at_ms=1000, time_signature=TS44, beats_per_bar=4)
    b = MeterChange(at_ms=2000, time_signature=TS68, beats_per_bar=2)
    assert RhythmEdits(meter_changes=(a, b)).meter_changes == (a, b)
    with pytest.raises(ValidationError):
        RhythmEdits(meter_changes=(b, a))
    with pytest.raises(ValidationError):
        RhythmEdits(meter_changes=(a, a))
    with pytest.raises(ValidationError):
        MeterChange(at_ms=0, time_signature=TS44, beats_per_bar=33)


def test_shift_beats_bounds():
    for bad in (-17, 17):
        with pytest.raises(ValidationError):
            RhythmEdits(shift_beats=bad)
    assert RhythmEdits(shift_beats=-16).shift_beats == -16
    assert RhythmEdits(shift_beats=16).shift_beats == 16


def test_tempo_scale_only_half_one_or_double():
    assert RhythmEdits().tempo_scale == 1
    assert RhythmEdits(tempo_scale=0.5).tempo_scale == 0.5
    with pytest.raises(ValidationError):
        RhythmEdits(tempo_scale=3)


def test_metadata_without_rhythm_still_validates():
    m = metadata()
    assert m.rhythm is None
    assert m.sections == ()


@pytest.mark.parametrize("path", sorted((FIXTURES / "results").glob("*.json")))
def test_fixtures_carry_rhythm_and_sections(path):
    r = AnalysisResult.model_validate(json.loads(path.read_text(encoding="utf-8")))
    assert r.schema_version == "1.1"
    assert r.metadata.rhythm is not None
    assert r.metadata.rhythm.status == "detected"
    assert 2 <= len(r.metadata.sections) <= 4


def test_schema_1_0_results_still_load():
    path = next((FIXTURES / "results").glob("*.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["schema_version"] = "1.0"
    data["metadata"].pop("rhythm")
    data["metadata"].pop("sections")
    AnalysisResult.model_validate(data)


# --- Task 21: sections arrive later from a background stage -------------------------


def test_structure_defaults_to_unavailable_without_sections():
    assert metadata().structure == "unavailable"


def test_stored_sections_without_a_structure_status_read_as_done():
    ok = (section(0, 1000, SectionLabel.INTRO), section(1000, 9000, number=1))
    assert metadata(sections=ok).structure == "done"


def test_pending_or_unavailable_structure_carries_no_sections():
    ok = (section(0, 1000, SectionLabel.INTRO),)
    assert metadata(structure="pending").sections == ()
    for status in ("pending", "unavailable"):
        with pytest.raises(ValidationError):
            metadata(sections=ok, structure=status)
    with pytest.raises(ValidationError):
        metadata(structure="later")


@pytest.mark.parametrize("path", sorted((FIXTURES / "results").glob("*.json")))
def test_fixtures_with_sections_are_done(path):
    r = AnalysisResult.model_validate(json.loads(path.read_text(encoding="utf-8")))
    assert r.metadata.structure == "done"
