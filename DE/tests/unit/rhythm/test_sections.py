"""Model sections land on bar lines with the fixed label vocabulary."""

import pytest

from src.analysis_contract.models import validate_sections
from src.rhythm.domain import RawSection
from src.rhythm.sections import to_sections

DOWNBEATS = [i * 2000 for i in range(0, 21)]  # 2 s bars, 0..40 s
DURATION = 40_000


def _raw(start_s: float, end_s: float, label: str, conf: float | None = 0.9) -> RawSection:
    return RawSection(start_s=start_s, end_s=end_s, label=label, confidence=conf)


def _run(raw, downbeats=DOWNBEATS, duration=DURATION):
    out = to_sections(raw, downbeats, duration)
    validate_sections(out, duration_ms=duration)
    return out


def test_labels_map_onto_the_fixed_vocabulary():
    names = [
        ("Intro", "intro"),
        ("verse", "verse"),
        ("pre-chorus", "pre_chorus"),
        ("Pre_Chorus", "pre_chorus"),
        ("chorus", "chorus"),
        ("bridge", "bridge"),
        ("solo", "solo"),
        ("inst", "instrumental"),
        ("break", "instrumental"),
        ("outro", "outro"),
        ("mystery", "instrumental"),
    ]
    for i, (given, expected) in enumerate(names):
        out = _run([_raw(i * 2.0, i * 2.0 + 2.0, given)])
        assert [s.label for s in out] == [expected], given


def test_start_end_and_silence_are_dropped():
    raw = [_raw(0, 2, "start"), _raw(2, 10, "verse"), _raw(10, 12, "silence"), _raw(12, 14, "end")]
    out = _run(raw)
    assert [(s.label, s.start_ms, s.end_ms) for s in out] == [("verse", 2000, 10000)]


def test_boundaries_snap_to_the_nearest_bar_line():
    out = _run([_raw(0.3, 7.7, "verse"), _raw(7.7, 15.2, "chorus")])
    assert [(s.start_ms, s.end_ms) for s in out] == [(0, 8000), (8000, 16000)]


def test_snapping_picks_closest_downbeat():
    out = _run([_raw(2.9, 9.1, "verse")])
    assert (out[0].start_ms, out[0].end_ms) == (2000, 10000)
    out = _run([_raw(3.1, 8.9, "verse")])
    assert (out[0].start_ms, out[0].end_ms) == (4000, 8000)


def test_repeated_labels_are_numbered():
    raw = [
        _raw(0, 4, "intro"),
        _raw(4, 12, "verse"),
        _raw(12, 20, "chorus"),
        _raw(20, 28, "verse"),
        _raw(28, 36, "chorus"),
    ]
    out = _run(raw)
    assert [(s.label, s.number) for s in out] == [
        ("intro", None),
        ("verse", 1),
        ("chorus", 1),
        ("verse", 2),
        ("chorus", 2),
    ]


def test_adjacent_same_label_merge():
    out = _run([_raw(0, 8, "verse", 0.9), _raw(8, 16, "verse", 0.6), _raw(16, 24, "chorus")])
    assert [(s.label, s.start_ms, s.end_ms, s.number) for s in out] == [
        ("verse", 0, 16000, None),
        ("chorus", 16000, 24000, None),
    ]
    assert out[0].confidence == pytest.approx(0.6)


def test_no_downbeats_keeps_times():
    out = _run([_raw(0.123, 7.456, "verse"), _raw(7.456, 20.0, "chorus")], downbeats=[])
    assert [(s.start_ms, s.end_ms) for s in out] == [(123, 7456), (7456, 20000)]


def test_empty_model_output_is_no_sections():
    assert to_sections([], DOWNBEATS, DURATION) == ()


def test_clipped_to_track_and_empty_sections_dropped():
    out = _run([_raw(0, 3.2, "verse"), _raw(3.2, 3.4, "bridge"), _raw(3.4, 60.0, "outro")])
    assert [s.label for s in out] == ["verse", "outro"]
    assert out[-1].end_ms == DURATION


def test_small_gap_is_closed_but_leading_gap_is_kept():
    raw = [_raw(0, 4, "start"), _raw(4, 10, "verse"), _raw(10.5, 20, "chorus")]
    out = _run(raw, downbeats=[])
    assert out[0].start_ms == 4000
    assert out[0].end_ms == out[1].start_ms == 10500


def test_large_gap_without_downbeats_is_kept():
    out = _run([_raw(0, 5, "verse"), _raw(10, 20, "chorus")], downbeats=[])
    assert out[0].end_ms == 5000 and out[1].start_ms == 10000
