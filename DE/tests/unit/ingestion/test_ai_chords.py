import json
from pathlib import Path

from src.analysis_contract.models import ChordExtension, ChordQuality
from src.ingestion.infrastructure.ai_chords import (
    AiSegment,
    parse_predict,
    snap_to_beats,
    to_events,
    to_label,
)

FIXTURE = Path(__file__).resolve().parents[4] / "contracts/fixtures/ai/predict_ii_v_i_c.json"
BEATS = [0, 500, 1000, 1500]


def seg(start, end, root=0, quality=0, ext=0, bass=12, conf=0.5):
    return AiSegment(start, end, root, quality, ext, bass, conf)


def load():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_parse_predict_fixture():
    segs = parse_predict(load())
    assert len(segs) == 3
    assert all(isinstance(s.start_ms, int) and isinstance(s.end_ms, int) for s in segs)


def test_parse_predict_drops_silent_and_negative_root():
    payload = {
        "chords": [
            {
                "start_ms": 0,
                "end_ms": 10,
                "root_id": 0,
                "quality_id": 0,
                "ext_id": 0,
                "bass_id": 12,
                "confidence": 0.5,
                "silent": True,
            },
            {
                "start_ms": 10,
                "end_ms": 20,
                "root_id": -1,
                "quality_id": 0,
                "ext_id": 0,
                "bass_id": 12,
                "confidence": 0.5,
                "silent": False,
            },
            {
                "start_ms": 20,
                "end_ms": 30,
                "root_id": 0,
                "quality_id": 0,
                "ext_id": 0,
                "bass_id": 12,
                "confidence": 0.5,
                "silent": False,
            },
        ]
    }
    assert [s.start_ms for s in parse_predict(payload)] == [20]


def test_to_events_fixture():
    events = to_events(parse_predict(load()), 9000)
    assert [e.symbol for e in events] == ["Dm7", "G7", "Cmaj7"]
    assert [e.event_id for e in events] == ["e0001", "e0002", "e0003"]
    for e in events:
        assert e.confidence is not None
        assert e.confidence.root == e.confidence.quality == e.confidence.extension


def test_to_label_nearest_valid():
    label = to_label(seg(0, 1, 0, 0, 4, 12))
    assert label.quality == ChordQuality.dominant
    assert label.extension == ChordExtension.dom7
    assert to_label(seg(0, 1, 0, 2, 0, 12)).extension == ChordExtension.dom7


def test_to_label_bass():
    assert to_label(seg(0, 1, 0, 0, 0, 0)).bass is None
    assert to_label(seg(0, 1, 0, 0, 0, 12)).bass is None
    assert to_label(seg(0, 1, 0, 0, 0, 7)).bass is not None


def test_snap_within_quarter_beat():
    out = snap_to_beats([seg(0, 1110), seg(1110, 3000, 7)], BEATS)
    assert out[0].end_ms == 1000 and out[1].start_ms == 1000


def test_snap_keeps_far_boundary():
    out = snap_to_beats([seg(0, 1300), seg(1300, 3000, 7)], BEATS)
    assert (out[0].end_ms, out[1].start_ms) == (1300, 1300)


def test_snap_merges_short_segment_into_higher_confidence_neighbour():
    segs = [seg(0, 980, 0, conf=0.4), seg(980, 1020, 2, conf=0.9), seg(1020, 3000, 7, conf=0.6)]
    out = snap_to_beats(segs, BEATS)
    assert len(out) == 2
    assert out[0].end_ms == out[1].start_ms
    assert out[0].root_id == 0 and out[1].root_id == 7


def test_snap_short_equal_confidence_goes_to_previous():
    segs = [seg(0, 980, 0), seg(980, 1020, 2), seg(1020, 3000, 7)]
    out = snap_to_beats(segs, BEATS)
    assert [s.root_id for s in out] == [0, 7]


def test_snap_without_beats_is_noop():
    segs = [seg(0, 980), seg(980, 1020, 2)]
    assert snap_to_beats(segs, []) == segs


def test_to_events_clamps_drops_and_merges():
    segs = [seg(0, 1000, conf=0.4), seg(1000, 3000, conf=0.8), seg(3000, 5000, 7), seg(6000, 7000)]
    events = to_events(segs, 4000)
    assert [e.symbol for e in events] == ["C", "G"]
    assert events[0].end_ms == 3000
    assert events[1].end_ms == 4000
    assert all(e.end_ms > e.start_ms for e in events)
    assert abs(events[0].confidence.root - (0.4 * 1000 + 0.8 * 2000) / 3000) < 1e-6


def test_snap_keeps_silence_gap():
    out = snap_to_beats([seg(0, 1000), seg(1300, 3000, 7)], BEATS)
    assert (out[0].end_ms, out[1].start_ms) == (1000, 1300)


def test_snap_closes_narrow_gap():
    out = snap_to_beats([seg(0, 990), seg(1100, 3000, 7)], BEATS)
    assert out[0].end_ms == out[1].start_ms == 1000


def test_snap_single_segment_both_ends():
    out = snap_to_beats([seg(40, 1480)], BEATS)
    assert (out[0].start_ms, out[0].end_ms) == (0, 1500)


def test_snap_first_start_snapped():
    out = snap_to_beats([seg(90, 2000), seg(2000, 3000, 7)], BEATS)
    assert out[0].start_ms == 0


LONG_BEATS = list(range(0, 3001, 500))


def spans(out):
    return [(s.start_ms, s.end_ms) for s in out]


def test_merge_does_not_bridge_gap_before_short_segment():
    segs = [seg(0, 1000), seg(2000, 2100, 2), seg(2100, 3000, 7)]
    assert spans(snap_to_beats(segs, LONG_BEATS)) == [(0, 1000), (2000, 3000)]


def test_isolated_short_segment_is_dropped():
    segs = [seg(0, 1000), seg(1600, 1700, 2), seg(2500, 3000, 7)]
    assert spans(snap_to_beats(segs, LONG_BEATS)) == [(0, 1000), (2500, 3000)]
