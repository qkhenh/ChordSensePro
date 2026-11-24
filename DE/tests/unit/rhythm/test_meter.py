"""Raw beats and downbeats become meter segments; an unsure result is "unknown", never 4/4."""

import numpy as np
import pytest

from src.analysis_contract.models import RhythmAnalysis, TimeSignature
from src.rhythm.domain import RawRhythm
from src.rhythm.meter import (
    active_beat_start,
    beat_division,
    build_rhythm,
    first_confident_beat_s,
    unknown_rhythm,
)
from tests.support.rhythm_audio import synth

FPS = 100.0


def _ts(n: int, d: int) -> TimeSignature:
    return TimeSignature(numerator=n, denominator=d)


def _grid(bar_counts: list[int], interval_s) -> tuple[np.ndarray, np.ndarray]:
    """Beats and downbeats for bars of the given beat counts; interval may be per bar."""
    beats, downs, t = [], [], 0.5
    for i, count in enumerate(bar_counts):
        step = interval_s[i] if isinstance(interval_s, list) else interval_s
        downs.append(t)
        for _ in range(count):
            beats.append(t)
            t += step
    return np.array(beats), np.array(downs)


def _env(beats: np.ndarray, interval_s: float, division: int) -> np.ndarray:
    env = np.zeros(int((beats[-1] + interval_s + 1) * FPS))
    for b in beats:
        env[round(b * FPS)] = 1.0
        points = (0.5,) if division == 2 else (1 / 3, 2 / 3)
        for p in points:
            env[round((b + p * interval_s) * FPS)] = 0.6
    return env


def _raw(beats, downs, detector="test") -> RawRhythm:
    activation = np.where(np.isin(beats, downs), 1.0, 0.1)
    return RawRhythm(
        beats_s=beats, downbeats_s=downs, downbeat_activation=activation, detector=detector
    )


def _build(bar_counts, interval_s=0.6, division=2) -> RhythmAnalysis:
    beats, downs = _grid(bar_counts, interval_s)
    ref = interval_s if not isinstance(interval_s, list) else interval_s[0]
    return build_rhythm(_raw(beats, downs), _env(beats, ref, division), FPS)


def test_too_few_beats_is_unknown_never_four_four():
    beats, downs = _grid([3, 3], 0.6)  # 6 beats
    out = build_rhythm(_raw(beats, downs), _env(beats, 0.6, 2), FPS)
    assert out.status == "unknown"
    assert out.segments == ()
    assert unknown_rhythm("x").status == "unknown"
    one_down = _raw(*_grid([8, 4], 0.6))
    one_down = RawRhythm(
        one_down.beats_s, one_down.downbeats_s[:1], one_down.downbeat_activation, "t"
    )
    assert build_rhythm(one_down, _env(one_down.beats_s, 0.6, 2), FPS).status == "unknown"


def test_plain_four_four():
    out = _build([4] * 8)
    assert out.status == "detected"
    (seg,) = out.segments
    assert (seg.time_signature, seg.beats_per_bar, seg.accents) == (_ts(4, 4), 4, (0,))
    assert seg.tempo_bpm == pytest.approx(100, rel=0.01)
    assert out.meter_confidence >= 0.75 and out.alternative is None
    assert len(out.downbeats_ms) == 8 and len(out.beats_ms) == 32


def test_waltz_is_three_four():
    out = _build([3] * 8, 0.5)
    (seg,) = out.segments
    assert (seg.time_signature, seg.beats_per_bar) == (_ts(3, 4), 3)
    assert seg.tempo_bpm == pytest.approx(120, rel=0.01)


def test_compound_two_beats_divided_in_three_is_six_eight():
    out = _build([2] * 10, 0.9, division=3)
    (seg,) = out.segments
    assert (seg.time_signature, seg.beats_per_bar, seg.accents) == (_ts(6, 8), 2, (0, 3))
    out12 = _build([4] * 6, 1.0, division=3)
    assert out12.segments[0].time_signature == _ts(12, 8)
    assert out12.segments[0].accents == (0, 3, 6, 9)
    out9 = _build([3] * 6, 0.8, division=3)
    assert out9.segments[0].time_signature == _ts(9, 8)


def test_missed_downbeat_bar_is_split():
    beats, downs = _grid([4] * 8, 0.6)
    downs = np.delete(downs, 4)  # the tracker missed bar 4's downbeat
    out = build_rhythm(_raw(beats, downs), _env(beats, 0.6, 2), FPS)
    (seg,) = out.segments
    assert seg.beats_per_bar == 4 and seg.time_signature == _ts(4, 4)
    assert len(out.downbeats_ms) == 8
    assert all(d in out.beats_ms for d in out.downbeats_ms)


def test_single_three_four_bar_inside_four_four_is_its_own_segment():
    out = _build([4] * 4 + [3] + [4] * 4)
    got = [(s.start_bar, s.time_signature, s.beats_per_bar) for s in out.segments]
    assert got == [(0, _ts(4, 4), 4), (4, _ts(3, 4), 3), (5, _ts(4, 4), 4)]
    assert out.meter_confidence == pytest.approx(1.0)


def test_tempo_change_starts_a_segment():
    out = _build([4] * 10, [0.6] * 5 + [0.5] * 5)
    got = [(s.start_bar, s.time_signature) for s in out.segments]
    assert got == [(0, _ts(4, 4)), (5, _ts(4, 4))]
    assert out.segments[0].tempo_bpm == pytest.approx(100, rel=0.01)
    assert out.segments[1].tempo_bpm == pytest.approx(120, rel=0.01)


def test_small_tempo_drift_stays_one_segment():
    out = _build([4] * 8, [0.6] * 4 + [0.59] * 4)  # 1.7 %
    assert len(out.segments) == 1


def test_unsure_three_four_offers_six_eight():
    beats, downs = _grid([3] * 8, 0.5)
    flat = np.zeros(int((beats[-1] + 2) * FPS))  # no subdivision evidence at all
    out = build_rhythm(_raw(beats, downs), flat, FPS)
    assert out.status == "detected"
    assert out.segments[0].time_signature == _ts(3, 4)
    assert out.meter_confidence < 0.75
    assert out.alternative == _ts(6, 8)


def test_seven_eight_accents():
    out = _build([7] * 8, 0.25)
    (seg,) = out.segments
    assert (seg.time_signature, seg.beats_per_bar, seg.accents) == (_ts(7, 8), 7, (0, 2, 4))


def test_beat_division_reads_halves_and_thirds():
    beats, _ = _grid([4] * 4, 0.6)
    assert beat_division(_env(beats, 0.6, 2), FPS, beats)[0] == 2
    division, confidence = beat_division(_env(beats, 0.6, 3), FPS, beats)
    assert division == 3 and 0 < confidence <= 1


def test_downbeat_with_no_beat_nearby_is_dropped():
    beats, downs = _grid([4] * 8, 0.6)
    downs = np.append(downs, beats[-1] + 0.3)  # 300 ms from any beat
    out = build_rhythm(_raw(beats, downs), _env(beats, 0.6, 2), FPS)
    assert len(out.downbeats_ms) == 8


try:
    import librosa
except ImportError:  # only the synthetic-song tests need it
    librosa = None
needs_librosa = pytest.mark.skipif(librosa is None, reason="librosa not installed")

ANSWERS = ["4_4", "3_4", "6_8", "12_8", "7_8", "meter_change", "tempo_change", "drumless_intro_4_4"]


def _from_answer(name: str) -> tuple[RhythmAnalysis, object]:
    song = synth(name)
    beats = np.array(song.beats_ms) / 1000
    downs = np.array(song.downbeats_ms) / 1000
    env = librosa.onset.onset_strength(y=song.samples, sr=song.sr)
    return build_rhythm(_raw(beats, downs, "answer"), env, song.sr / 512), song


@needs_librosa
@pytest.mark.parametrize("name", ANSWERS)
def test_synthetic_song_meters_match_the_answer(name):
    out, song = _from_answer(name)
    assert out.status == "detected"
    got: list[tuple[int, TimeSignature, int]] = []
    for s in out.segments:  # a tempo-only split repeats the meter
        if not got or got[-1][1:] != (s.time_signature, s.beats_per_bar):
            got.append((s.start_bar, s.time_signature, s.beats_per_bar))
    assert got == song.meters


@needs_librosa
def test_synthetic_tempo_within_two_percent():
    expected = {"4_4": 100, "3_4": 120, "6_8": 70, "12_8": 60, "7_8": 240}
    for name, bpm in expected.items():
        out, _ = _from_answer(name)
        assert out.segments[0].tempo_bpm == pytest.approx(bpm, rel=0.02), name
    out, _ = _from_answer("tempo_change")
    assert [s.start_bar for s in out.segments] == [0, 8]
    assert out.segments[0].tempo_bpm == pytest.approx(100, rel=0.02)
    assert out.segments[1].tempo_bpm == pytest.approx(120, rel=0.02)


@needs_librosa
def test_silent_song_is_unknown():
    song = synth("silence")
    env = librosa.onset.onset_strength(y=song.samples, sr=song.sr)
    raw = RawRhythm(np.array([]), np.array([]), np.array([]), "answer")
    assert build_rhythm(raw, env, song.sr / 512).status == "unknown"


def _with_downbeats(n_beats: int, down_idx: list[int], interval_s: float = 0.6) -> RhythmAnalysis:
    beats = 0.5 + np.arange(n_beats) * interval_s
    return build_rhythm(_raw(beats, beats[down_idx]), _env(beats, interval_s, 2), FPS)


def test_partial_final_bar_keeps_every_downbeat():
    out = _with_downbeats(10, [0, 4, 8])
    assert len(out.downbeats_ms) == 3
    assert out.segments[0].beats_per_bar == 4 and out.meter_confidence >= 0.75


def test_two_downbeats_with_a_mismatched_tail_is_still_detected():
    out = _with_downbeats(10, [0, 4])
    assert out.status == "detected" and len(out.downbeats_ms) == 2
    assert out.segments[0].beats_per_bar == 4


def test_meter_the_contract_rejects_is_unknown():
    beats, downs = _grid([11] * 6, 0.6)  # 11 beats in three = 33/8
    assert build_rhythm(_raw(beats, downs), _env(beats, 0.6, 3), FPS).status == "unknown"


def test_tempo_above_400_bpm_is_unknown():
    assert _build([4] * 8, 0.1).status == "unknown"


def test_activation_length_mismatch_is_unknown():
    beats, downs = _grid([4] * 8, 0.6)
    bad = RawRhythm(beats, downs, np.ones(len(beats) - 1), "t")
    assert build_rhythm(bad, _env(beats, 0.6, 2), FPS).status == "unknown"


def test_tripled_bar_is_split():
    beats, downs = _grid([4] * 8, 0.6)
    downs = np.delete(downs, [4, 5])  # bar 4 swallows two missed downbeats
    out = build_rhythm(_raw(beats, downs), _env(beats, 0.6, 2), FPS)
    assert len(out.downbeats_ms) == 8 and len(out.segments) == 1


def test_one_bar_tempo_blip_does_not_split():
    assert len(_build([4] * 8, [0.6] * 4 + [0.5] + [0.6] * 3).segments) == 1


def test_five_eight_and_nine_eight_accents():
    assert _build([5] * 8, 0.25).segments[0].accents == (0, 2)
    assert _build([3] * 6, 0.8, division=3).segments[0].accents == (0, 3, 6)


def test_unsure_four_four_offers_twelve_eight():
    beats, downs = _grid([4] * 8, 0.6)
    out = build_rhythm(_raw(beats, downs), np.zeros(2000), FPS)
    assert out.segments[0].time_signature == _ts(4, 4) and out.alternative == _ts(12, 8)


def test_jittery_division_is_simple_with_compound_alternative():
    beats, downs = _grid([4] * 8, 0.6)
    env = np.zeros(int((beats[-1] + 2) * FPS))
    for b in beats:  # thirds only a little above halves: confidence 0.17
        env[round(b * FPS)] = 1.0
        env[round((b + 0.3) * FPS)] = 0.5
        env[round((b + 0.2) * FPS)] = env[round((b + 0.4) * FPS)] = 0.6
    division, confidence = beat_division(env, FPS, beats)
    assert division == 3 and confidence < 0.25
    out = build_rhythm(_raw(beats, downs), env, FPS)
    assert out.segments[0].time_signature == _ts(4, 4)
    assert out.meter_confidence <= 0.5
    assert out.alternative == _ts(12, 8)


def test_bars_before_the_confident_start_are_dropped():
    beats, downs = _grid([4] * 8, 0.6)
    out = build_rhythm(_raw(beats, downs), _env(beats, 0.6, 2), FPS, confident_from_s=downs[2])
    assert out.downbeats_ms[0] == round(downs[2] * 1000) == out.beats_ms[0]
    assert len(out.downbeats_ms) == 6 and len(out.beats_ms) == 24
    assert len(out.downbeat_activation) == 24


def test_bar_length_alternative_lowers_confidence():
    beats, downs = _grid([4] * 8, 0.6)
    out = build_rhythm(_raw(beats, downs), _env(beats, 0.6, 2), FPS, alternative_beats_per_bar=2)
    assert out.segments[0].time_signature == _ts(4, 4)
    assert out.meter_confidence <= 0.5 and out.alternative == _ts(2, 4)


def test_weak_bar_contrast_lowers_confidence():
    beats, downs = _grid([4] * 8, 0.6)
    sure = build_rhythm(_raw(beats, downs), _env(beats, 0.6, 2), FPS, contrast=0.9)
    weak = build_rhythm(_raw(beats, downs), _env(beats, 0.6, 2), FPS, contrast=0.3)
    assert sure.meter_confidence >= 0.75 > weak.meter_confidence


def test_swing_subdivision_with_only_late_triplet_stays_simple_division():
    beats, _ = _grid([4] * 8, 0.6)
    env = np.zeros(int((beats[-1] + 2) * FPS))
    for b in beats:
        env[round(b * FPS)] = 1.0
        env[round((b + 0.3) * FPS)] = 0.50  # half-beat energy
        env[round((b + 0.2) * FPS)] = 0.05  # first triplet silent (swing)
        env[round((b + 0.4) * FPS)] = 1.00  # late swing eighth strong
    division, _ = beat_division(env, FPS, beats)
    assert division == 2


def test_first_confident_beat_s_and_active_beat_start_keep_pickup():
    beats = np.array(
        [2.069, 2.969, 3.747, 4.536, 5.339, 6.156, 6.907, 7.728, 8.552, 9.382, 10.186],
        dtype=float,
    )
    downs = np.array([3.747, 6.907, 10.186], dtype=float)
    b_act = np.array([0.64, 0.83, 0.93, 0.96, 0.96, 0.86, 0.98, 0.99, 1.0, 1.0, 1.0], dtype=float)
    d_act = np.array([0.89, 0.0, 0.98, 0.0, 0.1, 0.0, 0.99, 0.0, 0.1, 0.0, 0.99], dtype=float)
    env = np.zeros(int((beats[-1] + 2) * FPS))
    for b in beats[1:]:  # beat 0 (2.069s) is in silence; beat 1 (2.969s) is the heard pickup
        env[round(b * FPS)] = 1.0
    assert first_confident_beat_s(beats, b_act, env, FPS) == pytest.approx(2.969)
    assert active_beat_start(beats, downs, b_act, env, FPS) == pytest.approx(3.747)
    raw = RawRhythm(beats, downs, d_act, "t", beat_activation=b_act)
    out = build_rhythm(raw, env, FPS, confident_from_s=3.747, pickup_from_s=2.969)
    assert out.status == "detected"
    assert out.beats_ms[0] == 2969
    assert out.downbeats_ms[0] == 3747
