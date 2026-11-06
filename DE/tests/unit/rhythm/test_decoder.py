"""Bar lengths and meter changes decoded from per-beat downbeat activations (hand-built)."""

import numpy as np
import pytest

from src.rhythm.decoder import (
    decode_bars,
    decode_rhythm,
    fill_gaps,
    has_short_interior_meter,
    regroup_compound,
    switches_are_clear,
)
from src.rhythm.domain import RawRhythm

FPS = 100.0


def _grid(bar_counts: list[int], step: float = 0.5, t0: float = 0.5):
    """Beat times and, per beat, its position in the bar."""
    positions = [k for count in bar_counts for k in range(count)]
    return t0 + np.arange(len(positions)) * step, np.array(positions)


def _clean(positions: np.ndarray, down: float = 0.95, other: float = 0.05) -> np.ndarray:
    return np.where(positions == 0, down, other)


def _bar_lengths(beats: np.ndarray, downbeats: np.ndarray) -> list[int]:
    idx = np.searchsorted(beats, downbeats)
    return np.diff(idx).tolist()


def test_waltz_with_over_firing_downbeats_decodes_three():
    beats, pos = _grid([3] * 24)
    rng = np.random.default_rng(1)
    level = np.array([0.97, 0.6, 0.72])[pos]  # every beat above 0.5: peak-picking sees 1-beat bars
    act = np.clip(level + rng.uniform(-0.03, 0.03, len(beats)), 0.55, 0.99)
    assert (act > 0.5).all()
    out = decode_bars(beats, act, None)
    assert out.confident_from_s == pytest.approx(beats[0])
    np.testing.assert_allclose(out.downbeats_s, beats[pos == 0])
    assert set(_bar_lengths(beats, out.downbeats_s)) == {3}


def test_single_three_beat_bar_inside_four_four():
    counts = [4] * 8 + [3] + [4] * 8
    beats, pos = _grid(counts, 0.6)
    out = decode_bars(beats, _clean(pos), np.ones(len(beats)))
    np.testing.assert_allclose(out.downbeats_s, beats[pos == 0])
    assert _bar_lengths(beats, out.downbeats_s) == counts[:-1]
    assert out.alternative_beats_per_bar is None
    assert out.contrast == pytest.approx(0.9)


def test_switch_cost_prevents_flicker():
    beats, pos = _grid([4] * 12, 0.6)
    act = _clean(pos)
    bar6 = np.flatnonzero(pos == 0)[6]
    act[bar6] = 0.4  # a weak downbeat ...
    act[bar6 + 2] = 0.9  # ... and a strong third beat in the same bar
    steady = decode_bars(beats, act, None)
    assert set(_bar_lengths(beats, steady.downbeats_s)) == {4}
    flicker = decode_bars(beats, act, None, switch_cost=0.0)
    assert set(_bar_lengths(beats, flicker.downbeats_s)) != {4}


def test_low_activation_intro_has_no_bars():
    beats, pos = _grid([4] * 16, 0.6)
    beat_act = np.where(np.arange(len(beats)) < 16, 0.2, 1.0)  # 4 bars the model hardly hears
    out = decode_bars(beats, _clean(pos), beat_act)
    assert out.confident_from_s == pytest.approx(beats[16])
    np.testing.assert_allclose(out.downbeats_s, beats[16:][pos[16:] == 0])


def test_flat_activation_is_not_confident():
    beats, _ = _grid([4] * 12)
    for level in (0.05, 0.5, 0.95):
        out = decode_bars(beats, np.full(len(beats), level), None)
        assert out.confident_from_s is None
        assert len(out.downbeats_s) == 0
    rng = np.random.default_rng(2)
    noise = decode_bars(beats, rng.uniform(0.4, 0.6, len(beats)), None)
    assert noise.confident_from_s is None


def test_alternative_when_two_bar_lengths_score_alike():
    beats, pos = _grid([4] * 12)
    act = np.array([0.95, 0.05, 0.5, 0.05])[pos]  # beat 3 could start a 2-beat bar or not
    out = decode_bars(beats, act, None)
    (length,) = set(_bar_lengths(beats, out.downbeats_s))
    assert {length, out.alternative_beats_per_bar} == {2, 4}
    clean = decode_bars(beats, _clean(pos), None)
    assert clean.alternative_beats_per_bar is None


def _eighth_env(beats: np.ndarray, extra: tuple[float, ...] = ()) -> np.ndarray:
    """An onset on every beat (and at the given fractions of each beat gap)."""
    env = np.zeros(int((beats[-1] + 1) * FPS))
    step = float(np.median(np.diff(beats)))
    for b in beats:
        env[round(b * FPS)] = 1.0
        for f in extra:
            env[round((b + f * step) * FPS)] = 1.0
    return env


def test_regroup_eighths_into_dotted_quarters():
    beats = 0.5 + np.arange(60) * 0.28  # 6/8 tracked in eighths
    pos = np.arange(60) % 6
    down = np.where(pos == 0, 0.9, 0.1)
    down[pos == 3] = 0.3
    raw = RawRhythm(beats, beats[pos == 0], down, "t", beat_activation=np.full(60, 0.8))
    out = regroup_compound(raw, _eighth_env(beats), FPS)
    np.testing.assert_allclose(out.beats_s, beats[::3])
    np.testing.assert_allclose(out.downbeat_activation, np.tile([0.9, 0.3], 10))
    np.testing.assert_allclose(out.downbeats_s, beats[pos == 0])
    assert out.beat_activation is not None and len(out.beat_activation) == 20


def test_regroup_leaves_simple_meter_alone():
    eighths = 0.5 + np.arange(56) * 0.25  # 7/8 tracked in eighths, sixteenths in between
    pos = np.arange(56) % 7
    raw = RawRhythm(eighths, eighths[pos == 0], np.where(pos == 0, 0.9, 0.1), "t")
    assert regroup_compound(raw, _eighth_env(eighths, (0.5,)), FPS) is raw
    quarters = 0.5 + np.arange(32) * 0.6  # a slow beat is never an eighth
    raw4 = RawRhythm(quarters, quarters[::4], np.tile([0.9, 0.1, 0.1, 0.1], 8), "t")
    assert regroup_compound(raw4, _eighth_env(quarters), FPS) is raw4


def test_missing_beats_in_a_gap_are_filled():
    beats = 0.5 + np.arange(24) * 0.6
    holed = np.delete(beats, [10, 11, 12])
    act = np.where(np.isin(holed, beats[::4]), 0.95, 0.05)
    raw = RawRhythm(holed, beats[::4], act, "t", beat_activation=np.ones(len(holed)))
    out = fill_gaps(raw)
    np.testing.assert_allclose(out.beats_s, beats, atol=1e-9)
    assert out.downbeat_activation[10:13].tolist() == [0.5, 0.5, 0.5]
    assert out.beat_activation is not None and out.beat_activation[10:13].tolist() == [0, 0, 0]
    steady = RawRhythm(beats, beats[::4], np.ones(24), "t")
    assert fill_gaps(steady) is steady


def _accent_env(beats: np.ndarray, accent_every: int) -> np.ndarray:
    env = np.zeros(int((beats[-1] + 1) * FPS))
    for i, b in enumerate(beats):
        env[round(b * FPS)] = 1.0 if i % accent_every == 0 else 0.4
        env[round((b + 0.5 * (beats[1] - beats[0])) * FPS)] = 0.6
    return env


def test_decode_rhythm_four_four_end_to_end():
    beats, pos = _grid([4] * 12, 0.6)
    raw = RawRhythm(beats, beats[pos == 0], _clean(pos), "t", beat_activation=np.ones(48))
    out = decode_rhythm(raw, _accent_env(beats, 2), FPS)
    assert out.status == "detected"
    (seg,) = out.segments
    assert (seg.time_signature.numerator, seg.time_signature.denominator) == (4, 4)
    assert len(out.downbeats_ms) == 12 and out.meter_confidence >= 0.75


def test_drumless_intro_is_dropped_end_to_end():
    beats, pos = _grid([4] * 12, 0.6)
    env = _accent_env(beats, 2)
    env[: round(beats[16] * FPS) - 5] = 0.0  # no onsets during the first 4 bars
    raw = RawRhythm(beats, beats[pos == 0], _clean(pos), "t", beat_activation=np.ones(48))
    out = decode_rhythm(raw, env, FPS)
    assert out.status == "detected"
    assert out.downbeats_ms[0] == round(beats[16] * 1000) and out.beats_ms[0] == out.downbeats_ms[0]


def test_accents_grouping_beats_in_threes_against_two_beat_bars_is_unknown():
    beats = 0.5 + np.arange(60) * 0.667  # a 12/8 hemiola: quarter-note beats ...
    act = np.where(np.arange(60) % 2 == 0, 0.95, 0.05)  # ... the model's downbeats every two
    raw = RawRhythm(beats, beats[::2], act, "t", beat_activation=np.ones(60))
    assert decode_rhythm(raw, _accent_env(beats, 3), FPS).status == "unknown"


def test_no_confident_stretch_is_unknown():
    beats, _ = _grid([4] * 12)
    raw = RawRhythm(beats, beats[::4], np.full(48, 0.5), "t")
    assert decode_rhythm(raw, _accent_env(beats, 4), FPS).status == "unknown"
    empty = RawRhythm(np.array([]), np.array([]), np.array([]), "t")
    assert decode_rhythm(empty, np.zeros(100), FPS).status == "unknown"


def _even_env(beats: np.ndarray) -> np.ndarray:
    """Every beat accented alike, eighths in between: no accent period, division 2."""
    return _accent_env(beats, 1)


def test_clear_meter_switch_keeps_full_confidence():
    counts = [4] * 8 + [3] * 8
    beats, pos = _grid(counts, 0.6)
    raw = RawRhythm(beats, beats[pos == 0], _clean(pos), "t", beat_activation=np.ones(len(beats)))
    out = decode_rhythm(raw, _even_env(beats), FPS)
    assert [s.beats_per_bar for s in out.segments] == [4, 3]
    assert out.meter_confidence >= 0.75


def test_lone_odd_bar_is_unsure_even_with_clear_bar_lines():
    # The model can mark a lone 3/4 bar clearly but four bars late (synthetic meter_change,
    # local contrast 0.75-0.93), so a short interior meter is shown with a "?" (owner 2026-11-06).
    counts = [4] * 8 + [3] + [4] * 8
    beats, pos = _grid(counts, 0.6)
    raw = RawRhythm(beats, beats[pos == 0], _clean(pos), "t", beat_activation=np.ones(len(beats)))
    out = decode_rhythm(raw, _even_env(beats), FPS)
    assert [s.beats_per_bar for s in out.segments] == [4, 3, 4]  # the bars are still kept
    assert out.meter_confidence <= 0.5


@pytest.mark.parametrize(
    ("counts", "short"),
    [
        ([4] * 8 + [3] + [4] * 8, True),  # one odd bar
        ([4] * 8 + [2] * 3 + [4] * 8, True),  # three odd bars
        ([4] * 8 + [3] * 4 + [4] * 8, False),  # four bars is a section of its own
        ([4] * 8 + [3] * 2, False),  # a short run at the end is not between two meters
        ([2] * 2 + [4] * 8, False),  # nor at the start
        ([4] * 12, False),
    ],
)
def test_has_short_interior_meter(counts: list[int], short: bool):
    _, pos = _grid(counts)
    starts = np.append(np.flatnonzero(pos == 0), len(pos))  # the last start closes the song
    assert has_short_interior_meter(starts) is short


def test_meter_switch_without_clear_bar_lines_on_both_sides_is_unsure():
    counts = [4] * 24 + [3] * 24  # the 3/4 side barely marks its bar lines (contrast 0.2) ...
    beats, pos = _grid(counts, 0.5)
    act = np.where(np.arange(len(beats)) < 96, _clean(pos), np.array([0.6, 0.4, 0.4])[pos % 3])
    raw = RawRhythm(beats, beats[pos == 0], act, "t", beat_activation=np.ones(len(beats)))
    out = decode_rhythm(raw, _even_env(beats), FPS)
    assert [s.beats_per_bar for s in out.segments] == [4, 3]
    assert out.meter_confidence < 0.75  # ... though the whole song's contrast is 0.59


def test_switches_are_clear_checks_both_sides():
    _, pos = _grid([4] * 6 + [3] * 6, 0.5)
    starts = np.flatnonzero(pos == 0)
    act = _clean(pos)
    assert switches_are_clear(act, starts)
    blurred = act.copy()
    blurred[24:] = np.array([0.6, 0.4, 0.4])[pos[24:] % 3]  # after the switch: contrast 0.2
    assert not switches_are_clear(blurred, starts)
    blurred = act.copy()
    blurred[8:24] = 0.5  # before the switch: no bar lines at all
    assert not switches_are_clear(blurred, starts)
    assert switches_are_clear(np.full(48, 0.5), np.arange(0, 48, 4))  # no switch, nothing to judge
