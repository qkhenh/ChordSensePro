"""Bar lengths and meter changes decoded from per-beat downbeat activations (hand-built)."""

import numpy as np
import pytest

from src.rhythm.decoder import (
    decimate_double_tempo,
    decode_bars,
    decode_rhythm,
    dedup_beats,
    fill_gaps,
    has_short_interior_meter,
    regroup_compound,
    regularize_steady_beats,
    straighten_lead_in,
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


def test_dedup_beats_drops_weaker_double_beat():
    beats = np.array([2.969, 3.747, 4.536, 5.339, 6.043, 6.156, 6.907, 7.728], dtype=float)
    b_act = np.array([0.832, 0.931, 0.956, 0.959, 0.796, 0.857, 0.975, 0.993], dtype=float)
    d_act = np.array([0.001, 0.975, 0.000, 0.928, 0.000, 0.000, 0.993, 0.000], dtype=float)
    b_out, ba_out, da_out = dedup_beats(beats, b_act, d_act)
    np.testing.assert_allclose(b_out, [2.969, 3.747, 4.536, 5.339, 6.156, 6.907, 7.728])
    assert len(ba_out) == 7 and len(da_out) == 7


def test_double_beat_and_half_bar_accents_decode_four_four_at_72_bpm_with_pickup():
    # Synthetic replica of "Phép Màu": unconfident beat at 2.069s, pickup at 2.969s,
    # first downbeat at 3.747s, double-beat at 6.043s/6.156s, half-bar accents in intro,
    # 4/4 @ ~72 BPM.
    step = 60.0 / 72.0
    body = 3.747 + np.arange(48) * step
    beats = np.concatenate(([2.069, 2.969], body[:3], [6.043, 6.156], body[4:]))
    b_act = np.ones(len(beats), dtype=float) * 0.98
    b_act[0] = 0.642
    b_act[1] = 0.832
    b_act[5] = 0.796
    b_act[6] = 0.857
    d_act = np.zeros(len(beats), dtype=float)
    d_act[0] = 0.894
    # First 3 bars have strong beat 1 and secondary accent on beat 3; remaining bars have clean 4/4
    clean_idx = [2, 3, 4, 6, *range(7, len(beats))]
    for bar_pos, bi in enumerate(clean_idx):
        if bar_pos % 4 == 0:
            d_act[bi] = 0.98
        elif bar_pos % 4 == 2 and bar_pos < 12:
            d_act[bi] = 0.90
        elif bar_pos % 4 == 2 and bar_pos < 28:
            d_act[bi] = 0.15
    env = _even_env(beats)
    env[: round(2.5 * FPS)] = 0.0  # 2.069s is in silence
    raw = RawRhythm(beats, beats[d_act > 0.5], d_act, "beat_this:final0", beat_activation=b_act)
    out = decode_rhythm(raw, env, FPS)
    assert out.status == "detected"
    assert out.beats_ms[0] == 2969
    assert out.downbeats_ms[0] == 3747
    assert (
        out.segments[0].time_signature.numerator,
        out.segments[0].time_signature.denominator,
    ) == (4, 4)
    assert 70.0 <= out.segments[0].tempo_bpm <= 74.0


def test_decimate_double_tempo_halves_eight_beat_downbeat_grid():
    step = 60.0 / 144.0  # double-tempo eighth tracking (~0.4167s)
    beats = 0.5 + np.arange(64) * step
    d_act = np.where(np.arange(64) % 8 == 0, 0.95, 0.05)
    b_act = np.ones(64, dtype=float)
    env = _even_env(beats)
    raw = RawRhythm(beats, beats[::8], d_act, "t", beat_activation=b_act)
    decimated = decimate_double_tempo(raw, env, FPS)
    assert len(decimated.beats_s) == 32
    out = decode_rhythm(raw, env, FPS)
    assert out.status == "detected"
    assert (
        out.segments[0].time_signature.numerator,
        out.segments[0].time_signature.denominator,
    ) == (4, 4)
    assert out.segments[0].tempo_bpm == pytest.approx(72.0, rel=0.02)


# Per-beat downbeat activation Beat This! gave for the first 36 beats of "Phép Màu" (owner's
# song, pure 4/4 at 72 BPM, the music enters with two pickup beats): the intro marks every
# second beat, half a bar out of phase with the very clear bar lines of the rest of the song.
_HALF_BAR_INTRO = [
    *(0.0, 0.97, 0.0, 0.93, 0.0, 0.99, 0.0, 0.91, 0.0, 0.99, 0.0, 0.70, 0.0, 0.99, 0.0, 0.13),
    *(0.0, 0.99, 0.0, 0.15, 0.0, 0.99, 0.0, 0.21, 0.0, 0.99, 0.0, 0.07, 0.0, 0.99, 0.0, 0.58),
    *(0.0, 0.0, 0.0),
]


def test_half_bar_intro_follows_the_phase_of_the_song_instead_of_a_two_beat_bar():
    act = np.array([*_HALF_BAR_INTRO, *([0.99, 0.0, 0.0, 0.0] * 40)])
    beats = 3.0 + np.arange(len(act)) * (60 / 72)
    out = decode_bars(beats, act, np.ones(len(act)))
    assert set(_bar_lengths(beats, out.downbeats_s)) == {4}
    assert out.downbeats_s[0] == pytest.approx(beats[3])  # beats 1 and 2 are the pickup
    assert not has_short_interior_meter(np.searchsorted(beats, out.downbeats_s))


def test_two_beat_bar_after_a_clean_intro_is_kept():
    # no bar line shows at the song's phase before the short bar: it is a real 2/4 bar
    beats, positions = _grid([4] * 6 + [2] + [4] * 20)
    out = decode_bars(beats, _clean(positions), np.ones(len(beats)))
    assert _bar_lengths(beats, out.downbeats_s)[:8] == [4] * 6 + [2, 4]


def _lagging_intro(lags_ms: list[float], n: int = 60):
    step = 60 / 72
    true = 2.7 + np.arange(n) * step
    beats = true.copy()
    beats[: len(lags_ms)] += np.array(lags_ms) / 1000
    return true, beats


def _env_at(times: np.ndarray) -> np.ndarray:
    env = np.full(round((times[-1] + 2) * FPS), 0.01)
    for t in times:
        env[round(t * FPS)] = 1.0
    return env


def test_beats_trailing_into_a_steady_song_are_put_back_on_its_grid():
    true, beats = _lagging_intro([264, 209, 165, 136, 120])
    act = np.zeros(len(beats))
    raw = RawRhythm(beats, beats[:0], act, "fake", beat_activation=np.ones(len(beats)))
    out = straighten_lead_in(raw, _env_at(true), FPS)
    np.testing.assert_allclose(out.beats_s[:5], true[:5], atol=0.015)
    np.testing.assert_allclose(out.beats_s[5:], beats[5:])


def test_an_intro_that_really_is_faster_keeps_its_beats():
    _, beats = _lagging_intro([264, 209, 165, 136, 120])
    raw = RawRhythm(beats, beats[:0], np.zeros(len(beats)), "fake")
    out = straighten_lead_in(raw, _env_at(beats), FPS)  # the onsets are where the beats are
    np.testing.assert_allclose(out.beats_s, beats)


def test_steady_beats_are_left_alone():
    true, _ = _lagging_intro([])
    raw = RawRhythm(true, true[:0], np.zeros(len(true)), "fake")
    assert straighten_lead_in(raw, _env_at(true), FPS) is raw


def _jittered(bpm: float, n: int, seed: int = 3, jitter_ms: float = 12.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 5.0 + np.arange(n) * 60 / bpm + rng.uniform(-jitter_ms, jitter_ms, n) / 1000


def test_a_steady_song_gets_an_even_grid_at_a_whole_bpm():
    # owner 2026-11-11: a song at 72 must not read 72.2, 72.6, 71.4 from bar to bar
    beats = _jittered(72.01, 240)
    raw = RawRhythm(beats, beats[:0], np.zeros(len(beats)), "fake")
    out = regularize_steady_beats(raw)
    gaps = np.diff(out.beats_s)
    np.testing.assert_allclose(gaps, 60 / 72, atol=1e-9)
    assert np.abs(out.beats_s - beats).max() < 0.03  # still where the music is


def test_a_slowing_ending_keeps_its_own_beats():
    steady = _jittered(72, 200)
    ending = steady[-1] + np.cumsum(np.linspace(0.86, 1.0, 12))
    beats = np.concatenate((steady, ending))
    out = regularize_steady_beats(RawRhythm(beats, beats[:0], np.zeros(len(beats)), "fake"))
    np.testing.assert_allclose(np.diff(out.beats_s[:200]), 60 / 72, atol=1e-9)
    np.testing.assert_allclose(out.beats_s[203:], beats[203:])


def test_a_tempo_between_whole_numbers_keeps_its_own_value():
    beats = _jittered(72.5, 240)
    out = regularize_steady_beats(RawRhythm(beats, beats[:0], np.zeros(len(beats)), "fake"))
    np.testing.assert_allclose(np.diff(out.beats_s), 60 / 72.5, atol=2e-4)


def test_a_song_that_drifts_is_left_alone():
    gaps = 60 / np.linspace(68, 78, 239)  # a live take speeding up all the way
    beats = 5.0 + np.concatenate(([0.0], np.cumsum(gaps)))
    raw = RawRhythm(beats, beats[:0], np.zeros(len(beats)), "fake")
    assert regularize_steady_beats(raw) is raw


def test_steady_song_reports_a_whole_tempo_end_to_end():
    beats, pos = _grid([4] * 40, 60 / 72)
    jitter = np.random.default_rng(5).uniform(-0.012, 0.012, len(beats))
    raw = RawRhythm(
        beats + jitter,
        (beats + jitter)[pos == 0],
        _clean(pos),
        "t",
        beat_activation=np.ones(len(beats)),
    )
    out = decode_rhythm(raw, _even_env(beats), FPS)
    assert [round(s.tempo_bpm, 2) for s in out.segments] == [72.0]
    assert set(np.diff(out.beats_ms).tolist()) <= {833, 834}
