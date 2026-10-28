"""The synthetic songs must actually click where their answers say they do."""

from dataclasses import replace
from functools import cache
from itertools import pairwise

import numpy as np
import pytest

from src.analysis_contract.models import SectionLabel, TimeSignature
from tests.support.rhythm_audio import (
    CHORDS,
    PREROLL_CHORD,
    PROGRESSIONS,
    SyntheticSong,
    synth,
)

NAMES = [
    "4_4",
    "3_4",
    "6_8",
    "12_8",
    "7_8",
    "meter_change",
    "tempo_change",
    "silence",
    "drumless_intro_4_4",
]


@cache
def cached(name: str) -> SyntheticSong:
    return synth(name)  # type: ignore[arg-type]


SOUNDING = [n for n in NAMES if n != "silence"]
ONSET_TOLERANCE_MS = 5


def onsets(song: SyntheticSong) -> tuple[np.ndarray, np.ndarray]:
    """(times_ms, strengths) of rectified-envelope rises, a burst's ringing merged within 60 ms."""
    x = np.abs(np.diff(song.samples.astype(np.float64)))  # high-pass: transients only
    win = int(song.sr * 0.002)
    x = np.concatenate([np.zeros(win), x])  # a hit at sample 0 still rises
    env = np.convolve(x, np.ones(win) / win, mode="same")
    rise = np.maximum(env[win:] - env[:-win], 0.0)
    threshold = max(0.1 * rise.max(), 1e-3)
    padded = np.concatenate([[0.0], rise, [0.0]])
    mid = padded[1:-1]
    idx = np.flatnonzero((mid >= threshold) & (mid >= padded[:-2]) & (mid > padded[2:]))
    times: list[float] = []
    strengths: list[float] = []
    for i in idx:
        t = (i - win) * 1000.0 / song.sr
        if times and t - times[-1] < 60:
            strengths[-1] = max(strengths[-1], float(rise[i]))
        else:
            times.append(t)
            strengths.append(float(rise[i]))
    return np.array(times), np.array(strengths)


def kick_times(song: SyntheticSong) -> np.ndarray:
    times, strengths = onsets(song)
    return times[strengths > 0.5 * strengths.max()]


def _intervals(beats: list[int]) -> list[int]:
    gaps = [b - a for a, b in pairwise(beats)]
    return [*gaps, gaps[-1]]


def _hits(times: np.ndarray, at_ms: float) -> bool:
    return bool(len(times) and np.min(np.abs(times - at_ms)) <= ONSET_TOLERANCE_MS)


def check_rhythm(song: SyntheticSong, compound: bool) -> None:
    """Raise AssertionError unless the audio's hits are exactly the answers' grid."""
    times, strengths = onsets(song)
    sub = 3 if compound else 2
    absent = (1 / 2,) if compound else (1 / 3, 2 / 3)
    grid = 0
    for beat, gap in zip(song.beats_ms, _intervals(song.beats_ms), strict=True):
        for k in range(sub):
            assert _hits(times, beat + k * gap / sub), f"no onset at {beat} + {k}/{sub} beat"
            grid += 1
        for frac in absent:
            assert not _hits(times, beat + frac * gap), f"onset at {frac} of beat {beat}"
    assert len(times) == grid, (len(times), grid)  # nothing off the grid, nothing missing
    strength_at = {b: strengths[np.argmin(np.abs(times - b))] for b in song.beats_ms}
    downs = set(song.downbeats_ms)
    others = [v for b, v in strength_at.items() if b not in downs]
    assert min(strength_at[b] for b in downs) > 1.2 * max(others), "downbeats are not the kicks"


@pytest.mark.parametrize("name", NAMES)
def test_answers_match_the_rendered_clicks(name: str) -> None:
    song = cached(name)  # type: ignore[arg-type]
    if name == "silence":
        assert len(onsets(song)[0]) == 0
        assert song.beats_ms == [] and song.downbeats_ms == []
        assert song.meters == [] and song.sections == []
        return
    assert song.sr == 22050
    assert song.samples.dtype == np.float32
    assert 30 <= len(song.samples) / song.sr <= 45
    assert set(song.downbeats_ms) <= set(song.beats_ms)
    check_rhythm(song, compound=name in ("6_8", "12_8"))


@pytest.mark.parametrize("name", ["4_4", "6_8", "7_8", "tempo_change"])
def test_wrong_answers_are_caught(name: str) -> None:
    song = cached(name)  # type: ignore[arg-type]
    compound = name == "6_8"
    sub = 3 if compound else 2
    gaps = _intervals(song.beats_ms)
    shifted = [round(b + g / sub) for b, g in zip(song.beats_ms, gaps, strict=True)]
    with pytest.raises(AssertionError):
        check_rhythm(replace(song, beats_ms=shifted, downbeats_ms=[]), compound)
    with pytest.raises(AssertionError):  # every other beat dropped
        check_rhythm(replace(song, beats_ms=song.beats_ms[::2]), compound)
    with pytest.raises(AssertionError):  # wrong subdivision
        check_rhythm(song, not compound)
    snares = [b for b in song.beats_ms if b not in song.downbeats_ms][:4]
    with pytest.raises(AssertionError):  # downbeats that are not the kicks
        check_rhythm(replace(song, downbeats_ms=snares), compound)


@pytest.mark.parametrize("name", NAMES)
def test_synth_is_deterministic(name: str) -> None:
    a, b = synth(name, seed=1), synth(name, seed=1)  # type: ignore[arg-type]
    assert np.array_equal(a.samples, b.samples)
    assert a.beats_ms == b.beats_ms


def test_drumless_intro_has_no_onsets_before_the_first_downbeat() -> None:
    song = cached("drumless_intro_4_4")
    assert song.beats_ms[0] == 8000 and song.downbeats_ms[0] == 8000
    assert not (onsets(song)[0] < 7900).any()


def test_meter_plans() -> None:
    assert cached("4_4").meters == [(0, TimeSignature(numerator=4, denominator=4), 4)]
    assert cached("6_8").meters[0][2] == 2
    assert cached("12_8").meters[0][2] == 4
    assert cached("7_8").meters[0][2] == 7
    change = cached("meter_change")
    assert [(m[0], m[1].numerator, m[2]) for m in change.meters] == [
        (0, 4, 4),
        (8, 3, 3),
        (9, 4, 4),
    ]
    assert len(change.downbeats_ms) == 17


@pytest.mark.parametrize("name", SOUNDING)
def test_rendered_kicks_give_the_bar_lengths_in_the_meters(name: str) -> None:
    song = cached(name)  # type: ignore[arg-type]
    kicks = kick_times(song)
    assert len(kicks) == len(song.downbeats_ms)
    assert np.all(np.abs(kicks - np.array(song.downbeats_ms)) <= ONSET_TOLERANCE_MS)
    edges = [*kicks, np.inf]
    for bar, (a, b) in enumerate(pairwise(edges)):
        beats_in_bar = [x for x in song.beats_ms if a - 5 <= x < b - 5]
        expected = [m for m in song.meters if m[0] <= bar][-1][2]
        assert len(beats_in_bar) == expected, (name, bar)


def test_meter_change_has_one_three_beat_bar_and_tempo_change_speeds_up() -> None:
    gaps = np.diff(kick_times(cached("meter_change")))
    assert abs(gaps[8] - 1800) <= 5  # the lone 3/4 bar
    assert np.all(np.abs(np.delete(gaps, 8) - 2400) <= 5)
    gaps = np.diff(kick_times(cached("tempo_change")))
    assert np.all(np.abs(gaps[:8] - 2400) <= 5)
    assert np.all(np.abs(gaps[8:] - 2000) <= 5)


def _chord_at(song: SyntheticSong, start_ms: float, end_ms: float) -> int:
    seg = song.samples[int(start_ms * song.sr / 1000) : int(end_ms * song.sr / 1000)]
    t = np.arange(len(seg)) / song.sr
    power = [sum(abs(np.sum(seg * np.exp(-2j * np.pi * f * t))) for f in chord) for chord in CHORDS]
    return int(np.argmax(power))


def expected_chords(song: SyntheticSong) -> list[int]:
    """Per bar, the chord its section's progression gives it (from the answers alone)."""
    out: list[int] = []
    for start, end, label in song.sections:
        bars = [d for d in song.downbeats_ms if start <= d < end]
        progression = PROGRESSIONS[label]
        out += [progression[i % len(progression)] for i in range(len(bars))]
    return out


@pytest.mark.parametrize("name", SOUNDING)
def test_sections_are_contiguous(name: str) -> None:
    song = cached(name)  # type: ignore[arg-type]
    secs = song.sections
    assert secs[0][0] == 0
    assert all(a[1] == b[0] for a, b in pairwise(secs))
    assert abs(secs[-1][1] - len(song.samples) * 1000 / song.sr) < 2
    assert all(isinstance(s[2], SectionLabel) for s in secs)


def check_chords(song: SyntheticSong) -> None:
    """Raise AssertionError unless each bar's two halves sound its progression chord and the
    chord changes on every downbeat."""
    expected = expected_chords(song)
    assert len(expected) == len(song.downbeats_ms)
    ends = [*song.downbeats_ms[1:], song.sections[-1][1]]
    for bar, (a, b) in enumerate(zip(song.downbeats_ms, ends, strict=True)):
        mid = (a + b) / 2
        assert _chord_at(song, a + 150, mid - 100) == expected[bar], (bar, "first half")
        assert _chord_at(song, mid + 100, b - 150) == expected[bar], (bar, "second half")
        if bar:
            assert expected[bar] != expected[bar - 1], (bar, "no change on the downbeat")


@pytest.mark.parametrize("name", SOUNDING)
def test_the_pad_changes_chord_on_every_downbeat_and_never_mid_bar(name: str) -> None:
    check_chords(cached(name))  # type: ignore[arg-type]


def test_drumless_pre_roll_holds_one_chord() -> None:
    song = cached("drumless_intro_4_4")
    for a in range(500, 7000, 1500):
        assert _chord_at(song, a, a + 1000) == PREROLL_CHORD
    assert expected_chords(song)[0] != PREROLL_CHORD


@pytest.mark.parametrize("name", ["4_4", "3_4", "meter_change"])
def test_wrong_bar_lines_are_caught_by_the_chords(name: str) -> None:
    song = cached(name)  # type: ignore[arg-type]
    beats = song.beats_ms  # every bar line moved two beats late
    late = [beats[beats.index(d) + 2] for d in song.downbeats_ms[:-1]]
    with pytest.raises(AssertionError):
        check_chords(replace(song, downbeats_ms=late))
