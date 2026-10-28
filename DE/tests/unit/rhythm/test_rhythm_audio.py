"""The synthetic songs must actually click where their answers say they do."""

from itertools import pairwise

import numpy as np
import pytest

from src.analysis_contract.models import SectionLabel, TimeSignature
from tests.support.rhythm_audio import SyntheticSong, synth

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
ONSET_TOLERANCE_MS = 5


def onset_times_ms(song: SyntheticSong) -> np.ndarray:
    """Onsets by rectified envelope rise, numpy only."""
    x = np.abs(song.samples.astype(np.float64))
    win = int(song.sr * 0.002)
    env = np.convolve(x, np.ones(win) / win, mode="same")
    rise = np.maximum(env[win:] - env[:-win], 0.0)
    threshold = max(0.1 * rise.max(), 1e-3)
    peaks = [
        i
        for i in range(1, len(rise) - 1)
        if rise[i] >= threshold and rise[i] >= rise[i - 1] and rise[i] > rise[i + 1]
    ]
    return np.array(peaks, dtype=np.float64) * 1000.0 / song.sr


@pytest.mark.parametrize("name", NAMES)
def test_answers_match_the_rendered_clicks(name: str) -> None:
    song = synth(name)  # type: ignore[arg-type]
    onsets = onset_times_ms(song)
    if name == "silence":
        assert len(onsets) == 0
        assert song.beats_ms == [] and song.downbeats_ms == []
        assert song.meters == [] and song.sections == []
        return
    assert song.sr == 22050
    assert song.samples.dtype == np.float32
    assert 30 <= len(song.samples) / song.sr <= 45
    for beat in song.beats_ms:
        assert np.min(np.abs(onsets - beat)) <= ONSET_TOLERANCE_MS, (name, beat)
    assert set(song.downbeats_ms) <= set(song.beats_ms)


@pytest.mark.parametrize("name", NAMES)
def test_synth_is_deterministic(name: str) -> None:
    a, b = synth(name, seed=1), synth(name, seed=1)  # type: ignore[arg-type]
    assert np.array_equal(a.samples, b.samples)
    assert a.beats_ms == b.beats_ms


def test_drumless_intro_has_no_onsets_before_the_first_downbeat() -> None:
    song = synth("drumless_intro_4_4")
    assert song.beats_ms[0] == 8000 and song.downbeats_ms[0] == 8000
    assert not (onset_times_ms(song) < 7900).any()


def test_meter_plans() -> None:
    assert synth("4_4").meters == [(0, TimeSignature(numerator=4, denominator=4), 4)]
    assert synth("6_8").meters[0][2] == 2
    assert synth("12_8").meters[0][2] == 4
    assert synth("7_8").meters[0][2] == 7
    change = synth("meter_change")
    assert [(m[0], m[1].numerator, m[2]) for m in change.meters] == [
        (0, 4, 4),
        (8, 3, 3),
        (9, 4, 4),
    ]
    assert len(change.downbeats_ms) == 17


def test_tempo_change_speeds_up_at_bar_nine() -> None:
    beats = synth("tempo_change").beats_ms
    assert beats[1] - beats[0] == 600
    assert beats[-1] - beats[-2] == 500
    downbeats = synth("tempo_change").downbeats_ms
    assert downbeats[8] - downbeats[7] == 2400
    assert downbeats[9] - downbeats[8] == 2000


@pytest.mark.parametrize("name", [n for n in NAMES if n != "silence"])
def test_sections_are_contiguous_and_cover_the_song(name: str) -> None:
    song = synth(name)  # type: ignore[arg-type]
    secs = song.sections
    assert secs[0][0] == 0
    assert all(a[1] == b[0] for a, b in pairwise(secs))
    assert abs(secs[-1][1] - len(song.samples) * 1000 / song.sr) < 2
    assert all(isinstance(s[2], SectionLabel) for s in secs)
