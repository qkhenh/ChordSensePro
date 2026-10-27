from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.ingestion.infrastructure.beat_tracker import detect_beat_grid

SR = 22050


def click_track(path: Path, bpm: float, offset_ms: int, beats: int, accent_every: int = 4) -> Path:
    """Short noise-burst clicks on every beat, the bar's first one louder and lower."""
    seconds = offset_ms / 1000 + beats * 60 / bpm + 1.0
    audio = np.zeros(int(seconds * SR), dtype=np.float32)
    rng = np.random.default_rng(7)
    for i in range(beats):
        start = int((offset_ms / 1000 + i * 60 / bpm) * SR)
        n = int(0.03 * SR)
        t = np.arange(n) / SR
        loud = i % accent_every == 0
        tone = np.sin(2 * np.pi * (1000 if loud else 1600) * t)
        burst = (tone + 0.3 * rng.standard_normal(n)) * np.exp(-t * 120)
        audio[start : start + n] += (1.0 if loud else 0.5) * burst.astype(np.float32)
    sf.write(path, audio, SR)
    return path


@pytest.mark.parametrize("bpm", [114.0, 90.0, 140.0])
def test_tempo_is_measured_from_the_audio(tmp_path, bpm):
    grid = detect_beat_grid(click_track(tmp_path / "a.wav", bpm, 300, 40))
    assert grid.tempo_bpm == pytest.approx(bpm, abs=2.0)


def test_first_beat_offset_is_where_the_first_click_is(tmp_path):
    grid = detect_beat_grid(click_track(tmp_path / "a.wav", 114.0, 350, 40))
    assert grid.first_beat_offset_ms == pytest.approx(350, abs=50)


def test_the_accented_beat_marks_the_start_of_the_bar(tmp_path):
    # Two silent-ish lead-in beats: the first click heard is beat 3 of its bar.
    path = click_track(tmp_path / "a.wav", 114.0, 300, 41)
    grid = detect_beat_grid(path)
    assert grid.time_signature.numerator == 4
    assert grid.beats_per_bar == 4
    beat_ms = 60000 / 114.0
    assert (grid.first_beat_offset_ms - 300) % round(4 * beat_ms) == pytest.approx(0, abs=60)


def test_silence_falls_back_to_a_low_confidence_grid(tmp_path):
    path = tmp_path / "silent.wav"
    sf.write(path, np.zeros(SR * 3, dtype=np.float32), SR)
    grid = detect_beat_grid(path)
    assert 40 <= grid.tempo_bpm <= 240
    assert grid.tempo_confidence < 0.3


def test_warm_up_runs_the_tracker_without_a_file():
    from src.ingestion.infrastructure.beat_tracker import warm_up

    assert warm_up() is None
