"""Waveform peaks for the practice page's strip: one value per 10 ms, 0..255 (Task 9)."""

import json

import numpy as np
import pytest

soundfile = pytest.importorskip("soundfile")

from src.rhythm.peaks import PEAKS_RATE_HZ, compute_peaks, load_or_compute_peaks  # noqa: E402

SR = 44_100


def write_wav(path, samples: np.ndarray) -> None:
    soundfile.write(str(path), samples.astype(np.float32), SR, subtype="PCM_16")


def test_peaks_length_is_duration_times_rate(tmp_path):
    wav = tmp_path / "a.wav"
    write_wav(wav, np.zeros(int(SR * 1.5) + 100))  # 1.5 s and a sliver: the sliver counts
    assert PEAKS_RATE_HZ == 100
    assert len(compute_peaks(wav)) == 151


def test_silence_is_all_zero_and_full_scale_is_255(tmp_path):
    silent = tmp_path / "silent.wav"
    write_wav(silent, np.zeros(SR))
    assert set(compute_peaks(silent)) == {0}

    loud = tmp_path / "loud.wav"
    square = np.where(np.arange(SR) % 100 < 50, 1.0, -1.0)
    write_wav(loud, square)
    assert set(compute_peaks(loud)) == {255}


def test_each_window_holds_its_own_loudest_sample(tmp_path):
    wav = tmp_path / "steps.wav"
    samples = np.zeros(SR // 10)  # 10 windows of 441 samples
    samples[441 * 3 + 7] = -0.5  # window 3: a single negative spike
    samples[441 * 8 : 441 * 9] = 0.25
    write_wav(wav, samples)
    peaks = compute_peaks(wav)
    assert len(peaks) == 10
    assert peaks[3] == round(0.5 * 255)
    assert peaks[8] == round(0.25 * 255)
    assert [p for i, p in enumerate(peaks) if i not in (3, 8)] == [0] * 8


def test_second_call_reads_the_cache(tmp_path):
    wav = tmp_path / "a.wav"
    write_wav(wav, np.full(SR // 2, 0.5))
    cache = tmp_path / "peaks" / "hash.json"
    first = load_or_compute_peaks(wav, cache)
    assert json.loads(cache.read_text())["peaks"] == first
    wav.unlink()  # a second call must not need the audio
    assert load_or_compute_peaks(wav, cache) == first


def test_a_broken_cache_is_recomputed(tmp_path):
    wav = tmp_path / "a.wav"
    write_wav(wav, np.full(SR // 2, 0.5))
    cache = tmp_path / "hash.json"
    cache.write_text("{not json")
    assert len(load_or_compute_peaks(wav, cache)) == 50
