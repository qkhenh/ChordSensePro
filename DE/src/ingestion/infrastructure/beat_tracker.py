"""Measures the beat grid (tempo, first bar line, beats per bar) from the audio itself.

Uses librosa's onset-strength beat tracker. Time signature is assumed 4/4: the tracker does not
tell metres apart, so only the bar-line phase is estimated (the beat that sounds strongest, on
average, over four).
"""

from pathlib import Path

import librosa
import numpy as np

from src.analysis_contract.models import BeatGrid, TimeSignature

_SR = 22050
_START_BPM = 115.0  # prior for the tracker; the common range of popular music
_MIN_BPM, _MAX_BPM = 70.0, 180.0  # a tracker's tempo is only meaningful up to doubling/halving
_BEATS_PER_BAR = 4
_SILENT = 1e-3


def _fallback() -> BeatGrid:
    return BeatGrid(
        tempo_bpm=120.0,
        tempo_confidence=0.1,
        time_signature=TimeSignature(numerator=4, denominator=4),
        beats_per_bar=_BEATS_PER_BAR,
        first_beat_offset_ms=0,
    )


def _fold(bpm: float) -> float:
    while bpm < _MIN_BPM:
        bpm *= 2
    while bpm > _MAX_BPM:
        bpm /= 2
    return bpm


def warm_up() -> None:
    """Run the tracker once on a few seconds of clicks: librosa's first call costs seconds of
    imports and JIT compilation, which would otherwise land on the first person to upload."""
    clicks = np.zeros(_SR * 6, dtype=np.float32)
    clicks[:: _SR // 2] = 1.0
    _grid_of(clicks, _SR)


def detect_beat_grid(audio_path: str | Path) -> BeatGrid:
    y, sr = librosa.load(str(audio_path), sr=_SR, mono=True)
    return _grid_of(y, sr)


def _grid_of(y: np.ndarray, sr: int) -> BeatGrid:
    onsets = librosa.onset.onset_strength(y=y, sr=sr)
    if onsets.size == 0 or float(onsets.max()) < _SILENT:
        return _fallback()

    _, frames = librosa.beat.beat_track(onset_envelope=onsets, sr=sr, start_bpm=_START_BPM)
    if len(frames) < 2 * _BEATS_PER_BAR:
        return _fallback()
    times = librosa.frames_to_time(frames, sr=sr)
    # A line through the beats: finer than the frame grid (23 ms) the tracker snaps them to.
    interval, origin = (float(v) for v in np.polyfit(np.arange(len(times)), times, 1))
    strengths = onsets[np.minimum(frames, onsets.size - 1)]

    # Which of the four beat positions carries the accent: that one starts the bar.
    phase = int(np.argmax([strengths[p::_BEATS_PER_BAR].mean() for p in range(_BEATS_PER_BAR)]))

    # The bar line nearest the start of the song, not wherever the tracker's first beat landed.
    bar = _BEATS_PER_BAR * interval
    first_bar = (origin + phase * interval) % bar

    steadiness = 1.0 - min(1.0, float(np.std(np.diff(times)) / interval))
    loudness = float(np.mean(strengths) / onsets.max())
    return BeatGrid(
        tempo_bpm=round(_fold(60.0 / interval), 2),
        tempo_confidence=round(max(0.0, min(1.0, steadiness * min(1.0, 2 * loudness))), 2),
        time_signature=TimeSignature(numerator=4, denominator=4),
        beats_per_bar=_BEATS_PER_BAR,
        first_beat_offset_ms=max(0, round(first_bar * 1000)),
    )
