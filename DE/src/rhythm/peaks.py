"""Waveform peaks for the practice page's strip: the loudest sample of every 10 ms window,
scaled 0..255. Read in blocks so a long song never sits in memory whole."""

import json
from pathlib import Path

import numpy as np

PEAKS_RATE_HZ = 100


def compute_peaks(wav_path: Path) -> list[int]:
    import soundfile  # the `beats`/`audio` extras; the API needs it only for this route

    info = soundfile.info(str(wav_path))
    window = max(1, round(info.samplerate / PEAKS_RATE_HZ))
    peaks: list[int] = []
    for block in soundfile.blocks(str(wav_path), blocksize=window, dtype="float32", always_2d=True):
        loudest = float(np.max(np.abs(block))) if block.size else 0.0
        peaks.append(round(min(loudest, 1.0) * 255))
    return peaks


def load_or_compute_peaks(wav_path: Path, cache_path: Path) -> list[int]:
    """Peaks from ``cache_path`` when it holds them, else computed from the WAV and cached."""
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("rate_hz") == PEAKS_RATE_HZ and isinstance(cached.get("peaks"), list):
            return [int(p) for p in cached["peaks"]]
    except (OSError, ValueError, AttributeError):
        pass  # no cache yet, or a broken one: compute again
    peaks = compute_peaks(wav_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"rate_hz": PEAKS_RATE_HZ, "peaks": peaks}), encoding="utf-8")
    tmp.replace(cache_path)  # never leave a half-written cache behind
    return peaks
