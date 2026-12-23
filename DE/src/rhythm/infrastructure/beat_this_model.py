"""Beat This! (CPJKU) adapter implementing ``BeatModel``."""

from __future__ import annotations

import os

import numpy as np

from src.rhythm.domain import BeatModel, RawRhythm

FPS = 50.0


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _activation_at(prob: np.ndarray, fps: float, times_s: np.ndarray) -> np.ndarray:
    """Peak frame-wise probability within +-2 frames of each beat."""
    out = np.zeros(len(times_s), dtype=float)
    for k, t in enumerate(times_s):
        i = round(float(t) * fps)
        lo, hi = max(i - 2, 0), min(i + 3, len(prob))
        out[k] = float(prob[lo:hi].max()) if lo < hi else 0.0
    return np.clip(out, 0.0, 1.0)


def _refine(times_s: np.ndarray, logits: np.ndarray, fps: float) -> np.ndarray:
    """Sub-frame peak times via parabolic interpolation."""
    out = np.asarray(times_s, dtype=float).copy()
    for k, t in enumerate(out):
        i = round(float(t) * fps)
        if 0 < i < len(logits) - 1:
            a, c, e = logits[i - 1], logits[i], logits[i + 1]
            den = a - 2 * c + e
            if den < 0:
                out[k] = (i + float(np.clip(0.5 * (a - e) / den, -0.5, 0.5))) / fps
    return out


class BeatThisModel(BeatModel):
    """Beat This! (CPJKU) beat and downbeat tracker with minimal peak-picking (no DBN)."""

    fps = FPS

    def __init__(self, checkpoint: str | None = None, device: str = "cpu") -> None:
        from beat_this.inference import Audio2Frames
        from beat_this.model.postprocessor import Postprocessor

        ckpt = checkpoint or os.getenv("RHYTHM_BEAT_THIS_CKPT", "final0")
        self.name = f"beat_this-{ckpt}"
        self._frames = Audio2Frames(checkpoint_path=ckpt, device=device)
        self._post = Postprocessor(type="minimal")

    def track(self, audio_path: str) -> RawRhythm:
        import soundfile

        signal, sr = soundfile.read(str(audio_path), dtype="float32")
        beat_logits, down_logits = self._frames(signal, sr)
        beats, downbeats = self._post(beat_logits, down_logits)
        beat_l = beat_logits.cpu().numpy().astype(float)
        down_l = down_logits.cpu().numpy().astype(float)
        beats_ref = _refine(np.asarray(beats, dtype=float), beat_l, self.fps)
        downbeats_ref = _refine(np.asarray(downbeats, dtype=float), down_l, self.fps)
        return RawRhythm(
            beats_s=beats_ref,
            downbeats_s=downbeats_ref,
            downbeat_activation=_activation_at(_sigmoid(down_l), self.fps, beats_ref),
            detector=self.name,
            beat_activation=_activation_at(_sigmoid(beat_l), self.fps, beats_ref),
        )
