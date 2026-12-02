from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class AudioBuffer:
    channels: np.ndarray
    sample_rate: int
    filename: str = ""

    def mono_f32(self) -> np.ndarray:
        if self.channels.ndim > 1:
            return self.channels.mean(axis=0).astype(np.float32)
        return self.channels.astype(np.float32)

    @property
    def num_samples(self) -> int:
        return int(self.channels.shape[-1])

    @property
    def duration_ms(self) -> float:
        return round(self.num_samples / float(max(self.sample_rate, 1)) * 1000.0, 1)


@dataclass
class ChordSegment:
    start_ms: float
    end_ms: float
    chord: str
    root_id: int
    quality_id: int
    ext_id: int
    bass_id: int = 12
    confidence: float = 0.0
    silent: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "root_id": self.root_id,
            "quality_id": self.quality_id,
            "ext_id": self.ext_id,
            "bass_id": self.bass_id,
            "chord": self.chord,
            "confidence": self.confidence,
            "silent": self.silent,
        }


@dataclass
class PredictionOutput:
    duration_ms: float
    separated: bool
    demucs_mode: str
    segments: int
    elapsed_ms: float
    chords: list[dict[str, Any]] = field(default_factory=list)
    peaks: list[float] | None = None
