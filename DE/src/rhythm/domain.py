"""What a beat model hands back, before it is turned into a contract RhythmAnalysis."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class RawRhythm:
    """Seconds, as any beat model reports them."""

    beats_s: np.ndarray
    downbeats_s: np.ndarray
    downbeat_activation: np.ndarray  # per beat, 0..1
    detector: str


class BeatModel(Protocol):
    name: str

    def track(self, audio_path: str) -> RawRhythm: ...
