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
    beat_activation: np.ndarray | None = None  # per beat, 0..1: how sure the model is of the beat


class BeatModel(Protocol):
    name: str

    def track(self, audio_path: str) -> RawRhythm: ...


@dataclass(frozen=True)
class RawSection:
    """One labelled stretch as a structure model reports it, in seconds."""

    start_s: float
    end_s: float
    label: str
    confidence: float | None


class StructureModel(Protocol):
    name: str

    def segment(
        self, audio_path: str, beats_s: np.ndarray, downbeats_s: np.ndarray
    ) -> list[RawSection]: ...
