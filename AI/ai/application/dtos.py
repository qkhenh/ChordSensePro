from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ai.config import (
    CONFIDENCE_THRESHOLD,
    CROP_S,
    DEMUCS_MODE_DEFAULT,
    DEMUCS_MODEL,
    MIN_DURATION_MS,
    RMS_THRESHOLD_DB,
    SAMPLE_RATE,
    STEP_S,
    USE_DEMUCS_DEFAULT,
)


@dataclass(frozen=True)
class PredictAudioRequest:
    raw_bytes: bytes | None = None
    filepath: Path | None = None
    filename: str = ""
    sample_rate: int = SAMPLE_RATE
    crop_s: int = CROP_S
    step_s: float = STEP_S
    rms_threshold_db: float = RMS_THRESHOLD_DB
    confidence_threshold: float = CONFIDENCE_THRESHOLD
    min_duration_ms: float = MIN_DURATION_MS
    separate: bool = USE_DEMUCS_DEFAULT
    demucs_mode: str = DEMUCS_MODE_DEFAULT
    demucs_model: str = DEMUCS_MODEL
    include_silence: bool = False
    compute_peaks: bool = False
    n_peaks: int = 1000


@dataclass(frozen=True)
class PredictArrayRequest:
    audio_int16: np.ndarray
    sample_rate: int = SAMPLE_RATE
    crop_s: int = CROP_S
    step_s: float = STEP_S
    rms_threshold_db: float = RMS_THRESHOLD_DB
    confidence_threshold: float = CONFIDENCE_THRESHOLD
    min_duration_ms: float = MIN_DURATION_MS
    include_silence: bool = False


@dataclass
class PredictAudioResponse:
    duration_ms: float
    separated: bool
    demucs_mode: str
    segments: int
    elapsed_ms: float
    chords: list[dict[str, Any]] = field(default_factory=list)
    peaks: list[float] | None = None


@dataclass(frozen=True)
class TrainRequest:
    config_path: str
    resume: str | None = None
    warm_ckpt: str | None = None
    phase1_ckpt: str | None = None
    phase2_ckpt: str | None = None


@dataclass(frozen=True)
class EvaluateRequest:
    config_path: str
    checkpoint_path: str
    split: str = "test"
    output_json: str | None = None


@dataclass(frozen=True)
class ExportOnnxRequest:
    config_path: str
    checkpoint_path: str
    output_path: str = "results/model.onnx"
    opset: int = 17
    benchmark: bool = False
