from __future__ import annotations

from typing import Any

import numpy as np

from ai.application.dtos import PredictArrayRequest, PredictAudioRequest
from ai.bootstrap import ApplicationContainer, get_container
from ai.config import (
    CONFIDENCE_THRESHOLD,
    DEMUCS_MODE_DEFAULT,
    DEMUCS_MODEL,
    RMS_THRESHOLD_DB,
    SAMPLE_RATE,
    STEP_S,
    USE_DEMUCS_DEFAULT,
)


class InferenceController:
    def __init__(self, container: ApplicationContainer | None = None):
        self._container = container or get_container()

    @property
    def container(self) -> ApplicationContainer:
        return self._container

    def health(self) -> dict[str, Any]:
        pred = self._container.get_predictor(autoload=False)
        if pred is not None and pred.is_v6:
            arch_v = 6
        elif pred is not None and pred.is_v5:
            arch_v = 5
        else:
            arch_v = 4
        return {
            "status": "ok",
            "model": self._container.model_path,
            "arch_version": arch_v,
            "demucs_model": DEMUCS_MODEL,
            "demucs_mode": DEMUCS_MODE_DEFAULT,
        }

    def predict_upload(
        self,
        raw_bytes: bytes,
        filename: str,
        step_s: float = STEP_S,
        rms_threshold_db: float = RMS_THRESHOLD_DB,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        separate: bool = USE_DEMUCS_DEFAULT,
        demucs_mode: str = DEMUCS_MODE_DEFAULT,
        include_silence: bool = False,
    ) -> dict[str, Any]:
        req = PredictAudioRequest(
            raw_bytes=raw_bytes,
            filename=filename,
            sample_rate=SAMPLE_RATE,
            step_s=step_s,
            rms_threshold_db=rms_threshold_db,
            confidence_threshold=confidence_threshold,
            separate=separate,
            demucs_mode=demucs_mode,
            demucs_model=DEMUCS_MODEL,
            include_silence=include_silence,
        )
        use_case = self._container.build_predict_use_case(autoload_predictor=True)
        resp = use_case.execute_bytes(req)
        return {
            "duration_ms": resp.duration_ms,
            "separated": resp.separated,
            "demucs_mode": resp.demucs_mode,
            "segments": resp.segments,
            "elapsed_ms": resp.elapsed_ms,
            "chords": resp.chords,
        }

    def predict_int16_buffer(
        self,
        raw_bytes: bytes,
        step_s: float = STEP_S,
        include_silence: bool = False,
    ) -> dict[str, Any]:
        audio = np.frombuffer(raw_bytes, dtype=np.int16)
        req = PredictArrayRequest(
            audio_int16=audio,
            sample_rate=SAMPLE_RATE,
            step_s=step_s,
            include_silence=include_silence,
        )
        use_case = self._container.build_predict_use_case(autoload_predictor=True)
        resp = use_case.execute_array(req)
        return {
            "segments": resp.segments,
            "chords": resp.chords,
        }
