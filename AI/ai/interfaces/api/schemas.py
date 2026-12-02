from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    model: str
    arch_version: int
    demucs_model: str
    demucs_mode: str


class ChordSegmentSchema(BaseModel):
    start_ms: float
    end_ms: float
    root_id: int | None = None
    quality_id: int | None = None
    ext_id: int | None = None
    bass_id: int | None = None
    chord: str
    confidence: float
    silent: bool | None = None


class PredictResponse(BaseModel):
    duration_ms: float
    separated: bool
    demucs_mode: str
    segments: int
    elapsed_ms: float
    chords: list[dict]


class PredictNpyResponse(BaseModel):
    segments: int
    chords: list[dict]
