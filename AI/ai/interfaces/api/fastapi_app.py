from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ai.bootstrap import ApplicationContainer, get_container
from ai.config import (
    CONFIDENCE_THRESHOLD,
    CORS_ORIGINS,
    DEMUCS_MODE_DEFAULT,
    RMS_THRESHOLD_DB,
    STEP_S,
    USE_DEMUCS_DEFAULT,
)
from ai.interfaces.api.schemas import HealthResponse, PredictNpyResponse, PredictResponse
from ai.interfaces.controllers import InferenceController

SUPPORTED_AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")


def create_app(container: ApplicationContainer | None = None) -> FastAPI:
    app = FastAPI(title="ChordSense Pro — Chord Recognition API", version="1.2.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    ctrl = InferenceController(container=container or get_container())

    @app.get("/health", response_model=HealthResponse)
    def health():
        return ctrl.health()

    @app.post("/predict", response_model=PredictResponse)
    async def predict(
        file: UploadFile = File(...),
        step_s: float = Query(default=STEP_S, ge=0.1, le=5.0),
        rms_threshold_db: float = Query(default=RMS_THRESHOLD_DB),
        confidence_threshold: float = Query(default=CONFIDENCE_THRESHOLD, ge=0.0, le=1.0),
        separate: bool = Query(default=USE_DEMUCS_DEFAULT, description="Strip vocals & drums via htdemucs_ft"),
        demucs_mode: str = Query(default=DEMUCS_MODE_DEFAULT, description="'auto' (bypass solo piano/guitar) | 'always' | 'off'"),
        include_silence: bool = Query(default=False, description="Include N (silent) segments in output"),
    ):
        filename = file.filename or ""
        if not filename.lower().endswith(SUPPORTED_AUDIO_EXTENSIONS):
            raise HTTPException(status_code=400, detail="Unsupported file format")
        data = await file.read()
        try:
            payload = ctrl.predict_upload(
                raw_bytes=data,
                filename=filename,
                step_s=step_s,
                rms_threshold_db=rms_threshold_db,
                confidence_threshold=confidence_threshold,
                separate=separate,
                demucs_mode=demucs_mode,
                include_silence=include_silence,
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Audio decode/separation failed: {exc}")
        return JSONResponse(payload)

    @app.post("/predict_npy", response_model=PredictNpyResponse)
    async def predict_npy(
        file: UploadFile = File(...),
        step_s: float = Query(default=STEP_S, ge=0.1, le=5.0),
        include_silence: bool = Query(default=False),
    ):
        data = await file.read()
        try:
            payload = ctrl.predict_int16_buffer(
                raw_bytes=data,
                step_s=step_s,
                include_silence=include_silence,
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"NPY decode failed: {exc}")
        return JSONResponse(payload)

    return app


app = create_app()
