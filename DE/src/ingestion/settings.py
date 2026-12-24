"""Ingestion settings (env prefix ``INGEST_``, also read from DE/.env)."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.identity.settings import ENV_FILE

DE_DIR = Path(__file__).parents[2]


class IngestSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="INGEST_", env_file=ENV_FILE, extra="ignore")

    data_dir: Path = DE_DIR / "data"
    # NFR-12. "100 MB" is taken as 100 MiB (ruling D6 in the M2 plan).
    max_upload_bytes: int = Field(default=100 * 1024 * 1024, gt=0)
    max_duration_ms: int = Field(default=600_000, gt=0)
    # The analysis itself. UC1 EF1 asks for 90 s; the real model on a CPU cannot meet it
    # (~250 s for a 10-minute song plus ~60 s of beat tracking), so the limit is 540 s.
    job_timeout_s: float = Field(default=540, gt=0)
    # The whole job, from fetching to the saved chart: a link plus decoding plus the
    # analysis. Celery's limits sit above it and orphan recovery waits for it.
    job_deadline_s: float = Field(default=600, gt=0)
    mock_stage_delay_ms: int = Field(default=0, ge=0)
    # "ai": the model service below; "mock": golden fixtures (unit tests, the existing e2e).
    engine: Literal["ai", "mock"] = "ai"
    media_resolver: Literal["real", "fake"] = "real"
    ai_service_url: str = "http://127.0.0.1:8001"
    # One /predict call, counted from when it is sent (calls queue one at a time).
    ai_timeout_s: float = Field(default=480, gt=0)
    # Part of model_version, hence of the analysis cache key: known without the service.
    ai_model_name: str = Field(default="v5.1-fullsong-p3", min_length=1)
    # Strip vocals and drums with Demucs (htdemucs_ft, other + bass) before the chord model, as
    # in the training data. Meant for a GPU: on a CPU it adds minutes per song (set it to 0 there).
    ai_separate: bool = True
    job_runner: Literal["inprocess", "celery"] = "inprocess"
    temp_ttl_s: int = Field(default=3600, gt=0)
    redis_url: str = "redis://127.0.0.1:6379/0"  # Celery broker and job events
