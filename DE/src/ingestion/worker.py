"""Celery worker entry point.

    rtk uv run celery -A src.ingestion.worker worker --pool=solo --loglevel=INFO

Needs the same environment as the API (DATABASE_URL/POSTGRES_*, AUTH_JWT_SECRET, INGEST_*).
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from src.api.wiring import build_container, build_ingestion
from src.identity.settings import AuthSettings
from src.ingestion.application.executor import JobExecutor
from src.ingestion.application.structure_stage import StructureStage
from src.ingestion.infrastructure.celery_app import configure, configure_structure, make_celery
from src.ingestion.infrastructure.events_redis import RedisJobEvents
from src.ingestion.settings import IngestSettings
from src.persistence import database_url


@asynccontextmanager
async def open_executor() -> AsyncIterator[JobExecutor]:
    """Services for one task. No pooling: the next task runs in a different event loop."""
    engine = create_async_engine(database_url(), poolclass=NullPool)
    ingestion = build_ingestion(
        IngestSettings(job_runner="celery"), engine, build_container(AuthSettings(), engine)
    )
    try:
        yield ingestion.executor
    finally:
        if isinstance(ingestion.events, RedisJobEvents):
            await ingestion.events.aclose()
        await engine.dispose()


@asynccontextmanager
async def open_structure_stage() -> AsyncIterator[StructureStage]:
    """The song-sections stage for one task (Task 21), built like ``open_executor``."""
    engine = create_async_engine(database_url(), poolclass=NullPool)
    ingestion = build_ingestion(
        IngestSettings(job_runner="celery"), engine, build_container(AuthSettings(), engine)
    )
    try:
        if ingestion.structure is None:
            raise RuntimeError("a sections task arrived but STRUCTURE_ENABLED is off here")
        yield ingestion.structure.stage
    finally:
        if isinstance(ingestion.events, RedisJobEvents):
            await ingestion.events.aclose()
        await engine.dispose()


_settings = IngestSettings()
app = make_celery(_settings.redis_url, job_deadline_s=_settings.job_deadline_s)
configure(open_executor)
configure_structure(open_structure_stage)
