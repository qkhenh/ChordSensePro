"""Production wiring: PostgreSQL repositories behind the identity services."""

from datetime import timedelta
from threading import Thread

import httpx
from sqlalchemy.ext.asyncio import AsyncEngine

from src.api.container import Container, IngestionContainer
from src.identity.application.auth_service import AuthService
from src.identity.application.media_tickets import MediaTicketService
from src.identity.application.passwords import PasswordHasher
from src.identity.application.quota import QuotaService, StaticPolicyProvider
from src.identity.application.tokens import TokenService
from src.identity.infrastructure.memory import InMemoryRevocationStore
from src.identity.infrastructure.postgres import PgUsageRepository, PgUserRepository
from src.identity.settings import AuthSettings
from src.ingestion.application.demo import DemoCatalog, wav_duration_ms
from src.ingestion.application.executor import JobExecutor
from src.ingestion.application.fetcher import SafeFetcher
from src.ingestion.application.structure_stage import (
    InProcessStructureRunner,
    StructureRunner,
    StructureStage,
)
from src.ingestion.application.submission import SubmissionService
from src.ingestion.infrastructure.ai_engine import HttpAnalysisEngine
from src.ingestion.infrastructure.events import InMemoryJobEvents
from src.ingestion.infrastructure.ffmpeg import FfmpegNormalizer
from src.ingestion.infrastructure.media import FakeMediaResolver, RealMediaResolver, YtDlpClient
from src.ingestion.infrastructure.mock_engine import MockAnalysisEngine
from src.ingestion.infrastructure.postgres import (
    PgAnalysisCache,
    PgChartRepository,
    PgJobRepository,
)
from src.ingestion.infrastructure.runner import InProcessJobRunner
from src.ingestion.settings import IngestSettings


def _mock_engine(settings: IngestSettings, rhythm) -> MockAnalysisEngine:
    """The mock engine, measuring rhythm and bars from the audio when the analyzer exists."""
    from src.rhythm.analyzer import read_duration_ms

    if rhythm is None:
        return MockAnalysisEngine(stage_delay_ms=settings.mock_stage_delay_ms)
    return MockAnalysisEngine(
        stage_delay_ms=settings.mock_stage_delay_ms,
        rhythm_analyzer=rhythm,
        duration_reader=read_duration_ms,
    )


def _ai_engine(settings: IngestSettings, rhythm) -> HttpAnalysisEngine:
    """The real model service, with beats measured in this process when the analyzer exists."""
    from src.rhythm.analyzer import read_duration_ms

    return HttpAnalysisEngine(
        httpx.AsyncClient(base_url=settings.ai_service_url),
        model_name=settings.ai_model_name,
        timeout_s=settings.ai_timeout_s,
        separate=settings.ai_separate,
        rhythm_analyzer=rhythm,
        duration_reader=read_duration_ms,
    )


def _engine(settings: IngestSettings, rhythm) -> HttpAnalysisEngine | MockAnalysisEngine:
    """The analysis engine; ``rhythm`` is the shared RhythmAnalyzer (None without the extra)."""
    from src.rhythm.analyzer import warm_up

    if rhythm is not None:
        Thread(target=warm_up, args=(rhythm,), name="rhythm-analyzer-warm-up", daemon=True).start()
    return (
        _ai_engine(settings, rhythm) if settings.engine == "ai" else _mock_engine(settings, rhythm)
    )


def build_container(settings: AuthSettings, engine: AsyncEngine) -> Container:
    users = PgUserRepository(engine)
    tokens = TokenService(
        settings.jwt_secret.get_secret_value(),
        access_ttl=timedelta(minutes=settings.access_ttl_minutes),
        refresh_ttl=timedelta(days=settings.refresh_ttl_days),
        # Dev only: revoked refresh tokens become valid again after a restart (context.md,
        # open risks). Replace with Redis or a PG table before running for real (M2.6).
        revocations=InMemoryRevocationStore(),
    )
    return Container(
        users=users,
        auth=AuthService(users, PasswordHasher(cost=settings.bcrypt_cost), tokens),
        tokens=tokens,
        quota=QuotaService(PgUsageRepository(engine), StaticPolicyProvider()),
        tickets=MediaTicketService(
            settings.jwt_secret.get_secret_value(),
            ttl=timedelta(minutes=settings.media_ticket_ttl_minutes),
        ),
    )


def build_ingestion(
    settings: IngestSettings, engine: AsyncEngine, container: Container
) -> IngestionContainer:
    from src.rhythm.analyzer import build_analyzers

    rhythm, structure_analyzer = build_analyzers()
    analysis = _engine(settings, rhythm)
    jobs, charts, cache = (
        PgJobRepository(engine),
        PgChartRepository(engine),
        PgAnalysisCache(engine, model_version=analysis.model_version),
    )
    normalizer = FfmpegNormalizer()
    distributed = settings.job_runner == "celery"
    celery_app = None
    if distributed:  # imported here so the API runs without the optional `jobs` extra
        from src.ingestion.infrastructure.celery_app import make_celery

        celery_app = make_celery(settings.redis_url, job_deadline_s=settings.job_deadline_s)
    structure: StructureRunner | None = None
    if structure_analyzer is not None:  # STRUCTURE_ENABLED=1 and All-In-One installed
        stage = StructureStage(structure_analyzer, charts, cache, settings.data_dir)
        if celery_app is not None:
            from src.ingestion.infrastructure.celery_app import CeleryStructureRunner

            structure = CeleryStructureRunner(celery_app, stage)
        else:
            structure = InProcessStructureRunner(stage)
    timeout_errors: tuple[type[BaseException], ...] = (TimeoutError,)
    if distributed:  # imported here so the API runs without the optional `jobs` extra
        from celery.exceptions import SoftTimeLimitExceeded

        from src.ingestion.infrastructure.events_redis import RedisJobEvents

        events = RedisJobEvents(settings.redis_url)
        timeout_errors = (TimeoutError, SoftTimeLimitExceeded)
    else:
        events = InMemoryJobEvents()
    resolver = (
        RealMediaResolver(
            SafeFetcher(max_bytes=settings.max_upload_bytes),
            max_duration_ms=settings.max_duration_ms,
            max_bytes=settings.max_upload_bytes,
            ytdlp=YtDlpClient(max_bytes=settings.max_upload_bytes),
        )
        if settings.media_resolver == "real"
        else FakeMediaResolver(None)
    )
    executor = JobExecutor(
        jobs=jobs,
        charts=charts,
        cache=cache,
        engine=analysis,
        normalizer=normalizer,
        resolver=resolver,
        quota=container.quota,
        events=events,
        settings=settings,
        timeout_errors=timeout_errors,
        structure=structure,
    )
    if celery_app is not None:
        from src.ingestion.infrastructure.celery_app import CeleryJobRunner

        runner = CeleryJobRunner(celery_app)
    else:
        runner = InProcessJobRunner(executor)
    demo = DemoCatalog(settings.data_dir / "demo", wav_duration_ms)
    submission = SubmissionService(
        jobs=jobs,
        charts=charts,
        runner=runner,
        quota=container.quota,
        normalizer=normalizer,
        cache=cache,
        settings=settings,
        demo=demo,
    )
    return IngestionContainer(
        submission=submission,
        jobs=jobs,
        charts=charts,
        events=events,
        runner=runner,
        executor=executor,
        demo=demo,
        cache=cache,
        settings=settings,
        structure=structure,
    )
