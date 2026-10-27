"""Production wiring: PostgreSQL repositories behind the identity services."""

from datetime import timedelta
from threading import Thread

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
from src.ingestion.application.demo import DemoCatalog
from src.ingestion.application.executor import JobExecutor
from src.ingestion.application.submission import SubmissionService
from src.ingestion.infrastructure.events import InMemoryJobEvents
from src.ingestion.infrastructure.ffmpeg import FfmpegNormalizer
from src.ingestion.infrastructure.media import FakeMediaResolver
from src.ingestion.infrastructure.mock_engine import FIXTURES_DIR, MockAnalysisEngine
from src.ingestion.infrastructure.postgres import (
    PgAnalysisCache,
    PgChartRepository,
    PgJobRepository,
)
from src.ingestion.infrastructure.runner import InProcessJobRunner
from src.ingestion.settings import IngestSettings


def _mock_engine(settings: IngestSettings) -> MockAnalysisEngine:
    """The mock engine, with tempo and bars measured from the audio when librosa is installed."""
    try:
        import soundfile

        from src.ingestion.infrastructure.beat_tracker import detect_beat_grid, warm_up
    except ImportError:  # the optional `beats` extra is not installed: pure fixtures
        return MockAnalysisEngine(stage_delay_ms=settings.mock_stage_delay_ms)
    Thread(target=warm_up, name="beat-tracker-warm-up", daemon=True).start()
    return MockAnalysisEngine(
        stage_delay_ms=settings.mock_stage_delay_ms,
        beat_detector=detect_beat_grid,
        duration_reader=lambda path: round(soundfile.info(path).duration * 1000),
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
    mock = _mock_engine(settings)
    jobs, charts, cache = (
        PgJobRepository(engine),
        PgChartRepository(engine),
        PgAnalysisCache(engine, model_version=mock.model_version),
    )
    normalizer = FfmpegNormalizer()
    distributed = settings.job_runner == "celery"
    timeout_errors: tuple[type[BaseException], ...] = (TimeoutError,)
    if distributed:  # imported here so the API runs without the optional `jobs` extra
        from celery.exceptions import SoftTimeLimitExceeded

        from src.ingestion.infrastructure.events_redis import RedisJobEvents

        events = RedisJobEvents(settings.redis_url)
        timeout_errors = (TimeoutError, SoftTimeLimitExceeded)
    else:
        events = InMemoryJobEvents()
    executor = JobExecutor(
        jobs=jobs,
        charts=charts,
        cache=cache,
        engine=mock,
        normalizer=normalizer,
        resolver=FakeMediaResolver(None),
        quota=container.quota,
        events=events,
        settings=settings,
        timeout_errors=timeout_errors,
    )
    if distributed:
        from src.ingestion.infrastructure.celery_app import CeleryJobRunner, make_celery

        runner = CeleryJobRunner(
            make_celery(settings.redis_url, job_deadline_s=settings.job_deadline_s)
        )
    else:
        runner = InProcessJobRunner(executor)
    demo = DemoCatalog(settings.data_dir / "demo", FIXTURES_DIR)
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
        settings=settings,
    )
