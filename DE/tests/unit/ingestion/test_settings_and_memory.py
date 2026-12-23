from datetime import UTC, datetime
from uuid import uuid4

from src.analysis_contract.models import JobState, SourceKind
from src.ingestion.domain.job import advance, new_job
from src.ingestion.infrastructure.memory import InMemoryJobRepository
from src.ingestion.settings import IngestSettings

NOW = datetime(2026, 10, 26, tzinfo=UTC)


def make_job(title="t"):
    return new_job(owner_id=uuid4(), source_kind=SourceKind.FILE, title=title, now=NOW)


def test_defaults_follow_the_spec_limits():
    s = IngestSettings()
    assert s.max_upload_bytes == 100 * 1024 * 1024
    assert s.max_duration_ms == 600_000
    # The real model on a CPU: ~250 s for a 10-minute song plus ~60 s of beat tracking.
    assert s.job_timeout_s == 540
    assert s.job_deadline_s == 600
    assert s.job_runner == "inprocess"


def test_defaults_use_the_real_model_service_and_real_links(monkeypatch):
    for name in (
        "ENGINE",
        "MEDIA_RESOLVER",
        "AI_SERVICE_URL",
        "AI_TIMEOUT_S",
        "AI_MODEL_NAME",
        "AI_SEPARATE",
    ):
        monkeypatch.delenv(f"INGEST_{name}", raising=False)
    s = IngestSettings(_env_file=None)
    assert s.engine == "ai"
    assert s.media_resolver == "real"
    assert s.ai_service_url == "http://127.0.0.1:8001"
    assert s.ai_timeout_s == 480
    assert s.ai_model_name == "v5.1-fullsong-p3"
    assert s.ai_separate is False  # Demucs on the CPU is too slow for the 540 s analysis limit


def test_stem_separation_is_switched_on_by_environment(monkeypatch):
    monkeypatch.setenv("INGEST_AI_SEPARATE", "1")
    assert IngestSettings(_env_file=None).ai_separate is True


async def test_repository_never_overwrites_a_finished_job():
    repo = InMemoryJobRepository()
    job = await repo.add(make_job())
    await repo.save(advance(job, state=JobState.DONE, chart_id=uuid4(), now=NOW))
    await repo.save(job)  # a late writer still holding the queued snapshot
    assert (await repo.get(job.id)).state == JobState.DONE


async def test_refund_flag_flips_exactly_once():
    repo = InMemoryJobRepository()
    job = await repo.add(make_job())
    assert await repo.try_mark_refunded(job.id) is True
    assert await repo.try_mark_refunded(job.id) is False


async def test_list_unfinished_only_returns_queued_and_processing():
    repo = InMemoryJobRepository()
    open_job = await repo.add(make_job("a"))
    finished = await repo.add(make_job("b"))
    await repo.save(advance(finished, state=JobState.DONE, chart_id=uuid4(), now=NOW))
    assert [j.id for j in await repo.list_unfinished()] == [open_job.id]
