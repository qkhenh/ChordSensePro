"""The app sweeps stale temporary directories at startup and keeps doing so in the background."""

import os
from dataclasses import replace
from uuid import uuid4

import httpx
import structlog

from src.analysis_contract.models import JobStage, JobState, SourceKind
from src.api.app import check_ai_service, create_app
from src.api.settings import ApiSettings
from src.ingestion.domain.job import new_job
from src.ingestion.infrastructure.ffmpeg import FfmpegNormalizer
from tests.support.identity import FakeClock, make_container
from tests.support.ingestion import build_ingestion, make_user


async def test_startup_removes_stale_work_directories_and_shutdown_stops_the_sweeper(tmp_path):
    clock = FakeClock()
    container = make_container(clock)
    ingestion = build_ingestion(
        tmp_path / "data", quota=container.quota, clock=clock, normalizer=FfmpegNormalizer()
    )
    stale = tmp_path / "data" / "tmp" / str(uuid4())
    stale.mkdir(parents=True)
    (stale / "upload.bin").write_bytes(b"x")
    long_ago = clock().timestamp() - 10 * ingestion.settings.temp_ttl_s
    os.utime(stale, (long_ago, long_ago))

    app = create_app(container, ApiSettings(), ingestion=ingestion)
    async with app.router.lifespan_context(app):
        assert not stale.exists()
        assert not app.state.sweeper.done()
    assert app.state.sweeper.done()


async def test_an_app_without_ingestion_services_still_starts_and_stops():
    app = create_app(make_container(FakeClock()), ApiSettings())
    async with app.router.lifespan_context(app):
        assert not hasattr(app.state, "sweeper")


async def test_startup_fails_jobs_a_crashed_process_left_behind_even_fresh_ones(tmp_path):
    clock = FakeClock()
    container = make_container(clock)
    ingestion = build_ingestion(
        tmp_path / "data", quota=container.quota, clock=clock, normalizer=FfmpegNormalizer()
    )
    user = make_user()
    receipt = await container.quota.consume(user)
    job = await ingestion.jobs.add(
        new_job(
            owner_id=user.id,
            source_kind=SourceKind.FILE,
            title="t",
            now=clock(),
            quota_charged=receipt.charged,
            charged_on=receipt.day,
        )
    )
    await ingestion.jobs.save(
        replace(job, state=JobState.PROCESSING, stage=JobStage.SEPARATING, progress=0.45)
    )
    clock.advance(seconds=5)  # restarted 5 s after the crash: far below the 300 s deadline
    assert (await container.quota.status(user)).used == 1

    app = create_app(container, ApiSettings(), ingestion=ingestion)
    async with app.router.lifespan_context(app):
        assert (await ingestion.jobs.get(job.id)).state == JobState.FAILED
        assert (await container.quota.status(user)).used == 0
        assert not app.state.recovery.done()
    assert app.state.recovery.done()


async def test_an_unreachable_model_service_is_only_a_warning():
    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with structlog.testing.capture_logs() as logs:
        healthy = await check_ai_service("http://ai.test", transport=httpx.MockTransport(refused))
    assert healthy is False
    assert {"event": "ai_service_unreachable", "url": "http://ai.test"}.items() <= logs[0].items()
    assert logs[0]["log_level"] == "warning"


async def test_a_failing_health_answer_is_only_a_warning():
    transport = httpx.MockTransport(lambda _r: httpx.Response(503))
    with structlog.testing.capture_logs() as logs:
        assert await check_ai_service("http://ai.test", transport=transport) is False
    assert logs[0]["event"] == "ai_service_unreachable"


async def test_a_healthy_model_service_is_quiet():
    seen: list[str] = []

    def health(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, json={"status": "ok"})

    with structlog.testing.capture_logs() as logs:
        assert await check_ai_service("http://ai.test", transport=httpx.MockTransport(health))
    assert seen == ["/health"]
    assert logs == []


async def test_startup_reschedules_charts_whose_sections_were_left_pending(tmp_path):
    from tests.unit.ingestion.test_chart_repository_overrides import chart
    from tests.unit.ingestion.test_structure_repository import SECTIONS, pending
    from tests.unit.ingestion.test_structure_stage import FakeAnalyzer

    clock = FakeClock()
    container = make_container(clock)
    ingestion = build_ingestion(
        tmp_path / "data",
        quota=container.quota,
        clock=clock,
        normalizer=FfmpegNormalizer(),
        structure_analyzer=FakeAnalyzer(),
    )
    left = pending(chart(uuid4()))
    await ingestion.charts.add(left)
    audio = tmp_path / "data" / "audio"
    audio.mkdir(parents=True)
    (audio / f"{left.source.content_hash}.wav").write_bytes(b"wav")

    app = create_app(container, ApiSettings(), ingestion=ingestion)
    async with app.router.lifespan_context(app):
        await ingestion.structure.drain()
        meta = (await ingestion.charts.get(left.id, left.owner_id)).metadata
        assert (meta.structure, meta.sections) == ("done", SECTIONS)


async def test_shutdown_does_not_wait_for_a_running_sections_stage(tmp_path):
    from tests.unit.ingestion.test_chart_repository_overrides import chart
    from tests.unit.ingestion.test_structure_repository import pending
    from tests.unit.ingestion.test_structure_stage import FakeAnalyzer

    clock = FakeClock()
    container = make_container(clock)
    ingestion = build_ingestion(
        tmp_path / "data",
        quota=container.quota,
        clock=clock,
        normalizer=FfmpegNormalizer(),
        structure_analyzer=FakeAnalyzer(sleep_s=0.5),
    )
    app = create_app(container, ApiSettings(), ingestion=ingestion)
    async with app.router.lifespan_context(app):
        c = pending(chart(uuid4()))
        await ingestion.charts.add(c)
        audio = tmp_path / "data" / "audio"
        audio.mkdir(parents=True, exist_ok=True)
        (audio / f"{c.source.content_hash}.wav").write_bytes(b"wav")
        await ingestion.structure.schedule(c.id, c.owner_id)
    assert ingestion.structure.pending == 0
