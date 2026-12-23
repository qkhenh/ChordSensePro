"""Ingestion repositories against real PostgreSQL (database *_test)."""

import asyncio
import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from src.analysis_contract.models import (
    AnalysisResult,
    ErrorCode,
    JobError,
    JobStage,
    JobState,
    RhythmEdits,
    SourceKind,
)
from src.identity.infrastructure.postgres import PgUserRepository
from src.ingestion.application.charts import build_chart
from src.ingestion.domain.job import advance, new_job
from src.ingestion.infrastructure.mock_engine import FIXTURES_DIR
from src.ingestion.infrastructure.postgres import (
    PgAnalysisCache,
    PgChartRepository,
    PgJobRepository,
)
from tests.support.ingestion import make_user
from tests.unit.ingestion import test_structure_repository as structure

pytestmark = pytest.mark.integration

DE_DIR = Path(__file__).parents[2]
NOW = datetime(2026, 10, 26, 12, 0, tzinfo=UTC)
RESULT = AnalysisResult.model_validate_json(
    (FIXTURES_DIR / "ii_v_i_c.result.json").read_text(encoding="utf-8")
)


@pytest.fixture(scope="module", autouse=True)
def migrated():
    url = os.environ["TEST_DATABASE_URL"]
    assert url.rsplit("/", 1)[-1].endswith("_test"), "refusing to touch a non-test database"
    cfg = Config(str(DE_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(DE_DIR / "migrations"))
    cfg.set_main_option("sqlalchemy.url", url)
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")


@pytest.fixture
async def engine() -> AsyncEngine:
    engine = create_async_engine(os.environ["TEST_DATABASE_URL"])
    async with engine.begin() as conn:
        await conn.exec_driver_sql("TRUNCATE app.users, app.analyses CASCADE")
    yield engine
    await engine.dispose()


@pytest.fixture
async def owner(engine):
    return await PgUserRepository(engine).add(make_user())


def queued_job(owner, **kwargs):
    return new_job(owner_id=owner.id, source_kind=SourceKind.FILE, title="Song", now=NOW, **kwargs)


class TestPgJobRepository:
    async def test_round_trip_keeps_every_field(self, engine, owner):
        repo = PgJobRepository(engine)
        job = queued_job(
            owner, input_path="/data/tmp/x/song.mp3", fingerprint="a" * 64, charged_on=NOW.date()
        )
        await repo.add(job)
        assert await repo.get(job.id) == job

    async def test_a_cache_hit_job_can_be_added_already_done(self, engine, owner):
        repo = PgJobRepository(engine)
        chart = build_chart(queued_job(owner), RESULT, now=NOW)
        await PgChartRepository(engine).add(chart)
        done = advance(queued_job(owner), state=JobState.DONE, chart_id=chart.id, now=NOW)
        await repo.add(done)
        stored = await repo.get(done.id)
        assert (stored.state, stored.progress, stored.result_chart_id) == (
            JobState.DONE,
            1.0,
            chart.id,
        )
        assert await repo.list_unfinished() == []

    async def test_unknown_job_is_none(self, engine):
        assert await PgJobRepository(engine).get(uuid4()) is None

    async def test_progress_and_stage_survive_a_save(self, engine, owner):
        repo = PgJobRepository(engine)
        job = await repo.add(queued_job(owner))
        moved = advance(
            job, state=JobState.PROCESSING, stage=JobStage.SEPARATING, progress=0.45, now=NOW
        )
        await repo.save(moved)
        stored = await repo.get(job.id)
        assert (stored.state, stored.stage, stored.progress) == (
            JobState.PROCESSING,
            JobStage.SEPARATING,
            0.45,
        )

    async def test_a_failed_job_keeps_its_error(self, engine, owner):
        repo = PgJobRepository(engine)
        job = await repo.add(queued_job(owner))
        error = JobError(code=ErrorCode.ANALYSIS_TIMEOUT, message="slow", retryable=True)
        await repo.save(advance(job, state=JobState.FAILED, error=error, now=NOW))
        stored = await repo.get(job.id)
        assert (stored.state, stored.error) == (JobState.FAILED, error)

    async def test_a_finished_job_is_never_overwritten(self, engine, owner):
        repo = PgJobRepository(engine)
        job = await repo.add(queued_job(owner))
        error = JobError(code=ErrorCode.AI_FAILURE, message="x")
        await repo.save(advance(job, state=JobState.FAILED, error=error, now=NOW))
        await repo.save(job)  # a late writer holding the queued snapshot
        assert (await repo.get(job.id)).state == JobState.FAILED

    async def test_list_unfinished_returns_queued_and_processing_only(self, engine, owner):
        repo = PgJobRepository(engine)
        waiting = await repo.add(queued_job(owner))
        running = await repo.add(queued_job(owner))
        await repo.save(
            advance(running, state=JobState.PROCESSING, stage=JobStage.NORMALIZING, now=NOW)
        )
        failed = await repo.add(queued_job(owner))
        await repo.save(
            advance(
                failed,
                state=JobState.FAILED,
                error=JobError(code=ErrorCode.AI_FAILURE, message="x"),
                now=NOW,
            )
        )
        assert {j.id for j in await repo.list_unfinished()} == {waiting.id, running.id}

    async def test_refund_flag_flips_exactly_once_even_under_concurrency(self, engine, owner):
        repo = PgJobRepository(engine)
        job = await repo.add(queued_job(owner))
        outcomes = await asyncio.gather(*(repo.try_mark_refunded(job.id) for _ in range(10)))
        assert outcomes.count(True) == 1
        assert (await repo.get(job.id)).quota_charged is False

    async def test_saving_never_resurrects_a_flipped_refund_flag(self, engine, owner):
        repo = PgJobRepository(engine)
        job = await repo.add(queued_job(owner))
        await repo.try_mark_refunded(job.id)
        await repo.save(
            advance(job, state=JobState.PROCESSING, stage=JobStage.NORMALIZING, now=NOW)
        )
        assert (await repo.get(job.id)).quota_charged is False


class TestPgChartRepository:
    async def test_round_trip_and_owner_isolation(self, engine, owner):
        repo = PgChartRepository(engine)
        chart = build_chart(queued_job(owner), RESULT, now=NOW)
        await repo.add(chart)
        assert await repo.get(chart.id, owner.id) == chart
        assert await repo.get(chart.id, uuid4()) is None
        assert await repo.get(uuid4(), owner.id) is None

    async def test_rhythm_edits_round_trip_and_refuse_a_stale_version(self, engine, owner):
        repo = PgChartRepository(engine)
        chart = build_chart(queued_job(owner), RESULT, now=NOW)
        await repo.add(chart)
        edits = RhythmEdits(shift_beats=2, tempo_scale=2)

        saved = await repo.replace_rhythm_edits(
            chart.id, owner.id, expected_version=1, edits=edits, now=NOW
        )
        assert saved is not None
        assert (saved.version, saved.is_customized) == (2, True)
        assert (await repo.get(chart.id, owner.id)).rhythm_edits == edits
        stale = await repo.replace_rhythm_edits(
            chart.id, owner.id, expected_version=1, edits=None, now=NOW
        )
        assert stale is None
        stranger = await repo.replace_rhythm_edits(
            chart.id, uuid4(), expected_version=2, edits=None, now=NOW
        )
        assert stranger is None
        reset = await repo.replace_rhythm_edits(
            chart.id, owner.id, expected_version=2, edits=None, now=NOW
        )
        assert (reset.rhythm_edits, reset.is_customized) == (None, False)

    async def test_deleting_the_owner_removes_the_chart(self, engine, owner):
        repo = PgChartRepository(engine)
        chart = build_chart(queued_job(owner), RESULT, now=NOW)
        await repo.add(chart)
        async with engine.begin() as conn:
            await conn.exec_driver_sql("TRUNCATE app.users CASCADE")
        assert await repo.get(chart.id, owner.id) is None


class TestPgAnalysisCache:
    async def test_put_get_round_trip(self, engine):
        cache = PgAnalysisCache(engine)
        assert await cache.get(RESULT.content_hash) is None
        await cache.put(RESULT)
        assert await cache.get(RESULT.content_hash) == RESULT

    async def test_put_twice_keeps_the_first_result(self, engine):
        cache = PgAnalysisCache(engine)
        await cache.put(RESULT)
        await cache.put(RESULT.model_copy(update={"job_id": uuid4()}))
        assert (await cache.get(RESULT.content_hash)).job_id == RESULT.job_id

    async def test_a_result_of_another_model_version_is_stale_and_gets_replaced(self, engine):
        stale = PgAnalysisCache(engine)  # the engine that made RESULT
        await stale.put(RESULT)
        current = PgAnalysisCache(engine, model_version="newer-model")
        assert await current.get(RESULT.content_hash) is None
        fresh = RESULT.model_copy(
            update={"metadata": RESULT.metadata.model_copy(update={"model_version": "newer-model"})}
        )
        await current.put(fresh)
        assert (await current.get(RESULT.content_hash)).metadata.model_version == "newer-model"

    async def test_fingerprints_point_at_a_cached_result(self, engine):
        cache = PgAnalysisCache(engine)
        await cache.put(RESULT)
        assert await cache.fingerprint_to_hash("c" * 64) is None
        await cache.remember_fingerprint("c" * 64, RESULT.content_hash)
        await cache.remember_fingerprint("c" * 64, RESULT.content_hash)  # idempotent
        assert await cache.fingerprint_to_hash("c" * 64) == RESULT.content_hash


class TestPgChartList:
    async def _add(self, repo, owner, n, *, age_s=0, result=RESULT):
        from datetime import timedelta

        job = queued_job(owner)
        chart = build_chart(job, result, now=NOW).model_copy(
            update={"title": f"s{n}", "updated_at": NOW - timedelta(seconds=age_s)}
        )
        await repo.add(chart)
        return chart

    async def test_summaries_carry_the_numbers_read_from_the_jsonb_document(self, engine, owner):
        repo = PgChartRepository(engine)
        blues = AnalysisResult.model_validate_json(
            (FIXTURES_DIR / "blues_f.result.json").read_text(encoding="utf-8")
        )
        chart = await self._add(repo, owner, 1, result=blues)
        (summary,) = await repo.list(owner.id, limit=10, after=None)
        assert (summary.id, summary.title, summary.duration_ms) == (chart.id, "s1", 30150)
        assert (summary.tempo_bpm, summary.key) == (100.0, "F major")
        assert (summary.source_kind, summary.playback_kind) == (SourceKind.FILE, "file")
        assert (summary.version, summary.is_customized, summary.updated_at) == (1, False, NOW)

    async def test_pages_walk_every_chart_once_newest_first_even_with_equal_timestamps(
        self, engine, owner
    ):
        repo = PgChartRepository(engine)
        made = [await self._add(repo, owner, i, age_s=0 if i < 6 else i) for i in range(23)]

        seen, after = [], None
        while True:
            page = await repo.list(owner.id, limit=7, after=after)
            seen += [s.id for s in page]
            if len(page) < 7:
                break
            after = (page[-1].updated_at, page[-1].id)
        assert len(seen) == len(set(seen)) == 23 and set(seen) == {c.id for c in made}
        stamps = [(s.updated_at, s.id) for s in [await _one(repo, owner, i) for i in seen[:3]]]
        assert stamps == sorted(stamps, reverse=True)

    async def test_only_the_owners_charts_are_listed(self, engine, owner):
        repo = PgChartRepository(engine)
        other = await PgUserRepository(engine).add(make_user())
        await self._add(repo, owner, 1)
        await self._add(repo, other, 2)
        assert [s.title for s in await repo.list(owner.id, limit=10, after=None)] == ["s1"]


async def _one(repo, owner, chart_id):
    page = await repo.list(owner.id, limit=100, after=None)
    return next(s for s in page if s.id == chart_id)


class TestPgStructureFillIn:
    """Task 21: the same checks the in-memory repository passes."""

    async def test_fill_in_keeps_version_and_time(self, engine, owner):
        await structure.check_fill_in_keeps_version_and_time(PgChartRepository(engine), owner.id)

    async def test_fill_in_refuses_a_chart_that_moved_on(self, engine, owner):
        await structure.check_fill_in_refuses_a_chart_that_moved_on(
            PgChartRepository(engine), owner.id
        )

    async def test_lists_only_pending_charts(self, engine, owner):
        await structure.check_lists_only_pending_charts(PgChartRepository(engine), owner.id)

    async def test_redetect_can_leave_structure_pending(self, engine, owner):
        await structure.check_redetect_can_leave_structure_pending(
            PgChartRepository(engine), owner.id
        )

    async def test_cache_takes_sections_once(self, engine, owner):
        await structure.check_cache_takes_sections_once(PgAnalysisCache(engine), owner.id)
