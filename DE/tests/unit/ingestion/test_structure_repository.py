"""Task 21: the repository and cache side of sections that arrive after the chart opens.

The ``check_*`` coroutines take any ChartRepository / AnalysisCache, so the PostgreSQL
integration tests run the very same checks.
"""

from datetime import UTC, datetime
from uuid import uuid4

from src.analysis_contract.models import (
    AnalysisResult,
    Chart,
    RhythmAnalysis,
    SectionLabel,
    SongSection,
)
from src.ingestion.infrastructure.memory import InMemoryAnalysisCache, InMemoryChartRepository
from tests.unit.ingestion.test_chart_repository_overrides import chart

LATER = datetime(2026, 11, 25, 9, 0, tzinfo=UTC)
SECTIONS = (
    SongSection(start_ms=0, end_ms=2000, label=SectionLabel.INTRO),
    SongSection(start_ms=2000, end_ms=6000, label=SectionLabel.VERSE, number=1),
)


def pending(c: Chart) -> Chart:
    meta = c.metadata.model_copy(update={"sections": (), "structure": "pending"})
    return c.model_copy(update={"metadata": meta})


def pending_result(c: Chart) -> AnalysisResult:
    from src.ingestion.infrastructure.mock_engine import FIXTURES_DIR

    result = AnalysisResult.model_validate_json(
        (FIXTURES_DIR / "ii_v_i_c.result.json").read_text(encoding="utf-8")
    )
    meta = result.metadata.model_copy(update={"sections": (), "structure": "pending"})
    return result.model_copy(update={"metadata": meta, "content_hash": c.source.content_hash})


def other_rhythm(rhythm: RhythmAnalysis) -> RhythmAnalysis:
    return rhythm.model_copy(update={"meter_confidence": rhythm.meter_confidence / 2})


async def check_fill_in_keeps_version_and_time(repo, owner) -> None:
    c = pending(chart(owner))
    await repo.add(c)
    saved = await repo.replace_analysis_sections(
        c.id, owner, sections=SECTIONS, status="done", for_rhythm=c.metadata.rhythm
    )
    assert saved is not None
    assert (saved.metadata.structure, saved.metadata.sections) == ("done", SECTIONS)
    assert (saved.version, saved.updated_at) == (c.version, c.updated_at)
    stored = await repo.get(c.id, owner)
    assert stored.metadata.sections == SECTIONS


async def check_fill_in_refuses_a_chart_that_moved_on(repo, owner) -> None:
    c = pending(chart(owner))
    await repo.add(c)
    stale = other_rhythm(c.metadata.rhythm)
    assert (
        await repo.replace_analysis_sections(
            c.id, owner, sections=SECTIONS, status="done", for_rhythm=stale
        )
        is None
    )
    done = await repo.replace_analysis_sections(
        c.id, owner, sections=(), status="unavailable", for_rhythm=c.metadata.rhythm
    )
    assert done is not None and done.metadata.structure == "unavailable"
    again = await repo.replace_analysis_sections(
        c.id, owner, sections=SECTIONS, status="done", for_rhythm=c.metadata.rhythm
    )
    assert again is None  # only a pending chart takes a fill-in
    assert (await repo.get(c.id, owner)).metadata.structure == "unavailable"


async def check_lists_only_pending_charts(repo, owner) -> None:
    waiting, finished = pending(chart(owner)), chart(owner)
    await repo.add(waiting)
    await repo.add(finished)
    found = await repo.list_structure_pending()
    assert (waiting.id, owner) in found
    assert (finished.id, owner) not in found


async def check_redetect_can_leave_structure_pending(repo, owner) -> None:
    c = chart(owner)
    await repo.add(c)
    saved = await repo.replace_analysis_rhythm(
        c.id,
        owner,
        rhythm=other_rhythm(c.metadata.rhythm),
        sections=(),
        structure="pending",
        model_version="m2",
        now=LATER,
    )
    assert (saved.metadata.structure, saved.metadata.sections) == ("pending", ())
    assert saved.version == c.version + 1


async def check_cache_takes_sections_once(cache, owner) -> None:
    result = pending_result(chart(owner))
    await cache.put(result)
    await cache.replace_sections(result.content_hash, SECTIONS, "done")
    cached = await cache.get(result.content_hash)
    assert (cached.metadata.structure, cached.metadata.sections) == ("done", SECTIONS)
    await cache.replace_sections(result.content_hash, (), "unavailable")
    assert (await cache.get(result.content_hash)).metadata.structure == "done"


async def test_fill_in_keeps_version_and_time():
    await check_fill_in_keeps_version_and_time(InMemoryChartRepository(), uuid4())


async def test_fill_in_refuses_a_chart_that_moved_on():
    await check_fill_in_refuses_a_chart_that_moved_on(InMemoryChartRepository(), uuid4())


async def test_fill_in_is_none_for_a_stranger():
    owner, repo = uuid4(), InMemoryChartRepository()
    c = pending(chart(owner))
    await repo.add(c)
    assert (
        await repo.replace_analysis_sections(
            c.id, uuid4(), sections=SECTIONS, status="done", for_rhythm=c.metadata.rhythm
        )
        is None
    )


async def test_lists_only_pending_charts():
    await check_lists_only_pending_charts(InMemoryChartRepository(), uuid4())


async def test_redetect_can_leave_structure_pending():
    await check_redetect_can_leave_structure_pending(InMemoryChartRepository(), uuid4())


async def test_cache_takes_sections_once():
    await check_cache_takes_sections_once(InMemoryAnalysisCache(), uuid4())
