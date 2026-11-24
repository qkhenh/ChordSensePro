"""Task 21: the executor stores a chart with pending sections and schedules the stage."""

from dataclasses import dataclass, field
from uuid import UUID

from src.analysis_contract.models import SourceKind
from src.ingestion.infrastructure.mock_engine import MockAnalysisEngine
from tests.support.ingestion import make_world

URL = "https://cdn.example.com/a/song.mp3"


class NoSectionsEngine(MockAnalysisEngine):
    """A detected rhythm and no sections yet, like the real model service gives."""

    async def analyze(self, request, on_progress):
        result = await super().analyze(request, on_progress)
        meta = result.metadata.model_copy(update={"sections": (), "structure": "unavailable"})
        return result.model_copy(update={"metadata": meta})


@dataclass
class RecordingScheduler:
    scheduled: list[tuple[UUID, UUID]] = field(default_factory=list)

    async def schedule(self, chart_id: UUID, owner_id: UUID) -> None:
        self.scheduled.append((chart_id, owner_id))


async def run(world, **submit):
    job = await world.submit(**submit)
    await world.executor.run(job.id)
    done = await world.jobs.get(job.id)
    return await world.charts.get(done.result_chart_id, world.user.id), done


async def test_a_detected_rhythm_leaves_sections_pending_and_schedules_the_stage(tmp_path):
    scheduler = RecordingScheduler()
    world = make_world(tmp_path, engine=NoSectionsEngine(), structure=scheduler)
    chart, done = await run(world)
    assert (chart.metadata.structure, chart.metadata.sections) == ("pending", ())
    assert scheduler.scheduled == [(chart.id, world.user.id)]
    assert (await world.cache.get(done.content_hash)).metadata.structure == "pending"


async def test_without_a_structure_stage_sections_are_unavailable(tmp_path):
    world = make_world(tmp_path, engine=NoSectionsEngine())
    chart, _ = await run(world)
    assert chart.metadata.structure == "unavailable"


async def test_a_result_that_already_has_sections_schedules_nothing(tmp_path):
    scheduler = RecordingScheduler()
    world = make_world(tmp_path, structure=scheduler)  # fixture results carry sections
    chart, _ = await run(world)
    assert chart.metadata.structure == "done" and chart.metadata.sections
    assert scheduler.scheduled == []


async def test_a_linked_song_keeps_no_wav_so_sections_are_unavailable(tmp_path):
    scheduler = RecordingScheduler()
    world = make_world(tmp_path, engine=NoSectionsEngine(), structure=scheduler)
    chart, _ = await run(world, kind=SourceKind.URL, url=URL, name="Song")
    assert chart.source.playback.kind != "file"
    assert chart.metadata.structure == "unavailable"
    assert scheduler.scheduled == []


async def test_cache_hit_with_done_copies_sections(tmp_path):
    scheduler = RecordingScheduler()
    world = make_world(tmp_path, engine=NoSectionsEngine(), structure=scheduler)
    _, done = await run(world)
    meta = (await world.cache.get(done.content_hash)).metadata
    await world.cache.replace_sections(done.content_hash, _sections(meta), "done")
    scheduler.scheduled.clear()

    again, _ = await run(world)
    assert again.metadata.structure == "done" and again.metadata.sections
    assert scheduler.scheduled == []


async def test_cache_hit_with_pending_schedules_stage(tmp_path):
    scheduler = RecordingScheduler()
    world = make_world(tmp_path, engine=NoSectionsEngine(), structure=scheduler)
    await run(world)  # the stage never ran: the cache still says pending
    again, _ = await run(world)
    assert again.metadata.structure == "pending"
    assert scheduler.scheduled[-1] == (again.id, world.user.id)


def _sections(meta):
    from src.analysis_contract.models import SectionLabel, SongSection

    return (SongSection(start_ms=0, end_ms=min(2000, meta.duration_ms), label=SectionLabel.INTRO),)
