"""Task 21: song sections detected in a background stage after the chart opens."""

import asyncio
import threading
import time
from uuid import uuid4

from src.ingestion.application.structure_stage import InProcessStructureRunner, StructureStage
from src.ingestion.infrastructure.memory import InMemoryAnalysisCache, InMemoryChartRepository
from src.rhythm.meter import unknown_rhythm
from tests.unit.ingestion.test_chart_repository_overrides import chart
from tests.unit.ingestion.test_structure_repository import SECTIONS, pending, pending_result


class FakeAnalyzer:
    """Stands in for StructureAnalyzer (All-In-One); records what it was given."""

    def __init__(self, sections=SECTIONS, *, error=None, sleep_s=0.0):
        self.sections, self.error, self.sleep_s = sections, error, sleep_s
        self.calls: list[tuple[str, int]] = []
        self.running = 0
        self.most_at_once = 0
        self._lock = threading.Lock()

    def analyze(self, audio_path, rhythm, duration_ms):
        with self._lock:
            self.running += 1
            self.most_at_once = max(self.most_at_once, self.running)
        try:
            self.calls.append((str(audio_path), duration_ms))
            time.sleep(self.sleep_s)
            if self.error:
                raise self.error
            return self.sections
        finally:
            with self._lock:
                self.running -= 1


async def setup(tmp_path, analyzer, *, wav=True, timeout_s=5.0):
    owner, charts, cache = uuid4(), InMemoryChartRepository(), InMemoryAnalysisCache()
    c = pending(chart(owner))
    await charts.add(c)
    await cache.put(pending_result(c))
    if wav:
        audio = tmp_path / "audio"
        audio.mkdir(exist_ok=True)
        (audio / f"{c.source.content_hash}.wav").write_bytes(b"wav")
    stage = StructureStage(analyzer, charts, cache, tmp_path, timeout_s=timeout_s)
    return stage, charts, cache, c


async def structure_of(charts, c):
    meta = (await charts.get(c.id, c.owner_id)).metadata
    return meta.structure, meta.sections


async def test_pending_chart_gets_sections_and_done(tmp_path):
    analyzer = FakeAnalyzer()
    stage, charts, cache, c = await setup(tmp_path, analyzer)
    await stage.run(c.id, c.owner_id)
    assert await structure_of(charts, c) == ("done", SECTIONS)
    assert analyzer.calls == [
        (str(tmp_path / "audio" / f"{c.source.content_hash}.wav"), c.metadata.duration_ms)
    ]
    cached = await cache.get(c.source.content_hash)
    assert (cached.metadata.structure, cached.metadata.sections) == ("done", SECTIONS)


async def test_sections_fill_in_does_not_bump_version(tmp_path):
    stage, charts, _, c = await setup(tmp_path, FakeAnalyzer())
    await stage.run(c.id, c.owner_id)
    stored = await charts.get(c.id, c.owner_id)
    assert (stored.version, stored.updated_at) == (c.version, c.updated_at)


async def test_stage_failure_marks_unavailable(tmp_path):
    stage, charts, cache, c = await setup(tmp_path, FakeAnalyzer(error=RuntimeError("boom")))
    await stage.run(c.id, c.owner_id)  # never raises
    assert await structure_of(charts, c) == ("unavailable", ())
    assert (await cache.get(c.source.content_hash)).metadata.structure == "unavailable"


async def test_no_sections_found_marks_unavailable(tmp_path):
    stage, charts, _, c = await setup(tmp_path, FakeAnalyzer(sections=()))
    await stage.run(c.id, c.owner_id)
    assert await structure_of(charts, c) == ("unavailable", ())


async def test_stage_timeout_marks_unavailable(tmp_path):
    stage, charts, _, c = await setup(tmp_path, FakeAnalyzer(sleep_s=0.5), timeout_s=0.05)
    await stage.run(c.id, c.owner_id)
    assert await structure_of(charts, c) == ("unavailable", ())


async def test_missing_wav_marks_unavailable_without_running_the_model(tmp_path):
    analyzer = FakeAnalyzer()
    stage, charts, _, c = await setup(tmp_path, analyzer, wav=False)
    await stage.run(c.id, c.owner_id)
    assert await structure_of(charts, c) == ("unavailable", ())
    assert analyzer.calls == []


async def test_unknown_rhythm_marks_unavailable_without_running_the_model(tmp_path):
    analyzer = FakeAnalyzer()
    stage, charts, _, c = await setup(tmp_path, analyzer)
    unknown = unknown_rhythm(c.metadata.rhythm.detector)
    await charts.add(
        c.model_copy(update={"metadata": c.metadata.model_copy(update={"rhythm": unknown})})
    )
    await stage.run(c.id, c.owner_id)
    assert await structure_of(charts, c) == ("unavailable", ())
    assert analyzer.calls == []


async def test_a_chart_that_moved_on_keeps_its_new_state(tmp_path):
    """The person re-detected the rhythm while the stage ran: old sections are dropped."""
    analyzer = FakeAnalyzer(sleep_s=0.2)
    stage, charts, _, c = await setup(tmp_path, analyzer)
    task = asyncio.create_task(stage.run(c.id, c.owner_id))
    await asyncio.sleep(0.05)
    changed = c.metadata.rhythm.model_copy(update={"meter_confidence": 0.1})
    await charts.add(
        c.model_copy(update={"metadata": c.metadata.model_copy(update={"rhythm": changed})})
    )
    await task
    assert await structure_of(charts, c) == ("pending", ())


async def test_a_chart_gone_meanwhile_is_ignored(tmp_path):
    stage, _, _, c = await setup(tmp_path, FakeAnalyzer())
    await stage.run(uuid4(), c.owner_id)  # nothing to do, nothing raised


async def test_only_one_stage_runs_at_a_time(tmp_path):
    analyzer = FakeAnalyzer(sleep_s=0.1)
    stage, charts, _, c = await setup(tmp_path, analyzer)
    other = pending(chart(c.owner_id))
    await charts.add(other)
    (tmp_path / "audio" / f"{other.source.content_hash}.wav").write_bytes(b"wav")
    await asyncio.gather(stage.run(c.id, c.owner_id), stage.run(other.id, other.owner_id))
    assert analyzer.most_at_once == 1
    assert len(analyzer.calls) == 2


async def test_in_process_runner_runs_the_stage_in_the_background(tmp_path):
    stage, charts, _, c = await setup(tmp_path, FakeAnalyzer())
    runner = InProcessStructureRunner(stage)
    await runner.schedule(c.id, c.owner_id)
    await runner.drain()
    assert await structure_of(charts, c) == ("done", SECTIONS)


async def test_orphaned_pending_rescheduled_or_unavailable(tmp_path):
    stage, charts, _, kept = await setup(tmp_path, FakeAnalyzer())
    lost = pending(chart(kept.owner_id))
    gone = lost.source.model_copy(update={"content_hash": "f" * 64})  # its WAV was deleted
    lost = lost.model_copy(update={"source": gone})
    await charts.add(lost)
    runner = InProcessStructureRunner(stage)
    assert await stage.recover(runner) == 1
    await runner.drain()
    assert await structure_of(charts, kept) == ("done", SECTIONS)
    assert await structure_of(charts, lost) == ("unavailable", ())


async def test_closing_the_runner_stops_waiting_and_leaves_the_chart_pending(tmp_path):
    """Shutdown must not wait minutes for All-In-One; start-up recovery picks the chart up."""
    stage, charts, _, c = await setup(tmp_path, FakeAnalyzer(sleep_s=0.3))
    runner = InProcessStructureRunner(stage)
    await runner.schedule(c.id, c.owner_id)
    await asyncio.sleep(0.05)
    await runner.close()
    assert runner.pending == 0
    assert await structure_of(charts, c) == ("pending", ())
