"""Song sections in a background stage after the chart opens (Task 21).

All-In-One needs minutes of CPU per song, more than the job deadline leaves after the chord
model, so a chart is stored with ``structure="pending"`` and this stage fills the sections in
later. It never bumps the chart's ``version``: an AI-layer fill-in must not make a person's
in-flight edit conflict.
"""

import asyncio
from pathlib import Path
from typing import Protocol
from uuid import UUID

import structlog

from src.analysis_contract.models import RhythmAnalysis, SongSection, StructureStatus
from src.ingestion.domain.ports import AnalysisCache, ChartRepository

log = structlog.get_logger("ingestion.structure")

DEFAULT_TIMEOUT_S = 600.0


class SectionsAnalyzer(Protocol):
    """What the stage needs of ``src.rhythm.analyzer.StructureAnalyzer``."""

    def analyze(
        self, audio_path: str | Path, rhythm: RhythmAnalysis, duration_ms: int
    ) -> tuple[SongSection, ...]: ...


class StructureScheduler(Protocol):
    async def schedule(self, chart_id: UUID, owner_id: UUID) -> None: ...


class StructureRunner(StructureScheduler, Protocol):
    """A scheduler that also owns the stage (start-up recovery) and its own shutdown."""

    stage: "StructureStage"

    async def drain(self) -> None:
        """Wait for every scheduled stage (tests)."""
        ...

    async def close(self) -> None:
        """Stop waiting at shutdown; unfinished charts stay pending for the next start-up."""
        ...


class StructureStage:
    def __init__(
        self,
        analyzer: SectionsAnalyzer,
        charts: ChartRepository,
        cache: AnalysisCache,
        data_dir: Path,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        self._analyzer = analyzer
        self._charts = charts
        self._cache = cache
        self._data_dir = data_dir
        self._timeout_s = timeout_s
        self._one_at_a_time = asyncio.Semaphore(1)  # one CPU-heavy model run per process

    def audio_path(self, content_hash: str) -> Path:
        return self._data_dir / "audio" / f"{content_hash}.wav"

    async def run(self, chart_id: UUID, owner_id: UUID) -> None:
        """Detect and store the sections of one pending chart. Never raises: any failure,
        a timeout, a missing WAV or an unknown rhythm ends in ``unavailable``."""
        try:
            chart = await self._charts.get(chart_id, owner_id)
            if chart is None or chart.metadata.structure != "pending":
                return
            rhythm = chart.metadata.rhythm
            path = self.audio_path(chart.source.content_hash)
            sections: tuple[SongSection, ...] = ()
            if rhythm is not None and rhythm.status == "detected" and path.is_file():
                sections = await self._detect(path, rhythm, chart.metadata.duration_ms)
            status: StructureStatus = "done" if sections else "unavailable"
            saved = await self._charts.replace_analysis_sections(
                chart_id, owner_id, sections=sections, status=status, for_rhythm=rhythm
            )
            if saved is not None:
                await self._cache.replace_sections(chart.source.content_hash, sections, status)
            log.info("structure_stage_done", chart_id=str(chart_id), status=status)
        except Exception:
            log.exception("structure_stage_failed", chart_id=str(chart_id))

    async def _detect(
        self, path: Path, rhythm: RhythmAnalysis, duration_ms: int
    ) -> tuple[SongSection, ...]:
        async with self._one_at_a_time:
            try:
                return await asyncio.wait_for(
                    asyncio.to_thread(self._analyzer.analyze, path, rhythm, duration_ms),
                    timeout=self._timeout_s,
                )
            except TimeoutError:
                # The worker thread cannot be stopped; it finishes on its own and is ignored.
                log.warning("structure_stage_timeout", path=str(path), timeout_s=self._timeout_s)
            except Exception:
                log.warning("structure_stage_model_failed", path=str(path), exc_info=True)
        return ()

    async def recover(self, scheduler: StructureScheduler) -> int:
        """At start-up: schedule again every chart left ``pending`` by a stage that died,
        or mark it ``unavailable`` when its WAV is gone. Returns how many were scheduled."""
        scheduled = 0
        for chart_id, owner_id in await self._charts.list_structure_pending():
            chart = await self._charts.get(chart_id, owner_id)
            if chart is None:
                continue
            if self.audio_path(chart.source.content_hash).is_file():
                await scheduler.schedule(chart_id, owner_id)
                scheduled += 1
            else:
                await self._charts.replace_analysis_sections(
                    chart_id,
                    owner_id,
                    sections=(),
                    status="unavailable",
                    for_rhythm=chart.metadata.rhythm,
                )
        return scheduled


class InProcessStructureRunner:
    """Runs the stage as background tasks of the API process (dev, tests, single process)."""

    def __init__(self, stage: StructureStage) -> None:
        self.stage = stage
        self._tasks: set[asyncio.Task] = set()

    async def schedule(self, chart_id: UUID, owner_id: UUID) -> None:
        # The loop keeps only weak references to tasks: hold them until they finish.
        task = asyncio.create_task(self.stage.run(chart_id, owner_id))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    @property
    def pending(self) -> int:
        return len(self._tasks)

    async def drain(self) -> None:
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def close(self) -> None:
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
