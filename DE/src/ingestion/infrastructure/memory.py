"""In-memory adapters for unit tests and the single-process dev server."""

from dataclasses import replace
from datetime import datetime
from uuid import UUID

from src.analysis_contract.models import (
    AnalysisMetadata,
    AnalysisResult,
    Chart,
    EventOverride,
    JobState,
    RhythmAnalysis,
    RhythmEdits,
    SongSection,
    StructureStatus,
)
from src.ingestion.domain.job import Job
from src.ingestion.domain.ports import ChartSummary
from src.rhythm.analyzer import legacy_beat_grid

_FINAL = (JobState.DONE, JobState.FAILED)


def _metadata_with(chart: Chart, **changes) -> AnalysisMetadata:
    """The chart's metadata with ``changes``, validated again (sections vs. structure)."""
    return AnalysisMetadata.model_validate({**chart.metadata.model_dump(), **changes})


def _summary(chart: Chart) -> ChartSummary:
    meta = chart.metadata
    tempo_bpm = (
        None
        if meta.rhythm is not None and meta.rhythm.status == "unknown"
        else meta.beat_grid.tempo_bpm
    )
    return ChartSummary(
        id=chart.id,
        title=chart.title,
        artist=chart.artist,
        source_kind=chart.source.kind,
        playback_kind=chart.source.playback.kind,
        duration_ms=meta.duration_ms,
        tempo_bpm=tempo_bpm,
        key=f"{meta.key.tonic.value} {meta.key.mode}",
        is_customized=chart.is_customized,
        version=chart.version,
        updated_at=chart.updated_at,
    )


class InMemoryJobRepository:
    def __init__(self) -> None:
        self._jobs: dict[UUID, Job] = {}

    async def add(self, job: Job) -> Job:
        self._jobs[job.id] = job
        return job

    async def get(self, job_id: UUID) -> Job | None:
        return self._jobs.get(job_id)

    async def save(self, job: Job) -> None:
        current = self._jobs.get(job.id)
        if current is not None and current.state in _FINAL:
            return
        self._jobs[job.id] = job

    async def list_unfinished(self) -> list[Job]:
        return [j for j in self._jobs.values() if j.state not in _FINAL]

    async def try_mark_refunded(self, job_id: UUID) -> bool:
        job = self._jobs.get(job_id)
        if job is None or not job.quota_charged:
            return False
        self._jobs[job_id] = replace(job, quota_charged=False)
        return True


class InMemoryChartRepository:
    def __init__(self) -> None:
        self._charts: dict[UUID, Chart] = {}

    async def add(self, chart: Chart) -> None:
        self._charts[chart.id] = chart

    async def get(self, chart_id: UUID, owner_id: UUID) -> Chart | None:
        chart = self._charts.get(chart_id)
        return chart if chart is not None and chart.owner_id == owner_id else None

    async def replace_overrides(
        self,
        chart_id: UUID,
        owner_id: UUID,
        *,
        expected_version: int,
        overrides: tuple[EventOverride, ...],
        now: datetime,
    ) -> Chart | None:
        chart = await self.get(chart_id, owner_id)
        if chart is None or chart.version != expected_version:
            return None
        updated = chart.model_copy(
            update={
                "overrides": overrides,
                "is_customized": bool(overrides) or chart.rhythm_edits is not None,
                "version": chart.version + 1,
                "updated_at": now,
            }
        )
        self._charts[chart_id] = updated
        return updated

    async def replace_rhythm_edits(
        self,
        chart_id: UUID,
        owner_id: UUID,
        *,
        expected_version: int,
        edits: RhythmEdits | None,
        now: datetime,
    ) -> Chart | None:
        chart = await self.get(chart_id, owner_id)
        if chart is None or chart.version != expected_version:
            return None
        updated = chart.model_copy(
            update={
                "rhythm_edits": edits,
                "is_customized": bool(chart.overrides) or edits is not None,
                "version": chart.version + 1,
                "updated_at": now,
            }
        )
        self._charts[chart_id] = updated
        return updated

    async def replace_analysis_rhythm(
        self,
        chart_id: UUID,
        owner_id: UUID,
        *,
        rhythm: RhythmAnalysis,
        sections: tuple[SongSection, ...],
        structure: StructureStatus,
        model_version: str,
        now: datetime,
    ) -> Chart | None:
        chart = await self.get(chart_id, owner_id)
        if chart is None:
            return None
        grid = legacy_beat_grid(rhythm) or chart.metadata.beat_grid
        metadata = _metadata_with(
            chart,
            beat_grid=grid,
            rhythm=rhythm,
            sections=sections,
            structure=structure,
            model_version=model_version,
        )
        updated = chart.model_copy(
            update={
                "metadata": metadata,
                "version": chart.version + 1,
                "updated_at": now,
            }
        )
        self._charts[chart_id] = updated
        return updated

    async def replace_analysis_sections(
        self,
        chart_id: UUID,
        owner_id: UUID,
        *,
        sections: tuple[SongSection, ...],
        status: StructureStatus,
        for_rhythm: RhythmAnalysis | None,
    ) -> Chart | None:
        chart = await self.get(chart_id, owner_id)
        if (
            chart is None
            or chart.metadata.structure != "pending"
            or chart.metadata.rhythm != for_rhythm
        ):
            return None
        metadata = _metadata_with(chart, sections=sections, structure=status)
        updated = chart.model_copy(update={"metadata": metadata})
        self._charts[chart_id] = updated
        return updated

    async def list_structure_pending(self) -> tuple[tuple[UUID, UUID], ...]:
        return tuple(
            (c.id, c.owner_id) for c in self._charts.values() if c.metadata.structure == "pending"
        )

    async def list(
        self, owner_id: UUID, *, limit: int, after: tuple[datetime, UUID] | None
    ) -> list[ChartSummary]:
        mine = sorted(
            (c for c in self._charts.values() if c.owner_id == owner_id),
            key=lambda c: (c.updated_at, c.id),
            reverse=True,
        )
        if after is not None:
            mine = [c for c in mine if (c.updated_at, c.id) < after]
        return [_summary(c) for c in mine[:limit]]


class InMemoryAnalysisCache:
    def __init__(self, model_version: str | None = None) -> None:
        self._model_version = model_version  # only results of this version are served
        self._results: dict[str, AnalysisResult] = {}
        self._fingerprints: dict[str, str] = {}

    async def get(self, content_hash: str) -> AnalysisResult | None:
        result = self._results.get(content_hash)
        if result and self._model_version and result.metadata.model_version != self._model_version:
            return None  # made by an older engine: analyse again
        return result

    async def put(self, result: AnalysisResult) -> None:
        self._results[result.content_hash] = result

    async def replace_sections(
        self, content_hash: str, sections: tuple[SongSection, ...], status: StructureStatus
    ) -> None:
        result = self._results.get(content_hash)
        if result is None or result.metadata.structure != "pending":
            return
        metadata = AnalysisMetadata.model_validate(
            {**result.metadata.model_dump(), "sections": sections, "structure": status}
        )
        self._results[content_hash] = result.model_copy(update={"metadata": metadata})

    async def fingerprint_to_hash(self, fingerprint: str) -> str | None:
        return self._fingerprints.get(fingerprint)

    async def remember_fingerprint(self, fingerprint: str, content_hash: str) -> None:
        self._fingerprints[fingerprint] = content_hash
