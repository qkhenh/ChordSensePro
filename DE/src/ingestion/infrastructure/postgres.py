"""PostgreSQL adapters (SQLAlchemy Core, asyncpg) for the ingestion ports."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import Float, Integer, cast, func, null, or_, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine

from src.analysis_contract.legacy import upgrade_chart_row, upgrade_result
from src.analysis_contract.models import (
    AnalysisMetadata,
    AnalysisResult,
    Chart,
    EventOverride,
    JobError,
    JobStage,
    JobState,
    RhythmAnalysis,
    RhythmEdits,
    SongSection,
    SourceKind,
    StructureStatus,
)
from src.ingestion.domain.job import Job
from src.ingestion.domain.ports import ChartSummary
from src.persistence.tables import analyses, charts, jobs, source_fingerprints
from src.rhythm.analyzer import legacy_beat_grid

_FINAL = (JobState.DONE.value, JobState.FAILED.value)
_UNFINISHED = (JobState.QUEUED.value, JobState.PROCESSING.value)


def _job_from_row(row) -> Job:
    return Job(
        id=row.id,
        owner_id=row.owner_id,
        source_kind=SourceKind(row.source_kind),
        title=row.title,
        created_at=row.created_at,
        updated_at=row.updated_at,
        source_url=row.source_url,
        input_path=row.input_path,
        fingerprint=row.fingerprint,
        content_hash=row.content_hash,
        state=JobState(row.state),
        stage=JobStage(row.stage) if row.stage else None,
        progress=round(float(row.progress), 4),  # REAL column: drop float32 noise
        error=JobError.model_validate(row.error) if row.error else None,
        result_chart_id=row.result_chart_id,
        quota_charged=row.quota_charged,
        charged_on=row.charged_on,
    )


class PgJobRepository:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def add(self, job: Job) -> Job:
        stmt = insert(jobs).values(
            id=job.id,
            owner_id=job.owner_id,
            source_kind=job.source_kind.value,
            source_url=job.source_url,
            title=job.title,
            input_path=job.input_path,
            fingerprint=job.fingerprint,
            content_hash=job.content_hash,
            state=job.state.value,
            stage=job.stage.value if job.stage else None,
            progress=job.progress,
            error=null() if job.error is None else job.error.model_dump(mode="json"),
            result_chart_id=job.result_chart_id,
            quota_charged=job.quota_charged,
            charged_on=job.charged_on,
            created_at=job.created_at,
            updated_at=job.updated_at,
            finished_at=job.updated_at if job.state.value in _FINAL else None,
        )
        async with self._engine.begin() as conn:
            await conn.execute(stmt)
        return job

    async def get(self, job_id: UUID) -> Job | None:
        async with self._engine.connect() as conn:
            row = (await conn.execute(select(jobs).where(jobs.c.id == job_id))).first()
        return _job_from_row(row) if row else None

    async def save(self, job: Job) -> None:
        # quota_charged is deliberately not written: only try_mark_refunded may flip it.
        stmt = (
            update(jobs)
            .where(jobs.c.id == job.id, jobs.c.state.not_in(_FINAL))
            .values(
                state=job.state.value,
                stage=job.stage.value if job.stage else None,
                progress=job.progress,
                error=null() if job.error is None else job.error.model_dump(mode="json"),
                result_chart_id=job.result_chart_id,
                content_hash=job.content_hash,
                input_path=job.input_path,
                updated_at=job.updated_at,
                finished_at=job.updated_at if job.state.value in _FINAL else None,
            )
        )
        async with self._engine.begin() as conn:
            await conn.execute(stmt)

    async def list_unfinished(self) -> list[Job]:
        stmt = select(jobs).where(jobs.c.state.in_(_UNFINISHED)).order_by(jobs.c.created_at)
        async with self._engine.connect() as conn:
            return [_job_from_row(row) for row in await conn.execute(stmt)]

    async def try_mark_refunded(self, job_id: UUID) -> bool:
        stmt = (
            update(jobs)
            .where(jobs.c.id == job_id, jobs.c.quota_charged)
            .values(quota_charged=False)
            .returning(jobs.c.id)
        )
        async with self._engine.begin() as conn:
            return (await conn.execute(stmt)).first() is not None


def _rhythm_json(edits: RhythmEdits | None):
    """JSON for the column; SQL NULL (not JSON null) when the person has no edits."""
    return null() if edits is None else edits.model_dump(mode="json")


class PgChartRepository:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def add(self, chart: Chart) -> None:
        stmt = insert(charts).values(
            id=chart.id,
            owner_id=chart.owner_id,
            title=chart.title,
            artist=chart.artist,
            source=chart.source.model_dump(mode="json"),
            metadata=chart.metadata.model_dump(mode="json"),
            ai_events=[e.model_dump(mode="json") for e in chart.ai_events],
            overrides=[o.model_dump(mode="json") for o in chart.overrides],
            rhythm_edits=_rhythm_json(chart.rhythm_edits),
            is_customized=chart.is_customized,
            forked_from=chart.forked_from,
            content_hash=chart.source.content_hash,
            version=chart.version,
            created_at=chart.created_at,
            updated_at=chart.updated_at,
        )
        async with self._engine.begin() as conn:
            await conn.execute(stmt)

    async def list(
        self, owner_id: UUID, *, limit: int, after: tuple[datetime, UUID] | None
    ) -> list[ChartSummary]:
        c = charts.c
        stmt = (
            select(
                c.id,
                c.title,
                c.artist,
                c.source["kind"].astext.label("source_kind"),
                c.source["playback"]["kind"].astext.label("playback_kind"),
                cast(c.metadata["duration_ms"].astext, Integer).label("duration_ms"),
                cast(c.metadata["beat_grid"]["tempo_bpm"].astext, Float).label("tempo_bpm"),
                c.metadata["rhythm"]["status"].astext.label("rhythm_status"),
                (c.metadata["key"]["tonic"].astext + " " + c.metadata["key"]["mode"].astext).label(
                    "key"
                ),
                c.is_customized,
                c.version,
                c.updated_at,
            )
            .where(c.owner_id == owner_id)
            .order_by(c.updated_at.desc(), c.id.desc())
            .limit(limit)
        )
        if after is not None:
            stmt = stmt.where(tuple_(c.updated_at, c.id) < tuple_(*after))
        async with self._engine.connect() as conn:
            rows = (await conn.execute(stmt)).all()
        return [
            ChartSummary(
                id=r.id,
                title=r.title,
                artist=r.artist,
                source_kind=SourceKind(r.source_kind),
                playback_kind=r.playback_kind,
                duration_ms=r.duration_ms,
                tempo_bpm=None if r.rhythm_status == "unknown" else r.tempo_bpm,
                key=r.key,
                is_customized=r.is_customized,
                version=r.version,
                updated_at=r.updated_at,
            )
            for r in rows
        ]

    async def replace_overrides(
        self,
        chart_id: UUID,
        owner_id: UUID,
        *,
        expected_version: int,
        overrides: tuple[EventOverride, ...],
        now: datetime,
    ) -> Chart | None:
        c = charts.c
        stmt = (
            update(charts)
            .where(c.id == chart_id, c.owner_id == owner_id, c.version == expected_version)
            .values(
                overrides=[o.model_dump(mode="json") for o in overrides],
                is_customized=or_(bool(overrides), c.rhythm_edits.isnot(None)),
                version=expected_version + 1,
                updated_at=now,
            )
            .returning(c.id)
        )
        async with self._engine.begin() as conn:
            swapped = (await conn.execute(stmt)).first()
        return await self.get(chart_id, owner_id) if swapped else None

    async def replace_rhythm_edits(
        self,
        chart_id: UUID,
        owner_id: UUID,
        *,
        expected_version: int,
        edits: RhythmEdits | None,
        now: datetime,
    ) -> Chart | None:
        c = charts.c
        stmt = (
            update(charts)
            .where(c.id == chart_id, c.owner_id == owner_id, c.version == expected_version)
            .values(
                rhythm_edits=_rhythm_json(edits),
                is_customized=or_(func.jsonb_array_length(c.overrides) > 0, edits is not None),
                version=expected_version + 1,
                updated_at=now,
            )
            .returning(c.id)
        )
        async with self._engine.begin() as conn:
            swapped = (await conn.execute(stmt)).first()
        return await self.get(chart_id, owner_id) if swapped else None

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
        current = await self.get(chart_id, owner_id)
        if current is None:
            return None
        grid = legacy_beat_grid(rhythm) or current.metadata.beat_grid
        metadata = AnalysisMetadata.model_validate(
            {
                **current.metadata.model_dump(),
                "beat_grid": grid,
                "rhythm": rhythm,
                "sections": sections,
                "structure": structure,
                "model_version": model_version,
            }
        )
        c = charts.c
        stmt = (
            update(charts)
            .where(c.id == chart_id, c.owner_id == owner_id)
            .values(
                metadata=metadata.model_dump(mode="json"),
                version=c.version + 1,
                updated_at=now,
            )
            .returning(c.id)
        )
        async with self._engine.begin() as conn:
            swapped = (await conn.execute(stmt)).first()
        return await self.get(chart_id, owner_id) if swapped else None

    async def replace_analysis_sections(
        self,
        chart_id: UUID,
        owner_id: UUID,
        *,
        sections: tuple[SongSection, ...],
        status: StructureStatus,
        for_rhythm: RhythmAnalysis | None,
    ) -> Chart | None:
        c = charts.c
        mine = (c.id == chart_id, c.owner_id == owner_id)
        async with self._engine.begin() as conn:
            row = (await conn.execute(select(charts).where(*mine).with_for_update())).first()
            if row is None:
                return None
            current = _chart_from_row(row._mapping)
            if current.metadata.structure != "pending" or current.metadata.rhythm != for_rhythm:
                return None
            metadata = AnalysisMetadata.model_validate(
                {**current.metadata.model_dump(), "sections": sections, "structure": status}
            )
            await conn.execute(
                update(charts).where(*mine).values(metadata=metadata.model_dump(mode="json"))
            )
        return current.model_copy(update={"metadata": metadata})

    async def list_structure_pending(self) -> tuple[tuple[UUID, UUID], ...]:
        c = charts.c
        stmt = select(c.id, c.owner_id).where(c.metadata["structure"].astext == "pending")
        async with self._engine.connect() as conn:
            rows = (await conn.execute(stmt)).all()
        return tuple((r.id, r.owner_id) for r in rows)

    async def get(self, chart_id: UUID, owner_id: UUID) -> Chart | None:
        stmt = select(charts).where(charts.c.id == chart_id, charts.c.owner_id == owner_id)
        async with self._engine.connect() as conn:
            row = (await conn.execute(stmt)).first()
        return None if row is None else _chart_from_row(row._mapping)


def _chart_from_row(data) -> Chart:
    """A ``charts`` row (older schema versions upgraded on read) as a Chart."""
    return Chart.model_validate(
        upgrade_chart_row(
            {
                "id": data["id"],
                "owner_id": data["owner_id"],
                "title": data["title"],
                "artist": data["artist"],
                "source": data["source"],
                "metadata": data["metadata"],
                "ai_events": data["ai_events"],
                "overrides": data["overrides"],
                "rhythm_edits": data["rhythm_edits"],
                "is_customized": data["is_customized"],
                "forked_from": data["forked_from"],
                "version": data["version"],
                "created_at": data["created_at"],
                "updated_at": data["updated_at"],
            }
        )
    )


class PgAnalysisCache:
    """Cached analyses. With `model_version` only results of that version are served, and a new
    result of that version replaces an older one: a better engine is never hidden by the cache."""

    def __init__(self, engine: AsyncEngine, model_version: str | None = None) -> None:
        self._engine = engine
        self._model_version = model_version

    async def get(self, content_hash: str) -> AnalysisResult | None:
        stmt = select(analyses.c.result).where(analyses.c.content_hash == content_hash)
        if self._model_version:
            stmt = stmt.where(analyses.c.model_version == self._model_version)
        async with self._engine.connect() as conn:
            value = (await conn.execute(stmt)).scalar()
        return AnalysisResult.model_validate(upgrade_result(value)) if value else None

    async def put(self, result: AnalysisResult) -> None:
        row = insert(analyses).values(
            content_hash=result.content_hash,
            result=result.model_dump(mode="json"),
            model_version=result.metadata.model_version,
            pipeline_version=result.metadata.pipeline_version,
        )
        # The same version twice keeps the first result; another version replaces a stale one.
        stmt = row.on_conflict_do_update(
            index_elements=[analyses.c.content_hash],
            set_={
                "result": row.excluded.result,
                "model_version": row.excluded.model_version,
                "pipeline_version": row.excluded.pipeline_version,
            },
            where=analyses.c.model_version != row.excluded.model_version,
        )
        async with self._engine.begin() as conn:
            await conn.execute(stmt)

    async def replace_sections(
        self, content_hash: str, sections: tuple[SongSection, ...], status: StructureStatus
    ) -> None:
        where = analyses.c.content_hash == content_hash
        async with self._engine.begin() as conn:
            value = (
                await conn.execute(select(analyses.c.result).where(where).with_for_update())
            ).scalar()
            if not value:
                return
            result = AnalysisResult.model_validate(upgrade_result(value))
            if result.metadata.structure != "pending":
                return
            metadata = AnalysisMetadata.model_validate(
                {**result.metadata.model_dump(), "sections": sections, "structure": status}
            )
            filled = result.model_copy(update={"metadata": metadata})
            await conn.execute(
                update(analyses).where(where).values(result=filled.model_dump(mode="json"))
            )

    async def fingerprint_to_hash(self, fingerprint: str) -> str | None:
        stmt = select(source_fingerprints.c.content_hash).where(
            source_fingerprints.c.fingerprint == fingerprint
        )
        async with self._engine.connect() as conn:
            return (await conn.execute(stmt)).scalar()

    async def remember_fingerprint(self, fingerprint: str, content_hash: str) -> None:
        stmt = (
            insert(source_fingerprints)
            .values(fingerprint=fingerprint, content_hash=content_hash)
            .on_conflict_do_update(
                index_elements=[source_fingerprints.c.fingerprint],
                set_={"content_hash": content_hash},
            )
        )
        async with self._engine.begin() as conn:
            await conn.execute(stmt)
