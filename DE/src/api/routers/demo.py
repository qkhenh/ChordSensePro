from fastapi import APIRouter, HTTPException

from src.api.deps import CurrentUser, IngestionDep
from src.api.schemas import DemoTrackOut, JobAccepted
from src.ingestion.application.demo import DemoTrack
from src.ingestion.domain.errors import DemoNotFound

router = APIRouter(tags=["demo"])


@router.get("/demo-tracks")
async def demo_tracks(_: CurrentUser, c: IngestionDep) -> list[DemoTrackOut]:
    return [await _described(c, track) for track in c.demo.tracks()]


async def _described(c: IngestionDep, track: DemoTrack) -> DemoTrackOut:
    """Tempo and key come from the cached real analysis of this song's audio, if there is one."""
    out = DemoTrackOut(**vars(track))
    if not c.demo.audio_path(track.id).exists():
        return out
    content_hash = await c.cache.fingerprint_to_hash(c.demo.fingerprint(track.id))
    result = await c.cache.get(content_hash) if content_hash else None
    if result is not None:
        meta = result.metadata
        out.tempo_bpm = meta.beat_grid.tempo_bpm
        out.key = f"{meta.key.tonic.value} {meta.key.mode}"
    return out


@router.post("/analyze/demo/{demo_id}", status_code=202)
async def analyze_demo(demo_id: str, user: CurrentUser, c: IngestionDep) -> JobAccepted:
    try:
        job = await c.submission.submit_demo(user, demo_id)
    except DemoNotFound:
        raise HTTPException(404, "Demo track not found") from None
    return JobAccepted(job_id=job.id)
