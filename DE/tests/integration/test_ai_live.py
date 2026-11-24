"""The real model service + the real beat tracker on the ii-V-I demo (spec §5.3, plan Task 10).

Needs the model service running (``scripts/run-ai-service.ps1``); skipped when its
``/health`` does not answer. Slow on a CPU (the beat tracker loads its weights once).
"""

from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from src.analysis_contract.models import AnalysisRequest, SourceKind
from src.ingestion.infrastructure.ai_engine import HttpAnalysisEngine
from src.ingestion.settings import IngestSettings

DEMO = Path(__file__).parents[2] / "data" / "demo" / "demo-ii_v_i_c.wav"
SERVICE_URL = IngestSettings().ai_service_url


def _service_up() -> bool:
    try:
        return httpx.get(f"{SERVICE_URL}/health", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


pytestmark = [
    pytest.mark.ai_live,
    pytest.mark.skipif(not _service_up(), reason=f"model service not answering at {SERVICE_URL}"),
    pytest.mark.skipif(not DEMO.exists(), reason="run scripts/gen_demo_audio.py first"),
]


async def _nothing(_progress) -> None:
    return None


async def test_real_model_reads_the_ii_v_i_demo():
    from src.rhythm.analyzer import RhythmAnalyzer, read_duration_ms
    from src.rhythm.infrastructure.beat_this_model import BeatThisModel

    settings = IngestSettings()
    async with httpx.AsyncClient(base_url=settings.ai_service_url) as client:
        engine = HttpAnalysisEngine(
            client,
            model_name=settings.ai_model_name,
            timeout_s=settings.ai_timeout_s,
            rhythm_analyzer=RhythmAnalyzer(BeatThisModel()),
            duration_reader=read_duration_ms,
        )
        request = AnalysisRequest(
            job_id=uuid4(),
            content_hash="0" * 64,
            source_kind=SourceKind.FILE,
            audio_path=str(DEMO),
        )
        result = await engine.analyze(request, _nothing)

    assert [event.symbol for event in result.chord_events] == ["Dm7", "G7", "Cmaj7"]
    assert result.metadata.rhythm is not None
    assert result.metadata.model_version.startswith("chordsense-v5.1-fullsong-p3+")
