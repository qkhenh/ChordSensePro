"""``HttpAnalysisEngine``: the backend adapter that asks the model service for chords."""

import asyncio
import json
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from src.analysis_contract.models import (
    AnalysisRequest,
    ErrorCode,
    JobProgress,
    JobStage,
    RhythmAnalysis,
    SourceKind,
)
from src.analysis_contract.ports import AnalysisError
from src.ingestion.infrastructure.ai_engine import HttpAnalysisEngine

FIXTURES = Path(__file__).resolve().parents[4] / "contracts" / "fixtures"
PREDICT = json.loads((FIXTURES / "ai" / "predict_ii_v_i_c.json").read_text(encoding="utf-8"))
_GOLDEN = json.loads((FIXTURES / "rhythm" / "rhythm_golden.json").read_text(encoding="utf-8"))
# 4/4 at 120 BPM: a beat every 500 ms from 0 to 7500, bars at 0, 2000, 4000, 6000.
RHYTHM = RhythmAnalysis.model_validate(
    next(c for c in _GOLDEN["cases"] if c["name"] == "meter change at a beat")["metadata"]["rhythm"]
)
MODEL = "v5.1-fullsong-p3"
HASH = "cd" * 32


class FakeRhythm:
    version = "beat_this-final0+decoder-3"

    def __init__(self, rhythm: RhythmAnalysis = RHYTHM, fail: bool = False) -> None:
        self.rhythm, self.fail, self.calls = rhythm, fail, 0

    def analyze(self, _audio_path) -> RhythmAnalysis:
        self.calls += 1
        if self.fail:
            raise RuntimeError("beat tracker crashed")
        return self.rhythm


def ok(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json=PREDICT)


def make_engine(
    handler=ok, *, rhythm=None, timeout_s: float = 5.0, separate: bool = False
) -> HttpAnalysisEngine:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://ai.test")
    return HttpAnalysisEngine(
        client,
        model_name=MODEL,
        timeout_s=timeout_s,
        separate=separate,
        rhythm_analyzer=rhythm,
        duration_reader=lambda _path: 9000,
        audio_reader=lambda _path: b"RIFF-fake-wav",
    )


def make_request(stem: str = "song") -> AnalysisRequest:
    return AnalysisRequest(
        job_id=uuid4(),
        content_hash=HASH,
        source_kind=SourceKind.FILE,
        audio_path=f"/data/tmp/{stem}.wav",
    )


async def run(engine: HttpAnalysisEngine, request: AnalysisRequest | None = None):
    seen: list[JobProgress] = []

    async def on_progress(progress: JobProgress) -> None:
        seen.append(progress)

    return await engine.analyze(request or make_request(), on_progress), seen


async def failure(handler, **kwargs) -> AnalysisError:
    with pytest.raises(AnalysisError) as exc:
        await run(make_engine(handler, **kwargs))
    assert exc.value.code == ErrorCode.AI_FAILURE
    assert exc.value.message
    return exc.value


async def test_result_has_model_chords_rhythm_and_key():
    rhythm = FakeRhythm()
    result, _ = await run(make_engine(rhythm=rhythm))
    assert [e.symbol for e in result.chord_events] == ["Dm7", "G7", "Cmaj7"]
    assert [e.event_id for e in result.chord_events] == ["e0001", "e0002", "e0003"]
    # Snapped onto the beats: the model's 1973 ms boundary sits 27 ms before beat 2000.
    assert [(e.start_ms, e.end_ms) for e in result.chord_events] == [
        (0, 2000),
        (2000, 4000),
        (4000, 8000),
    ]
    assert (result.metadata.key.tonic, result.metadata.key.mode) == ("C", "major")
    assert result.metadata.rhythm == RHYTHM
    assert result.metadata.beat_grid.tempo_bpm == 120
    assert result.metadata.model_version.startswith("chordsense-v5.1-fullsong-p3+")
    assert result.metadata.model_version == f"chordsense-{MODEL}+{FakeRhythm.version}"
    assert result.metadata.pipeline_version == "ai-http-1"
    assert result.metadata.sections == ()
    assert result.metadata.duration_ms == 9000
    assert result.schema_version == "1.2"
    assert rhythm.calls == 1


async def test_progress_goes_beat_tracking_then_recognizing():
    request = make_request()
    _, seen = await run(make_engine(rhythm=FakeRhythm()), request)
    assert [(p.stage, p.progress) for p in seen] == [
        (JobStage.BEAT_TRACKING, 0.35),
        (JobStage.RECOGNIZING, 0.6),
    ]
    assert all(p.job_id == request.job_id for p in seen)


async def test_request_sends_separate_false_and_include_silence_false():
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return ok(request)

    await run(make_engine(handler), make_request("my-song"))
    (request,) = sent
    assert request.method == "POST"
    assert request.url.path == "/predict"
    assert dict(request.url.params) == {"separate": "false", "include_silence": "false"}
    body = request.read()
    assert b'name="file"; filename="my-song.wav"' in body
    assert b"Content-Type: audio/wav" in body
    assert b"RIFF-fake-wav" in body


async def test_asks_the_service_to_separate_the_stems_when_enabled():
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return ok(request)

    await run(make_engine(handler, separate=True), make_request())
    (request,) = sent
    assert dict(request.url.params) == {"separate": "true", "include_silence": "false"}


def test_separated_results_are_cached_apart_from_unseparated_ones():
    # model_version is part of the cache key: an answer computed on the full mix must not be
    # served for a request that asks for the separated stems, nor the other way round
    plain = make_engine().model_version
    separated = make_engine(separate=True).model_version
    assert separated != plain
    assert "+demucs-stereo+" in separated  # not the older results made from a mono mix
    assert "demucs" not in plain


async def test_connect_error_is_retryable_ai_failure():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    assert (await failure(handler)).retryable is True


async def test_timeout_is_retryable_ai_failure():
    async def slow(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200, json=PREDICT)

    assert (await failure(slow, timeout_s=0.05)).retryable is True


async def test_an_http_read_timeout_is_retryable_ai_failure():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    assert (await failure(handler)).retryable is True


async def test_http_500_is_retryable_ai_failure():
    assert (await failure(lambda _r: httpx.Response(500, text="boom"))).retryable is True


async def test_http_422_is_not_retryable():
    assert (
        await failure(lambda _r: httpx.Response(422, json={"detail": "bad"}))
    ).retryable is False


async def test_a_malformed_answer_is_an_ai_failure():
    await failure(lambda _r: httpx.Response(200, text="not json"))


async def test_no_chords_gives_an_empty_chart_with_neutral_key():
    engine = make_engine(lambda _r: httpx.Response(200, json={"chords": []}), rhythm=FakeRhythm())
    result, _ = await run(engine)
    assert result.chord_events == ()
    assert (result.metadata.key.tonic, result.metadata.key.mode) == ("C", "major")
    assert result.metadata.key.confidence == 0


async def test_two_analyses_never_overlap_at_the_service():
    open_now = peak = 0

    async def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal open_now, peak
        open_now += 1
        peak = max(peak, open_now)
        await asyncio.sleep(0.05)
        open_now -= 1
        return httpx.Response(200, json=PREDICT)

    engine = make_engine(handler)
    await asyncio.gather(run(engine), run(engine), run(engine))
    assert peak == 1


async def test_waiting_for_the_service_does_not_count_against_the_timeout():
    async def handler(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.15)
        return httpx.Response(200, json=PREDICT)

    # Each call takes 0.15 s of a 0.25 s budget; the second waits 0.15 s for the first.
    engine = make_engine(handler, timeout_s=0.25)
    first, second = await asyncio.gather(run(engine), run(engine))
    assert first[0].chord_events == second[0].chord_events


async def test_without_rhythm_uses_default_grid_and_no_snapping():
    engine = make_engine()
    result, _ = await run(engine)
    grid = result.metadata.beat_grid
    assert (grid.tempo_bpm, grid.tempo_confidence, grid.beats_per_bar) == (120, 0, 4)
    assert (grid.time_signature.numerator, grid.time_signature.denominator) == (4, 4)
    assert grid.first_beat_offset_ms == 0
    assert result.metadata.rhythm is None
    assert [(e.start_ms, e.end_ms) for e in result.chord_events] == [
        (0, 1973),
        (1973, 4000),
        (4000, 8000),
    ]
    assert engine.model_version == f"chordsense-{MODEL}+no-rhythm"
    assert result.metadata.model_version == engine.model_version


async def test_an_unknown_rhythm_keeps_the_default_grid_and_no_snapping():
    unknown = RhythmAnalysis(
        status="unknown",
        beats_ms=(),
        downbeat_activation=(),
        downbeats_ms=(),
        segments=(),
        meter_confidence=0,
        detector="golden",
    )
    result, _ = await run(make_engine(rhythm=FakeRhythm(unknown)))
    assert result.metadata.beat_grid.tempo_confidence == 0
    assert result.metadata.rhythm == unknown
    assert result.chord_events[0].end_ms == 1973


async def test_a_crashing_rhythm_analysis_is_treated_as_no_rhythm():
    result, _ = await run(make_engine(rhythm=FakeRhythm(fail=True)))
    assert result.metadata.rhythm is None
    assert result.metadata.beat_grid.tempo_confidence == 0
    assert result.chord_events[0].end_ms == 1973
