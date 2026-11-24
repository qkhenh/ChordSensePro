import asyncio
import json
import time
from itertools import pairwise
from uuid import uuid4

import pytest

from src.analysis_contract.models import (
    AnalysisRequest,
    AnalysisResult,
    BeatGrid,
    JobStage,
    MeterSegment,
    RhythmAnalysis,
    SourceKind,
    TimeSignature,
)
from src.analysis_contract.ports import AnalysisError
from src.ingestion.infrastructure.mock_engine import FIXTURES_DIR, MockAnalysisEngine
from src.rhythm.meter import unknown_rhythm

FIXTURE_NAMES = sorted(p.name.removesuffix(".result.json") for p in FIXTURES_DIR.glob("*.json"))


def request(stem: str, content_hash: str = "ab" * 32) -> AnalysisRequest:
    return AnalysisRequest(
        job_id=uuid4(),
        content_hash=content_hash,
        source_kind=SourceKind.FILE,
        audio_path=f"/data/tmp/{stem}.wav",
    )


async def ignore(_) -> None:
    return None


def test_the_seven_golden_results_are_available():
    assert len(FIXTURE_NAMES) == 7


async def test_demo_stems_select_exactly_that_fixture():
    engine = MockAnalysisEngine(FIXTURES_DIR)
    for name in FIXTURE_NAMES:
        expected = AnalysisResult.model_validate_json(
            (FIXTURES_DIR / f"{name}.result.json").read_text(encoding="utf-8")
        )
        result = await engine.analyze(request(f"demo-{name}"), ignore)
        assert result.chord_events == expected.chord_events
        assert result.metadata == expected.metadata


async def test_other_files_are_spread_over_all_fixtures_by_content_hash():
    engine = MockAnalysisEngine(FIXTURES_DIR)
    seen = set()
    for i in range(len(FIXTURE_NAMES)):
        result = await engine.analyze(request("song", f"{i:064x}"), ignore)
        seen.add(tuple(e.symbol for e in result.chord_events))
    assert len(seen) == len(FIXTURE_NAMES)


async def test_an_unknown_demo_name_falls_back_to_the_hash_choice():
    engine = MockAnalysisEngine(FIXTURES_DIR)
    result = await engine.analyze(request("demo-not-a-fixture"), ignore)
    assert result.chord_events


async def test_fail_ai_is_retryable():
    with pytest.raises(AnalysisError) as exc:
        await MockAnalysisEngine(FIXTURES_DIR).analyze(request("fail-ai"), ignore)
    assert exc.value.retryable is True


async def test_fail_timeout_never_finishes():
    engine = MockAnalysisEngine(FIXTURES_DIR)
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(engine.analyze(request("fail-timeout"), ignore), 0.1)


async def test_reports_separating_beat_tracking_and_recognizing():
    seen = []

    async def record(progress):
        seen.append((progress.stage, progress.progress))

    await MockAnalysisEngine(FIXTURES_DIR).analyze(request("song"), record)
    assert seen == [
        (JobStage.SEPARATING, 0.45),
        (JobStage.BEAT_TRACKING, 0.7),
        (JobStage.RECOGNIZING, 0.9),
    ]


async def test_stage_delay_slows_each_step():
    engine = MockAnalysisEngine(FIXTURES_DIR, stage_delay_ms=30)
    started = time.perf_counter()
    await engine.analyze(request("song"), ignore)
    assert time.perf_counter() - started >= 0.09 - 0.01


def test_fixture_files_are_valid_json_documents():
    for path in FIXTURES_DIR.glob("*.json"):
        assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == "1.1"


async def test_files_named_slow_take_longer_per_step_than_the_rest():
    engine = MockAnalysisEngine(FIXTURES_DIR, slow_step_ms=40)

    started = time.perf_counter()
    await engine.analyze(request("slow-song"), ignore)
    slow = time.perf_counter() - started

    started = time.perf_counter()
    await engine.analyze(request("song"), ignore)
    normal = time.perf_counter() - started

    assert slow >= 3 * 0.04 - 0.02
    assert normal < 0.08


# --- the beat grid comes from the audio, the chords are re-laid on its bars ---------------------


def measured_grid(tempo: float = 114.0, offset: int = 350) -> BeatGrid:
    return BeatGrid(
        tempo_bpm=tempo,
        tempo_confidence=0.8,
        time_signature=TimeSignature(numerator=4, denominator=4),
        beats_per_bar=4,
        first_beat_offset_ms=offset,
    )


def measuring_engine(duration_ms: int = 60_000, tempo: float = 114.0, offset: int = 350):
    return MockAnalysisEngine(
        FIXTURES_DIR,
        beat_detector=lambda _path: measured_grid(tempo, offset),
        duration_reader=lambda _path: duration_ms,
    )


async def test_an_uploaded_song_gets_the_measured_tempo_and_duration():
    result = await measuring_engine().analyze(request("song"), ignore)
    assert result.metadata.beat_grid == measured_grid()
    assert result.metadata.duration_ms == 60_000


async def test_a_measured_result_drops_the_fixtures_own_rhythm_and_sections():
    result = await measuring_engine(duration_ms=2_000).analyze(request("song"), ignore)
    assert result.metadata.rhythm is None
    assert result.metadata.sections == ()
    assert result.metadata.structure == "unavailable"


async def test_chords_are_laid_on_the_measured_bars_and_fill_the_song():
    result = await measuring_engine().analyze(request("song"), ignore)
    bar_ms = 4 * 60000 / 114.0
    events = result.chord_events
    assert events[0].start_ms == 0
    assert events[-1].end_ms == 60_000
    for event in events[1:]:
        assert (event.start_ms - 350) / bar_ms == pytest.approx(
            round((event.start_ms - 350) / bar_ms), abs=0.01
        )
    assert len({e.event_id for e in events}) == len(events)
    assert all(a.end_ms == b.start_ms for a, b in pairwise(events))


async def test_demo_stems_keep_their_own_beat_grid():
    result = await measuring_engine().analyze(request("demo-blues_f"), ignore)
    assert result.metadata.beat_grid.tempo_bpm == 100.0


async def test_the_beat_detector_runs_off_the_event_loop():
    import threading

    seen = []

    def detector(_path):
        seen.append(threading.get_ident())
        return measured_grid()

    engine = MockAnalysisEngine(
        FIXTURES_DIR, beat_detector=detector, duration_reader=lambda _path: 60_000
    )
    await engine.analyze(request("song"), ignore)
    assert seen
    assert seen[0] != threading.get_ident()


async def test_a_detector_that_fails_leaves_the_fixture_grid_instead_of_failing_the_job():
    def broken(_path):
        raise RuntimeError("cannot decode")

    engine = MockAnalysisEngine(FIXTURES_DIR, beat_detector=broken)
    expected = await MockAnalysisEngine(FIXTURES_DIR).analyze(request("song"), ignore)
    result = await engine.analyze(request("song"), ignore)
    assert result.metadata == expected.metadata
    assert result.chord_events == expected.chord_events


async def test_a_measured_result_says_so_in_its_model_version():
    engine = measuring_engine()
    assert engine.model_version == "fixture-beats-0.1"
    result = await engine.analyze(request("song"), ignore)
    assert result.metadata.model_version == engine.model_version
    assert MockAnalysisEngine(FIXTURES_DIR).model_version == "fixture-model-0.1"


class _FakeRhythmAnalyzer:
    version = "beat_this-final0+decoder-3"

    def __init__(self, rhythm: RhythmAnalysis) -> None:
        self._rhythm = rhythm

    def analyze(self, _audio_path: str) -> RhythmAnalysis:
        return self._rhythm


def _detected_rhythm() -> RhythmAnalysis:
    beats = tuple(3747 + k * 833 for k in range(64))
    downbeats = beats[::4]
    return RhythmAnalysis(
        status="detected",
        beats_ms=beats,
        downbeat_activation=tuple(0.95 if i % 4 == 0 else 0.05 for i in range(len(beats))),
        downbeats_ms=downbeats,
        segments=(
            MeterSegment(
                start_bar=0,
                time_signature=TimeSignature(numerator=4, denominator=4),
                beats_per_bar=4,
                tempo_bpm=72.0,
                accents=(0,),
            ),
        ),
        meter_confidence=0.88,
        detector="beat_this-final0",
    )


async def test_upload_gets_detected_rhythm_and_chords_relaid_on_detected_downbeats():
    rhythm = _detected_rhythm()
    engine = MockAnalysisEngine(
        FIXTURES_DIR,
        rhythm_analyzer=_FakeRhythmAnalyzer(rhythm),  # type: ignore[arg-type]
        duration_reader=lambda _p: 60_000,
    )
    assert engine.model_version == "fixture-rhythm-beat_this-final0+decoder-3"
    result = await engine.analyze(request("song"), ignore)
    assert result.metadata.rhythm == rhythm
    assert result.metadata.beat_grid.tempo_bpm == 72.0
    assert result.metadata.beat_grid.first_beat_offset_ms == 3747
    assert result.metadata.sections == ()
    assert result.metadata.structure == "unavailable"
    assert result.chord_events[0].start_ms == 0
    assert result.chord_events[1].start_ms == rhythm.downbeats_ms[1]
    assert result.chord_events[-1].end_ms == 60_000


async def test_unknown_rhythm_keeps_chords_and_fixture_grid_while_storing_unknown_rhythm():
    unk = unknown_rhythm("beat_this-final0")
    engine = MockAnalysisEngine(
        FIXTURES_DIR,
        rhythm_analyzer=_FakeRhythmAnalyzer(unk),  # type: ignore[arg-type]
        duration_reader=lambda _p: 60_000,
    )
    result = await engine.analyze(request("song"), ignore)
    assert result.metadata.rhythm == unk
    assert result.metadata.duration_ms == 60_000
    assert result.chord_events[0].start_ms == 0
    assert result.chord_events[-1].end_ms == 60_000
