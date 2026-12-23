"""Mock ``AnalysisEngine``: answers from the golden fixtures and simulates the job lifecycle.

Scenario is chosen from the stem of ``audio_path`` (the Normalizer names the WAV after the
sanitised upload name, so a developer controls it with the file name):

* ``demo-<fixture>``  -> exactly that fixture (used by the demo catalog)
* contains ``fail-ai``      -> ``AnalysisError(AI_FAILURE)``
* contains ``fail-timeout`` -> never finishes (exercises the 90 s timeout)
* contains ``slow``         -> every step takes ``slow_step_ms`` (default 1 s): a job long enough
  to reload the page in the middle of
* anything else       -> fixture ``int(content_hash, 16) % 7``; when a ``beat_detector`` is given
  its beat grid and duration are measured from the audio, and the fixture's chords are re-laid
  on the measured bars (the chords themselves are still the fixture's)
"""

import asyncio
import math
from collections.abc import Callable, Sequence
from pathlib import Path

from src.analysis_contract.models import (
    AnalysisRequest,
    AnalysisResult,
    BeatGrid,
    ChordEvent,
    ErrorCode,
    JobProgress,
    JobStage,
    JobState,
)
from src.analysis_contract.ports import AnalysisError, ProgressCallback
from src.rhythm.analyzer import RhythmAnalyzer, legacy_beat_grid

FIXTURES_DIR = Path(__file__).parents[4] / "contracts" / "fixtures" / "results"
_STEPS = ((JobStage.SEPARATING, 0.45), (JobStage.BEAT_TRACKING, 0.7), (JobStage.RECOGNIZING, 0.9))


def _bar_ms(grid: BeatGrid) -> float:
    return grid.beats_per_bar * 60000 / grid.tempo_bpm


def _relay(
    events: list[ChordEvent], source: BeatGrid, target: BeatGrid, duration_ms: int
) -> list[ChordEvent]:
    """The same chord-per-bar pattern on ``target``'s bars, repeated until the song ends."""
    if not events:
        return []
    from_bar, to_bar = _bar_ms(source), _bar_ms(target)
    cycle = math.ceil(
        max((e.end_ms - source.first_beat_offset_ms) / from_bar for e in events) - 1e-9
    )
    placed: list[tuple[float, ChordEvent]] = []
    repeat = 0
    while True:
        for event in events:
            bar = (event.start_ms - source.first_beat_offset_ms) / from_bar + repeat * cycle
            start = target.first_beat_offset_ms + bar * to_bar
            if bar <= 0 and repeat == 0:
                start = 0  # whatever sounds before the first bar line belongs to the first chord
            if start >= duration_ms:
                break
            placed.append((start, event))
        else:
            repeat += 1
            continue
        break
    out: list[ChordEvent] = []
    for i, (start, event) in enumerate(placed):
        end = placed[i + 1][0] if i + 1 < len(placed) else duration_ms
        out.append(
            event.model_copy(
                update={"event_id": f"e{i + 1:04d}", "start_ms": round(start), "end_ms": round(end)}
            )
        )
    return [e for e in out if e.end_ms > e.start_ms]


def _relay_on_downbeats(
    events: list[ChordEvent],
    source: BeatGrid,
    target_downbeats_ms: Sequence[int],
    duration_ms: int,
) -> list[ChordEvent]:
    """Re-lay the fixture's chord pattern onto measured ``target_downbeats_ms``."""
    if not events or not target_downbeats_ms:
        return []
    from_bar = _bar_ms(source)
    cycle = math.ceil(
        max((e.end_ms - source.first_beat_offset_ms) / from_bar for e in events) - 1e-9
    )
    n_bars = len(target_downbeats_ms)
    last_span = (
        float(target_downbeats_ms[-1] - target_downbeats_ms[-2]) if n_bars >= 2 else from_bar
    )
    placed: list[tuple[float, ChordEvent]] = []
    repeat = 0
    while True:
        for event in events:
            bar = (event.start_ms - source.first_beat_offset_ms) / from_bar + repeat * cycle
            if bar <= 0 and repeat == 0:
                start = 0.0  # whatever sounds before the first bar line belongs to the first chord
            else:
                bar_idx = math.floor(bar + 1e-9)
                frac = max(0.0, bar - bar_idx)
                if bar_idx < n_bars - 1:
                    b0 = float(target_downbeats_ms[bar_idx])
                    b1 = float(target_downbeats_ms[bar_idx + 1])
                    start = b0 + frac * (b1 - b0)
                else:
                    b0 = float(target_downbeats_ms[-1]) + (bar_idx - (n_bars - 1)) * last_span
                    start = b0 + frac * last_span
            if start >= duration_ms:
                break
            placed.append((start, event))
        else:
            repeat += 1
            continue
        break
    out: list[ChordEvent] = []
    for i, (start, event) in enumerate(placed):
        end = placed[i + 1][0] if i + 1 < len(placed) else duration_ms
        out.append(
            event.model_copy(
                update={"event_id": f"e{i + 1:04d}", "start_ms": round(start), "end_ms": round(end)}
            )
        )
    return [e for e in out if e.end_ms > e.start_ms]


def _scale_events(
    events: list[ChordEvent], source_duration_ms: int, target_duration_ms: int
) -> list[ChordEvent]:
    """Scale chord events proportionally on time when no bar lines are known."""
    if not events or source_duration_ms <= 0 or source_duration_ms == target_duration_ms:
        return list(events)
    scale = target_duration_ms / source_duration_ms
    placed = [
        (e.start_ms * scale, e) for e in events if round(e.start_ms * scale) < target_duration_ms
    ]
    out: list[ChordEvent] = []
    for i, (start, event) in enumerate(placed):
        end = placed[i + 1][0] if i + 1 < len(placed) else target_duration_ms
        out.append(
            event.model_copy(
                update={
                    "event_id": f"e{i + 1:04d}",
                    "start_ms": 0 if i == 0 else round(start),
                    "end_ms": round(end),
                }
            )
        )
    return [e for e in out if e.end_ms > e.start_ms]


class MockAnalysisEngine:
    def __init__(
        self,
        fixtures_dir: Path = FIXTURES_DIR,
        stage_delay_ms: int = 0,
        slow_step_ms: int = 1000,
        beat_detector: Callable[[str], BeatGrid] | None = None,
        rhythm_analyzer: RhythmAnalyzer | None = None,
        duration_reader: Callable[[str], int] | None = None,
    ) -> None:
        if rhythm_analyzer is not None:
            self.model_version = f"fixture-rhythm-{rhythm_analyzer.version}"
        elif beat_detector is not None:
            self.model_version = "fixture-beats-0.1"
        else:
            self.model_version = "fixture-model-0.1"
        self._beat_detector = beat_detector
        self._rhythm_analyzer = rhythm_analyzer
        self._duration_reader = duration_reader
        self._delay = stage_delay_ms / 1000
        self._slow_delay = slow_step_ms / 1000
        self._results: dict[str, AnalysisResult] = {
            path.name.removesuffix(".result.json"): AnalysisResult.model_validate_json(
                path.read_text(encoding="utf-8")
            )
            for path in sorted(fixtures_dir.glob("*.result.json"))
        }
        self._names = list(self._results)

    def _pick(self, request: AnalysisRequest) -> AnalysisResult:
        stem = Path(request.audio_path).stem
        if stem.startswith("demo-") and stem.removeprefix("demo-") in self._results:
            return self._results[stem.removeprefix("demo-")]
        return self._results[self._names[int(request.content_hash, 16) % len(self._names)]]

    async def analyze(
        self, request: AnalysisRequest, on_progress: ProgressCallback
    ) -> AnalysisResult:
        stem = Path(request.audio_path).stem
        if "fail-timeout" in stem:
            await asyncio.sleep(3600)
        delay = max(self._delay, self._slow_delay) if "slow" in stem else self._delay
        for stage, progress in _STEPS:
            if delay:
                await asyncio.sleep(delay)
            await on_progress(
                JobProgress(
                    job_id=request.job_id,
                    state=JobState.PROCESSING,
                    stage=stage,
                    progress=progress,
                )
            )
            if "fail-ai" in stem and stage == JobStage.BEAT_TRACKING:
                raise AnalysisError(
                    ErrorCode.AI_FAILURE, "The analysis model failed on this audio", retryable=True
                )
        result = self._pick(request).model_copy(
            update={"job_id": request.job_id, "content_hash": request.content_hash}
        )
        if stem.startswith("demo-"):
            return result
        if self._rhythm_analyzer is not None:
            return await self._measured_rhythm(result, request.audio_path, self._rhythm_analyzer)
        detector = self._beat_detector
        if detector is None:
            return result
        return await self._measured(result, request.audio_path, detector)

    async def _measured_rhythm(
        self, result: AnalysisResult, audio_path: str, analyzer: RhythmAnalyzer
    ) -> AnalysisResult:
        try:
            rhythm = await asyncio.to_thread(analyzer.analyze, audio_path)
            duration = (
                await asyncio.to_thread(self._duration_reader, audio_path)
                if self._duration_reader
                else result.metadata.duration_ms
            )
        except Exception:
            return result
        if rhythm.status == "detected" and rhythm.downbeats_ms:
            grid = legacy_beat_grid(rhythm) or result.metadata.beat_grid
            events = _relay_on_downbeats(
                result.chord_events, result.metadata.beat_grid, rhythm.downbeats_ms, duration
            )
        else:
            grid = result.metadata.beat_grid
            events = _scale_events(result.chord_events, result.metadata.duration_ms, duration)
        metadata = result.metadata.model_copy(
            update={
                "beat_grid": grid,
                "duration_ms": duration,
                "model_version": self.model_version,
                "rhythm": rhythm,
                "sections": (),
                "structure": "unavailable",
            }
        )
        return result.model_copy(update={"metadata": metadata, "chord_events": events})

    async def _measured(
        self, result: AnalysisResult, audio_path: str, detector: Callable[[str], BeatGrid]
    ) -> AnalysisResult:
        """Decoding and beat tracking take seconds: off the event loop, and a file the tracker
        cannot read keeps the fixture's grid rather than failing the job."""
        try:
            grid = await asyncio.to_thread(detector, audio_path)
            duration = (
                await asyncio.to_thread(self._duration_reader, audio_path)
                if self._duration_reader
                else result.metadata.duration_ms
            )
        except Exception:
            return result
        # The fixture's rhythm and sections belong to its own timeline, not the measured one.
        metadata = result.metadata.model_copy(
            update={
                "beat_grid": grid,
                "duration_ms": duration,
                "model_version": self.model_version,
                "rhythm": None,
                "sections": (),
                "structure": "unavailable",
            }
        )
        events = _relay(result.chord_events, result.metadata.beat_grid, grid, duration)
        return result.model_copy(update={"metadata": metadata, "chord_events": events})
