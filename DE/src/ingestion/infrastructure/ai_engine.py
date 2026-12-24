"""``AnalysisEngine`` adapter that asks the chord model service over HTTP (spec §5.3).

Beats come from the in-process ``RhythmAnalyzer``; chords from ``POST /predict`` on the model
service, snapped onto those beats; the key is estimated here from the chords.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import structlog

from src.analysis_contract.models import (
    SCHEMA_VERSION,
    AnalysisMetadata,
    AnalysisRequest,
    AnalysisResult,
    BeatGrid,
    ErrorCode,
    JobProgress,
    JobStage,
    JobState,
    RhythmAnalysis,
    TimeSignature,
)
from src.analysis_contract.ports import AnalysisError, ProgressCallback
from src.ingestion.infrastructure.ai_chords import parse_predict, snap_to_beats, to_events
from src.ingestion.infrastructure.key_estimate import estimate_key
from src.rhythm.analyzer import RhythmAnalyzer, legacy_beat_grid

log = structlog.get_logger("ingestion")

PIPELINE_VERSION = "ai-http-1"
# The grid used when the rhythm is unknown or not analysed: nothing to snap chords onto.
DEFAULT_GRID = BeatGrid(
    tempo_bpm=120,
    tempo_confidence=0,
    time_signature=TimeSignature(numerator=4, denominator=4),
    beats_per_bar=4,
    first_beat_offset_ms=0,
)


def _read_bytes(path: str) -> bytes:
    return Path(path).read_bytes()


def _failure(message: str, *, retryable: bool) -> AnalysisError:
    return AnalysisError(ErrorCode.AI_FAILURE, message, retryable=retryable)


class HttpAnalysisEngine:
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        model_name: str,
        timeout_s: float,
        separate: bool = False,
        rhythm_analyzer: RhythmAnalyzer | None,
        duration_reader: Callable[[str], int],
        audio_reader: Callable[[str], bytes] = _read_bytes,
    ) -> None:
        rhythm_part = rhythm_analyzer.version if rhythm_analyzer is not None else "no-rhythm"
        # Chords recognised on the separated stems differ from those on the full mix: the
        # model version (part of the cache key) says which one a cached result is.
        # "stereo": earlier results were separated from a mono downmix, which gave other chords.
        stems_part = "+demucs-stereo" if separate else ""
        self.model_version = f"chordsense-{model_name}{stems_part}+{rhythm_part}"
        # separate: the service strips vocals and drums with Demucs before the chord model
        self._params = {"separate": "true" if separate else "false", "include_silence": "false"}
        self._client = client
        self._timeout_s = timeout_s
        self._rhythm_analyzer = rhythm_analyzer
        self._duration_reader = duration_reader
        self._audio_reader = audio_reader
        # The service runs one inference at a time: queue here rather than at its socket.
        self._one_at_a_time = asyncio.Semaphore(1)

    async def analyze(
        self, request: AnalysisRequest, on_progress: ProgressCallback
    ) -> AnalysisResult:
        await self._report(request, on_progress, JobStage.BEAT_TRACKING, 0.35)
        rhythm = await self._rhythm(request.audio_path)
        duration_ms = await asyncio.to_thread(self._duration_reader, request.audio_path)
        audio = await asyncio.to_thread(self._audio_reader, request.audio_path)

        await self._report(request, on_progress, JobStage.RECOGNIZING, 0.6)
        payload = await self._predict(Path(request.audio_path).name, audio)

        grid = legacy_beat_grid(rhythm) if rhythm is not None else None
        try:
            segments = parse_predict(payload)
            if grid is not None and rhythm is not None:
                segments = snap_to_beats(segments, rhythm.beats_ms)
            events = to_events(segments, duration_ms)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            log.warning("ai_answer_malformed", error=str(exc))
            raise _failure(
                "The chord recognizer gave an unreadable answer", retryable=False
            ) from exc
        metadata = AnalysisMetadata(
            duration_ms=duration_ms,
            key=estimate_key(events),
            beat_grid=grid or DEFAULT_GRID,
            model_version=self.model_version,
            pipeline_version=PIPELINE_VERSION,
            rhythm=rhythm,
            sections=(),
        )
        return AnalysisResult(
            schema_version=SCHEMA_VERSION,
            job_id=request.job_id,
            content_hash=request.content_hash,
            metadata=metadata,
            chord_events=events,
        )

    @staticmethod
    async def _report(
        request: AnalysisRequest, on_progress: ProgressCallback, stage: JobStage, progress: float
    ) -> None:
        await on_progress(
            JobProgress(
                job_id=request.job_id, state=JobState.PROCESSING, stage=stage, progress=progress
            )
        )

    async def _rhythm(self, audio_path: str) -> RhythmAnalysis | None:
        """The detected rhythm; ``None`` without an analyzer or when it crashes (the chart
        then has the default grid, it does not fail)."""
        if self._rhythm_analyzer is None:
            return None
        try:
            return await asyncio.to_thread(self._rhythm_analyzer.analyze, audio_path)
        except Exception as exc:
            log.warning("rhythm_analysis_failed", audio_path=audio_path, error=str(exc))
            return None

    async def _predict(self, filename: str, audio: bytes) -> dict[str, Any]:
        async with self._one_at_a_time:
            # The limit counts from the moment the request is actually sent, not the wait.
            try:
                async with asyncio.timeout(self._timeout_s):
                    response = await self._client.post(
                        "/predict",
                        params=self._params,
                        files={"file": (filename, audio, "audio/wav")},
                        timeout=self._timeout_s,
                    )
            except (TimeoutError, httpx.TimeoutException) as exc:
                log.warning("ai_service_timeout", timeout_s=self._timeout_s)
                raise _failure(
                    "The chord recognizer did not answer in time", retryable=True
                ) from exc
            except httpx.TransportError as exc:
                log.warning("ai_service_unreachable", error=str(exc))
                raise _failure("The chord recognizer could not be reached", retryable=True) from exc
        if response.status_code >= 500:
            log.warning("ai_service_error", status=response.status_code)
            raise _failure("The chord recognizer failed on this audio", retryable=True)
        if response.status_code >= 400:
            log.warning("ai_service_rejected", status=response.status_code)
            raise _failure("The chord recognizer could not read this audio", retryable=False)
        try:
            payload = response.json()
        except ValueError as exc:
            raise _failure(
                "The chord recognizer gave an unreadable answer", retryable=False
            ) from exc
        if not isinstance(payload, dict):
            raise _failure("The chord recognizer gave an unreadable answer", retryable=False)
        return payload
