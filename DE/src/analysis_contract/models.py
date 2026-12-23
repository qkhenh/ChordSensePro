"""Gateway <-> AI contract v1.2: the single source of truth for chart/job payloads.

Pydantic here generates ``contracts/openapi.json`` and, from it, the frontend types.
Time is always absolute integer milliseconds; the grid/bar view is derived by clients.
Roman numerals and scale suggestions are deliberately NOT part of this contract: they
are derived on the client by the Harmonic Engine (FR-04).
"""

import re
from enum import StrEnum
from itertools import pairwise
from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from src.shared.domain.value_objects import (
    CHORD_SUFFIX,
    VALID_COMBOS,
    ChordExtension,
    ChordQuality,
    RootNote,
)

SCHEMA_VERSION = "1.2"
# 1.0 results (no rhythm/sections) stay readable; 1.0/1.1 chord vocabularies (``suspended``,
# pairs that are not real chords) are upgraded on read by ``legacy.py``.
SchemaVersion = Literal["1.0", "1.1", "1.2"]

Mode = Literal["major", "minor"]
UnitInterval = Annotated[float, Field(ge=0.0, le=1.0)]
Sha256Hex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
EventId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,32}$")]


class ContractModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --- enums ------------------------------------------------------------------------


class SourceKind(StrEnum):
    FILE = "file"
    URL = "url"
    RECORDING = "recording"
    DEMO = "demo"


class JobState(StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    DONE = "done"
    FAILED = "failed"


class JobStage(StrEnum):
    FETCHING = "fetching"
    NORMALIZING = "normalizing"
    SEPARATING = "separating"
    BEAT_TRACKING = "beat_tracking"
    RECOGNIZING = "recognizing"


class ErrorCode(StrEnum):
    UNSUPPORTED_FORMAT = "unsupported_format"
    FILE_TOO_LARGE = "file_too_large"
    DURATION_TOO_LONG = "duration_too_long"
    URL_UNRESOLVABLE = "url_unresolvable"
    SSRF_BLOCKED = "ssrf_blocked"
    QUOTA_EXCEEDED = "quota_exceeded"
    ANALYSIS_TIMEOUT = "analysis_timeout"
    AI_FAILURE = "ai_failure"


ERROR_HTTP_STATUS: dict[ErrorCode, int] = {
    ErrorCode.UNSUPPORTED_FORMAT: 415,
    ErrorCode.FILE_TOO_LARGE: 413,
    ErrorCode.DURATION_TOO_LONG: 413,
    ErrorCode.URL_UNRESOLVABLE: 422,
    ErrorCode.SSRF_BLOCKED: 422,
    ErrorCode.QUOTA_EXCEEDED: 429,
    ErrorCode.ANALYSIS_TIMEOUT: 504,
    ErrorCode.AI_FAILURE: 502,
}


class OverrideOp(StrEnum):
    SET = "set"
    DELETE = "delete"
    INSERT = "insert"


# --- chord vocabulary -------------------------------------------------------------


class ChordLabelDTO(ContractModel):
    """A real chord: (quality, extension) must be one of ``VALID_COMBOS`` (schema 1.2)."""

    root: RootNote
    quality: ChordQuality
    extension: ChordExtension = ChordExtension.none
    bass: RootNote | None = None  # slash-chord bass; null when the model does not detect it

    @model_validator(mode="after")
    def _real_chord(self):
        if (self.quality, self.extension) not in VALID_COMBOS:
            raise ValueError(f"not a real chord: {self.quality.value} + {self.extension.value}")
        if self.bass is not None and self.bass == self.root:
            raise ValueError("bass must differ from root (omit it for root position)")
        return self


def chord_symbol(chord: ChordLabelDTO) -> str:
    """Canonical (Chordie-style) symbol: ``Am7``, ``Cmaj9``, ``G7sus4``, ``G7/B``."""
    base = chord.root.value + CHORD_SUFFIX[(chord.quality, chord.extension)]
    return f"{base}/{chord.bass.value}" if chord.bass is not None else base


class Confidence(ContractModel):
    root: UnitInterval
    quality: UnitInterval
    extension: UnitInterval


class ChordEvent(ContractModel):
    event_id: EventId
    start_ms: Annotated[int, Field(ge=0)]
    end_ms: int
    chord: ChordLabelDTO
    symbol: str
    confidence: Confidence | None = None
    is_user_edited: bool = False

    @model_validator(mode="after")
    def _consistent(self):
        if self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be greater than start_ms")
        expected = chord_symbol(self.chord)
        if self.symbol != expected:
            raise ValueError(f"symbol {self.symbol!r} does not match chord (expected {expected!r})")
        return self


def validate_timeline(events, *, duration_ms: int | None = None) -> None:
    """Events must be sorted, unique by id, non-overlapping and inside the track."""
    ids = [e.event_id for e in events]
    if len(set(ids)) != len(ids):
        raise ValueError("event_id values must be unique")
    for prev, cur in pairwise(events):
        if cur.start_ms < prev.start_ms:
            raise ValueError("events must be sorted by start_ms")
        if cur.start_ms < prev.end_ms:
            raise ValueError(f"events {prev.event_id} and {cur.event_id} overlap")
    if duration_ms is not None and events and max(e.end_ms for e in events) > duration_ms:
        raise ValueError("an event ends after metadata.duration_ms")


# --- musical metadata -------------------------------------------------------------


class TimeSignature(ContractModel):
    numerator: Annotated[int, Field(ge=1, le=32)]
    denominator: Literal[2, 4, 8, 16]


def _strictly_increasing(values: list[int] | None) -> list[int] | None:
    if values is not None and any(b <= a for a, b in pairwise(values)):
        raise ValueError("downbeats_ms must be strictly increasing")
    return values


class BeatGrid(ContractModel):
    """``tempo_bpm`` counts the tracker's beats; ``beats_per_bar`` says how many per bar
    (6/8 tracked in dotted quarters has 2). ``downbeats_ms``, when present, overrides
    any grid interpolated from tempo (irregular tempo)."""

    tempo_bpm: Annotated[float, Field(gt=0, le=400)]
    tempo_confidence: UnitInterval
    time_signature: TimeSignature
    beats_per_bar: Annotated[int, Field(ge=1, le=12)]
    first_beat_offset_ms: Annotated[int, Field(ge=0)]
    downbeats_ms: Annotated[
        list[Annotated[int, Field(ge=0)]] | None, AfterValidator(_strictly_increasing)
    ] = None


class KeyEstimate(ContractModel):
    tonic: RootNote
    mode: Mode
    confidence: UnitInterval


class KeyHint(ContractModel):
    tonic: RootNote
    mode: Mode


# --- rhythm, song structure and the person's rhythm edits (schema 1.1) -------------


class SectionLabel(StrEnum):
    INTRO = "intro"
    VERSE = "verse"
    PRE_CHORUS = "pre_chorus"
    CHORUS = "chorus"
    BRIDGE = "bridge"
    SOLO = "solo"
    INSTRUMENTAL = "instrumental"
    OUTRO = "outro"


class MeterSegment(ContractModel):
    """A run of bars sharing one meter. ``beats_per_bar`` counts tracked beats (entries of
    ``RhythmAnalysis.beats_ms``); ``accents`` are click positions in 1/denominator units."""

    start_bar: Annotated[int, Field(ge=0)]  # index into RhythmAnalysis.downbeats_ms
    time_signature: TimeSignature
    beats_per_bar: Annotated[int, Field(ge=1, le=32)]
    tempo_bpm: Annotated[float, Field(gt=0, le=400)]  # of the tracked beat
    accents: tuple[Annotated[int, Field(ge=0)], ...]

    @model_validator(mode="after")
    def _accents(self):
        a = self.accents
        if not a or a[0] != 0:
            raise ValueError("accents must start at 0")
        if any(y <= x for x, y in pairwise(a)):
            raise ValueError("accents must be strictly increasing")
        if a[-1] >= self.time_signature.numerator:
            raise ValueError("accents must fall inside the bar")
        return self


def _increasing(values, what: str) -> None:
    if any(b <= a for a, b in pairwise(values)):
        raise ValueError(f"{what} must be strictly increasing")


class RhythmAnalysis(ContractModel):
    status: Literal["detected", "unknown"]
    beats_ms: tuple[Annotated[int, Field(ge=0)], ...]
    downbeat_activation: tuple[UnitInterval, ...]  # same length as beats_ms
    downbeats_ms: tuple[Annotated[int, Field(ge=0)], ...]
    segments: tuple[MeterSegment, ...]
    meter_confidence: UnitInterval
    alternative: TimeSignature | None = None
    detector: Annotated[str, Field(min_length=1)]

    @model_validator(mode="after")
    def _shape(self):
        if self.status == "unknown":
            if self.beats_ms or self.downbeats_ms or self.segments or self.downbeat_activation:
                raise ValueError("an unknown rhythm carries no beats, downbeats or segments")
            return self
        _increasing(self.beats_ms, "beats_ms")
        _increasing(self.downbeats_ms, "downbeats_ms")
        if len(self.downbeats_ms) < 2:
            raise ValueError("a detected rhythm needs at least two downbeats")
        if len(self.downbeat_activation) != len(self.beats_ms):
            raise ValueError("downbeat_activation must have one value per beat")
        if not set(self.downbeats_ms) <= set(self.beats_ms):
            raise ValueError("every downbeat must also be a beat")
        if not self.segments:
            raise ValueError("a detected rhythm needs at least one segment")
        starts = [s.start_bar for s in self.segments]
        if starts[0] != 0:
            raise ValueError("the first segment must start at bar 0")
        _increasing(starts, "segment start_bar")
        if starts[-1] >= len(self.downbeats_ms):
            raise ValueError("a segment starts after the last downbeat")
        return self


class SongSection(ContractModel):
    start_ms: Annotated[int, Field(ge=0)]
    end_ms: int
    label: SectionLabel
    number: Annotated[int, Field(ge=1)] | None = None  # "Verse 2"
    confidence: UnitInterval | None = None

    @model_validator(mode="after")
    def _span(self):
        if self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be greater than start_ms")
        return self


def validate_sections(sections, *, duration_ms: int | None = None) -> None:
    """Sections must be sorted, non-overlapping and (when known) inside the track."""
    for prev, cur in pairwise(sections):
        if cur.start_ms < prev.end_ms:
            raise ValueError("sections must be sorted and must not overlap")
    if duration_ms is not None and sections and max(s.end_ms for s in sections) > duration_ms:
        raise ValueError("a section ends after metadata.duration_ms")


class ManualGrid(ContractModel):
    """Only for ``status == "unknown"``: the person's tap and meter."""

    tempo_bpm: Annotated[float, Field(gt=0, le=400)]
    first_downbeat_ms: Annotated[int, Field(ge=0)]
    time_signature: TimeSignature


class MeterChange(ContractModel):
    at_ms: Annotated[int, Field(ge=0)]  # a beat of the effective beat list
    time_signature: TimeSignature
    beats_per_bar: Annotated[int, Field(ge=1, le=32)]


class RhythmEdits(ContractModel):
    meter: TimeSignature | None = None  # whole song refit to this meter
    tempo_scale: Literal[0.5, 1, 2] = 1
    shift_beats: Annotated[int, Field(ge=-16, le=16)] = 0  # moves every bar line N beats
    meter_changes: tuple[MeterChange, ...] = ()
    manual_grid: ManualGrid | None = None
    sections: tuple[SongSection, ...] | None = None  # None = AI sections; () = none

    @model_validator(mode="after")
    def _shape(self):
        _increasing([c.at_ms for c in self.meter_changes], "meter_changes at_ms")
        if self.sections:
            validate_sections(self.sections)
        return self


# Song sections come from a slower model that runs after the chart opens (Task 21):
# "pending" = still running, "done" = ``sections`` holds its answer, "unavailable" = none.
StructureStatus = Literal["pending", "done", "unavailable"]


class AnalysisMetadata(ContractModel):
    duration_ms: Annotated[int, Field(gt=0)]
    key: KeyEstimate
    beat_grid: BeatGrid
    model_version: Annotated[str, Field(min_length=1)]
    pipeline_version: Annotated[str, Field(min_length=1)]
    rhythm: RhythmAnalysis | None = None
    sections: tuple[SongSection, ...] = ()
    structure: StructureStatus = "unavailable"

    @model_validator(mode="before")
    @classmethod
    def _structure_of_stored_sections(cls, data):
        """Results stored before the status existed: sections present means they are done."""
        if isinstance(data, dict) and "structure" not in data and data.get("sections"):
            return {**data, "structure": "done"}
        return data

    @model_validator(mode="after")
    def _sections(self):
        validate_sections(self.sections, duration_ms=self.duration_ms)
        if self.structure != "done" and self.sections:
            raise ValueError(f"sections must be empty while structure is {self.structure!r}")
        return self


# --- request / progress / result --------------------------------------------------


class AnalysisOptions(ContractModel):
    key_hint: KeyHint | None = None
    model_version: str | None = None


class AnalysisRequest(ContractModel):
    schema_version: SchemaVersion = SCHEMA_VERSION
    job_id: UUID
    content_hash: Sha256Hex
    source_kind: SourceKind
    audio_path: Annotated[
        str, Field(min_length=1)
    ]  # canonical WAV 44.1 kHz mono from the Normalizer
    source_url: str | None = None  # audit only; the AI never fetches
    options: AnalysisOptions = AnalysisOptions()

    @model_validator(mode="after")
    def _url_source(self):
        if self.source_kind == SourceKind.URL and not self.source_url:
            raise ValueError("source_url is required when source_kind is 'url'")
        if self.source_url is not None and not re.match(r"^https?://", self.source_url):
            raise ValueError("source_url must be an http(s) URL")
        return self


class JobError(ContractModel):
    code: ErrorCode
    message: Annotated[str, Field(min_length=1)]
    retryable: bool = False


class JobProgress(ContractModel):
    job_id: UUID
    state: JobState
    stage: JobStage | None = None
    progress: UnitInterval
    error: JobError | None = None
    result_chart_id: UUID | None = None

    @model_validator(mode="after")
    def _state_rules(self):
        if self.state == JobState.PROCESSING and self.stage is None:
            raise ValueError("stage is required while processing")
        if self.state == JobState.QUEUED and (self.stage is not None or self.progress != 0.0):
            raise ValueError("a queued job has no stage and zero progress")
        if self.state == JobState.DONE:
            if self.result_chart_id is None:
                raise ValueError("result_chart_id is required when done")
            if self.progress != 1.0:
                raise ValueError("progress must be 1.0 when done")
        if self.state == JobState.FAILED and self.error is None:
            raise ValueError("error is required when failed")
        if self.state != JobState.FAILED and self.error is not None:
            raise ValueError("error is only allowed when failed")
        if self.state != JobState.DONE and self.result_chart_id is not None:
            raise ValueError("result_chart_id is only allowed when done")
        return self


class AnalysisResult(ContractModel):
    schema_version: SchemaVersion
    job_id: UUID
    content_hash: Sha256Hex
    metadata: AnalysisMetadata
    chord_events: tuple[ChordEvent, ...]

    @model_validator(mode="after")
    def _timeline(self):
        validate_timeline(self.chord_events, duration_ms=self.metadata.duration_ms)
        return self


# --- stored chart (layered document) ----------------------------------------------


class PlaybackSource(ContractModel):
    """How the client plays the audio. YouTube/SoundCloud are embedded players: the
    server keeps no audio for them."""

    kind: Literal["file", "youtube", "soundcloud", "direct"]
    audio_url: str | None = None
    embed_id: str | None = None

    @model_validator(mode="after")
    def _shape(self):
        if self.kind in ("file", "direct"):
            if not self.audio_url or self.embed_id:
                raise ValueError(f"kind={self.kind} requires audio_url and forbids embed_id")
        elif not self.embed_id or self.audio_url:
            raise ValueError(f"kind={self.kind} requires embed_id and forbids audio_url")
        return self


class ChartSource(ContractModel):
    kind: SourceKind
    url: str | None = None
    content_hash: Sha256Hex
    playback: PlaybackSource


class EventOverride(ContractModel):
    event_id: EventId
    op: OverrideOp
    event: ChordEvent | None = None

    @model_validator(mode="after")
    def _shape(self):
        if self.op == OverrideOp.DELETE:
            if self.event is not None:
                raise ValueError("a delete override must not carry an event")
        elif self.event is None:
            raise ValueError(f"a {self.op.value} override requires an event")
        elif self.event.event_id != self.event_id:
            raise ValueError("override event_id must equal event.event_id")
        return self


class Chart(ContractModel):
    id: UUID
    owner_id: UUID
    title: Annotated[str, Field(min_length=1)]
    artist: str | None = None
    source: ChartSource
    metadata: AnalysisMetadata
    ai_events: tuple[ChordEvent, ...]  # immutable AI baseline
    overrides: tuple[EventOverride, ...] = ()  # personal layer
    rhythm_edits: RhythmEdits | None = None
    is_customized: bool = False
    forked_from: UUID | None = None
    version: Annotated[int, Field(ge=1)]
    created_at: AwareDatetime
    updated_at: AwareDatetime

    @model_validator(mode="after")
    def _layers(self):
        validate_timeline(self.ai_events, duration_ms=self.metadata.duration_ms)
        baseline_ids = {e.event_id for e in self.ai_events}
        seen: set[str] = set()
        for o in self.overrides:
            if o.event_id in seen:
                raise ValueError(f"only one override per event is allowed ({o.event_id})")
            seen.add(o.event_id)
            if o.op == OverrideOp.INSERT and o.event_id in baseline_ids:
                raise ValueError(f"insert: event_id {o.event_id} already exists in the baseline")
            if o.op != OverrideOp.INSERT and o.event_id not in baseline_ids:
                raise ValueError(f"{o.op.value}: unknown baseline event {o.event_id}")
        return self


__all__ = [
    "ERROR_HTTP_STATUS",
    "SCHEMA_VERSION",
    "AnalysisMetadata",
    "AnalysisOptions",
    "AnalysisRequest",
    "AnalysisResult",
    "BeatGrid",
    "Chart",
    "ChartSource",
    "ChordEvent",
    "ChordLabelDTO",
    "Confidence",
    "ContractModel",
    "ErrorCode",
    "EventOverride",
    "JobError",
    "JobProgress",
    "JobStage",
    "JobState",
    "KeyEstimate",
    "KeyHint",
    "ManualGrid",
    "MeterChange",
    "MeterSegment",
    "OverrideOp",
    "PlaybackSource",
    "RhythmAnalysis",
    "RhythmEdits",
    "SectionLabel",
    "SongSection",
    "SourceKind",
    "StructureStatus",
    "TimeSignature",
    "chord_symbol",
    "validate_sections",
    "validate_timeline",
]
