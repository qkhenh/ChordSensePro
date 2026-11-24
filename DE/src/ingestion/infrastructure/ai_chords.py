"""Turn the model service's ``/predict`` segments into beat-snapped contract chord events."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from src.analysis_contract.legacy import nearest_valid
from src.analysis_contract.models import (
    ChordEvent,
    ChordLabelDTO,
    Confidence,
    chord_symbol,
)
from src.shared.domain.value_objects import ChordExtension, ChordQuality, RootNote

NO_BASS = 12
SNAP_FRACTION = 0.25
MIN_SEGMENT_BEATS = 0.5

_QUALITIES = list(ChordQuality)
_EXTENSIONS = list(ChordExtension)


@dataclass(frozen=True)
class AiSegment:
    start_ms: int
    end_ms: int
    root_id: int
    quality_id: int
    ext_id: int
    bass_id: int
    confidence: float


def parse_predict(payload: dict[str, Any]) -> list[AiSegment]:
    """Segments of a ``/predict`` payload, without silent ones or ones with no root."""
    segments: list[AiSegment] = []
    for raw in payload.get("chords", []):
        if raw.get("silent") or int(raw["root_id"]) < 0:
            continue
        segments.append(
            AiSegment(
                start_ms=round(float(raw["start_ms"])),
                end_ms=round(float(raw["end_ms"])),
                root_id=int(raw["root_id"]),
                quality_id=int(raw["quality_id"]),
                ext_id=int(raw["ext_id"]),
                bass_id=int(raw.get("bass_id", NO_BASS)),
                confidence=float(raw.get("confidence", 0.0)),
            )
        )
    return segments


def to_label(seg: AiSegment) -> ChordLabelDTO:
    quality, extension = nearest_valid(_QUALITIES[seg.quality_id], _EXTENSIONS[seg.ext_id])
    root = RootNote.from_semitone(seg.root_id)
    bass = None
    if 0 <= seg.bass_id < NO_BASS and seg.bass_id != seg.root_id:
        bass = RootNote.from_semitone(seg.bass_id)
    return ChordLabelDTO(root=root, quality=quality, extension=extension, bass=bass)


def _beat_gap(beats: Sequence[int], t: float) -> float:
    """Gap between the two beats around ``t`` (the neighbouring gap beyond the ends)."""
    i = bisect_left(beats, t)
    i = min(max(i, 1), len(beats) - 1)
    return float(beats[i] - beats[i - 1])


def _snap(t: int, beats: Sequence[int]) -> int:
    gap = _beat_gap(beats, t)
    i = bisect_left(beats, t)
    candidates = beats[max(i - 1, 0) : i + 1]
    nearest = min(candidates, key=lambda b: (abs(b - t), b))  # ties: the earlier beat
    # Note: t equidistant from its two bracketing beats is gap / 2 away, more than the
    # gap / 4 limit, so the tie rule never decides a snap; it only keeps this deterministic.
    return nearest if abs(nearest - t) <= SNAP_FRACTION * gap else t


def _merge_short(segs: list[AiSegment], beats: Sequence[int]) -> list[AiSegment]:
    segs = list(segs)
    while len(segs) > 1:
        short = [
            i
            for i, s in enumerate(segs)
            if s.end_ms - s.start_ms
            < MIN_SEGMENT_BEATS * _beat_gap(beats, (s.start_ms + s.end_ms) / 2)
        ]
        if not short:
            break
        i = min(short, key=lambda k: segs[k].end_ms - segs[k].start_ms)
        s = segs[i]
        prev = segs[i - 1] if i > 0 and segs[i - 1].end_ms == s.start_ms else None
        nxt = segs[i + 1] if i + 1 < len(segs) and segs[i + 1].start_ms == s.end_ms else None
        # Only a neighbour touching the short segment may absorb it; otherwise it is dropped.
        if prev is not None and (nxt is None or prev.confidence >= nxt.confidence):
            segs[i - 1] = replace(prev, end_ms=s.end_ms)
        elif nxt is not None:
            segs[i + 1] = replace(nxt, start_ms=s.start_ms)
        del segs[i]
    return segs


def snap_to_beats(segs: list[AiSegment], beats_ms: Sequence[int]) -> list[AiSegment]:
    """Snap every start and end to a nearby beat, then absorb segments shorter than half a beat.

    A gap between two segments wider than half a beat survives; a narrower one closes.
    """
    beats = sorted(beats_ms)
    if len(beats) < 2 or not segs:
        return list(segs)
    out: list[AiSegment] = []
    for s in segs:
        start, end = _snap(s.start_ms, beats), _snap(s.end_ms, beats)
        if out:
            prev, prev_orig_end = out[-1], segs[len(out) - 1].end_ms
            if s.start_ms - prev_orig_end <= MIN_SEGMENT_BEATS * _beat_gap(beats, s.start_ms):
                start = prev.end_ms
            start = max(start, prev.end_ms)
        out.append(replace(s, start_ms=start, end_ms=max(end, start)))
    return _merge_short(out, beats)


def to_events(segs: list[AiSegment], duration_ms: int) -> tuple[ChordEvent, ...]:
    merged: list[tuple[int, int, ChordLabelDTO, float]] = []
    for s in segs:
        start, end = max(s.start_ms, 0), min(s.end_ms, duration_ms)
        if end <= start:
            continue
        label = to_label(s)
        if merged and merged[-1][1] == start and merged[-1][2] == label:
            m_start, m_end, _, m_conf = merged[-1]
            total = (m_end - m_start) + (end - start)
            conf = (m_conf * (m_end - m_start) + s.confidence * (end - start)) / total
            merged[-1] = (m_start, end, label, conf)
        else:
            merged.append((start, end, label, s.confidence))
    events = []
    for n, (start, end, label, conf) in enumerate(merged, start=1):
        c = min(max(conf, 0.0), 1.0)
        events.append(
            ChordEvent(
                event_id=f"e{n:04d}",
                start_ms=start,
                end_ms=end,
                chord=label,
                symbol=chord_symbol(label),
                confidence=Confidence(root=c, quality=c, extension=c),
            )
        )
    return tuple(events)
