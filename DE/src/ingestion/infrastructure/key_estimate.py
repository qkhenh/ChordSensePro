"""Krumhansl-Kessler key estimate from chord events."""

from __future__ import annotations

import math
from collections.abc import Sequence

from src.analysis_contract.models import ChordEvent, KeyEstimate
from src.ingestion.application.demo_audio import chord_pitch_classes
from src.shared.domain.value_objects import RootNote

_KK_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_KK_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]


def _pearson(a: Sequence[float], b: Sequence[float]) -> float:
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den > 0 else 0.0


def estimate_key(events: Sequence[ChordEvent]) -> KeyEstimate:
    chroma = [0.0] * 12
    for e in events:
        c = e.confidence
        trust = 1.0 if c is None else (c.root + c.quality + c.extension) / 3
        for pc in chord_pitch_classes(e.chord):
            chroma[pc] += (e.end_ms - e.start_ms) * trust
    if not any(chroma):
        return KeyEstimate(tonic=RootNote.C, mode="major", confidence=0)
    scores = []
    for tonic in range(12):
        for mode, profile in (("major", _KK_MAJOR), ("minor", _KK_MINOR)):
            rotated = [profile[(pc - tonic) % 12] for pc in range(12)]
            scores.append((_pearson(chroma, rotated), tonic, mode))
    scores.sort(key=lambda s: -s[0])
    (r1, tonic, mode), (r2, _, _) = scores[0], scores[1]
    confidence = 0.0 if r1 <= 0 else min(max((r1 - r2) / r1, 0.0), 1.0)
    return KeyEstimate(tonic=RootNote.from_semitone(tonic), mode=mode, confidence=confidence)
