"""Raw structure-model sections become contract sections on bar lines (pure)."""

import bisect
import re
from collections.abc import Sequence
from itertools import pairwise

from src.analysis_contract.models import SectionLabel, SongSection
from src.rhythm.domain import RawSection

_DROPPED = {"start", "end", "silence"}
_LABELS: dict[str, SectionLabel] = {
    "intro": "intro",
    "verse": "verse",
    "prechorus": "pre_chorus",
    "chorus": "chorus",
    "bridge": "bridge",
    "solo": "solo",
    "inst": "instrumental",
    "instrumental": "instrumental",
    "break": "instrumental",
    "outro": "outro",
}
_GAP_WITHOUT_BARS_MS = 2000


def _map_label(raw: str) -> SectionLabel | None:
    key = re.sub(r"[\s_\-]+", "", raw.lower())
    if key in _DROPPED:
        return None
    return _LABELS.get(key, "instrumental")


def _snap(ms: float, downbeats: Sequence[int]) -> int:
    if not downbeats:
        return round(ms)
    i = bisect.bisect_left(downbeats, ms)
    candidates = downbeats[max(i - 1, 0) : i + 1]
    return min(candidates, key=lambda d: (abs(d - ms), d))


def _bar_ms(downbeats: Sequence[int]) -> int:
    if len(downbeats) < 2:
        return _GAP_WITHOUT_BARS_MS
    gaps = sorted(b - a for a, b in pairwise(downbeats))
    return gaps[len(gaps) // 2]


def to_sections(
    raw: list[RawSection], downbeats_ms: Sequence[int], duration_ms: int
) -> tuple[SongSection, ...]:
    downbeats = sorted(downbeats_ms)
    bar_ms = _bar_ms(downbeats)
    max_gap = bar_ms - 1 if downbeats else _GAP_WITHOUT_BARS_MS

    pieces: list[list] = []  # [start, end, label, confidence]
    for r in sorted(raw, key=lambda r: r.start_s):
        label = _map_label(r.label)
        if label is None:
            continue
        start = min(max(_snap(r.start_s * 1000, downbeats), 0), duration_ms)
        end = min(max(_snap(r.end_s * 1000, downbeats), 0), duration_ms)
        if end > start:
            pieces.append([start, end, label, r.confidence])

    # Neighbours never overlap; a small gap (a dropped start/end piece) is closed.
    for cur, nxt in pairwise(pieces):
        if nxt[0] < cur[1] or nxt[0] - cur[1] <= max_gap:
            cur[1] = nxt[0]
    pieces = [p for p in pieces if p[1] > p[0]]

    merged: list[list] = []
    for p in pieces:
        last = merged[-1] if merged else None
        if last and last[2] == p[2] and last[1] == p[0]:
            last[1] = p[1]
            confs = [c for c in (last[3], p[3]) if c is not None]
            last[3] = min(confs) if confs else None
        else:
            merged.append(p)

    totals: dict[str, int] = {}
    for p in merged:
        totals[p[2]] = totals.get(p[2], 0) + 1
    seen: dict[str, int] = {}
    out: list[SongSection] = []
    for start, end, label, conf in merged:
        seen[label] = seen.get(label, 0) + 1
        number = seen[label] if totals[label] > 1 else None
        out.append(
            SongSection(start_ms=start, end_ms=end, label=label, number=number, confidence=conf)
        )
    return tuple(out)
