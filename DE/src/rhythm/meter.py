"""Raw beats and downbeats -> meter segments. Pure (numpy only).

The system never guesses a default meter: when it cannot tell, the result is
``status="unknown"``, never 4/4.
"""

from itertools import groupby, pairwise
from typing import Literal

import numpy as np

from src.analysis_contract.models import MeterSegment, RhythmAnalysis, TimeSignature
from src.rhythm.domain import RawRhythm

MIN_BEATS = 8
MIN_DOWNBEATS = 2
SNAP_MS = 70  # a downbeat further than this from every beat is dropped
THIRDS_OVER_HALF = 1.12
THIRD_BALANCE_RATIO = 0.75
CONFIDENT_BEAT = 0.5
MIN_CONFIDENT_RUN = 4
SUPPORT_FRACTION = 0.25
TEMPO_SPLIT = 0.04
UNSURE = 0.75
# A beat tracked at 250 ms is the eighth note of a 7/8 bar (240 BPM); the brief's
# "< 250 ms" would exclude exactly that, so the boundary is inclusive with a little slack.
EIGHTH_BEAT_MAX_MS = 260
# Below this the onsets cannot tell halves from thirds: Task 6 saw +-20 ms of beat jitter flip
# a 4/4 song to 12/8 at confidence 0.06. The division is then 2, the compound reading is offered
# as the alternative and the meter confidence is capped.
DIVISION_FLOOR = 0.25
UNSURE_CAP = 0.5  # meter_confidence when another reading is about as likely
CONTRAST_SURE = 0.5  # a decoded bar contrast at or above this costs the meter no confidence

_ACCENTS = {
    (5, 8): (0, 2),
    (7, 8): (0, 2, 4),
    (6, 8): (0, 3),
    (9, 8): (0, 3, 6),
    (12, 8): (0, 3, 6, 9),
}
_OTHER_READING = {
    (3, 4): (6, 8),
    (6, 8): (3, 4),
    (4, 4): (12, 8),
    (12, 8): (4, 4),
    (2, 4): (6, 8),
}


def unknown_rhythm(detector: str) -> RhythmAnalysis:
    return RhythmAnalysis(
        status="unknown",
        beats_ms=(),
        downbeat_activation=(),
        downbeats_ms=(),
        segments=(),
        meter_confidence=0.0,
        detector=detector,
    )


def _peak(env: np.ndarray, t_s: float, fps: float) -> float:
    i = round(t_s * fps)
    lo, hi = max(i - 1, 0), min(i + 2, len(env))
    return float(env[lo:hi].max()) if lo < hi else 0.0


def beat_division(
    onset_env: np.ndarray, fps: float, beats_s: np.ndarray
) -> tuple[Literal[2, 3], float]:
    """Whether each beat splits in two or three, and how clearly the onsets say so."""
    halves, third_1, third_2 = [], [], []
    for a, b in pairwise(beats_s):
        d = b - a
        halves.append(_peak(onset_env, a + d / 2, fps))
        third_1.append(_peak(onset_env, a + d / 3, fps))
        third_2.append(_peak(onset_env, a + 2 * d / 3, fps))
    if not halves:
        return 2, 0.0
    half = float(np.median(halves))
    t1_med = float(np.median(third_1))
    t2_med = float(np.median(third_2))
    third = float(np.sqrt(max(0.0, t1_med * t2_med)))
    top = max(half, third)
    confidence = 0.0 if top <= 0 else float(np.clip(abs(third - half) / top, 0.0, 1.0))
    if third > half * THIRDS_OVER_HALF and min(t1_med, t2_med) > half * THIRD_BALANCE_RATIO:
        return 3, confidence
    return 2, confidence


def first_confident_beat_s(
    beats_s: np.ndarray,
    beat_act: np.ndarray,
    onset_env: np.ndarray,
    fps: float,
) -> float | None:
    """First beat of the earliest ``MIN_CONFIDENT_RUN``-beat stretch both played and heard."""
    beats = np.asarray(beats_s, dtype=float)
    if len(beats) < MIN_CONFIDENT_RUN or len(beat_act) != len(beats):
        return None
    peaks = np.array([_peak(onset_env, float(t), fps) for t in beats], dtype=float)
    typical = float(np.median(peaks)) if len(peaks) else 0.0
    support = (
        np.clip(peaks / (SUPPORT_FRACTION * typical), 0.0, 1.0)
        if typical > 0
        else np.zeros(len(peaks), dtype=float)
    )
    sure = np.minimum(np.clip(np.asarray(beat_act, dtype=float), 0.0, 1.0), support)
    ok = sure >= CONFIDENT_BEAT
    for idx in range(0, len(beats) - MIN_CONFIDENT_RUN + 1):
        if bool(np.all(ok[idx : idx + MIN_CONFIDENT_RUN])):
            return float(beats[idx])
    return None


def active_beat_start(
    beats_s: np.ndarray,
    downbeats_s: np.ndarray,
    beat_act: np.ndarray,
    onset_env: np.ndarray,
    fps: float,
) -> float | None:
    """First downbeat at or after ``first_confident_beat_s``."""
    start = first_confident_beat_s(beats_s, beat_act, onset_env, fps)
    if start is None:
        return None
    dbs = np.asarray(downbeats_s, dtype=float)
    valid = dbs[dbs >= start - 1e-6]
    if valid.size == 0:
        return None
    return float(valid[0])


def _bar_starts(beat_idx: list[int], n_beats: int) -> tuple[list[int], int]:
    """Every downbeat's beat index (plus splits of bars holding 2x or 3x their neighbours')
    and how many leading bars are complete. A trailing partial bar still starts at its
    downbeat but is not counted."""
    counts = [b - a for a, b in pairwise(beat_idx)]
    tail = n_beats - beat_idx[-1]
    tail_complete = tail == counts[-1]
    if tail_complete:
        counts.append(tail)
    starts: list[int] = []
    for i, c in enumerate(counts):
        starts.append(beat_idx[i])
        neighbours = [counts[j] for j in (i - 1, i + 1) if 0 <= j < len(counts)]
        if neighbours and len(set(neighbours)) == 1:
            m = neighbours[0]
            if m >= 2 and c in (2 * m, 3 * m):  # a missed downbeat
                starts.extend(beat_idx[i] + m * k for k in range(1, c // m))
    if not tail_complete:
        starts.append(beat_idx[-1])
    return starts, len(starts) - (0 if tail_complete else 1)


def _runs(counts: list[int]) -> list[list[int]]:
    """Bar-index runs of equal counts; a lone bar not between equal neighbours joins a neighbour."""
    runs = [[i for i, _ in g] for _, g in groupby(enumerate(counts), key=lambda p: p[1])]
    out: list[list[int]] = []
    for k, run in enumerate(runs):
        between_equal = 0 < k < len(runs) - 1 and counts[runs[k - 1][-1]] == counts[runs[k + 1][-1]]
        if len(run) == 1 and not between_equal and (out or k + 1 < len(runs)):
            if out:
                out[-1] = out[-1] + run
            else:
                runs[k + 1] = run + runs[k + 1]
            continue
        out.append(run)
    return out


def _tempo_cuts(bar_tempos: list[float]) -> list[int]:
    """Offsets where two bars in a row leave the running tempo by more than 4 %."""
    cuts, start = [], 0
    for i in range(1, len(bar_tempos)):
        ref = float(np.median(bar_tempos[start:i]))
        pair = bar_tempos[i : i + 2]
        if len(pair) == 2 and all(abs(t - ref) / ref > TEMPO_SPLIT for t in pair):
            cuts.append(i)
            start = i
    return cuts


def _meter(bpb: int, division: int, interval_ms: float) -> TimeSignature:
    if division == 3:
        return TimeSignature(numerator=bpb * 3, denominator=8)
    if bpb in (5, 7) and interval_ms <= EIGHTH_BEAT_MAX_MS:
        return TimeSignature(numerator=bpb, denominator=8)
    return TimeSignature(numerator=bpb, denominator=4)


def _snap(beats_ms: np.ndarray, downbeats_ms: np.ndarray) -> list[int]:
    idx: set[int] = set()
    for d in downbeats_ms:
        j = int(np.argmin(np.abs(beats_ms - d)))
        if abs(beats_ms[j] - d) <= SNAP_MS:
            idx.add(j)
    return sorted(idx)


def build_rhythm(
    raw: RawRhythm,
    onset_env: np.ndarray,
    fps: float,
    *,
    confident_from_s: float | None = None,
    pickup_from_s: float | None = None,
    contrast: float | None = None,
    alternative_beats_per_bar: int | None = None,
    max_confidence: float = 1.0,
) -> RhythmAnalysis:
    """Meter segments from beats and downbeats.

    The keyword arguments come from the bar decoder (``src.rhythm.decoder``): beats and bars
    before ``confident_from_s`` are dropped (except confident pickup beats from ``pickup_from_s``),
    a weak bar ``contrast`` lowers the confidence, a runner-up bar length becomes the
    ``alternative`` and ``max_confidence`` caps the confidence (an unclear meter switch).
    """
    if len(raw.beats_s) < MIN_BEATS or len(raw.downbeats_s) < MIN_DOWNBEATS:
        return unknown_rhythm(raw.detector)
    if len(raw.downbeat_activation) != len(raw.beats_s):
        return unknown_rhythm(raw.detector)
    beats_ms = np.round(np.asarray(raw.beats_s, dtype=float) * 1000).astype(int)
    keep = np.concatenate(([True], np.diff(beats_ms) > 0))
    beats_ms = beats_ms[keep]
    activation = np.clip(np.asarray(raw.downbeat_activation, dtype=float)[keep], 0.0, 1.0)
    downbeats_ms = np.round(np.asarray(raw.downbeats_s, dtype=float) * 1000)
    if confident_from_s is not None:  # owner: bars before the main part only where confident
        start_ms = round(confident_from_s * 1000)
        beat_start_ms = round(pickup_from_s * 1000) if pickup_from_s is not None else start_ms
        kept = beats_ms >= beat_start_ms
        beats_ms, activation = beats_ms[kept], activation[kept]
        downbeats_ms = downbeats_ms[downbeats_ms >= start_ms - SNAP_MS]
    down_idx = _snap(beats_ms, downbeats_ms)
    if len(beats_ms) < MIN_BEATS or len(down_idx) < MIN_DOWNBEATS:
        return unknown_rhythm(raw.detector)

    starts, n_bars = _bar_starts(down_idx, len(beats_ms))
    ends = [*starts[1:], len(beats_ms)]
    counts = [e - s for s, e in zip(starts[:n_bars], ends, strict=False)]
    beats_s = beats_ms / 1000
    global_division, global_conf = beat_division(onset_env, fps, beats_s)

    def bar_tempo(i: int) -> float:  # from this bar's beat gaps, closing on the next downbeat
        gaps = np.diff(beats_ms[starts[i] : min(ends[i] + 1, len(beats_ms))])
        return 60000 / float(np.median(gaps))

    pieces: list[list[int]] = []  # the bars of each segment, tempo splits applied
    for run in _runs(counts):  # complete bars only
        cuts = [0, *_tempo_cuts([bar_tempo(i) for i in run]), len(run)]
        pieces += [run[a:b] for a, b in pairwise(cuts)]

    segments: list[MeterSegment] = []
    readings: list[tuple[int, float, bool]] = []  # per segment: division, interval, floored
    agree = 0
    weighted_conf = 0.0
    for k, bars in enumerate(pieces):
        bpb = max({counts[i] for i in bars}, key=lambda c: sum(counts[i] == c for i in bars))
        agree += sum(counts[i] == bpb for i in bars)
        lo = starts[bars[0]]
        hi = starts[pieces[k + 1][0]] if k + 1 < len(pieces) else len(beats_ms)
        gaps = np.diff(beats_ms[lo : min(hi + 1, len(beats_ms))])
        interval = float(np.median(gaps))
        even = np.abs(gaps - interval) <= 1  # an even grid, rounded to whole milliseconds
        run = len(gaps) if even.all() else int(np.argmin(even))
        if run >= max(8, 0.5 * len(gaps)):
            interval = float(beats_ms[lo + run] - beats_ms[lo]) / run  # its exact beat
        if len(bars) >= 4:
            division, conf = beat_division(onset_env, fps, beats_s[lo:hi])
        else:  # fewer than four bars is too little evidence for its own division
            division, conf = global_division, global_conf
        floored = conf < DIVISION_FLOOR
        if floored:  # never a confident x/8 from jitter
            division = 2
        readings.append((division, interval, floored))
        weighted_conf += conf * len(bars)
        try:
            meter = _meter(bpb, division, interval)
            segments.append(
                MeterSegment(
                    start_bar=bars[0],
                    time_signature=meter,
                    beats_per_bar=bpb,
                    tempo_bpm=60000 / interval,
                    accents=_ACCENTS.get((meter.numerator, meter.denominator), (0,)),
                )
            )
        except ValueError:  # a meter or tempo the contract rejects: say so, do not invent one
            return unknown_rhythm(raw.detector)

    confidence = agree / n_bars * weighted_conf / n_bars
    if contrast is not None:
        confidence *= min(1.0, contrast / CONTRAST_SURE)
    confidence = float(np.clip(min(confidence, max_confidence), 0.0, 1.0))
    main_k = int(np.argmax([len(b) for b in pieces]))
    main = segments[main_k].time_signature
    division, interval, floored = readings[main_k]
    other = _OTHER_READING.get((main.numerator, main.denominator))
    compound = TimeSignature(numerator=other[0], denominator=other[1]) if other else None
    by_length = None
    if alternative_beats_per_bar and alternative_beats_per_bar != segments[main_k].beats_per_bar:
        try:
            by_length = _meter(alternative_beats_per_bar, division, interval)
        except ValueError:
            by_length = None
    alternative = None
    if floored:
        confidence = min(confidence, UNSURE_CAP)
        alternative = compound
    elif by_length is not None and by_length != main:
        confidence = min(confidence, UNSURE_CAP)
        alternative = by_length
    elif confidence < UNSURE:
        alternative = compound
    try:
        return RhythmAnalysis(
            status="detected",
            beats_ms=tuple(int(x) for x in beats_ms),
            downbeat_activation=tuple(float(x) for x in activation),
            downbeats_ms=tuple(int(beats_ms[s]) for s in starts),
            segments=tuple(segments),
            meter_confidence=confidence,
            alternative=alternative,
            detector=raw.detector,
        )
    except ValueError:
        return unknown_rhythm(raw.detector)
