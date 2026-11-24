"""Bar lengths, meter changes and the confident start, decoded from per-beat activations.

A beat model's peak-picked downbeats are not trusted as they are (Task 6: over-firing on 3/4,
eighth-level 6/8, a missed meter change, bars in a drumless intro). Instead a Viterbi pass
over (bar length, position) states picks the bar lines that best explain the per-beat
downbeat activation, and only the stretch where both the bar lines and the beats are clear is
kept. When nothing is clear the result is ``unknown``, never a guessed 4/4.

Pure (numpy only): the beat model and the onset envelope are computed elsewhere.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from src.analysis_contract.models import RhythmAnalysis
from src.rhythm.domain import RawRhythm
from src.rhythm.meter import MIN_BEATS, SNAP_MS, beat_division, build_rhythm, unknown_rhythm

CANDIDATES = (2, 3, 4, 5, 6, 7)
SWITCH_COST = 8.0  # nats for a new bar of a different length
ACTIVATION_CLIP = (0.02, 0.98)
WINDOW_BARS = 4
CONFIDENT_CONTRAST = 0.25  # bar starts must stand out by this much within the window ...
CONFIDENT_BEAT = 0.5  # ... and the beats there must be this sure
MIN_CONTRAST = 0.15  # below this over the whole song nothing is confident
# A runner-up bar length whose own best path is within this many nats per beat of the decoded
# path: a third beat at 0.4-0.6 between clear 0.95 downbeats makes 2 and 4 this close.
ALT_MARGIN_PER_BEAT = 0.1
# A change of bar length is only stated with full confidence when the bar lines are clear
# (CONFIDENT_CONTRAST) over WINDOW_BARS bars on both sides of it; otherwise the meter is capped
# below "sure" (owner: never confidently wrong).
UNCLEAR_SWITCH_CONFIDENCE = 0.5
# A bar length lasting fewer bars than this between two others (a lone 3/4 bar in 4/4) gets
# the same cap even when its bar lines look clear: Beat This! marked the synthetic
# meter_change bar four bars late with local contrast 0.75-0.93 (owner 2026-11-06).
SHORT_METER_BARS = 4

# A lone half bar (2 beats in 4/4) before the main run of bars is a phase slip, not a meter
# change, when the bars before it also show bar lines at the main run's phase with at least
# this mean activation: an intro marked every second beat (owner's "Phép Màu", 2026-11-11).
REPHASE_MIN_ACTIVATION = 0.25
# Lead-in beats trailing into a steady tempo (the model lags a soft entrance by up to a third of
# a beat) go back on the steady grid when the onsets are there rather than at the tracked beats.
LEAD_FIT_BEATS = 32
LEAD_MAX_BEATS = 16
LEAD_STEADY = 0.05  # the fitted stretch stays within this fraction of a beat of its line
LEAD_MAX_DEVIATION = 0.4  # a lead-in beat further than this from the grid is another count
LEAD_MIN_DEVIATION = 0.08  # ... and one closer than this needs no moving
LEAD_ONSET_REACH_S = 0.045  # onsets this far from a time still count for it
LEAD_ONSET_GAIN = 1.0  # the grid must carry at least the onset strength of the beats
# A steady stretch: beats within this fraction of a beat of one even grid, at least this many
# and this share of the song.
STEADY_TOLERANCE = 0.06
STEADY_MIN_BEATS = 32
STEADY_MIN_SHARE = 0.5
STEADY_FIT_BEATS = 8  # fewer beats on the line than this give no tempo to refine

EIGHTH_MAX_S = 0.3  # a tracked beat shorter than this may be the eighth of a compound meter
REGROUP_CONFIDENCE = 0.5
MIN_BEAT_RATIO = 0.45  # a beat closer than this fraction of the median beat gap is a duplicate
DOUBLE_TEMPO_MAX_S = 0.46  # tracked beats faster than ~130.4 BPM may be double-tempo eighths
GAP_RATIO = 1.5  # a beat gap this many local beats long has beats missing
GAP_CONTEXT = 4  # beat gaps either side that set the local beat
FILLED_DOWNBEAT = 0.5  # a filled beat says nothing either way about a bar line
# A beat counts as heard when its onset reaches this fraction of the song's median beat onset.
# Pad-only intros sit near 0.001 of it, quiet but played intros at 0.3-0.6.
SUPPORT_FRACTION = 0.25
# Beat accents (onset strength over its local median) that repeat every 3 beats while the bars
# are 2 or 4 beats long (or every 2 against 3-beat bars) mean the bar lines and the music
# disagree, as in a 12/8 tracked as a quarter-note hemiola; the meter is then unknown.
ACCENT_CONTEXT = 8
ACCENT_MIN = 0.3
ACCENT_MARGIN = 0.3
_ACCENT_LAGS = {2: (2, 3), 4: (2, 3), 3: (3, 2)}  # bar length -> (own lag, conflicting lag)


@dataclass(frozen=True)
class DecodedBars:
    downbeats_s: np.ndarray  # bar starts on the winning path, from confident_from_s on
    confident_from_s: float | None  # None: no confident stretch -> the caller returns unknown
    contrast: float  # 0..1, mean downbeat activation on bar starts minus elsewhere
    alternative_beats_per_bar: int | None  # runner-up bar length when its score is within margin


def _viterbi(
    activation: np.ndarray, candidates: Sequence[int], switch_cost: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Per beat: bar length and position on the best path, and the path's log score."""
    a = np.clip(activation, *ACTIVATION_CLIP)
    bar_len = np.array([b for b in candidates for _ in range(b)])
    pos = np.array([k for b in candidates for k in range(b)])
    starts = np.flatnonzero(pos == 0)
    ends = np.flatnonzero(pos == bar_len - 1)
    inner = np.flatnonzero(pos > 0)
    cost = switch_cost * (1 - np.eye(len(candidates)))  # [to, from]
    emission = np.where(pos[None, :] == 0, np.log(a)[:, None], np.log(1 - a)[:, None])
    score = emission[0].copy()
    back = np.zeros((len(a), len(pos)), dtype=int)
    for i in range(1, len(a)):
        prev = np.empty(len(pos), dtype=int)
        prev[inner] = inner - 1  # the position advances by one each beat
        options = score[ends][None, :] - cost  # a new bar may change length
        best = np.argmax(options, axis=1)
        prev[starts] = ends[best]
        new = score[prev]
        new[starts] = options[np.arange(len(candidates)), best]
        score = new + emission[i]
        back[i] = prev
    state = int(np.argmax(score))
    total = float(score[state])
    path = np.empty(len(a), dtype=int)
    for i in range(len(a) - 1, -1, -1):
        path[i] = state
        state = back[i][state]
    return bar_len[path], pos[path], total


def _contrast(a: np.ndarray, starts: np.ndarray, lo: int, hi: int) -> float:
    is_start = np.zeros(hi - lo, dtype=bool)
    inside = starts[(starts >= lo) & (starts < hi)]
    is_start[inside - lo] = True
    if is_start.all() or not is_start.any():
        return 0.0
    seg = a[lo:hi]
    return float(np.clip(seg[is_start].mean() - seg[~is_start].mean(), 0.0, 1.0))


def _confident_start(a: np.ndarray, starts: np.ndarray, sure: np.ndarray | None) -> int | None:
    """Index into ``starts`` of the first bar from which a 4-bar window is clear."""
    n = len(a)
    for j, s in enumerate(starts):
        e = starts[j + WINDOW_BARS] if j + WINDOW_BARS < len(starts) else n
        if _contrast(a, starts, s, e) < CONFIDENT_CONTRAST:
            continue
        if sure is not None:
            bar_end = starts[j + 1] if j + 1 < len(starts) else n
            # the start bar itself must be heard, or one unheard bar rides on three clear ones
            if sure[s:e].mean() < CONFIDENT_BEAT or sure[s:bar_end].mean() < CONFIDENT_BEAT:
                continue
        return j
    return None


def _alternative(
    a: np.ndarray, starts: np.ndarray, candidates: Sequence[int], switch_cost: float
) -> int | None:
    lengths = np.diff(starts)
    if len(lengths) == 0:
        return None
    main = int(np.bincount(lengths).argmax())
    _, _, free = _viterbi(a, candidates, switch_cost)
    others = [(_viterbi(a, (b,), switch_cost)[2], b) for b in candidates if b != main]
    if not others:
        return None
    score, other = max(others)
    return other if (free - score) / len(a) <= ALT_MARGIN_PER_BEAT else None


def _coalesce_two_four(kept: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Merge runs of 2-beat half-bars into 4-beat bars when the song is in 4/4 or the alternating
    half-bar downbeats are weaker than the true bar starts."""
    if len(kept) < 5:
        return kept
    lengths = np.diff(kept)
    has_four = bool((lengths == 4).any())
    drop: set[int] = set()
    i = 0
    while i < len(lengths):
        if lengths[i] != 2:
            i += 1
            continue
        j = i
        while j < len(lengths) and lengths[j] == 2:
            j += 1
        count = j - i
        if count >= 4:
            even = kept[i:j:2]
            odd = kept[i + 1 : j : 2]
            even_mean = float(a[even].mean())
            odd_mean = float(a[odd].mean())
            if has_four or (abs(even_mean - odd_mean) >= 0.05 and min(even_mean, odd_mean) < 0.85):
                stop = j + 1 if j == len(lengths) else j
                if even_mean >= odd_mean:
                    for k in range(i + 1, stop, 2):
                        drop.add(k)
                else:
                    for k in range(i + 2, stop, 2):
                        drop.add(k)
        i = j
    if not drop:
        return kept
    mask = np.ones(len(kept), dtype=bool)
    for k in drop:
        mask[k] = False
    return kept[mask]


def _rephase_half_bar_intro(kept: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Bar lines before a lone half bar moved to the phase of the bars after it.

    Only when the bars before it are fewer than the equal bars after it, all of the same
    length, and already show bar lines at the later phase; the beats left over at the start
    become the pickup.
    """
    lengths = np.diff(kept)
    if len(lengths) < 3:
        return kept
    main = int(np.bincount(lengths).argmax())
    if main % 2 or main < 4:
        return kept
    odd = np.flatnonzero(lengths != main)
    if len(odd) == 0 or lengths[odd[0]] != main // 2 or odd[0] == 0:
        return kept
    j = int(odd[0])
    after = int(odd[1]) - j - 1 if len(odd) > 1 else len(lengths) - j - 1
    if after <= j:
        return kept
    moved = np.arange(int(kept[j + 1]) - main, int(kept[0]) - 1, -main)[::-1]
    if len(moved) == 0 or float(a[moved].mean()) < REPHASE_MIN_ACTIVATION:
        return kept
    return np.concatenate((moved, kept[j + 1 :]))


def decode_bars(
    beats_s: np.ndarray,
    downbeat_activation: np.ndarray,
    beat_activation: np.ndarray | None,
    *,
    candidates: Sequence[int] = CANDIDATES,
    switch_cost: float = SWITCH_COST,
) -> DecodedBars:
    beats = np.asarray(beats_s, dtype=float)
    a = np.clip(np.asarray(downbeat_activation, dtype=float), 0.0, 1.0)
    nothing = np.array([], dtype=float)
    if len(a) != len(beats) or len(a) < 2 * min(candidates):
        return DecodedBars(nothing, None, 0.0, None)
    _, pos, _ = _viterbi(a, candidates, switch_cost)
    starts = np.flatnonzero(pos == 0)
    overall = _contrast(a, starts, 0, len(a))
    sure = None
    if beat_activation is not None and len(beat_activation) == len(a):
        sure = np.clip(np.asarray(beat_activation, dtype=float), 0.0, 1.0)
    first = _confident_start(a, starts, sure) if overall >= MIN_CONTRAST else None
    if first is None:
        return DecodedBars(nothing, None, overall, None)
    kept = starts[first:]
    if switch_cost > 0 and 4 in candidates:
        kept = _coalesce_two_four(kept, a)
    kept = _rephase_half_bar_intro(kept, a)
    s0 = int(kept[0])
    return DecodedBars(
        downbeats_s=beats[kept],
        confident_from_s=float(beats[s0]),
        contrast=_contrast(a, kept, s0, len(a)),
        alternative_beats_per_bar=_alternative(a[s0:], kept - s0, candidates, switch_cost),
    )


def switches_are_clear(downbeat_activation: np.ndarray, bar_starts: np.ndarray) -> bool:
    """Whether every change of bar length has clear bar lines on both sides of it.

    ``bar_starts`` are beat indices of the decoded bar starts; the last one may start a
    partial bar and is never a switch.
    """
    a = np.clip(np.asarray(downbeat_activation, dtype=float), 0.0, 1.0)
    starts = np.asarray(bar_starts, dtype=int)
    lengths = np.diff(starts)
    for j in range(1, len(lengths)):
        if lengths[j] == lengths[j - 1]:
            continue
        before = _contrast(a, starts, int(starts[max(j - WINDOW_BARS, 0)]), int(starts[j]))
        after_end = int(starts[min(j + WINDOW_BARS, len(starts) - 1)])
        after = _contrast(a, starts, int(starts[j]), after_end)
        if min(before, after) < CONFIDENT_CONTRAST:
            return False
    return True


def has_short_interior_meter(bar_starts: np.ndarray) -> bool:
    """Whether a bar length between two others lasts fewer than ``SHORT_METER_BARS`` bars.

    ``bar_starts`` are beat indices of the decoded bar starts; the last one may start a
    partial bar and is not counted.
    """
    lengths = np.diff(np.asarray(bar_starts, dtype=int))
    if len(lengths) == 0:
        return False
    run_ends = np.flatnonzero(np.diff(lengths)) + 1
    runs = np.diff(np.concatenate(([0], run_ends, [len(lengths)])))
    return bool((runs[1:-1] < SHORT_METER_BARS).any())


def _peaks(onset_env: np.ndarray, fps: float, times_s: np.ndarray, reach: int = 1) -> np.ndarray:
    """Onset strength at each time (maximum over +-1 frame, as ``meter.beat_division``)."""
    out = np.zeros(len(times_s))
    for k, t in enumerate(times_s):
        i = round(float(t) * fps)
        lo, hi = max(i - reach, 0), min(i + reach + 1, len(onset_env))
        out[k] = float(onset_env[lo:hi].max()) if lo < hi else 0.0
    return out


def onset_support(onset_env: np.ndarray, fps: float, beats_s: np.ndarray) -> np.ndarray:
    """Per beat 0..1: whether the audio has an onset there (a beat in a pad is not heard)."""
    peaks = _peaks(onset_env, fps, beats_s)
    typical = float(np.median(peaks)) if len(peaks) else 0.0
    if typical <= 0:
        return np.zeros(len(peaks))
    return np.clip(peaks / (SUPPORT_FRACTION * typical), 0.0, 1.0)


def accent_conflict(
    onset_env: np.ndarray, fps: float, beats_s: np.ndarray, beats_per_bar: int
) -> bool:
    lags = _ACCENT_LAGS.get(beats_per_bar)
    peaks = _peaks(onset_env, fps, beats_s)
    if lags is None or len(peaks) == 0:
        return False
    heard = np.flatnonzero(peaks >= SUPPORT_FRACTION * np.median(peaks))
    if len(heard) == 0:
        return False
    peaks = peaks[heard[0] : heard[-1] + 1]  # silent edges would swamp the accents
    if len(peaks) < 4 * WINDOW_BARS:
        return False
    local = np.array(
        [
            np.median(peaks[max(i - ACCENT_CONTEXT, 0) : i + ACCENT_CONTEXT + 1])
            for i in range(len(peaks))
        ]
    )
    z = np.where(local > 0, peaks / np.where(local > 0, local, 1.0) - 1.0, 0.0)
    z = z - z.mean()
    var = float(np.mean(z * z))
    if var <= 0:
        return False
    own, other = (float(np.mean(z[:-lag] * z[lag:])) / var for lag in lags)
    return other >= ACCENT_MIN and other - own >= ACCENT_MARGIN


def fill_gaps(raw: RawRhythm) -> RawRhythm:
    """Evenly spaced beats where the model skipped some (a gap of several local beats).

    A filled beat is neutral about bar lines (activation 0.5) and was not heard by the model
    (beat activation 0).
    """
    beats = np.asarray(raw.beats_s, dtype=float)
    if len(beats) < 3:
        return raw
    gaps = np.diff(beats)
    inserts: list[tuple[int, np.ndarray]] = []
    for i, gap in enumerate(gaps):
        context = np.concatenate(
            (gaps[max(i - GAP_CONTEXT, 0) : i], gaps[i + 1 : i + 1 + GAP_CONTEXT])
        )
        if len(context) == 0:
            continue
        local = float(np.median(context))
        count = round(gap / local) if local > 0 else 0
        if gap > GAP_RATIO * local and count >= 2:
            inserts.append((i + 1, beats[i] + gap * np.arange(1, count) / count))
    if not inserts:
        return raw
    where = np.concatenate([np.full(len(t), i) for i, t in inserts])
    times = np.concatenate([t for _, t in inserts])
    beat_act = raw.beat_activation
    if beat_act is not None and len(beat_act) == len(beats):
        beat_act = np.insert(np.asarray(beat_act, dtype=float), where, 0.0)
    return replace(
        raw,
        beats_s=np.insert(beats, where, times),
        downbeat_activation=np.insert(
            np.asarray(raw.downbeat_activation, dtype=float), where, FILLED_DOWNBEAT
        ),
        beat_activation=beat_act,
    )


def regroup_compound(raw: RawRhythm, onset_env: np.ndarray, fps: float) -> RawRhythm:
    """Eighths of a compound meter merged three by three into dotted-quarter beats.

    Only when the tracked beat is shorter than 300 ms and the onsets say the merged beat
    divides in three (``beat_division`` on every third beat, confidence >= 0.5). The phase is
    the one whose beats carry the most downbeat activation; a merged beat's activations are the
    maximum of its three.
    """
    beats = np.asarray(raw.beats_s, dtype=float)
    act = np.asarray(raw.downbeat_activation, dtype=float)
    if len(beats) < 9 or len(act) != len(beats) or np.median(np.diff(beats)) >= EIGHTH_MAX_S:
        return raw
    phase = int(np.argmax([act[p::3].sum() for p in range(3)]))
    merged = beats[phase::3]
    division, confidence = beat_division(onset_env, fps, merged)
    if division != 3 or confidence < REGROUP_CONFIDENCE:
        return raw
    groups = np.arange(0, len(beats) - phase, 3)
    beat_act = raw.beat_activation
    if beat_act is not None and len(beat_act) == len(beats):
        beat_act = np.maximum.reduceat(np.asarray(beat_act, dtype=float)[phase:], groups)
    downbeats = np.asarray(raw.downbeats_s, dtype=float)
    on_merged = [d for d in downbeats if np.min(np.abs(merged - d)) * 1000 <= SNAP_MS]
    return replace(
        raw,
        beats_s=merged,
        downbeats_s=np.array(on_merged, dtype=float),
        downbeat_activation=np.maximum.reduceat(act[phase:], groups),
        beat_activation=beat_act,
    )


def dedup_beats(
    raw_or_beats: RawRhythm | np.ndarray,
    beat_act: np.ndarray | None = None,
    downbeat_act: np.ndarray | None = None,
) -> RawRhythm | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop duplicate beats closer than ``MIN_BEAT_RATIO`` of the median beat gap, keeping the
    beat with higher activation."""
    if isinstance(raw_or_beats, RawRhythm):
        raw = raw_or_beats
        beats = np.asarray(raw.beats_s, dtype=float)
        if len(beats) < 3:
            return raw
        b_act = (
            np.asarray(raw.beat_activation, dtype=float)
            if raw.beat_activation is not None and len(raw.beat_activation) == len(beats)
            else np.asarray(raw.downbeat_activation, dtype=float)
        )
        d_act = np.asarray(raw.downbeat_activation, dtype=float)
        min_gap = float(np.median(np.diff(beats))) * MIN_BEAT_RATIO
        keep: list[int] = [0]
        for idx in range(1, len(beats)):
            prev = keep[-1]
            if beats[idx] - beats[prev] < min_gap:
                if b_act[idx] > b_act[prev]:
                    keep[-1] = idx
            else:
                keep.append(idx)
        if len(keep) == len(beats):
            return raw
        kept = np.asarray(keep, dtype=int)
        return replace(
            raw,
            beats_s=beats[kept],
            downbeat_activation=d_act[kept],
            beat_activation=(
                np.asarray(raw.beat_activation, dtype=float)[kept]
                if raw.beat_activation is not None and len(raw.beat_activation) == len(beats)
                else raw.beat_activation
            ),
        )
    beats = np.asarray(raw_or_beats, dtype=float)
    b_act = np.asarray(beat_act, dtype=float) if beat_act is not None else np.ones(len(beats))
    d_act = (
        np.asarray(downbeat_act, dtype=float) if downbeat_act is not None else np.zeros(len(beats))
    )
    if len(beats) < 3:
        return beats, b_act, d_act
    min_gap = float(np.median(np.diff(beats))) * MIN_BEAT_RATIO
    keep = [0]
    for idx in range(1, len(beats)):
        prev = keep[-1]
        if beats[idx] - beats[prev] < min_gap:
            if b_act[idx] > b_act[prev]:
                keep[-1] = idx
        else:
            keep.append(idx)
    kept = np.asarray(keep, dtype=int)
    return beats[kept], b_act[kept], d_act[kept]


def decimate_double_tempo(raw: RawRhythm, onset_env: np.ndarray, fps: float) -> RawRhythm:
    """Halve double-tempo beats (> 130.4 BPM in simple division) when strong downbeats recur
    every 8 tracked beats (7..9)."""
    beats = np.asarray(raw.beats_s, dtype=float)
    d_act = np.asarray(raw.downbeat_activation, dtype=float)
    if (
        len(beats) < 16
        or len(d_act) != len(beats)
        or float(np.median(np.diff(beats))) >= DOUBLE_TEMPO_MAX_S
    ):
        return raw
    division, _ = beat_division(onset_env, fps, beats)
    if division != 2:
        return raw
    strong_db = np.flatnonzero(d_act >= 0.50)
    if strong_db.size < 4 or not (7.0 <= float(np.median(np.diff(strong_db))) <= 9.0):
        return raw
    phase = int(strong_db[0] % 2)
    beat_act = (
        np.asarray(raw.beat_activation, dtype=float)[phase::2]
        if raw.beat_activation is not None and len(raw.beat_activation) == len(beats)
        else raw.beat_activation
    )
    downbeats = np.asarray(raw.downbeats_s, dtype=float)
    decimated = beats[phase::2]
    on_decimated = [d for d in downbeats if np.min(np.abs(decimated - d)) * 1000 <= SNAP_MS]
    return replace(
        raw,
        beats_s=decimated,
        downbeats_s=np.array(on_decimated, dtype=float),
        downbeat_activation=d_act[phase::2],
        beat_activation=beat_act,
    )


def straighten_lead_in(raw: RawRhythm, onset_env: np.ndarray, fps: float) -> RawRhythm:
    """Lead-in beats that trail into a steady tempo, put back on that tempo's grid.

    The first ``LEAD_FIT_BEATS`` beats that keep a steady tempo give a line; the beats before
    them move onto it when each is the same beat count (within ``LEAD_MAX_DEVIATION``), all
    are off it on the same side (a tracker locking in) and the onsets sit on the line at least
    as much as on the tracked beats.
    """
    beats = np.asarray(raw.beats_s, dtype=float)
    if len(beats) < LEAD_FIT_BEATS + 2:
        return raw
    for j in range(min(LEAD_MAX_BEATS, len(beats) - LEAD_FIT_BEATS) + 1):
        k = np.arange(j, j + LEAD_FIT_BEATS)
        step, origin = np.polyfit(k, beats[k], 1)
        if step > 0 and np.abs(beats[k] - (step * k + origin)).max() <= LEAD_STEADY * step:
            break
    else:
        return raw
    if j == 0:
        return raw
    lead = np.arange(j)
    grid = step * lead + origin
    deviation = np.abs(beats[lead] - grid) / step
    if grid[0] < 0 or not LEAD_MIN_DEVIATION <= deviation.max() <= LEAD_MAX_DEVIATION:
        return raw
    far = deviation >= LEAD_MIN_DEVIATION  # a beat that hardly moves says nothing either way
    reach = max(1, round(LEAD_ONSET_REACH_S * fps))  # a soft entrance has no sharp onset
    on_grid = float(_peaks(onset_env, fps, grid[far], reach).sum())
    on_beats = float(_peaks(onset_env, fps, beats[lead][far], reach).sum())
    signs = np.sign(beats[lead] - grid)[far]
    converging = bool((signs == signs[0]).all())  # a tracker locking in, not a free intro
    if not converging or on_grid < LEAD_ONSET_GAIN * on_beats:
        return raw
    moved = beats.copy()
    moved[lead] = grid
    downbeats = np.asarray(raw.downbeats_s, dtype=float).copy()
    for i in lead:  # a peak-picked downbeat on a moved beat moves with it
        near = np.flatnonzero(np.abs(downbeats - beats[i]) * 1000 <= SNAP_MS)
        downbeats[near] = grid[i]
    return replace(raw, beats_s=moved, downbeats_s=downbeats)


def _longest_run(mask: np.ndarray) -> tuple[int, int]:
    """Start and end (exclusive) of the longest run of True."""
    best, start = (0, 0), None
    for i, on in enumerate([*mask.tolist(), False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


def regularize_steady_beats(raw: RawRhythm) -> RawRhythm:
    """Beats of a steady stretch put on one even grid, at a whole BPM when the song is at one.

    A recording made to a click has one tempo; the tracked beats jitter around it by 10-20 ms,
    which reads as 72.2, 72.6, 71.4 from bar to bar and makes the click uneven (owner
    2026-11-11). The longest run of beats staying within ``STEADY_TOLERANCE`` of a beat of one
    line is moved onto that line; the line takes the nearest whole BPM when the beats fit it as
    well. Beats outside the run (a slowing ending, a free intro) keep their times.
    """
    beats = np.asarray(raw.beats_s, dtype=float)
    n = len(beats)
    if n < STEADY_MIN_BEATS:
        return raw
    k = np.arange(n)
    step = float(np.median(np.diff(beats)))
    lo, hi = 0, n
    for _ in range(4):  # fit, keep the beats on the line, fit again
        residual = beats - k * step
        origin = float(np.median(residual[lo:hi]))
        lo, hi = _longest_run(np.abs(residual - origin) <= STEADY_TOLERANCE * step)
        if hi - lo < STEADY_FIT_BEATS:
            return raw
        step = float(np.polyfit(k[lo:hi], beats[lo:hi], 1)[0])
    needed = max(STEADY_MIN_BEATS, STEADY_MIN_SHARE * n)
    whole = 60.0 / round(60.0 / step)
    for candidate in (whole, step):
        residual = beats - k * candidate
        origin = float(np.median(residual[lo:hi]))
        on_line = np.abs(residual - origin) <= STEADY_TOLERANCE * candidate
        on_line[:lo] = on_line[hi:] = False
        run = _longest_run(on_line)
        if run[1] - run[0] >= needed and run[1] - run[0] >= 0.9 * (hi - lo):
            lo, hi = run
            break
    else:
        return raw
    moved = beats.copy()
    moved[lo:hi] = origin + k[lo:hi] * candidate
    if (lo > 0 and moved[lo] <= moved[lo - 1]) or (hi < n and moved[hi - 1] >= moved[hi]):
        return raw
    downbeats = np.asarray(raw.downbeats_s, dtype=float).copy()
    for i in range(lo, hi):  # a peak-picked downbeat on a moved beat moves with it
        near = np.flatnonzero(np.abs(downbeats - beats[i]) * 1000 <= SNAP_MS)
        downbeats[near] = moved[i]
    return replace(raw, beats_s=moved, downbeats_s=downbeats)


def decode_rhythm(raw: RawRhythm, onset_env: np.ndarray, fps: float) -> RhythmAnalysis:
    """Model output -> contract rhythm: dedup close beats, fill skipped beats, merge compound
    eighths, guard double-tempo, even out a steady tempo, straighten the lead-in, decode the
    bar lines, keep the confident stretch (plus pickup anacrusis) and build the meter segments."""
    if len(raw.beats_s) < MIN_BEATS or len(raw.downbeat_activation) != len(raw.beats_s):
        return unknown_rhythm(raw.detector)
    deduped = dedup_beats(raw)
    if not isinstance(deduped, RawRhythm):  # dedup_beats returns its argument's kind
        return unknown_rhythm(raw.detector)
    raw = decimate_double_tempo(
        regroup_compound(fill_gaps(deduped), onset_env, fps), onset_env, fps
    )
    raw = straighten_lead_in(regularize_steady_beats(raw), onset_env, fps)
    beats = np.asarray(raw.beats_s, dtype=float)
    sure = onset_support(onset_env, fps, beats)
    if raw.beat_activation is not None and len(raw.beat_activation) == len(beats):
        sure = np.minimum(np.clip(np.asarray(raw.beat_activation, dtype=float), 0.0, 1.0), sure)
    bars = decode_bars(beats, raw.downbeat_activation, sure)
    if bars.confident_from_s is None or len(bars.downbeats_s) < 2:
        return unknown_rhythm(raw.detector)
    idx = np.searchsorted(beats, bars.downbeats_s)
    beats_per_bar = int(np.bincount(np.diff(idx)).argmax())
    if accent_conflict(onset_env, fps, beats[idx[0] :], beats_per_bar):
        return unknown_rhythm(raw.detector)
    first_db_idx = int(idx[0])
    heard_before = np.flatnonzero(sure[:first_db_idx] >= CONFIDENT_BEAT)
    pickup_idx = first_db_idx
    if 0 < heard_before.size < beats_per_bar:
        while (
            pickup_idx > 0
            and first_db_idx - pickup_idx < beats_per_bar - 1
            and sure[pickup_idx - 1] >= CONFIDENT_BEAT
        ):
            pickup_idx -= 1
    pickup_from_s = float(beats[pickup_idx])
    return build_rhythm(
        replace(raw, downbeats_s=bars.downbeats_s),
        onset_env,
        fps,
        confident_from_s=bars.confident_from_s,
        pickup_from_s=pickup_from_s,
        contrast=bars.contrast,
        alternative_beats_per_bar=bars.alternative_beats_per_bar,
        max_confidence=(
            1.0
            if switches_are_clear(raw.downbeat_activation, idx)
            and not has_short_interior_meter(idx)
            else UNCLEAR_SWITCH_CONFIDENCE
        ),
    )
