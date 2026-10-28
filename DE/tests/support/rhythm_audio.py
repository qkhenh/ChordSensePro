"""Synthetic songs whose beats, downbeats, meters and sections are known exactly.

Each song is drums (kick on every downbeat, snare on secondary accents, hi-hat on
every subdivision) over a sustained chord pad, so an onset-based analysis can hear the
meter. The pad changes chord on every downbeat, as harmony does in real music (the main
downbeat cue a music-trained model learns): each section label cycles its own 2-4 chord
progression (``PROGRESSIONS``, indices into ``CHORDS``) from its first bar, and a progression's
first chord appears in no other progression, so the chord also changes at every section
boundary. The pad-only pre-roll of ``drumless_intro_4_4`` has no beats, so it holds one chord
(``PREROLL_CHORD``).

``beats_ms`` is the tracked beat: the quarter note for x/4, the dotted quarter for
6/8 and 12/8 (2 and 4 beats per bar, 3 hi-hats per beat) and the eighth note for
7/8 (7 beats per bar, accents grouped 2+2+3: kick on eighth 0, snare on 2 and 4).

Tempo of the tracked beat per song (interval in ms):
    4_4 100 BPM (600), 3_4 120 (500), 6_8 70 dotted-quarters (857.14),
    12_8 60 dotted-quarters (1000), 7_8 eighth at 240 (250),
    meter_change 100 BPM, tempo_change 100 -> 120 BPM (600 -> 500) at bar 9,
    drumless_intro_4_4 100 BPM after 8 s of pad.

Section plans, bars each (the last section takes the rest):
    4_4, 3_4, 6_8, 7_8, tempo_change: intro 2, verse 4, chorus 4, outro rest.
    12_8 (10 bars): intro 1, verse 3, chorus 3, outro rest.
    meter_change: intro 4, verse 4, chorus 9 (the 3/4 bar sits at the verse end),
    drumless_intro_4_4: intro = the 8 s pad, then verse 4, chorus 4, outro rest.
"""

from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

import numpy as np

from src.analysis_contract.models import SectionLabel, TimeSignature

SR = 22050
SongName = Literal[
    "4_4",
    "3_4",
    "6_8",
    "12_8",
    "7_8",
    "meter_change",
    "tempo_change",
    "silence",
    "drumless_intro_4_4",
]


@dataclass(frozen=True)
class SyntheticSong:
    name: str
    samples: np.ndarray  # mono float32
    sr: int
    beats_ms: list[int]
    downbeats_ms: list[int]
    meters: list[tuple[int, TimeSignature, int]]  # (start_bar, meter, beats_per_bar)
    sections: list[tuple[int, int, SectionLabel]]


@dataclass(frozen=True)
class _Bar:
    numerator: int
    denominator: int
    beats: int  # tracked beats in the bar
    sub: int  # hi-hats per tracked beat
    beat_ms: float
    snares: tuple[int, ...]  # beat indices (besides 0) that get a snare


def _bars(num: int, den: int, beats: int, sub: int, beat_ms: float, snares, count: int):
    return [_Bar(num, den, beats, sub, beat_ms, tuple(snares))] * count


_X4 = {  # name -> (numerator, denominator, beats, sub, beat_ms, snares, bars)
    "4_4": (4, 4, 4, 2, 600.0, (1, 3), 16),
    "3_4": (3, 4, 3, 2, 500.0, (1, 2), 24),
    "6_8": (6, 8, 2, 3, 60000 / 70, (1,), 20),
    "12_8": (12, 8, 4, 3, 1000.0, (2,), 10),
    "7_8": (7, 8, 7, 2, 250.0, (2, 4), 20),
}
_INTRO_PLAN = [
    (SectionLabel.INTRO, 2),
    (SectionLabel.VERSE, 4),
    (SectionLabel.CHORUS, 4),
    (SectionLabel.OUTRO, None),
]
_SHORT_PLAN = [
    (SectionLabel.INTRO, 1),
    (SectionLabel.VERSE, 3),
    (SectionLabel.CHORUS, 3),
    (SectionLabel.OUTRO, None),
]
_PREROLL_MS = 8000
CHORDS = [
    (220.0, 277.18, 329.63),  # 0 A
    (196.0, 246.94, 293.66),  # 1 G
    (174.61, 220.0, 261.63),  # 2 F
    (261.63, 329.63, 392.0),  # 3 C
    (293.66, 349.23, 440.0),  # 4 Dm
    (164.81, 196.0, 246.94),  # 5 Em
    (233.08, 293.66, 349.23),  # 6 Bb
]
PROGRESSIONS: dict[SectionLabel, tuple[int, ...]] = {
    SectionLabel.INTRO: (5, 1),
    SectionLabel.VERSE: (0, 1, 2, 1),
    SectionLabel.CHORUS: (3, 2, 4, 1),
    SectionLabel.OUTRO: (6, 2),
}
PREROLL_CHORD = 4


def _plan(name: str) -> tuple[list[_Bar], list[tuple[SectionLabel, int | None]], int]:
    """Bars, section plan (label, bars) and the pad-only pre-roll in ms."""
    if name in _X4:
        num, den, beats, sub, beat_ms, snares, count = _X4[name]
        plan = _SHORT_PLAN if name == "12_8" else _INTRO_PLAN
        return _bars(num, den, beats, sub, beat_ms, snares, count), plan, 0
    four = _Bar(4, 4, 4, 2, 600.0, (1, 3))
    if name == "meter_change":
        three = _Bar(3, 4, 3, 2, 600.0, (1, 2))
        bars = [four] * 8 + [three] + [four] * 8
        plan = [
            (SectionLabel.INTRO, 4),
            (SectionLabel.VERSE, 4),
            (SectionLabel.CHORUS, None),
        ]
        return bars, plan, 0
    if name == "tempo_change":
        fast = _Bar(4, 4, 4, 2, 500.0, (1, 3))
        return [four] * 8 + [fast] * 10, _INTRO_PLAN, 0
    if name == "drumless_intro_4_4":
        return [four] * 12, _INTRO_PLAN[1:], _PREROLL_MS
    raise ValueError(f"unknown synthetic song {name!r}")


def _env(n: int, decay_s: float) -> np.ndarray:
    return np.exp(-np.arange(n) / (decay_s * SR))


def _kick(rng: np.random.Generator) -> np.ndarray:
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    phase = 2 * np.pi * (50 * t + 100 * 0.04 * (1 - np.exp(-t / 0.04)))
    click = np.zeros(n)
    m = int(0.004 * SR)
    click[:m] = rng.uniform(-1, 1, m) * 3.0 * _env(m, 0.003)  # the beater's attack
    return 0.9 * np.cos(phase) * _env(n, 0.07) + click


def _snare(rng: np.random.Generator) -> np.ndarray:
    n = int(0.2 * SR)
    t = np.arange(n) / SR
    body = rng.uniform(-1, 1, n) * 0.6 + 0.4 * np.cos(2 * np.pi * 190 * t)
    return 0.7 * body * _env(n, 0.06)


def _hat(rng: np.random.Generator) -> np.ndarray:
    n = int(0.05 * SR)
    noise = np.diff(rng.uniform(-1, 1, n + 1))  # crude high-pass
    return 0.25 * noise * _env(n, 0.012)


def _mix(out: np.ndarray, clip: np.ndarray, at_s: float) -> None:
    i = round(at_s * SR)
    j = min(len(out), i + len(clip))
    if i < len(out):
        out[i:j] += clip[: j - i]


def _pad(total: int, changes: list[tuple[float, int]]) -> np.ndarray:
    """Sustained triads (``(start_ms, chord index)`` each, the first from 0), crossfaded over
    100 ms at each change, faded in at the start."""
    t = np.arange(total) / SR
    pad = np.zeros(total)
    edges = [0.0, *(c[0] for c in changes[1:]), total * 1000 / SR + 1]
    for (a, b), (_, chord) in zip(pairwise(edges), changes, strict=True):
        lo, hi = max(int((a - 60) * SR / 1000), 0), min(int((b + 60) * SR / 1000) + 1, total)
        ts = t[lo:hi]
        tone = sum(np.sin(2 * np.pi * f * ts) for f in CHORDS[chord]) / 3
        ms = ts * 1000
        gate = np.clip((ms - a) / 100 + 0.5, 0, 1) * np.clip((b - ms) / 100 + 0.5, 0, 1)
        pad[lo:hi] += 0.08 * tone * gate
    return pad * np.clip(t / 0.5, 0, 1)


def synth(name: SongName, seed: int = 0) -> SyntheticSong:
    if name == "silence":
        rng = np.random.default_rng(seed)
        noise = (rng.uniform(-1, 1, 30 * SR) * 1e-5).astype(np.float32)
        return SyntheticSong(name, noise, SR, [], [], [], [])

    rng = np.random.default_rng(seed)
    bars, plan, preroll = _plan(name)
    kick, snare = _kick(rng), _snare(rng)

    beats: list[int] = []
    downbeats: list[int] = []
    meters: list[tuple[int, TimeSignature, int]] = []
    bar_starts_ms: list[float] = []
    t_ms = float(preroll)
    drums: list[tuple[float, np.ndarray]] = []
    for index, bar in enumerate(bars):
        meter = TimeSignature(numerator=bar.numerator, denominator=bar.denominator)
        if not meters or meters[-1][1:] != (meter, bar.beats):
            meters.append((index, meter, bar.beats))
        bar_starts_ms.append(t_ms)
        for b in range(bar.beats):
            beat_at = t_ms + b * bar.beat_ms
            beats.append(round(beat_at))
            if b == 0:
                downbeats.append(round(beat_at))
                drums.append((beat_at, kick))
            elif b in bar.snares:
                drums.append((beat_at, snare))
            for s in range(bar.sub):
                drums.append((beat_at + s * bar.beat_ms / bar.sub, _hat(rng)))
        t_ms += bar.beats * bar.beat_ms

    total = round(t_ms * SR / 1000) + SR  # one second of tail
    end_ms = round(total * 1000 / SR)

    sections: list[tuple[int, int, SectionLabel]] = []
    chords: list[tuple[float, int]] = []  # (start_ms, chord): one per bar, plus the pre-roll's
    bar_i = 0
    if preroll:
        sections.append((0, preroll, SectionLabel.INTRO))
        chords.append((0.0, PREROLL_CHORD))
    for label, count in plan:
        start = round(bar_starts_ms[bar_i]) if bar_i or preroll else 0
        first = bar_i
        bar_i = len(bars) if count is None else bar_i + count
        stop = end_ms if bar_i >= len(bars) else round(bar_starts_ms[bar_i])
        sections.append((0 if not sections else start, stop, label))
        progression = PROGRESSIONS[label]
        chords += [
            (bar_starts_ms[b], progression[(b - first) % len(progression)])
            for b in range(first, min(bar_i, len(bars)))
        ]

    out = _pad(total, chords)
    for at_ms, clip in drums:
        _mix(out, clip, at_ms / 1000)
    out /= max(1.0, float(np.abs(out).max()))  # never clip when written as PCM
    return SyntheticSong(name, out.astype(np.float32), SR, beats, downbeats, meters, sections)
