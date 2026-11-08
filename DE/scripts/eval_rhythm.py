"""Measure a beat model (and a structure model) on songs whose answers are known.

    rtk uv run python scripts/eval_rhythm.py --model beat_this --audio-dir <dir>
    rtk uv run python scripts/eval_rhythm.py --model allin1 --audio-dir <dir> --reference <wav>
    rtk uv run python scripts/eval_rhythm.py --model beat_this --structure allin1 --audio-dir <dir>

Every ``<name>.wav`` in ``--audio-dir`` that has a ``<name>.answers.json`` beside it (see
``scripts/gen_rhythm_audio.py``) is run through ``BeatModel.track`` + ``decode_rhythm`` (and
``StructureModel.segment`` + ``to_sections``). Per song it prints: meter right/wrong,
downbeat F-measure (70 ms), tempo error %, section boundary hit rate (3 s) and seconds, then
a PASS/FAIL table for the Task 20 gates (``song_gate``).

``--reference`` (or ``RHYTHM_REFERENCE_AUDIO``) also checks the owner's reference song
"Đại lộ mặt trời": 4/4, 114 ± 1 BPM, a downbeat within 70 ms of 16.840 s (owner-approved
2026-10-28, replacing 17.000 s), one meter segment, and what the rhythm looks like before the
main part (a drumless intro and a pickup: bars there only where the model is confident).

The model wrappers below are throwaway spike code; the production adapters live in
``src/rhythm/infrastructure`` (Task 7). Product code never imports this script.
"""

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.analysis_contract.models import RhythmAnalysis, SongSection
from src.rhythm.decoder import decode_rhythm
from src.rhythm.domain import BeatModel, RawRhythm, RawSection, StructureModel
from src.rhythm.sections import to_sections

DOWNBEAT_WINDOW_MS = 70
SECTION_WINDOW_MS = 3000
ONSET_SR = 22050
ONSET_HOP = 512
REFERENCE_METER = (4, 4)
REFERENCE_BPM = 114.0
REFERENCE_BPM_TOLERANCE = 1.0
REFERENCE_DOWNBEAT_MS = 16840  # first downbeat of the main part
REFERENCE_SEGMENTS = 1


@dataclass(frozen=True)
class TimelinePart:
    """A stretch of a real song whose meter and bar length the owner gave us."""

    start_s: float
    end_s: float
    meter: tuple[int, int]
    bar_s: float


@dataclass(frozen=True)
class TimelineScore:
    bar_accuracy: tuple[float, ...]  # per part: right bars / bars the part holds, capped at 1
    boundary_error_s: tuple[float | None, ...]  # per later part: nearest meter change, or None
    passed: bool


# Owner, 2026-11-08: "Văn Mai Hương - Một Ngàn Nỗi Đau" is 4/4 at 126, 6/8 from 1:55 to 2:18,
# 4/4 again from 2:19 to 4:57, then free time (singer and piano rubato; not scored). The owner
# gave the 6/8 as "63": the beat model keeps the same 476 ms pulse through it and the onsets
# group it in threes (1428 ms) instead of twos (952 ms), so the eighth stays at 126 and a 6/8
# bar is 6 x 476 ms. Measured bar lines on that grid: 6/8 from 116.2 s, 4/4 back at 139.06 s.
PULSE_126_S = 60 / 126
MOT_NGAN_NOI_DAU = (
    TimelinePart(start_s=0.0, end_s=115.0, meter=(4, 4), bar_s=4 * PULSE_126_S),
    TimelinePart(start_s=115.0, end_s=138.0, meter=(6, 8), bar_s=6 * PULSE_126_S),
    TimelinePart(start_s=139.0, end_s=297.0, meter=(4, 4), bar_s=4 * PULSE_126_S),
)
TIMELINE_BAR_TOLERANCE = 0.05  # a bar is the right length within 5 %
TIMELINE_BOUNDARY_WINDOW_S = 2.0  # about one bar
TIMELINE_MIN_ACCURACY = 0.9

# Task 20 gates on the synthetic songs.
GATE_DOWNBEAT_F = 0.9
SIMPLE_GATE_SONGS = ("4_4", "3_4", "meter_change", "tempo_change")  # right meter per segment
COMPOUND_GATE_SONGS = ("6_8", "12_8", "7_8")  # right, unsure with the right alternative, unknown
UNSURE_CONFIDENCE = 0.75  # a wrong meter at or above this confidence is "confidently wrong"
DRUMLESS_SONG = "drumless_intro_4_4"
DRUMLESS_FIRST_BAR_MS = 7930  # no bars in the 8 s pad-only intro
SILENT_SONG = "silence"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _activation_at(prob: np.ndarray, fps: float, times_s: np.ndarray) -> np.ndarray:
    """Peak frame-wise downbeat probability within ±2 frames of each beat."""
    out = np.zeros(len(times_s))
    for k, t in enumerate(times_s):
        i = round(float(t) * fps)
        lo, hi = max(i - 2, 0), min(i + 3, len(prob))
        out[k] = float(prob[lo:hi].max()) if lo < hi else 0.0
    return np.clip(out, 0.0, 1.0)


def _refine(times_s: np.ndarray, logits: np.ndarray, fps: float) -> np.ndarray:
    """Sub-frame peak times (parabola through the peak frame and its neighbours).

    Peak-picked times sit on the 20 ms frame grid; a median of such gaps is 520 or 540 ms
    for a 526 ms beat (115.4 or 111.1 BPM), outside a 1 BPM tolerance.
    """
    out = np.asarray(times_s, dtype=float).copy()
    for k, t in enumerate(out):
        i = round(float(t) * fps)
        if 0 < i < len(logits) - 1:
            a, c, e = logits[i - 1], logits[i], logits[i + 1]
            den = a - 2 * c + e
            if den < 0:
                out[k] = (i + float(np.clip(0.5 * (a - e) / den, -0.5, 0.5))) / fps
    return out


class BeatThisModel:
    """Beat This! (CPJKU), checkpoint ``final0``, minimal peak-picking (no DBN, no meter prior)."""

    name = "beat_this-final0"
    fps = 50.0

    def __init__(self) -> None:
        from beat_this.inference import Audio2Frames
        from beat_this.model.postprocessor import Postprocessor

        self._frames = Audio2Frames(checkpoint_path="final0", device="cpu")
        self._post = Postprocessor(type="minimal")

    def track(self, audio_path: str) -> RawRhythm:
        import soundfile

        signal, sr = soundfile.read(audio_path, dtype="float32")
        beat_logits, down_logits = self._frames(signal, sr)
        beats, downbeats = self._post(beat_logits, down_logits)
        beat_l = beat_logits.cpu().numpy().astype(float)
        down_l = down_logits.cpu().numpy().astype(float)
        beats = _refine(np.asarray(beats, dtype=float), beat_l, self.fps)
        return RawRhythm(
            beats_s=beats,
            downbeats_s=_refine(np.asarray(downbeats, dtype=float), down_l, self.fps),
            downbeat_activation=_activation_at(_sigmoid(down_l), self.fps, beats),
            detector=self.name,
            beat_activation=_activation_at(_sigmoid(beat_l), self.fps, beats),
        )


class AllInOneModel:
    """All-In-One (allin1, via the ``all-in-one-infer`` fork), ``harmonix-all`` 8-fold ensemble.

    One run gives beats, downbeats and labelled sections; the result is kept per file so the
    structure call after the beat call costs nothing extra.
    """

    name = "allin1-harmonix-all"

    def __init__(self) -> None:
        import allin1_infer

        self._analyze = allin1_infer.analyze
        self._scratch = Path(tempfile.mkdtemp(prefix="allin1-"))
        self._cache: dict[str, object] = {}

    def _result(self, audio_path: str):
        if audio_path not in self._cache:
            self._cache[audio_path] = self._analyze(
                audio_path,
                device="cpu",
                include_activations=True,
                demix_dir=self._scratch / "demix",
                spec_dir=self._scratch / "spec",
                multiprocess=False,
            )
        return self._cache[audio_path]

    def track(self, audio_path: str) -> RawRhythm:
        r = self._result(audio_path)
        beats = np.asarray(r.beats, dtype=float)
        prob = np.asarray(r.activations["downbeat"], dtype=float)
        beat_prob = np.asarray(r.activations["beat"], dtype=float)
        return RawRhythm(
            beats_s=beats,
            downbeats_s=np.asarray(r.downbeats, dtype=float),
            downbeat_activation=_activation_at(prob, float(r.activation_fps), beats),
            detector=self.name,
            beat_activation=_activation_at(beat_prob, float(r.activation_fps), beats),
        )

    def segment(
        self, audio_path: str, beats_s: np.ndarray, downbeats_s: np.ndarray
    ) -> list[RawSection]:
        r = self._result(audio_path)
        return [RawSection(s.start, s.end, s.label, None) for s in r.segments]


def make_beat_model(name: str) -> BeatModel:
    return BeatThisModel() if name == "beat_this" else AllInOneModel()


def make_structure_model(name: str, beats: BeatModel) -> StructureModel | None:
    if name == "none":
        return None
    return beats if isinstance(beats, AllInOneModel) else AllInOneModel()


def onset_envelope(audio_path: str) -> tuple[np.ndarray, float]:
    import librosa

    y, sr = librosa.load(audio_path, sr=ONSET_SR, mono=True)
    return librosa.onset.onset_strength(y=y, sr=sr), sr / ONSET_HOP


def duration_ms(audio_path: str) -> int:
    import soundfile

    info = soundfile.info(audio_path)
    return round(info.frames / info.samplerate * 1000)


def to_rhythm(raw: RawRhythm, onset_env: np.ndarray, fps: float) -> RhythmAnalysis:
    """Model output -> contract rhythm; the same bar decoder for every model."""
    return decode_rhythm(raw, onset_env, fps)


@dataclass
class Run:
    raw: RawRhythm
    rhythm: RhythmAnalysis
    sections: tuple[SongSection, ...]
    wall_s: float
    cpu_s: float
    beat_s: float
    structure_s: float


def analyse(audio_path: str, beats: BeatModel, structure: StructureModel | None) -> Run:
    wall0, cpu0 = time.perf_counter(), time.process_time()
    raw = beats.track(audio_path)
    beat_s = time.perf_counter() - wall0
    env, fps = onset_envelope(audio_path)
    rhythm = to_rhythm(raw, env, fps)
    t1 = time.perf_counter()
    sections: tuple[SongSection, ...] = ()
    if structure is not None and rhythm.status == "detected":
        raw_sections = structure.segment(audio_path, raw.beats_s, raw.downbeats_s)
        sections = to_sections(raw_sections, rhythm.downbeats_ms, duration_ms(audio_path))
    structure_s = time.perf_counter() - t1
    return Run(
        raw=raw,
        rhythm=rhythm,
        sections=sections,
        wall_s=time.perf_counter() - wall0,
        cpu_s=time.process_time() - cpu0,
        beat_s=beat_s,
        structure_s=structure_s,
    )


def matched(truth: list[float], found: list[float], window: float) -> int:
    """One-to-one matches within the window (greedy on closest pairs)."""
    pairs = sorted(
        (abs(t - f), i, j)
        for i, t in enumerate(truth)
        for j, f in enumerate(found)
        if abs(t - f) <= window
    )
    used_t: set[int] = set()
    used_f: set[int] = set()
    for _, i, j in pairs:
        if i not in used_t and j not in used_f:
            used_t.add(i)
            used_f.add(j)
    return len(used_t)


def f_measure(truth: list[float], found: list[float], window: float) -> float:
    if not truth and not found:
        return 1.0
    if not truth or not found:
        return 0.0
    hits = matched(truth, found, window)
    precision, recall = hits / len(found), hits / len(truth)
    return 0.0 if hits == 0 else 2 * precision * recall / (precision + recall)


def _collapse(meters: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """(start_ms, numerator, denominator), neighbours with the same meter merged."""
    out: list[tuple[int, int, int]] = []
    for m in meters:
        if not out or out[-1][1:] != m[1:]:
            out.append(m)
    return out


def detected_meters(rhythm: RhythmAnalysis) -> list[tuple[int, int, int]]:
    return [
        (
            rhythm.downbeats_ms[s.start_bar],
            s.time_signature.numerator,
            s.time_signature.denominator,
        )
        for s in rhythm.segments
    ]


def meter_right(answers: dict, rhythm: RhythmAnalysis) -> bool:
    truth_meters = answers["meters"]
    if not truth_meters:
        return rhythm.status == "unknown"
    if rhythm.status != "detected":
        return False
    downbeats = answers["downbeats_ms"]
    truth = _collapse(
        [(downbeats[m["start_bar"]], m["numerator"], m["denominator"]) for m in truth_meters]
    )
    found = _collapse(detected_meters(rhythm))
    if [m[1:] for m in truth] != [m[1:] for m in found]:
        return False
    # every meter change lands on the right downbeat; the first start is the downbeat F's job
    return all(
        abs(t[0] - f[0]) <= DOWNBEAT_WINDOW_MS for t, f in zip(truth[1:], found[1:], strict=True)
    )


def tempo_error_pct(answers: dict, rhythm: RhythmAnalysis) -> float | None:
    """Median |segment tempo - true local tempo| / true, over the true beat gaps it covers."""
    beats = answers["beats_ms"]
    if rhythm.status != "detected" or len(beats) < 2:
        return None
    starts = [rhythm.downbeats_ms[s.start_bar] for s in rhythm.segments]
    errors = []
    for a, b in pairwise(beats):
        k = max(int(np.searchsorted(starts, a, side="right")) - 1, 0)
        true_bpm = 60000 / (b - a)
        errors.append(abs(rhythm.segments[k].tempo_bpm - true_bpm) / true_bpm * 100)
    return float(np.median(errors))


def section_hits(answers: dict, sections: tuple[SongSection, ...]) -> tuple[int, int]:
    truth = [s["start_ms"] for s in answers["sections"][1:]]
    found = [s.start_ms for s in sections[1:]]
    return matched(truth, found, SECTION_WINDOW_MS), len(truth)


def describe_meters(rhythm: RhythmAnalysis) -> str:
    if rhythm.status != "detected":
        return "unknown"
    return " ".join(
        f"{s.time_signature.numerator}/{s.time_signature.denominator}"
        f"@{rhythm.downbeats_ms[s.start_bar] / 1000:.2f}s({s.tempo_bpm:.1f})"
        for s in rhythm.segments
    )


def _meter_name(ts) -> str:
    return "-" if ts is None else f"{ts.numerator}/{ts.denominator}"


def song_gate(
    name: str, answers: dict, rhythm: RhythmAnalysis, ok: bool, down_f: float
) -> tuple[str, bool] | None:
    """(rule, passed) for a song the Task 20 gates name, else None."""
    if name in SIMPLE_GATE_SONGS:
        rule = f"right meter per segment, downbeat F >= {GATE_DOWNBEAT_F}"
        return rule, ok and down_f >= GATE_DOWNBEAT_F
    if name in COMPOUND_GATE_SONGS:
        truth = answers["meters"][0]
        alt = rhythm.alternative
        unsure_right = (
            rhythm.status == "detected"
            and rhythm.meter_confidence < UNSURE_CONFIDENCE
            and alt is not None
            and (alt.numerator, alt.denominator) == (truth["numerator"], truth["denominator"])
        )
        rule = f"right, or confidence < {UNSURE_CONFIDENCE} with the right alternative, or unknown"
        return rule, ok or unsure_right or rhythm.status == "unknown"
    if name == DRUMLESS_SONG:
        first = min(rhythm.downbeats_ms, default=None)
        rule = f"detected, no bars before {DRUMLESS_FIRST_BAR_MS / 1000:.2f} s"
        return rule, first is not None and first >= DRUMLESS_FIRST_BAR_MS
    if name == SILENT_SONG:
        return "unknown", rhythm.status == "unknown"
    return None


def print_gates(rows: list[dict]) -> None:
    print(f"\n{'song':<20} {'meter':<24} {'conf':>5} {'alt':>5} {'downF':>6} {'bars at':>8}  gate")
    for r in rows:
        if r["gate"] is None:
            continue
        first = "-" if r["first_bar_ms"] is None else f"{r['first_bar_ms'] / 1000:.2f}s"
        verdict = "PASS" if r["gate_pass"] else "FAIL"
        print(
            f"{r['song']:<20} {r['meters'][:24]:<24} {r['meter_confidence']:>5.2f} "
            f"{r['alternative']:>5} {r['downbeat_f']:>6.3f} {first:>8}  {verdict} ({r['gate']})"
        )


def evaluate_dir(audio_dir: Path, beats: BeatModel, structure: StructureModel | None) -> list:
    rows = []
    header = (
        f"{'song':<20} {'meter':<6} {'downF':>6} {'tempo%':>7} {'sect':>6} {'sec':>7}  detected"
    )
    print(header)
    for answers_path in sorted(audio_dir.glob("*.answers.json")):
        name = answers_path.name.removesuffix(".answers.json")
        wav = audio_dir / f"{name}.wav"
        if not wav.exists():
            continue
        answers = json.loads(answers_path.read_text())
        run = analyse(str(wav), beats, structure)
        ok = meter_right(answers, run.rhythm)
        down_f = f_measure(
            [float(x) for x in answers["downbeats_ms"]],
            [float(x) for x in run.rhythm.downbeats_ms],
            DOWNBEAT_WINDOW_MS,
        )
        tempo = tempo_error_pct(answers, run.rhythm)
        hits, total = section_hits(answers, run.sections) if structure else (0, 0)
        sect = f"{hits}/{total}" if structure else "-"
        tempo_s = "-" if tempo is None else f"{tempo:.2f}"
        gate = song_gate(name, answers, run.rhythm, ok, down_f)
        print(
            f"{name:<20} {'right' if ok else 'WRONG':<6} {down_f:>6.3f} {tempo_s:>7} "
            f"{sect:>6} {run.wall_s:>7.1f}  {describe_meters(run.rhythm)}"
        )
        rows.append(
            {
                "song": name,
                "meter_right": ok,
                "downbeat_f": round(down_f, 3),
                "tempo_error_pct": None if tempo is None else round(tempo, 2),
                "section_hits": [hits, total] if structure else None,
                "wall_s": round(run.wall_s, 2),
                "cpu_s": round(run.cpu_s, 2),
                "meters": describe_meters(run.rhythm),
                "meter_confidence": round(run.rhythm.meter_confidence, 3),
                "alternative": _meter_name(run.rhythm.alternative),
                "first_bar_ms": min(run.rhythm.downbeats_ms, default=None),
                "gate": None if gate is None else gate[0],
                "gate_pass": None if gate is None else bool(gate[1]),
                "sections": [(s.start_ms, s.label) for s in run.sections],
            }
        )
    print_gates(rows)
    return rows


def _main_segment(rhythm: RhythmAnalysis) -> int:
    ends = [s.start_bar for s in rhythm.segments[1:]] + [len(rhythm.downbeats_ms)]
    lengths = [e - s.start_bar for s, e in zip(rhythm.segments, ends, strict=True)]
    return int(np.argmax(lengths))


def check_reference(path: str, beats: BeatModel, structure: StructureModel | None) -> dict:
    run = analyse(path, beats, structure)
    r = run.rhythm
    print(f"\nreference {Path(path).name}: {run.wall_s:.1f} s wall, {run.cpu_s:.1f} s CPU")
    print(f"  beat model {run.beat_s:.1f} s, structure {run.structure_s:.1f} s")
    print(
        f"  status {r.status}; meters {describe_meters(r)}; confidence {r.meter_confidence:.2f}; "
        f"alternative {_meter_name(r.alternative)}"
    )
    out: dict = {"wall_s": round(run.wall_s, 1), "cpu_s": round(run.cpu_s, 1), "status": r.status}
    if r.status != "detected":
        print("  FAIL: rhythm unknown")
        return out | {"pass": False}
    main = r.segments[_main_segment(r)]
    meter = (main.time_signature.numerator, main.time_signature.denominator)
    meter_ok = meter == REFERENCE_METER
    tempo_ok = abs(main.tempo_bpm - REFERENCE_BPM) <= REFERENCE_BPM_TOLERANCE
    downbeats = np.asarray(r.downbeats_ms)
    nearest = int(downbeats[np.argmin(np.abs(downbeats - REFERENCE_DOWNBEAT_MS))])
    downbeat_ok = abs(nearest - REFERENCE_DOWNBEAT_MS) <= DOWNBEAT_WINDOW_MS
    segments_ok = len(r.segments) == REFERENCE_SEGMENTS
    before = REFERENCE_DOWNBEAT_MS - DOWNBEAT_WINDOW_MS
    raw_beats_before = int(np.sum(np.asarray(r.beats_ms) < before))
    model_downbeats_before = int(np.sum(run.raw.downbeats_s * 1000 < before))
    bars_before = [int(d) for d in downbeats if d < before]
    bar_ms = 60000 / REFERENCE_BPM * REFERENCE_METER[0]
    off_grid = [
        d
        for d in bars_before
        if abs((REFERENCE_DOWNBEAT_MS - d) / bar_ms - round((REFERENCE_DOWNBEAT_MS - d) / bar_ms))
        * bar_ms
        > DOWNBEAT_WINDOW_MS
    ]
    print(f"  meter {meter[0]}/{meter[1]}: {'PASS' if meter_ok else 'FAIL'}")
    print(f"  tempo {main.tempo_bpm:.2f} BPM: {'PASS' if tempo_ok else 'FAIL'}")
    print(f"  nearest downbeat {nearest} ms: {'PASS' if downbeat_ok else 'FAIL'}")
    print(f"  segments {len(r.segments)}: {'PASS' if segments_ok else 'FAIL'}")
    print(
        f"  bars start at {r.downbeats_ms[0] / 1000:.3f} s, beats at {r.beats_ms[0] / 1000:.3f} s"
    )
    print(
        f"  before {REFERENCE_DOWNBEAT_MS / 1000:.2f} s: {raw_beats_before} tracked beats, "
        f"{model_downbeats_before} model downbeats, {len(bars_before)} bars laid out "
        f"({len(off_grid)} off the 114-BPM grid)"
    )
    if bars_before:
        print(f"    bar starts before the main part (ms): {bars_before}")
    first_beats = [int(b) for b in r.beats_ms[:12]]
    print(f"    first tracked beats (ms): {first_beats}")
    if run.sections:
        labels = ", ".join(f"{s.label}@{s.start_ms / 1000:.1f}" for s in run.sections)
        print(f"  sections: {labels}")
    return out | {
        "meter": f"{meter[0]}/{meter[1]}",
        "tempo_bpm": round(main.tempo_bpm, 2),
        "nearest_downbeat_ms": nearest,
        "beats_before_main": raw_beats_before,
        "model_downbeats_before_main": model_downbeats_before,
        "bars_before_main": bars_before,
        "bars_before_main_off_grid": off_grid,
        "meters": describe_meters(r),
        "meter_confidence": round(r.meter_confidence, 3),
        "alternative": _meter_name(r.alternative),
        "segments": len(r.segments),
        "first_bar_ms": int(r.downbeats_ms[0]),
        "sections": [(s.start_ms, s.label) for s in run.sections],
        "pass": meter_ok and tempo_ok and downbeat_ok and segments_ok,
    }


def score_timeline(rhythm: RhythmAnalysis, parts: tuple[TimelinePart, ...]) -> TimelineScore:
    """How much of each annotated part has bars of the right length and meter, and how close
    a meter change lies to each part's start. Bars outside every part are not scored."""
    if rhythm.status != "detected":
        return TimelineScore((0.0,) * len(parts), (None,) * (len(parts) - 1), False)
    downs = np.asarray(rhythm.downbeats_ms, dtype=float) / 1000
    starts = [s.start_bar for s in rhythm.segments]
    meters = [(s.time_signature.numerator, s.time_signature.denominator) for s in rhythm.segments]
    segment_of = np.searchsorted(starts, np.arange(len(downs)), side="right") - 1
    accuracy = []
    for p in parts:
        right = sum(
            1
            for i in range(len(downs) - 1)
            if p.start_s <= downs[i] < p.end_s
            and abs(downs[i + 1] - downs[i] - p.bar_s) <= TIMELINE_BAR_TOLERANCE * p.bar_s
            and meters[segment_of[i]] == p.meter
        )
        expected = max(1, round((p.end_s - p.start_s) / p.bar_s))
        accuracy.append(min(1.0, right / expected))
    changes = downs[starts[1:]]
    errors: list[float | None] = []
    for p in parts[1:]:
        error = float(np.min(np.abs(changes - p.start_s))) if len(changes) else None
        ok = error is not None and error <= TIMELINE_BOUNDARY_WINDOW_S
        errors.append(round(error, 3) if ok else None)
    passed = all(a >= TIMELINE_MIN_ACCURACY for a in accuracy) and None not in errors
    return TimelineScore(tuple(accuracy), tuple(errors), passed)


def check_timeline(
    path: str, beats: BeatModel, structure: StructureModel | None, parts: tuple[TimelinePart, ...]
) -> dict:
    run = analyse(path, beats, structure)
    r = run.rhythm
    score = score_timeline(r, parts)
    print(f"\nmeter-change reference {Path(path).name}: {run.wall_s:.1f} s wall")
    print(f"  status {r.status}; confidence {r.meter_confidence:.2f}; meters {describe_meters(r)}")
    for p, a in zip(parts, score.bar_accuracy, strict=True):
        print(
            f"  {p.start_s:6.1f}-{p.end_s:6.1f} s {p.meter[0]}/{p.meter[1]} "
            f"({p.bar_s:.3f} s bars): {a:.0%} of bars right"
        )
    for p, e in zip(parts[1:], score.boundary_error_s, strict=True):
        found = "none" if e is None else f"{e:.2f} s off"
        print(f"  change at {p.start_s:.1f} s: {found}")
    print(f"  {'PASS' if score.passed else 'FAIL'}")
    return {
        "meters": describe_meters(r),
        "meter_confidence": round(r.meter_confidence, 3),
        "bar_accuracy": [round(a, 3) for a in score.bar_accuracy],
        "boundary_error_s": list(score.boundary_error_s),
        "pass": score.passed,
    }


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["beat_this", "allin1"], required=True)
    parser.add_argument("--structure", choices=["none", "allin1"], default=None)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--reference", default=os.environ.get("RHYTHM_REFERENCE_AUDIO"))
    parser.add_argument(
        "--meter-change-reference",
        default=os.environ.get("RHYTHM_METER_CHANGE_REFERENCE_AUDIO"),
        help='"Một Ngàn Nỗi Đau" as 44.1 kHz mono WAV (scored against MOT_NGAN_NOI_DAU)',
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)
    structure_name = args.structure or ("allin1" if args.model == "allin1" else "none")

    t0 = time.perf_counter()
    beats = make_beat_model(args.model)
    structure = make_structure_model(structure_name, beats)
    load_s = time.perf_counter() - t0
    print(f"model {beats.name} + {structure.name if structure else 'none'}: loaded {load_s:.1f} s")

    rows = evaluate_dir(args.audio_dir, beats, structure)
    report: dict = {"model": beats.name, "structure": structure_name, "load_s": round(load_s, 1)}
    report["songs"] = rows
    report["all_meters_right"] = all(r["meter_right"] for r in rows)
    gated = [r for r in rows if r["gate"] is not None]
    report["all_gates_pass"] = bool(gated) and all(r["gate_pass"] for r in gated)
    print(f"all meters right: {report['all_meters_right']}")
    print(f"all synthetic gates pass: {report['all_gates_pass']} ({len(gated)} songs gated)")
    if args.reference:
        report["reference"] = check_reference(args.reference, beats, structure)
        print(f"reference gates pass: {report['reference']['pass']}")
    if args.meter_change_reference:
        report["meter_change_reference"] = check_timeline(
            args.meter_change_reference, beats, structure, MOT_NGAN_NOI_DAU
        )
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
