"""Beat This! + decode_rhythm on real songs that have no answer file: print what it decides.

    rtk uv run python scripts/probe_rhythm.py <wav> [<wav> ...]

Use 44.1 kHz mono WAV, as the normalizer makes (``ffmpeg -i in.flac -ar 44100 -ac 1
-sample_fmt s16 out.wav``); keep the audio outside the repo. Prints the model's raw bar
lengths, the decoded bar lengths over time and the contract meter segments. Throwaway
measuring code like ``eval_rhythm.py``: product code never imports it.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
sys.path.insert(0, str(Path(__file__).parent))

from eval_rhythm import BeatThisModel, onset_envelope

from src.rhythm.decoder import (
    decode_bars,
    decode_rhythm,
    fill_gaps,
    onset_support,
    regroup_compound,
)


def mmss(ms: float) -> str:
    s = ms / 1000
    return f"{int(s // 60)}:{s % 60:05.2f}"


model = BeatThisModel()
for path in sys.argv[1:]:
    t0 = time.time()
    raw = model.track(path)
    env, fps = onset_envelope(path)
    out = decode_rhythm(raw, env, fps)
    wall = time.time() - t0
    print(f"\n=== {Path(path).stem}  ({wall:.1f} s)")
    print(
        f"raw: {len(raw.beats_s)} beats, {len(raw.downbeats_s)} model downbeats, "
        f"median beat {np.median(np.diff(raw.beats_s)) * 1000:.0f} ms"
    )
    # bar lengths of the model's own peak-picked downbeats, in runs
    idx = np.searchsorted(raw.beats_s, raw.downbeats_s)
    lens = np.diff(idx)
    runs, start = [], 0
    for i in range(1, len(lens) + 1):
        if i == len(lens) or lens[i] != lens[start]:
            runs.append((raw.downbeats_s[start] * 1000, int(lens[start]), i - start))
            start = i
    print(
        "model's raw bars (start, beats/bar x bars):",
        " ".join(f"{mmss(t)}:{b}x{n}" for t, b, n in runs[:60]),
        "..." if len(runs) > 60 else "",
    )
    print(
        f"status {out.status}, confidence {out.meter_confidence:.2f}, "
        f"alternative {out.alternative.numerator}/{out.alternative.denominator}"
        if out.alternative
        else f"status {out.status}, confidence {out.meter_confidence:.2f}, alternative -"
    )
    for seg in out.segments:
        at = out.downbeats_ms[seg.start_bar] if out.downbeats_ms else 0
        print(
            f"  from {mmss(at)} (bar {seg.start_bar}): {seg.time_signature.numerator}/"
            f"{seg.time_signature.denominator}, {seg.beats_per_bar} beats/bar, "
            f"{seg.tempo_bpm:.1f} BPM"
        )
    if out.downbeats_ms:
        print(
            f"  bars from {mmss(out.downbeats_ms[0])}, {len(out.downbeats_ms)} bars, "
            f"song {mmss(raw.beats_s[-1] * 1000)}"
        )
    # decoded bar lengths over time (before build_rhythm merges them)
    r2 = regroup_compound(fill_gaps(raw), env, fps)
    sure = onset_support(env, fps, r2.beats_s)
    if r2.beat_activation is not None:
        sure = np.minimum(np.clip(r2.beat_activation, 0, 1), sure)
    bars = decode_bars(r2.beats_s, r2.downbeat_activation, sure)
    if len(bars.downbeats_s) > 1:
        j = np.searchsorted(r2.beats_s, bars.downbeats_s)
        lens = np.diff(j)
        runs, start = [], 0
        for i in range(1, len(lens) + 1):
            if i == len(lens) or lens[i] != lens[start]:
                runs.append((bars.downbeats_s[start] * 1000, int(lens[start]), i - start))
                start = i
        print(
            f"decoded bars (contrast {bars.contrast:.2f}, regrouped "
            f"{len(r2.beats_s) != len(fill_gaps(raw).beats_s)}):",
            " ".join(f"{mmss(t)}:{b}x{n}" for t, b, n in runs),
        )
