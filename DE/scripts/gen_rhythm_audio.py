"""Write the synthetic rhythm songs (WAV + answers JSON) for manual and model evaluation.

    rtk uv run python scripts/gen_rhythm_audio.py <out_dir>

WAVs are never committed; render them into a scratch directory.
"""

import json
import sys
import wave
from pathlib import Path
from typing import get_args

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))

from tests.support.rhythm_audio import SongName, SyntheticSong, synth


def write_wav(path: Path, song: SyntheticSong) -> None:
    try:
        import soundfile
    except ImportError:  # the `beats` extra is optional
        pcm = (np.clip(song.samples, -1.0, 1.0) * 32767).astype("<i2")
        with wave.open(str(path), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(song.sr)
            f.writeframes(pcm.tobytes())
    else:
        soundfile.write(path, song.samples, song.sr, subtype="PCM_16")


def answers(song: SyntheticSong) -> dict:
    return {
        "beats_ms": song.beats_ms,
        "downbeats_ms": song.downbeats_ms,
        "meters": [
            {
                "start_bar": start,
                "numerator": meter.numerator,
                "denominator": meter.denominator,
                "beats_per_bar": beats,
            }
            for start, meter, beats in song.meters
        ],
        "sections": [
            {"start_ms": a, "end_ms": b, "label": label.value} for a, b, label in song.sections
        ],
    }


def main(args: list[str]) -> None:
    if len(args) != 1:
        raise SystemExit("usage: gen_rhythm_audio.py <out_dir>")
    out = Path(args[0])
    out.mkdir(parents=True, exist_ok=True)
    for name in get_args(SongName):
        song = synth(name)
        write_wav(out / f"{name}.wav", song)
        (out / f"{name}.answers.json").write_text(json.dumps(answers(song), indent=2))
        print(f"wrote {out / name}.wav")


if __name__ == "__main__":
    main(sys.argv[1:])
