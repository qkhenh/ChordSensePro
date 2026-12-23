"""Write contracts/fixtures/harmony/symbols_golden.json, which pins the symbol parser on both sides
(``DE/src/analysis_contract/symbols.py`` and ``web/src/harmony/symbol.ts``).

    rtk uv run python scripts/gen_symbols_golden.py

``valid`` holds every real chord (``CHORD_SUFFIX``) on the 12 roots, the same on the 5 flat
spellings (parsed to sharps), the pre-1.2 aliases ``sus``/``sus7`` and slash chords.
``invalid`` keeps the strings that must never parse.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.shared.domain.value_objects import (  # noqa: E402
    CHORD_SUFFIX,
    ChordExtension,
    ChordQuality,
    RootNote,
)

OUTPUT = Path(__file__).parents[2] / "contracts" / "fixtures" / "harmony" / "symbols_golden.json"

FLATS = {"Db": RootNote.Cs, "Eb": RootNote.Ds, "Gb": RootNote.Fs, "Ab": RootNote.Gs, "Bb": RootNote.As}
ALIASES = [
    ("Csus", RootNote.C, ChordQuality.sus4, ChordExtension.none),
    ("Csus7", RootNote.C, ChordQuality.sus4, ChordExtension.dom7),
    ("Dbsus", RootNote.Cs, ChordQuality.sus4, ChordExtension.none),
]
SLASH_CHORDS = [
    (ChordQuality.major, ChordExtension.none),
    (ChordQuality.major, ChordExtension.maj7),
    (ChordQuality.minor, ChordExtension.min7),
    (ChordQuality.dominant, ChordExtension.dom7),
]
INVALID = [
    "",
    " ",
    "H7",
    "C/C",
    "Cmaj7 ",
    " C",
    "C7 ",
    "C#b",
    "c",
    "am7",
    "Cfoo",
    "C/",
    "C/H",
    "C//E",
    "Cb",
    "Fb",
    "E#",
    "B#",
    "Cmaj7/C",
    "C" * 200,
    "C7\n",
    "C 7",
    "Cmaj",
    "C#m7b5/",
    "A#/A#",
    "Bb/Bb",
    # schema 1.2: no longer real chords, or never canonical
    "Cmmaj7",
    "C[major+min7]",
    "Csus2add9",
    "Cmaj7sus",
]


def case(text, root, quality, extension, bass=None):
    symbol = root.value + CHORD_SUFFIX[(quality, extension)]
    if bass is not None:
        symbol += "/" + bass.value
    chord = {
        "root": root.value,
        "quality": quality.value,
        "extension": extension.value,
        "bass": bass.value if bass is not None else None,
    }
    return {"text": text, "chord": chord, "symbol": symbol}


def valid_cases():
    out = []
    for root in RootNote:
        for (q, e), suffix in CHORD_SUFFIX.items():
            out.append(case(root.value + suffix, root, q, e))
    for spelling, root in FLATS.items():
        for (q, e), suffix in CHORD_SUFFIX.items():
            out.append(case(spelling + suffix, root, q, e))
    for text, root, q, e in ALIASES:
        out.append(case(text, root, q, e))
    for root in RootNote:
        for q, e in SLASH_CHORDS:
            for step in (4, 7):
                bass = RootNote.from_semitone(RootNote.semitone_index(root) + step)
                text = f"{root.value}{CHORD_SUFFIX[(q, e)]}/{bass.value}"
                out.append(case(text, root, q, e, bass))
    return out


def main() -> None:
    data = {"valid": valid_cases(), "invalid": INVALID}
    OUTPUT.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT}: {len(data['valid'])} valid, {len(data['invalid'])} invalid")


if __name__ == "__main__":
    main()
