"""Chord symbol text -> ``ChordLabelDTO``: the inverse of ``chord_symbol``.

Used to reject a symbol the contract could never have produced (``PATCH`` of a chord edit). A
symbol does not always say which of two labels it came from (``G7`` is dominant+dom7, ``Cm7`` is
minor+min7), so the canonical one is picked: dominant for any ``7...`` suffix, major otherwise,
and dom7 for ``sus7``. The TypeScript twin is ``web/src/harmony/symbol.ts``; both are pinned by
``contracts/fixtures/harmony/symbols_golden.json``.
"""

from src.shared.domain.value_objects import ChordExtension, ChordQuality, RootNote

from .models import ChordLabelDTO, chord_symbol

MAX_LENGTH = 32

_FLATS = {
    "Db": RootNote.Cs,
    "Eb": RootNote.Ds,
    "Gb": RootNote.Fs,
    "Ab": RootNote.Gs,
    "Bb": RootNote.As,
}
_ROOTS = {note.value: note for note in RootNote} | _FLATS


class InvalidSymbol(ValueError):
    """The text is not a chord symbol the contract can express."""


def _suffix_table() -> dict[str, tuple[ChordQuality, ChordExtension]]:
    options: dict[str, list[tuple[ChordQuality, ChordExtension]]] = {}
    for quality in ChordQuality:
        for extension in ChordExtension:
            label = ChordLabelDTO(root=RootNote.C, quality=quality, extension=extension)
            options.setdefault(chord_symbol(label)[1:], []).append((quality, extension))
    table = {}
    for suffix, found in options.items():
        dominant = [o for o in found if o[0] == ChordQuality.dominant]
        if suffix == "7":
            table[suffix] = (ChordQuality.dominant, ChordExtension.dom7)
        elif suffix == "m7":
            table[suffix] = (ChordQuality.minor, ChordExtension.min7)
        elif suffix == "sus7":
            table[suffix] = (ChordQuality.sus, ChordExtension.dom7)
        elif suffix.startswith("7") and dominant:
            table[suffix] = dominant[0]
        else:
            table[suffix] = found[0]
    return table


_SUFFIXES = _suffix_table()


def _split(text: str) -> tuple[RootNote, str, str | None]:
    """Root, suffix and the text after ``/``. "Db5" is D+b5: Db+5 has no such suffix."""
    for length in (2, 1):  # "Bb" and "C#" before "B" and "C"
        if text[:length] not in _ROOTS:
            continue
        body, slash, bass_text = text[length:].partition("/")
        if body in _SUFFIXES:
            return _ROOTS[text[:length]], body, bass_text if slash else None
    raise InvalidSymbol(f"not a chord symbol: {text[:MAX_LENGTH]!r}")


def parse_symbol(text: str) -> ChordLabelDTO:
    if not text or len(text) > MAX_LENGTH or any(c.isspace() for c in text):
        raise InvalidSymbol(f"not a chord symbol: {text[:MAX_LENGTH]!r}")
    root, body, bass_text = _split(text)
    bass = None
    if bass_text is not None:
        if bass_text not in _ROOTS:
            raise InvalidSymbol(f"bad bass note in {text!r}")
        bass = _ROOTS[bass_text]
        if bass == root:
            raise InvalidSymbol("the bass must differ from the root")
    quality, extension = _SUFFIXES[body]
    return ChordLabelDTO(root=root, quality=quality, extension=extension, bass=bass)
