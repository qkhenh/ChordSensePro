"""Chord symbol text -> ``ChordLabelDTO``: the inverse of ``chord_symbol``.

Used to reject a symbol the contract could never have produced (``PATCH`` of a chord edit). The
suffix table is ``CHORD_SUFFIX`` over ``VALID_COMBOS``, which is injective, so every suffix names
exactly one label. Two pre-1.2 spellings are still accepted and read as sus4: ``sus`` (``Csus4``)
and ``sus7`` (``C7sus4``). The TypeScript twin is ``web/src/harmony/symbol.ts``; both are pinned
by ``contracts/fixtures/harmony/symbols_golden.json``.
"""

from src.shared.domain.value_objects import (
    CHORD_SUFFIX,
    VALID_COMBOS,
    ChordExtension,
    ChordQuality,
    RootNote,
)

from .models import ChordLabelDTO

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


_ALIASES = {
    "sus": (ChordQuality.sus4, ChordExtension.none),
    "sus7": (ChordQuality.sus4, ChordExtension.dom7),
}


def _suffix_table() -> dict[str, tuple[ChordQuality, ChordExtension]]:
    table = {CHORD_SUFFIX[combo]: combo for combo in VALID_COMBOS}
    if len(table) != len(VALID_COMBOS) or table.keys() & _ALIASES.keys():
        raise RuntimeError("CHORD_SUFFIX must be injective and must not clash with an alias")
    return table | _ALIASES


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
