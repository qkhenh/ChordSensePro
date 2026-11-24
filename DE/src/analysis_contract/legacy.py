"""Upgrade chord data written before schema 1.2 so stored charts and results keep loading.

Before 1.2 a chord could be ``suspended`` (sus2 or sus4, undecided) and any quality could take
any extension, so labels such as major+min7 (``C[major+min7]``) or ``Csus7`` were stored. One
normalisation rule is used everywhere (stored data, model output, Python, TypeScript):

1. ``"suspended"`` becomes ``sus4``.
2. A (quality, extension) pair outside ``VALID_COMBOS`` becomes the nearest real chord:
   dominant + anything -> dom7; major + min7 -> dominant + dom7; minor + dom7 -> minor + min7;
   anything else keeps its quality with extension ``none``.
3. The ``symbol`` is recomputed (old symbols such as ``Cmmaj7`` became ``Cm(maj7)``).

Deliberate duplicate: ``migrations/versions/0004_six_chord_qualities.py`` carries a frozen copy
of this rule (migrations must not import ``src``). Keep both small; change them together.

Only the chord vocabulary is touched. A value this module cannot read (an unknown quality, a
missing ``chord``) is returned as is, so the contract models report it instead of this layer.
"""

from typing import Any

from src.shared.domain.value_objects import (
    CHORD_SUFFIX,
    VALID_COMBOS,
    ChordExtension,
    ChordQuality,
)

_LEGACY_QUALITIES = {"suspended": ChordQuality.sus4.value}


def nearest_valid(
    quality: ChordQuality, extension: ChordExtension
) -> tuple[ChordQuality, ChordExtension]:
    """The real chord closest to (quality, extension); a real chord is returned unchanged."""
    if (quality, extension) in VALID_COMBOS:
        return quality, extension
    if quality == ChordQuality.dominant:
        return quality, ChordExtension.dom7
    if quality == ChordQuality.major and extension == ChordExtension.min7:
        return ChordQuality.dominant, ChordExtension.dom7
    if quality == ChordQuality.minor and extension == ChordExtension.dom7:
        return quality, ChordExtension.min7
    return quality, ChordExtension.none


def upgrade_event(raw: dict[str, Any]) -> dict[str, Any]:
    """A ``ChordEvent`` in JSON form with a 1.2 label and symbol. The input is not mutated."""
    chord = raw.get("chord")
    if not isinstance(chord, dict):
        return raw
    try:
        quality = ChordQuality(_LEGACY_QUALITIES.get(chord["quality"], chord["quality"]))
        extension = ChordExtension(chord.get("extension", ChordExtension.none.value))
    except (KeyError, TypeError, ValueError):
        return raw
    quality, extension = nearest_valid(quality, extension)
    new_chord = {**chord, "quality": quality.value}
    if "extension" in chord or extension != ChordExtension.none:
        new_chord["extension"] = extension.value
    bass = chord.get("bass")
    symbol = f"{chord.get('root')}{CHORD_SUFFIX[(quality, extension)]}"
    if bass is not None:
        symbol = f"{symbol}/{bass}"
    if new_chord == chord and raw.get("symbol") == symbol:
        return raw
    return {**raw, "chord": new_chord, "symbol": symbol}


def _upgrade_events(events: Any) -> Any:
    if not isinstance(events, list):
        return events
    return [upgrade_event(e) if isinstance(e, dict) else e for e in events]


def _upgrade_override(raw: Any) -> Any:
    if not isinstance(raw, dict) or not isinstance(raw.get("event"), dict):
        return raw
    return {**raw, "event": upgrade_event(raw["event"])}


def upgrade_chart_row(raw: dict[str, Any]) -> dict[str, Any]:
    """A stored chart (``ai_events`` and every ``overrides[].event``) in 1.2 form."""
    out = dict(raw)
    if "ai_events" in raw:
        out["ai_events"] = _upgrade_events(raw["ai_events"])
    if isinstance(raw.get("overrides"), list):
        out["overrides"] = [_upgrade_override(o) for o in raw["overrides"]]
    return out


def upgrade_result(raw: dict[str, Any]) -> dict[str, Any]:
    """A stored ``AnalysisResult`` whose ``chord_events`` are in 1.2 form."""
    if "chord_events" not in raw:
        return raw
    return {**raw, "chord_events": _upgrade_events(raw["chord_events"])}


__all__ = ["nearest_valid", "upgrade_chart_row", "upgrade_event", "upgrade_result"]
