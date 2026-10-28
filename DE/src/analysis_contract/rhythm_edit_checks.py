"""Checks a person's rhythm edits against the chart they belong to."""

from itertools import pairwise

from .models import AnalysisMetadata, RhythmEdits, validate_sections


def _allowed_meter_change_times(beats_ms: tuple[int, ...], tempo_scale: float) -> set[int]:
    allowed = set(beats_ms)
    if tempo_scale == 2:  # doubling the tempo adds a beat between each pair
        allowed |= {(a + b) // 2 for a, b in pairwise(beats_ms)}
    return allowed


def check_rhythm_edits(metadata: AnalysisMetadata, edits: RhythmEdits | None) -> None:
    """Raise ValueError unless sections fit the track and meter changes sit on beats.

    Meter changes are only checked against detected beats; with no beats (``unknown`` or no
    rhythm) the person's ``manual_grid`` is what the changes align to.
    """
    if edits is None:
        return
    if edits.sections:
        validate_sections(edits.sections, duration_ms=metadata.duration_ms)
    rhythm = metadata.rhythm
    if rhythm is None or rhythm.status != "detected":
        return
    allowed = _allowed_meter_change_times(rhythm.beats_ms, edits.tempo_scale)
    for change in edits.meter_changes:
        if change.at_ms not in allowed:
            raise ValueError(f"meter change at {change.at_ms} ms is not on a beat")
