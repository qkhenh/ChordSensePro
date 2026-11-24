from src.analysis_contract.models import (
    ChordEvent,
    ChordExtension,
    ChordLabelDTO,
    ChordQuality,
    RootNote,
    chord_symbol,
)
from src.ingestion.infrastructure.key_estimate import estimate_key


def ev(i, root, quality, ext, start):
    label = ChordLabelDTO(root=root, quality=quality, extension=ext)
    return ChordEvent(
        event_id=f"e{i}",
        start_ms=start,
        end_ms=start + 2000,
        chord=label,
        symbol=chord_symbol(label),
    )


Q, X, R = ChordQuality, ChordExtension, RootNote


def test_ii_v_i_is_c_major():
    events = [
        ev(1, R.D, Q.minor, X.min7, 0),
        ev(2, R.G, Q.dominant, X.dom7, 2000),
        ev(3, R.C, Q.major, X.maj7, 4000),
    ]
    k = estimate_key(events)
    assert (k.tonic, k.mode) == (R.C, "major")


def test_a_minor():
    events = [
        ev(1, R.A, Q.minor, X.none, 0),
        ev(2, R.D, Q.minor, X.none, 2000),
        ev(3, R.E, Q.dominant, X.dom7, 4000),
        ev(4, R.A, Q.minor, X.none, 6000),
    ]
    k = estimate_key(events)
    assert (k.tonic, k.mode) == (R.A, "minor")


def test_empty():
    k = estimate_key([])
    assert (k.tonic, k.mode, k.confidence) == (R.C, "major", 0)
