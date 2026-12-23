"""The demo catalog (UC1 V1): the seven golden songs, ready to try without a quota."""

import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from src.ingestion.domain.fingerprint import file_fingerprint

ARTIST = "ChordSense demo"
# id -> display title, in the order the catalog is listed.
_TITLES = {
    "ii_v_i_c": "ii–V–I in C",
    "blues_f": "12-bar blues in F",
    "autumn_leaves_gm": "Autumn Leaves (G minor)",
    "pop_slash_c": "Pop progression with slash chords",
    "waltz_g_3_4": "Waltz in G (3/4)",
    "compound_6_8_e": "Compound meter 6/8 in E minor",
    "rubato_downbeats_c": "Rubato with marked downbeats",
}


@dataclass(frozen=True)
class DemoTrack:
    id: str
    title: str
    artist: str
    duration_ms: int
    tempo_bpm: float | None
    key: str | None


def wav_duration_ms(audio_path: str) -> int:
    """Duration of a PCM WAV from its header (stdlib only, no optional extras needed)."""
    with wave.open(audio_path) as handle:
        return round(handle.getnframes() * 1000 / handle.getframerate())


class DemoCatalog:
    """The seven demo songs. Tempo and key are not stored here: they come from the real analysis."""

    def __init__(self, audio_dir: Path, duration_reader: Callable[[str], int]) -> None:
        self._audio_dir = audio_dir
        self._duration_reader = duration_reader
        self._fingerprints: dict[str, str] = {}

    @property
    def ids(self) -> list[str]:
        return list(_TITLES)

    def tracks(self) -> list[DemoTrack]:
        return [self._track(demo_id) for demo_id in _TITLES]

    def get(self, demo_id: str) -> DemoTrack | None:
        return self._track(demo_id) if demo_id in _TITLES else None

    def audio_path(self, demo_id: str) -> Path:
        """Named ``demo-<id>.wav``: the mock engine picks the golden result by that stem."""
        return self._audio_dir / f"demo-{demo_id}.wav"

    def fingerprint(self, demo_id: str) -> str:
        """The same fingerprint ``submit_file`` gives these bytes, computed once per song."""
        if demo_id not in self._fingerprints:
            self._fingerprints[demo_id] = file_fingerprint(self.audio_path(demo_id))
        return self._fingerprints[demo_id]

    def _track(self, demo_id: str) -> DemoTrack:
        path = self.audio_path(demo_id)
        return DemoTrack(
            id=demo_id,
            title=_TITLES[demo_id],
            artist=ARTIST,
            duration_ms=self._duration_reader(str(path)) if path.exists() else 0,
            tempo_bpm=None,
            key=None,
        )
