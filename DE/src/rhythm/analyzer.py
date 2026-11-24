"""Rhythm and structure analyzers, legacy BeatGrid projection, and startup warm-up."""

from __future__ import annotations

import logging
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from src.analysis_contract.models import BeatGrid, MeterSegment, RhythmAnalysis, SongSection
from src.rhythm.decoder import decode_rhythm
from src.rhythm.domain import BeatModel, StructureModel
from src.rhythm.meter import unknown_rhythm
from src.rhythm.sections import to_sections

logger = logging.getLogger(__name__)

ONSET_SR = 22050
ONSET_HOP = 512

OnsetEnvelopeFn = Callable[[str], tuple[np.ndarray, float]]


def default_onset_envelope(audio_path: str) -> tuple[np.ndarray, float]:
    """Compute librosa onset strength envelope and frame rate (fps)."""
    import librosa

    y, sr = librosa.load(str(audio_path), sr=ONSET_SR, mono=True)
    return librosa.onset.onset_strength(y=y, sr=sr), float(sr) / ONSET_HOP


def read_duration_ms(audio_path: str) -> int:
    """Duration in ms from the audio header (fast: does not decode samples)."""
    import soundfile

    info = soundfile.info(str(audio_path))
    return max(1000, round(info.frames / info.samplerate * 1000))


class RhythmAnalyzer:
    """Detect beats, downbeats, and meter segments from an audio file."""

    def __init__(
        self,
        beats: BeatModel | None = None,
        onset: OnsetEnvelopeFn = default_onset_envelope,
    ) -> None:
        if beats is None:
            from src.rhythm.infrastructure.beat_this_model import BeatThisModel

            beats = BeatThisModel()
        self._beats = beats
        self._onset = onset

    @property
    def version(self) -> str:
        return f"{self._beats.name}+decoder-3"

    def analyze(self, audio_path: str | Path) -> RhythmAnalysis:
        try:
            raw = self._beats.track(str(audio_path))
            onset_env, fps = self._onset(str(audio_path))
            return decode_rhythm(raw, onset_env, fps)
        except Exception:
            logger.warning("Rhythm analysis failed for %s", audio_path, exc_info=True)
            return unknown_rhythm(self._beats.name)


class StructureAnalyzer:
    """Detect bar-snapped structural sections from an audio file and its detected rhythm."""

    def __init__(self, model: StructureModel | None = None) -> None:
        if model is None:
            from src.rhythm.infrastructure.allinone_structure import AllInOneStructure

            model = AllInOneStructure()
        self._model = model

    @property
    def version(self) -> str:
        return self._model.name

    def analyze(
        self,
        audio_path: str | Path,
        rhythm: RhythmAnalysis,
        duration_ms: int,
    ) -> tuple[SongSection, ...]:
        if rhythm.status != "detected" or not rhythm.downbeats_ms:
            return ()
        try:
            beats_s = np.asarray(rhythm.beats_ms, dtype=float) / 1000.0
            downbeats_s = np.asarray(rhythm.downbeats_ms, dtype=float) / 1000.0
            raw = self._model.segment(str(audio_path), beats_s, downbeats_s)
            return to_sections(raw, rhythm.downbeats_ms, duration_ms)
        except Exception:
            logger.warning("Structure analysis failed for %s", audio_path, exc_info=True)
            return ()


def _dominant_segment(rhythm: RhythmAnalysis) -> MeterSegment:
    """The segment covering the most bars (the first of equals): an intro at its own tempo
    must not name the song's tempo."""
    n_bars = len(rhythm.downbeats_ms)
    starts = [seg.start_bar for seg in rhythm.segments]
    ends = [*starts[1:], max(n_bars, starts[-1] + 1)]
    lengths = [end - start for start, end in zip(starts, ends, strict=True)]
    return rhythm.segments[lengths.index(max(lengths))]


def legacy_beat_grid(rhythm: RhythmAnalysis) -> BeatGrid | None:
    """Project a detected ``RhythmAnalysis`` onto the legacy ``BeatGrid`` contract.

    Returns ``None`` when ``rhythm.status != "detected"`` (the caller decides whether to fall
    back to a fixture's legacy beat grid).
    """
    if rhythm.status != "detected" or not rhythm.segments or not rhythm.downbeats_ms:
        return None
    seg = _dominant_segment(rhythm)
    return BeatGrid(
        tempo_bpm=round(float(seg.tempo_bpm), 2),
        tempo_confidence=float(rhythm.meter_confidence),
        time_signature=seg.time_signature,
        beats_per_bar=seg.beats_per_bar,
        first_beat_offset_ms=int(rhythm.downbeats_ms[0]),
    )


def build_analyzers() -> tuple[RhythmAnalyzer | None, StructureAnalyzer | None]:
    """Construct production rhythm and structure analyzers when their dependencies are installed."""
    rhythm: RhythmAnalyzer | None = None
    structure: StructureAnalyzer | None = None
    if os.getenv("RHYTHM_ENABLED", "1").lower() not in ("0", "false", "no"):
        try:
            from src.rhythm.infrastructure.beat_this_model import BeatThisModel

            rhythm = RhythmAnalyzer(BeatThisModel())
        except Exception:
            logger.warning("BeatThisModel unavailable; rhythm analyzer disabled", exc_info=True)
    if os.getenv("STRUCTURE_ENABLED", "0").lower() in ("1", "true", "yes"):
        try:
            from src.rhythm.infrastructure.allinone_structure import AllInOneStructure

            structure = StructureAnalyzer(AllInOneStructure())
        except Exception:
            logger.warning(
                "AllInOneStructure unavailable; structure analyzer disabled", exc_info=True
            )
    return rhythm, structure


def warm_up(analyzer: RhythmAnalyzer | None) -> None:
    """Run one short synthetic buffer through the analyzer to warm up torch/librosa caches."""
    if analyzer is None:
        return
    try:
        import soundfile

        sr = ONSET_SR
        samples = np.zeros(sr, dtype=np.float32)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = Path(f.name)
        try:
            soundfile.write(str(tmp_path), samples, sr)
            analyzer.analyze(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)
    except Exception:
        logger.debug("Rhythm analyzer warm-up skipped", exc_info=True)
