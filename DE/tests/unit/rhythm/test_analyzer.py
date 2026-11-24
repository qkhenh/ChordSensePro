"""Unit tests for RhythmAnalyzer, StructureAnalyzer, and legacy_beat_grid."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.analysis_contract.models import MeterSegment, RhythmAnalysis, TimeSignature
from src.rhythm.analyzer import RhythmAnalyzer, StructureAnalyzer, legacy_beat_grid
from src.rhythm.domain import BeatModel, RawRhythm, RawSection, StructureModel
from src.rhythm.meter import unknown_rhythm


class _FakeBeatModel(BeatModel):
    name = "fake_beats"

    def __init__(self, *, fail: bool = False) -> None:
        self._fail = fail

    def track(self, audio_path: str) -> RawRhythm:
        if self._fail:
            raise RuntimeError("boom")
        beats = 0.5 + np.arange(32) * 0.5
        pos = np.arange(32) % 4
        d_act = np.where(pos == 0, 0.95, 0.05)
        b_act = np.ones(32, dtype=float)
        return RawRhythm(
            beats_s=beats,
            downbeats_s=beats[pos == 0],
            downbeat_activation=d_act,
            detector=self.name,
            beat_activation=b_act,
        )


def _fake_onset(_path: str) -> tuple[np.ndarray, float]:
    fps = 100.0
    beats = 0.5 + np.arange(32) * 0.5
    env = np.zeros(int((beats[-1] + 2) * fps), dtype=float)
    for b in beats:
        env[round(b * fps)] = 1.0
        env[round((b + 0.25) * fps)] = 0.6
    return env, fps


class _FakeStructureModel(StructureModel):
    name = "fake_structure"

    def __init__(self, *, fail: bool = False) -> None:
        self._fail = fail
        self.called = False

    def segment(
        self, audio_path: str, beats_s: np.ndarray, downbeats_s: np.ndarray
    ) -> list[RawSection]:
        self.called = True
        if self._fail:
            raise RuntimeError("structure boom")
        return [
            RawSection(start_s=0.0, end_s=4.5, label="intro", confidence=0.9),
            RawSection(start_s=4.5, end_s=16.5, label="verse", confidence=0.9),
        ]


def test_rhythm_analyzer_decodes_beats_and_exposes_version(tmp_path: Path) -> None:
    analyzer = RhythmAnalyzer(_FakeBeatModel(), onset=_fake_onset)
    assert analyzer.version == "fake_beats+decoder-3"
    out = analyzer.analyze(tmp_path / "song.wav")
    assert out.status == "detected"
    assert out.detector == "fake_beats"
    assert (
        out.segments[0].time_signature.numerator,
        out.segments[0].time_signature.denominator,
    ) == (4, 4)
    assert out.segments[0].tempo_bpm == pytest.approx(120.0, rel=0.01)


def test_rhythm_analyzer_returns_unknown_on_exception(tmp_path: Path) -> None:
    analyzer = RhythmAnalyzer(_FakeBeatModel(fail=True), onset=_fake_onset)
    out = analyzer.analyze(tmp_path / "broken.wav")
    assert out.status == "unknown"
    assert out.detector == "fake_beats"


def test_structure_analyzer_snaps_sections_and_skips_unknown(tmp_path: Path) -> None:
    rhythm = RhythmAnalyzer(_FakeBeatModel(), onset=_fake_onset).analyze(tmp_path / "song.wav")
    model = _FakeStructureModel()
    s_analyzer = StructureAnalyzer(model)
    assert s_analyzer.version == "fake_structure"
    sections = s_analyzer.analyze(tmp_path / "song.wav", rhythm, duration_ms=17000)
    assert model.called is True
    assert [s.label for s in sections] == ["intro", "verse"]

    model_uncalled = _FakeStructureModel()
    assert (
        StructureAnalyzer(model_uncalled).analyze(
            tmp_path / "song.wav", unknown_rhythm("fake_beats"), duration_ms=17000
        )
        == ()
    )
    assert model_uncalled.called is False

    assert (
        StructureAnalyzer(_FakeStructureModel(fail=True)).analyze(
            tmp_path / "song.wav", rhythm, duration_ms=17000
        )
        == ()
    )


def test_legacy_beat_grid_uses_dominant_segment_and_returns_none_for_unknown() -> None:
    assert legacy_beat_grid(unknown_rhythm("fake")) is None

    beats_ms = tuple(range(500, 500 + 40 * 500, 500))
    downbeats_ms = (
        500,  # two bars of intro at their own tempo
        2500,
        4500,  # the song
        6500,
        8500,
        10500,
        12500,
        14500,
        16500,
    )
    rhythm = RhythmAnalysis(
        status="detected",
        beats_ms=beats_ms,
        downbeat_activation=tuple(0.9 if b in downbeats_ms else 0.1 for b in beats_ms),
        downbeats_ms=downbeats_ms,
        segments=(
            MeterSegment(
                start_bar=0,
                time_signature=TimeSignature(numerator=4, denominator=4),
                beats_per_bar=4,
                tempo_bpm=72.68,
                accents=(0,),
            ),
            MeterSegment(
                start_bar=2,
                time_signature=TimeSignature(numerator=4, denominator=4),
                beats_per_bar=4,
                tempo_bpm=71.86,
                accents=(0,),
            ),
        ),
        meter_confidence=0.85,
        detector="beat_this:final0",
    )
    grid = legacy_beat_grid(rhythm)
    assert grid is not None
    assert grid.time_signature == TimeSignature(numerator=4, denominator=4)
    assert grid.beats_per_bar == 4
    assert grid.tempo_bpm == 71.86  # the longer segment, not the intro
    assert grid.first_beat_offset_ms == 500
