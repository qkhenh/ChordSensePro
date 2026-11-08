"""Scoring a decoded rhythm against an owner-annotated timeline (meter changes, free tail)."""

import pytest

from scripts.eval_rhythm import MOT_NGAN_NOI_DAU, TimelinePart, score_timeline
from src.analysis_contract.models import MeterSegment, RhythmAnalysis, TimeSignature

FOUR = (4, 4)
SIX_EIGHT = (6, 8)
THREE = (3, 4)

TRUTH = (
    TimelinePart(start_s=0.0, end_s=20.0, meter=FOUR, bar_s=2.0),
    TimelinePart(start_s=20.0, end_s=32.0, meter=SIX_EIGHT, bar_s=3.0),
    TimelinePart(start_s=32.0, end_s=40.0, meter=FOUR, bar_s=2.0),
)


def bars(start_s: float, n: int, bar_s: float, meter: tuple[int, int]):
    return [(start_s + i * bar_s, meter) for i in range(n)]


def rhythm(laid_out: list[tuple[float, tuple[int, int]]], end_s: float) -> RhythmAnalysis:
    """One beat per bar is enough: the score only reads bar lines and segment meters."""
    downbeats = [round(t * 1000) for t, _ in laid_out] + [round(end_s * 1000)]
    segments = []
    for i, (_, meter) in enumerate(laid_out):
        if i == 0 or meter != laid_out[i - 1][1]:
            segments.append(
                MeterSegment(
                    start_bar=i,
                    time_signature=TimeSignature(numerator=meter[0], denominator=meter[1]),
                    beats_per_bar=1,
                    tempo_bpm=60.0,
                    accents=(0,),
                )
            )
    return RhythmAnalysis(
        status="detected",
        beats_ms=tuple(downbeats),
        downbeat_activation=(1.0,) * len(downbeats),
        downbeats_ms=tuple(downbeats),
        segments=tuple(segments),
        meter_confidence=0.5,
        detector="test",
    )


def test_a_rhythm_that_matches_every_part_passes():
    r = rhythm(bars(0, 10, 2.0, FOUR) + bars(20, 4, 3.0, SIX_EIGHT) + bars(32, 4, 2.0, FOUR), 40)

    score = score_timeline(r, TRUTH)

    assert score.bar_accuracy == (1.0, 1.0, 1.0)
    assert score.boundary_error_s == (0.0, 0.0)
    assert score.passed


def test_compound_bars_split_in_half_and_found_late_fail_the_middle_part():
    # what the decoder does on the real song: 3/4 bars of half the 6/8 bar, starting 4 s late
    r = rhythm(
        bars(0, 12, 2.0, FOUR) + bars(24, 8, 1.5, THREE) + bars(36, 2, 2.0, FOUR),
        40,
    )

    score = score_timeline(r, TRUTH)

    assert score.bar_accuracy[1] == 0.0
    assert score.boundary_error_s == (None, None)
    assert not score.passed


def test_a_wrong_bar_length_counts_against_its_part_even_with_the_right_label():
    r = rhythm(bars(0, 10, 2.0, FOUR) + bars(20, 6, 2.0, SIX_EIGHT) + bars(32, 4, 2.0, FOUR), 40)

    assert score_timeline(r, TRUTH).bar_accuracy[1] == 0.0


def test_bars_after_the_last_part_are_not_scored():
    free_tail = [(40.0, (7, 4)), (43.1, (5, 4)), (44.9, (3, 4))]
    r = rhythm(
        bars(0, 10, 2.0, FOUR) + bars(20, 4, 3.0, SIX_EIGHT) + bars(32, 4, 2.0, FOUR) + free_tail,
        46,
    )

    assert score_timeline(r, TRUTH).passed


def test_a_boundary_within_the_window_reports_its_error():
    r = rhythm(bars(0, 10, 2.0, FOUR) + bars(21, 4, 3.0, SIX_EIGHT) + bars(33, 3, 2.0, FOUR), 39)

    assert score_timeline(r, TRUTH).boundary_error_s == pytest.approx((1.0, 1.0))


def test_an_unknown_rhythm_scores_zero():
    r = RhythmAnalysis(
        status="unknown",
        beats_ms=(),
        downbeat_activation=(),
        downbeats_ms=(),
        segments=(),
        meter_confidence=0.0,
        detector="test",
    )

    score = score_timeline(r, TRUTH)

    assert score.bar_accuracy == (0.0, 0.0, 0.0)
    assert not score.passed


def test_the_owner_timeline_for_mot_ngan_noi_dau():
    # owner, 2026-11-08: 4/4 at 126; 6/8 from 1:55 to 2:18 with the eighth at the same pulse;
    # 4/4 again from 2:19 to 4:57; free time after that (not scored)
    meters = [p.meter for p in MOT_NGAN_NOI_DAU]
    assert meters == [FOUR, SIX_EIGHT, FOUR]
    assert MOT_NGAN_NOI_DAU[1].start_s == 115.0
    assert MOT_NGAN_NOI_DAU[-1].end_s == 297.0
    assert MOT_NGAN_NOI_DAU[0].bar_s == pytest.approx(4 * 60 / 126)
    assert MOT_NGAN_NOI_DAU[1].bar_s == pytest.approx(6 * 60 / 126)
