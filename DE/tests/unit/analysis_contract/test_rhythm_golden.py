"""The shared rhythm-map golden (contracts/fixtures/rhythm/rhythm_golden.json) stays valid
against the contract: the web engine is pinned by it, the backend must accept its inputs."""

import json
from pathlib import Path

import pytest

from src.analysis_contract.models import AnalysisMetadata, RhythmEdits

GOLDEN = Path(__file__).parents[4] / "contracts" / "fixtures" / "rhythm" / "rhythm_golden.json"
CASES = json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]


def test_the_golden_covers_every_case_the_plan_names():
    assert len(CASES) >= 14
    assert len({c["name"] for c in CASES}) == len(CASES)


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_every_golden_edit_validates(case):
    meta = AnalysisMetadata.model_validate(case["metadata"])
    if case["edits"] is not None:
        RhythmEdits.model_validate(case["edits"])
    if case["expect"]["status"] == "unknown":
        assert meta.rhythm is not None and meta.rhythm.status == "unknown"
        return
    bars = case["expect"]["bars"]
    assert bars, "a mapped case lists its bars"
    for bar in bars:
        assert bar["startMs"] < bar["endMs"] <= meta.duration_ms
        assert bar["accents"][0] == 0
        assert all(bar["startMs"] <= p < bar["endMs"] for p in bar["pulses"])
