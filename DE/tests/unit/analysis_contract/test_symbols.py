import json
from pathlib import Path

import pytest

from src.analysis_contract.models import ChordLabelDTO, chord_symbol
from src.analysis_contract.symbols import InvalidSymbol, parse_symbol

GOLDEN = json.loads(
    (
        Path(__file__).parents[4] / "contracts" / "fixtures" / "harmony" / "symbols_golden.json"
    ).read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", GOLDEN["valid"], ids=lambda c: c["text"])
def test_every_valid_text_parses_to_its_chord_and_symbol(case):
    chord = parse_symbol(case["text"])
    assert chord == ChordLabelDTO.model_validate(case["chord"])
    assert chord_symbol(chord) == case["symbol"]


@pytest.mark.parametrize("text", GOLDEN["invalid"], ids=repr)
def test_every_invalid_text_raises_invalid_symbol(text):
    with pytest.raises(InvalidSymbol):
        parse_symbol(text)


@pytest.mark.parametrize("case", GOLDEN["valid"], ids=lambda c: c["text"])
def test_chord_symbol_of_the_parsed_label_is_the_canonical_symbol(case):
    assert parse_symbol(chord_symbol(parse_symbol(case["text"]))) == parse_symbol(case["text"])
