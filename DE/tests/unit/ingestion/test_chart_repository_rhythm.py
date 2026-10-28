from datetime import UTC, datetime
from uuid import uuid4

import pytest

from src.analysis_contract.models import RhythmEdits
from src.ingestion.infrastructure.memory import InMemoryChartRepository
from tests.unit.ingestion.test_chart_repository_overrides import chart

NOW = datetime(2026, 10, 28, 9, 0, tzinfo=UTC)
EDITS = RhythmEdits(shift_beats=2, tempo_scale=2)


async def test_replace_rhythm_edits_round_trips_and_is_compare_and_swap():
    owner, repo = uuid4(), InMemoryChartRepository()
    c = chart(owner)
    await repo.add(c)

    first = await repo.replace_rhythm_edits(c.id, owner, expected_version=1, edits=EDITS, now=NOW)
    assert first is not None
    assert (first.version, first.is_customized, first.updated_at) == (2, True, NOW)
    assert (await repo.get(c.id, owner)).rhythm_edits == EDITS

    stale = await repo.replace_rhythm_edits(c.id, owner, expected_version=1, edits=None, now=NOW)
    assert stale is None

    back = await repo.replace_rhythm_edits(c.id, owner, expected_version=2, edits=None, now=NOW)
    assert (back.rhythm_edits, back.is_customized, back.version) == (None, False, 3)


@pytest.mark.parametrize("who", ["other", "missing"])
async def test_replace_rhythm_edits_is_none_for_a_stranger_or_a_missing_chart(who):
    owner, repo = uuid4(), InMemoryChartRepository()
    c = chart(owner)
    await repo.add(c)
    target = c.id if who == "other" else uuid4()
    asker = uuid4() if who == "other" else owner
    assert (
        await repo.replace_rhythm_edits(target, asker, expected_version=1, edits=EDITS, now=NOW)
        is None
    )
