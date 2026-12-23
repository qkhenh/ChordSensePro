from datetime import UTC, datetime
from uuid import uuid4

import pytest

from src.analysis_contract.models import AnalysisResult, EventOverride, SourceKind
from src.ingestion.application.charts import build_chart
from src.ingestion.domain.job import new_job
from src.ingestion.infrastructure.memory import InMemoryChartRepository
from src.ingestion.infrastructure.mock_engine import FIXTURES_DIR

NOW = datetime(2026, 10, 27, 9, 0, tzinfo=UTC)


def chart(owner):
    result = AnalysisResult.model_validate_json(
        (FIXTURES_DIR / "ii_v_i_c.result.json").read_text(encoding="utf-8")
    )
    job = new_job(owner_id=owner, source_kind=SourceKind.FILE, title="Song", now=NOW)
    return build_chart(job, result, now=NOW)


def delete_first(c) -> tuple[EventOverride, ...]:
    return (EventOverride(event_id=c.ai_events[0].event_id, op="delete"),)


async def test_replace_overrides_is_compare_and_swap():
    owner, repo = uuid4(), InMemoryChartRepository()
    c = chart(owner)
    await repo.add(c)

    first = await repo.replace_overrides(
        c.id, owner, expected_version=1, overrides=delete_first(c), now=NOW
    )
    assert first is not None
    assert (first.version, first.is_customized, first.updated_at) == (2, True, NOW)

    stale = await repo.replace_overrides(c.id, owner, expected_version=1, overrides=(), now=NOW)
    assert stale is None
    assert (await repo.get(c.id, owner)).version == 2


async def test_replace_overrides_with_nothing_clears_the_flag():
    owner, repo = uuid4(), InMemoryChartRepository()
    c = chart(owner)
    await repo.add(c)
    await repo.replace_overrides(
        c.id, owner, expected_version=1, overrides=delete_first(c), now=NOW
    )

    back = await repo.replace_overrides(c.id, owner, expected_version=2, overrides=(), now=NOW)
    assert back is not None
    assert (back.overrides, back.is_customized) == ((), False)


@pytest.mark.parametrize("who", ["other", "missing"])
async def test_replace_overrides_is_none_for_a_stranger_or_a_missing_chart(who):
    owner, repo = uuid4(), InMemoryChartRepository()
    c = chart(owner)
    await repo.add(c)
    target = c.id if who == "other" else uuid4()
    asker = uuid4() if who == "other" else owner
    assert (
        await repo.replace_overrides(target, asker, expected_version=1, overrides=(), now=NOW)
        is None
    )
