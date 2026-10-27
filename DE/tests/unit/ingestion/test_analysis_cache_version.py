from src.analysis_contract.models import AnalysisResult
from src.ingestion.infrastructure.memory import InMemoryAnalysisCache
from src.ingestion.infrastructure.mock_engine import FIXTURES_DIR

RESULT = AnalysisResult.model_validate_json(
    (FIXTURES_DIR / "ii_v_i_c.result.json").read_text(encoding="utf-8")
)


def made_by(version: str) -> AnalysisResult:
    return RESULT.model_copy(
        update={"metadata": RESULT.metadata.model_copy(update={"model_version": version})}
    )


async def test_a_result_from_another_model_version_is_not_served():
    cache = InMemoryAnalysisCache(model_version="v2")
    await cache.put(made_by("v1"))
    assert await cache.get(RESULT.content_hash) is None


async def test_a_new_analysis_replaces_the_stale_one():
    cache = InMemoryAnalysisCache(model_version="v2")
    await cache.put(made_by("v1"))
    await cache.put(made_by("v2"))
    assert (await cache.get(RESULT.content_hash)).metadata.model_version == "v2"


async def test_without_a_required_version_everything_is_served():
    cache = InMemoryAnalysisCache()
    await cache.put(made_by("v1"))
    assert await cache.get(RESULT.content_hash) is not None
