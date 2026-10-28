"""PATCH /api/v1/charts/{id}/rhythm: a person's rhythm corrections, saved with the version lock."""

from src.analysis_contract.models import RhythmAnalysis
from tests.unit.api.test_chart_events import edit, pro
from tests.unit.api.test_charts_list import add_chart, signup

BEATS = [i * 500 for i in range(9)]  # 120 bpm, 4 s
THREE_FOUR = {"numerator": 3, "denominator": 4}


def url(chart) -> str:
    return f"/api/v1/charts/{chart.id}/rhythm"


def body(edits: dict | None, base_version: int = 1) -> dict:
    return {"base_version": base_version, "edits": edits}


def change(at_ms: int) -> dict:
    return {"at_ms": at_ms, "time_signature": THREE_FOUR, "beats_per_bar": 3}


async def with_rhythm(api, owner, status="detected"):
    chart = await add_chart(api, owner)
    if status == "detected":
        rhythm = RhythmAnalysis(
            status="detected",
            beats_ms=tuple(BEATS),
            downbeat_activation=tuple(1.0 if i % 4 == 0 else 0.0 for i in range(len(BEATS))),
            downbeats_ms=(0, 2000, 4000),
            segments=[
                {
                    "start_bar": 0,
                    "time_signature": {"numerator": 4, "denominator": 4},
                    "beats_per_bar": 4,
                    "tempo_bpm": 120,
                    "accents": [0],
                }
            ],
            meter_confidence=0.9,
            detector="test",
        )
    else:
        rhythm = RhythmAnalysis(
            status="unknown",
            beats_ms=(),
            downbeat_activation=(),
            downbeats_ms=(),
            segments=(),
            meter_confidence=0.0,
            detector="test",
        )
    meta = chart.metadata.model_copy(update={"rhythm": rhythm})
    chart = chart.model_copy(update={"metadata": meta})
    await api.ingestion.charts.add(chart)
    return chart


async def test_free_gets_403(make_api):
    api = await make_api()
    headers, owner = await signup(api)
    chart = await add_chart(api, owner)
    r = await api.client.patch(url(chart), headers=headers, json=body({"shift_beats": 1}))
    assert r.status_code == 403


async def test_pro_saves_and_version_bumps(make_api):
    api = await make_api()
    headers, owner = await pro(api)
    chart = await add_chart(api, owner)
    r = await api.client.patch(
        url(chart), headers=headers, json=body({"shift_beats": 1, "tempo_scale": 2})
    )
    assert r.status_code == 200
    saved = r.json()
    assert saved["version"] == 2
    assert saved["is_customized"] is True
    assert saved["rhythm_edits"]["shift_beats"] == 1
    assert saved["rhythm_edits"]["tempo_scale"] == 2


async def test_replay_of_stored_edits_is_200_without_bump(make_api):
    api = await make_api()
    headers, owner = await pro(api)
    chart = await add_chart(api, owner)
    payload = body({"shift_beats": 1})
    first = await api.client.patch(url(chart), headers=headers, json=payload)
    again = await api.client.patch(url(chart), headers=headers, json=payload)
    assert again.status_code == 200
    assert again.json()["version"] == first.json()["version"] == 2


async def test_stale_base_version_is_409_version_conflict_with_current_version(make_api):
    api = await make_api()
    headers, owner = await pro(api)
    chart = await add_chart(api, owner)
    await api.client.patch(url(chart), headers=headers, json=body({"shift_beats": 1}))
    r = await api.client.patch(url(chart), headers=headers, json=body({"shift_beats": 2}))
    assert r.status_code == 409
    assert r.json()["code"] == "version_conflict"
    assert r.json()["version"] == 2


async def test_null_edits_resets_to_ai(make_api):
    api = await make_api()
    headers, owner = await pro(api)
    chart = await add_chart(api, owner)
    await api.client.patch(url(chart), headers=headers, json=body({"shift_beats": 1}))
    r = await api.client.patch(url(chart), headers=headers, json=body(None, base_version=2))
    assert r.status_code == 200
    assert r.json()["rhythm_edits"] is None
    assert r.json()["is_customized"] is False
    assert r.json()["version"] == 3


async def test_section_outside_track_is_422(make_api):
    api = await make_api()
    headers, owner = await pro(api)
    chart = await add_chart(api, owner)
    too_long = chart.metadata.duration_ms + 1
    sections = [{"start_ms": 0, "end_ms": too_long, "label": "verse"}]
    r = await api.client.patch(url(chart), headers=headers, json=body({"sections": sections}))
    assert r.status_code == 422


async def test_meter_change_not_on_a_beat_is_422(make_api):
    api = await make_api()
    headers, owner = await pro(api)
    chart = await with_rhythm(api, owner)
    r = await api.client.patch(
        url(chart), headers=headers, json=body({"meter_changes": [change(700)]})
    )
    assert r.status_code == 422


async def test_meter_change_on_a_beat_or_a_doubled_midpoint_is_saved(make_api):
    api = await make_api()
    headers, owner = await pro(api)
    chart = await with_rhythm(api, owner)
    r = await api.client.patch(
        url(chart), headers=headers, json=body({"meter_changes": [change(1000)]})
    )
    assert r.status_code == 200
    r = await api.client.patch(
        url(chart),
        headers=headers,
        json=body({"tempo_scale": 2, "meter_changes": [change(1250)]}, base_version=2),
    )
    assert r.status_code == 200


async def test_meter_change_without_detected_beats_is_not_checked(make_api):
    api = await make_api()
    headers, owner = await pro(api)
    chart = await with_rhythm(api, owner, status="unknown")
    r = await api.client.patch(
        url(chart), headers=headers, json=body({"meter_changes": [change(700)]})
    )
    assert r.status_code == 200


async def test_chord_edit_and_rhythm_edit_share_the_version(make_api):
    api = await make_api()
    headers, owner = await pro(api)
    chart = await add_chart(api, owner)
    await api.client.patch(url(chart), headers=headers, json=body({"shift_beats": 1}))
    r = await api.client.patch(
        f"/api/v1/charts/{chart.id}/events",
        headers=headers,
        json={"base_version": 1, "overrides": [edit(chart, quality="minor")]},
    )
    assert r.status_code == 409
    assert r.json()["version"] == 2
