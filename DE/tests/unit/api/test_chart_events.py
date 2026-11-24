"""PATCH /api/v1/charts/{id}/events: a person's corrections, saved with a version lock."""

from uuid import uuid4

from src.analysis_contract.models import ChordLabelDTO, chord_symbol
from tests.unit.api.test_charts_list import add_chart, signup


def url(chart) -> str:
    return f"/api/v1/charts/{chart.id}/events"


def edit(chart, index: int = 0, **chord) -> dict:
    """A ``set`` override of the chart's ``index``-th event to the given chord."""
    base = chart.ai_events[index]
    label = ChordLabelDTO.model_validate({**base.chord.model_dump(mode="json"), **chord})
    event = base.model_copy(update={"chord": label, "symbol": chord_symbol(label)})
    return {"event_id": base.event_id, "op": "set", "event": event.model_dump(mode="json")}


def body(overrides: list[dict], base_version: int = 1) -> dict:
    return {"base_version": base_version, "overrides": overrides}


async def pro(api, email="pro@example.com"):
    headers, owner = await signup(api, email)
    await api.container.users.set_role(owner, "paid")
    return headers, owner


class TestPatch:
    async def test_sets_overrides_and_bumps_the_version(self, make_api):
        api = await make_api()
        headers, owner = await pro(api)
        chart = await add_chart(api, owner)

        r = await api.client.patch(
            url(chart), headers=headers, json=body([edit(chart, quality="minor")])
        )
        assert r.status_code == 200
        saved = r.json()
        assert saved["version"] == 2
        assert saved["is_customized"] is True
        assert saved["overrides"][0]["event"]["chord"]["quality"] == "minor"

    async def test_replaying_the_same_patch_changes_nothing(self, make_api):
        api = await make_api()
        headers, owner = await pro(api)
        chart = await add_chart(api, owner)
        payload = body([edit(chart, quality="minor")])

        first = await api.client.patch(url(chart), headers=headers, json=payload)
        again = await api.client.patch(url(chart), headers=headers, json=payload)
        assert again.status_code == 200
        assert again.json()["version"] == first.json()["version"] == 2

    async def test_a_stale_base_version_is_409_with_the_current_version(self, make_api):
        api = await make_api()
        headers, owner = await pro(api)
        chart = await add_chart(api, owner)
        await api.client.patch(
            url(chart), headers=headers, json=body([edit(chart, quality="minor")])
        )

        r = await api.client.patch(
            url(chart),
            headers=headers,
            json=body([edit(chart, quality="dominant", extension="dom7")]),
        )
        assert r.status_code == 409
        assert r.json()["code"] == "version_conflict"
        assert r.json()["version"] == 2

    async def test_a_free_role_is_403(self, make_api):
        api = await make_api()
        headers, owner = await signup(api)
        chart = await add_chart(api, owner)

        r = await api.client.patch(
            url(chart), headers=headers, json=body([edit(chart, quality="minor")])
        )
        assert r.status_code == 403

    async def test_a_symbol_that_does_not_match_the_chord_is_422(self, make_api):
        api = await make_api()
        headers, owner = await pro(api)
        chart = await add_chart(api, owner)
        bad = edit(chart, quality="minor")
        bad["event"]["symbol"] = "Zzz"

        r = await api.client.patch(url(chart), headers=headers, json=body([bad]))
        assert r.status_code == 422

    async def test_an_unknown_event_is_422(self, make_api):
        api = await make_api()
        headers, owner = await pro(api)
        chart = await add_chart(api, owner)
        ghost = edit(chart, quality="minor")
        ghost["event_id"] = ghost["event"]["event_id"] = "nope"

        r = await api.client.patch(url(chart), headers=headers, json=body([ghost]))
        assert r.status_code == 422

    async def test_an_overlapping_override_is_422(self, make_api):
        api = await make_api()
        headers, owner = await pro(api)
        chart = await add_chart(api, owner)
        wide = edit(chart, 0)
        wide["event"]["end_ms"] = chart.ai_events[1].end_ms

        r = await api.client.patch(url(chart), headers=headers, json=body([wide]))
        assert r.status_code == 422

    async def test_empty_overrides_reset_to_the_ai_baseline(self, make_api):
        api = await make_api()
        headers, owner = await pro(api)
        chart = await add_chart(api, owner)
        await api.client.patch(
            url(chart), headers=headers, json=body([edit(chart, quality="minor")])
        )

        r = await api.client.patch(url(chart), headers=headers, json=body([], base_version=2))
        assert r.status_code == 200
        assert r.json()["overrides"] == []
        assert r.json()["is_customized"] is False
        assert r.json()["version"] == 3

    async def test_someone_elses_chart_is_404(self, make_api):
        api = await make_api()
        headers, _ = await pro(api)
        _, other = await signup(api, "bob@example.com")
        chart = await add_chart(api, other)

        r = await api.client.patch(
            url(chart), headers=headers, json=body([edit(chart, quality="minor")])
        )
        assert r.status_code == 404

    async def test_an_unknown_chart_is_404(self, make_api):
        api = await make_api()
        headers, _ = await pro(api)
        r = await api.client.patch(
            f"/api/v1/charts/{uuid4()}/events", headers=headers, json=body([])
        )
        assert r.status_code == 404
