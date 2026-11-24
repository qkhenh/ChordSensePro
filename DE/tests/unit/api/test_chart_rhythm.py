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


class _FakeRedetectAnalyzer:
    version = "beat_this-final0+decoder-3"

    def analyze(self, _path):
        return RhythmAnalysis(
            status="detected",
            beats_ms=(2969, 3747, 4536, 5339, 6156, 6907, 7728, 8552, 9382, 10186),
            downbeat_activation=(0.0, 0.98, 0.0, 0.1, 0.0, 0.99, 0.0, 0.1, 0.0, 0.99),
            downbeats_ms=(3747, 6907, 10186),
            segments=[
                {
                    "start_bar": 0,
                    "time_signature": {"numerator": 4, "denominator": 4},
                    "beats_per_bar": 4,
                    "tempo_bpm": 72.0,
                    "accents": [0],
                }
            ],
            meter_confidence=0.88,
            detector="beat_this-final0",
        )


def _write_stored_wav(api, chart) -> None:
    audio_dir = api.data_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    (audio_dir / f"{chart.source.content_hash}.wav").write_bytes(b"RIFF....WAVEfmt ")


async def test_redetect_replaces_rhythm_keeps_edit_layers_and_bumps_version(make_api, monkeypatch):
    from src.api.routers import charts as charts_router

    monkeypatch.setattr(charts_router, "build_analyzers", lambda: (_FakeRedetectAnalyzer(), None))
    api = await make_api()
    headers, owner = await pro(api)
    chart = await add_chart(api, owner)
    _write_stored_wav(api, chart)
    # Apply both chord and rhythm edits first
    await api.client.patch(
        f"/api/v1/charts/{chart.id}/events",
        headers=headers,
        json={"base_version": 1, "overrides": [edit(chart, quality="minor")]},
    )
    await api.client.patch(
        url(chart), headers=headers, json=body({"shift_beats": 1}, base_version=2)
    )

    r = await api.client.post(f"{url(chart)}/redetect", headers=headers)
    assert r.status_code == 200
    saved = r.json()
    assert saved["version"] == 4
    assert saved["metadata"]["rhythm"]["status"] == "detected"
    assert saved["metadata"]["rhythm"]["beats_ms"][0] == 2969
    assert saved["metadata"]["rhythm"]["downbeats_ms"][0] == 3747
    assert saved["metadata"]["beat_grid"]["tempo_bpm"] == 72.0
    assert len(saved["overrides"]) == 1
    assert saved["rhythm_edits"]["shift_beats"] == 1


async def test_free_user_may_redetect(make_api, monkeypatch):
    from src.api.routers import charts as charts_router

    monkeypatch.setattr(charts_router, "build_analyzers", lambda: (_FakeRedetectAnalyzer(), None))
    api = await make_api()
    headers, owner = await signup(api)
    chart = await add_chart(api, owner)
    _write_stored_wav(api, chart)

    r = await api.client.post(f"{url(chart)}/redetect", headers=headers)
    assert r.status_code == 200
    assert r.json()["metadata"]["rhythm"]["status"] == "detected"


async def test_redetect_no_wav_is_404(make_api, monkeypatch):
    from src.api.routers import charts as charts_router

    monkeypatch.setattr(charts_router, "build_analyzers", lambda: (_FakeRedetectAnalyzer(), None))
    api = await make_api()
    headers, owner = await signup(api)
    chart = await add_chart(api, owner)

    r = await api.client.post(f"{url(chart)}/redetect", headers=headers)
    assert r.status_code == 404


async def test_redetect_no_analyzer_is_503(make_api, monkeypatch):
    from src.api.routers import charts as charts_router

    monkeypatch.setattr(charts_router, "build_analyzers", lambda: (None, None))
    api = await make_api()
    headers, owner = await signup(api)
    chart = await add_chart(api, owner)
    _write_stored_wav(api, chart)

    r = await api.client.post(f"{url(chart)}/redetect", headers=headers)
    assert r.status_code == 503
    assert r.json()["code"] == "rhythm_unavailable"


class _FakeSections:
    """Stands in for StructureAnalyzer: one intro and one verse on the new bar lines."""

    def analyze(self, _path, rhythm, duration_ms):
        from src.analysis_contract.models import SectionLabel, SongSection

        first = rhythm.downbeats_ms[0]
        return (
            SongSection(start_ms=0, end_ms=first, label=SectionLabel.INTRO),
            SongSection(start_ms=first, end_ms=duration_ms, label=SectionLabel.VERSE, number=1),
        )


async def test_redetect_without_a_structure_stage_has_no_sections(make_api, monkeypatch):
    from src.api.routers import charts as charts_router

    monkeypatch.setattr(charts_router, "build_analyzers", lambda: (_FakeRedetectAnalyzer(), None))
    api = await make_api()
    headers, owner = await signup(api)
    chart = await add_chart(api, owner)
    _write_stored_wav(api, chart)

    r = await api.client.post(f"{url(chart)}/redetect", headers=headers)
    meta = r.json()["metadata"]
    assert (meta["structure"], meta["sections"]) == ("unavailable", [])


async def test_redetect_leaves_sections_pending_then_the_stage_fills_them_in(make_api, monkeypatch):
    from src.api.routers import charts as charts_router

    monkeypatch.setattr(charts_router, "build_analyzers", lambda: (_FakeRedetectAnalyzer(), None))
    api = await make_api(structure_analyzer=_FakeSections())
    headers, owner = await signup(api)
    chart = await add_chart(api, owner)
    _write_stored_wav(api, chart)

    r = await api.client.post(f"{url(chart)}/redetect", headers=headers)
    meta = r.json()["metadata"]
    assert (meta["structure"], meta["sections"]) == ("pending", [])
    version = r.json()["version"]

    await api.ingestion.structure.drain()
    later = (await api.client.get(f"/api/v1/charts/{chart.id}", headers=headers)).json()
    assert later["metadata"]["structure"] == "done"
    assert [s["label"] for s in later["metadata"]["sections"]] == ["intro", "verse"]
    assert later["version"] == version  # the fill-in never makes an edit conflict
