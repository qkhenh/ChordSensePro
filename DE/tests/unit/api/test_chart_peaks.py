"""GET /charts/{id}/peaks: the waveform strip's data for charts whose audio is stored (Task 9)."""

import numpy as np
import pytest

from src.analysis_contract.models import PlaybackSource, SourceKind
from tests.unit.api.test_chart_audio import add_chart, signup

soundfile = pytest.importorskip("soundfile")

SR = 44_100


async def chart_with_wav(api, owner, seconds=0.5, level=0.5):
    chart = await add_chart(api, owner, with_file=False)
    audio = api.data_dir / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    samples = np.full(int(SR * seconds), level, dtype=np.float32)
    soundfile.write(str(audio / f"{chart.source.content_hash}.wav"), samples, SR, subtype="PCM_16")
    return chart


def peaks_url(chart) -> str:
    return f"/api/v1/charts/{chart.id}/peaks"


async def test_peaks_of_a_stored_wav(make_api):
    api = await make_api()
    headers, owner = await signup(api)
    chart = await chart_with_wav(api, owner)
    r = await api.client.get(peaks_url(chart), headers=headers)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["rate_hz"] == 100
    assert len(body["peaks"]) == 50
    assert set(body["peaks"]) == {round(0.5 * 255)}
    assert (api.data_dir / "peaks" / f"{chart.source.content_hash}.json").is_file()


async def test_second_call_reads_the_cache(make_api):
    api = await make_api()
    headers, owner = await signup(api)
    chart = await chart_with_wav(api, owner)
    first = (await api.client.get(peaks_url(chart), headers=headers)).json()
    (api.data_dir / "audio" / f"{chart.source.content_hash}.wav").unlink()
    r = await api.client.get(peaks_url(chart), headers=headers)
    assert r.status_code == 200 and r.json() == first


@pytest.mark.parametrize(
    "playback",
    [
        PlaybackSource(kind="youtube", embed_id="dQw4w9WgXcQ"),
        PlaybackSource(kind="soundcloud", embed_id="https://soundcloud.com/a/b"),
    ],
)
async def test_embedded_source_is_404(make_api, playback):
    api = await make_api()
    headers, owner = await signup(api)
    chart = await add_chart(api, owner, playback=playback, kind=SourceKind.URL)
    assert (await api.client.get(peaks_url(chart), headers=headers)).status_code == 404


async def test_a_deleted_wav_without_a_cache_is_404(make_api):
    api = await make_api()
    headers, owner = await signup(api)
    chart = await add_chart(api, owner, with_file=False)
    assert (await api.client.get(peaks_url(chart), headers=headers)).status_code == 404


async def test_other_owner_is_404(make_api):
    api = await make_api()
    _, owner = await signup(api)
    chart = await chart_with_wav(api, owner)
    stranger, _ = await signup(api, email="bob@example.com")
    assert (await api.client.get(peaks_url(chart), headers=stranger)).status_code == 404


async def test_needs_a_sign_in(make_api):
    api = await make_api()
    _, owner = await signup(api)
    chart = await chart_with_wav(api, owner)
    assert (await api.client.get(peaks_url(chart))).status_code == 401
