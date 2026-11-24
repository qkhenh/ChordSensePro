from pathlib import Path

import pytest
from yt_dlp.utils import DownloadError

from src.analysis_contract.models import ErrorCode
from src.ingestion.domain.errors import IngestionError
from src.ingestion.infrastructure.media import RealMediaResolver

YOUTUBE = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
SOUNDCLOUD = "https://soundcloud.com/artist/track"
GOOD_INFO = {"title": "Song", "uploader": "Band", "duration": 200}


class FakeYtDlp:
    def __init__(self, info=None, download_error: Exception | None = None) -> None:
        self.info = GOOD_INFO if info is None else info
        self.download_error = download_error
        self.calls: list[str] = []

    def probe(self, url: str) -> dict:
        self.calls.append("probe")
        return self.info

    def download(self, url: str, dest_dir: Path) -> Path:
        self.calls.append("download")
        if self.download_error:
            raise self.download_error
        path = dest_dir / "x.m4a"
        path.write_bytes(b"audio")
        return path


class FakeFetcher:
    def __init__(self) -> None:
        self.urls: list[str] = []

    async def fetch(self, url: str, dest: Path) -> Path:
        self.urls.append(url)
        return dest


def make(ytdlp, fetcher=None, max_duration_ms=600_000):
    return RealMediaResolver(fetcher or FakeFetcher(), max_duration_ms=max_duration_ms, ytdlp=ytdlp)


async def test_youtube_probes_then_downloads(tmp_path):
    ytdlp = FakeYtDlp()
    media = await make(ytdlp).resolve(YOUTUBE, tmp_path)
    assert ytdlp.calls == ["probe", "download"]
    assert (media.title, media.artist, media.playback.kind) == ("Song", "Band", "youtube")
    assert media.path.exists()


async def test_soundcloud_goes_through_ytdlp(tmp_path):
    ytdlp = FakeYtDlp()
    media = await make(ytdlp).resolve(SOUNDCLOUD, tmp_path)
    assert ytdlp.calls == ["probe", "download"]
    assert media.playback.kind == "soundcloud"


async def test_too_long_is_rejected_before_download(tmp_path):
    ytdlp = FakeYtDlp({**GOOD_INFO, "duration": 601})
    with pytest.raises(IngestionError) as err:
        await make(ytdlp).resolve(YOUTUBE, tmp_path)
    assert err.value.code == ErrorCode.DURATION_TOO_LONG
    assert "download" not in ytdlp.calls


@pytest.mark.parametrize(
    "info",
    [
        {**GOOD_INFO, "entries": []},
        {**GOOD_INFO, "_type": "playlist"},
        {**GOOD_INFO, "is_live": True},
        {"title": "Song", "uploader": "Band"},
    ],
)
async def test_unsupported_media_is_unresolvable(tmp_path, info):
    ytdlp = FakeYtDlp(info)
    with pytest.raises(IngestionError) as err:
        await make(ytdlp).resolve(YOUTUBE, tmp_path)
    assert err.value.code == ErrorCode.URL_UNRESOLVABLE
    assert "download" not in ytdlp.calls


async def test_bot_check_is_reported_as_verification(tmp_path):
    ytdlp = FakeYtDlp(download_error=DownloadError("Sign in to confirm you're not a bot"))
    with pytest.raises(IngestionError) as err:
        await make(ytdlp).resolve(YOUTUBE, tmp_path)
    assert err.value.code == ErrorCode.URL_UNRESOLVABLE
    assert "verification" in str(err.value)


async def test_other_ytdlp_failure_is_unresolvable(tmp_path):
    ytdlp = FakeYtDlp(download_error=DownloadError("Video unavailable"))
    with pytest.raises(IngestionError) as err:
        await make(ytdlp).resolve(YOUTUBE, tmp_path)
    assert err.value.code == ErrorCode.URL_UNRESOLVABLE


async def test_direct_link_uses_the_safe_fetcher(tmp_path):
    ytdlp, fetcher = FakeYtDlp(), FakeFetcher()
    media = await make(ytdlp, fetcher).resolve("https://example.com/song.mp3", tmp_path)
    assert fetcher.urls == ["https://example.com/song.mp3"]
    assert ytdlp.calls == []
    assert media.playback.kind == "direct"
