from pathlib import Path

import pytest

from src.analysis_contract.models import ErrorCode
from src.ingestion.domain.errors import IngestionError
from src.ingestion.infrastructure.media import (
    DownloadError,
    RealMediaResolver,
    YoutubeDLError,
    YtDlpClient,
)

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


def make(ytdlp, fetcher=None, max_duration_ms=600_000, max_bytes=1000):
    return RealMediaResolver(
        fetcher or FakeFetcher(),
        max_duration_ms=max_duration_ms,
        ytdlp=ytdlp,
        max_bytes=max_bytes,
    )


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


async def test_known_oversize_is_file_too_large_before_download(tmp_path):
    ytdlp = FakeYtDlp({**GOOD_INFO, "filesize_approx": 5000})
    with pytest.raises(IngestionError) as err:
        await make(ytdlp).resolve(YOUTUBE, tmp_path)
    assert err.value.code == ErrorCode.FILE_TOO_LARGE
    assert "download" not in ytdlp.calls


async def test_downloaded_file_over_the_limit_is_file_too_large(tmp_path):
    with pytest.raises(IngestionError) as err:
        await make(FakeYtDlp(), max_bytes=3).resolve(YOUTUBE, tmp_path)
    assert err.value.code == ErrorCode.FILE_TOO_LARGE
    assert not list(tmp_path.iterdir())


async def test_missing_extra_is_a_clean_error(tmp_path, monkeypatch):
    monkeypatch.setattr("src.ingestion.infrastructure.media.YoutubeDL", None)
    resolver = make(YtDlpClient(max_bytes=1000))
    with pytest.raises(IngestionError) as err:
        await resolver.resolve(YOUTUBE, tmp_path)
    assert err.value.code == ErrorCode.URL_UNRESOLVABLE
    assert "not available on this server" in str(err.value)


@pytest.mark.parametrize("error", [YoutubeDLError("boom"), OSError("disk")])
async def test_other_failures_are_unresolvable(tmp_path, error):
    with pytest.raises(IngestionError) as err:
        await make(FakeYtDlp(download_error=error)).resolve(YOUTUBE, tmp_path)
    assert err.value.code == ErrorCode.URL_UNRESOLVABLE
