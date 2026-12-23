"""Media resolvers and the mapping from a link to how the client plays it."""

import asyncio
import hashlib
import math
import os
import re
import shutil
import struct
import sys
import wave
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import parse_qs, unquote, urlsplit

from src.analysis_contract.models import ErrorCode, PlaybackSource
from src.ingestion.application.fetcher import SafeFetcher
from src.ingestion.domain.errors import IngestionError
from src.ingestion.domain.naming import safe_stem, safe_title
from src.ingestion.domain.ports import ResolvedMedia

try:
    from yt_dlp import YoutubeDL
    from yt_dlp.utils import DownloadError, YoutubeDLError
except ImportError:  # the `media` extra is not installed; only the real resolver needs it

    class YoutubeDLError(Exception):  # type: ignore[no-redef]
        pass

    class DownloadError(YoutubeDLError):  # type: ignore[no-redef]
        pass

    YoutubeDL = None  # type: ignore[assignment,misc]

_TOO_LARGE = "the audio is larger than the limit"
_CANNOT_DOWNLOAD = "the link cannot be downloaded"
_YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}
_SOUNDCLOUD_HOSTS = {
    "soundcloud.com",
    "www.soundcloud.com",
    "m.soundcloud.com",
    "on.soundcloud.com",
}
_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
_VIDEO_PATH = re.compile(r"^/(?:embed|shorts|live|v)/([A-Za-z0-9_-]{11})(?:/|$)")


def _youtube_id(host: str, path: str, query: str) -> str | None:
    if host == "youtu.be":
        candidate = path.strip("/").split("/")[0]
    elif path == "/watch":
        candidate = (parse_qs(query).get("v") or [""])[0]
    else:
        match = _VIDEO_PATH.match(path)
        candidate = match.group(1) if match else ""
    return candidate if _VIDEO_ID.fullmatch(candidate) else None


def playback_for_url(url: str) -> PlaybackSource:
    """YouTube/SoundCloud play in their embedded players (the server keeps no audio);
    anything else is a direct link the browser plays from its origin."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if host in _YOUTUBE_HOSTS or host == "youtu.be":
        video = _youtube_id(host, parts.path, parts.query)
        if video is None:
            raise IngestionError(ErrorCode.URL_UNRESOLVABLE, "the link has no video id")
        return PlaybackSource(kind="youtube", embed_id=video)
    if host in _SOUNDCLOUD_HOSTS:
        return PlaybackSource(
            kind="soundcloud", embed_id=f"{parts.scheme}://{parts.netloc}{parts.path}"
        )
    return PlaybackSource(kind="direct", audio_url=url)


def _write_tone(dest: Path, url: str, seconds: int = 3, rate: int = 44_100) -> None:
    """A short tone whose pitch depends on the link, so different links give different audio."""
    freq = 220 + int(hashlib.sha256(url.encode()).hexdigest(), 16) % 440
    with wave.open(str(dest), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(
            b"".join(
                struct.pack("<h", int(9000 * math.sin(2 * math.pi * freq * i / rate)))
                for i in range(seconds * rate)
            )
        )


def _title_from_url(url: str) -> tuple[str, str]:
    """A display title from the last path segment (or the host), plus that raw segment."""
    parts = urlsplit(url)
    last = unquote(parts.path.rstrip("/").rsplit("/", 1)[-1])
    title = safe_title(last) if last else (parts.hostname or "Untitled")
    if title == "Untitled" and parts.hostname:
        title = parts.hostname
    return title, last


class FakeMediaResolver:
    """M2 stand-in for the yt-dlp resolver: "downloads" the demo audio, or a tone if none."""

    def __init__(self, demo_audio: Path | None) -> None:
        self._demo_audio = demo_audio

    async def resolve(self, url: str, dest_dir: Path) -> ResolvedMedia:
        if "fail-unresolvable" in url:
            raise IngestionError(ErrorCode.URL_UNRESOLVABLE, "the link cannot be resolved")
        title, last = _title_from_url(url)
        dest = dest_dir / f"{safe_stem(last or title)}.wav"
        if self._demo_audio is not None:
            shutil.copyfile(self._demo_audio, dest)
        else:
            _write_tone(dest, url)
        return ResolvedMedia(path=dest, title=title, artist=None, playback=playback_for_url(url))


class YtDlpPort(Protocol):
    def probe(self, url: str) -> dict[str, Any]: ...

    def download(self, url: str, dest_dir: Path) -> Path: ...


def _js_runtimes() -> dict[str, dict[str, str]]:
    """yt-dlp needs a JavaScript runtime for YouTube; use the deno binary from the venv."""
    names = ("deno.exe", "deno") if os.name == "nt" else ("deno",)
    for name in names:
        found = shutil.which(name)
        if found is None:
            for folder in (Path(sys.executable).parent, Path(sys.prefix) / "bin"):
                if (folder / name).exists():
                    found = str(folder / name)
                    break
        if found is not None:
            return {"deno": {"path": found}}
    return {"deno": {}}


class YtDlpClient:
    """The real yt-dlp: metadata first, then the best audio stream, with no post-processing
    (the normalizer converts whatever container comes back)."""

    def __init__(self, *, max_bytes: int) -> None:
        self._max_bytes = max_bytes

    def _options(self, dest_dir: Path | None) -> dict[str, Any]:
        options: dict[str, Any] = {
            "format": "bestaudio/best",
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "retries": 5,
            "fragment_retries": 5,
            "extractor_retries": 3,
            "socket_timeout": 30,
            "max_filesize": self._max_bytes,
            "js_runtimes": _js_runtimes(),
        }
        if dest_dir is not None:
            options["outtmpl"] = str(dest_dir / "%(id)s.%(ext)s")
        cookies = os.environ.get("YTDLP_COOKIES")
        if cookies and Path(cookies).is_file():
            options["cookiefile"] = cookies
        return options

    @staticmethod
    def _require_ytdlp() -> None:
        if YoutubeDL is None:
            raise IngestionError(
                ErrorCode.URL_UNRESOLVABLE, "link downloads are not available on this server"
            )

    def probe(self, url: str) -> dict[str, Any]:
        self._require_ytdlp()
        with YoutubeDL(self._options(None)) as ydl:
            return ydl.extract_info(url, download=False) or {}

    def download(self, url: str, dest_dir: Path) -> Path:
        self._require_ytdlp()
        with YoutubeDL(self._options(dest_dir)) as ydl:
            info = ydl.extract_info(url, download=True) or {}
        for item in info.get("requested_downloads") or []:
            path = Path(item.get("filepath") or "")
            if path.is_file():
                return path
        raise IngestionError(ErrorCode.URL_UNRESOLVABLE, "no audio could be downloaded")


class RealMediaResolver:
    """YouTube/SoundCloud links go through yt-dlp; any other link through the SSRF-safe fetcher."""

    def __init__(
        self,
        fetcher: SafeFetcher,
        *,
        max_duration_ms: int,
        ytdlp: YtDlpPort,
        max_bytes: int | None = None,
    ) -> None:
        self._fetcher = fetcher
        self._max_bytes = max_bytes
        self._max_duration_ms = max_duration_ms
        self._ytdlp = ytdlp

    async def resolve(self, url: str, dest_dir: Path) -> ResolvedMedia:
        playback = playback_for_url(url)
        if playback.kind == "direct":
            title, last = _title_from_url(url)
            dest = dest_dir / f"{safe_stem(last or title)}.audio"
            path = await self._fetcher.fetch(url, dest)
            return ResolvedMedia(path=path, title=title, artist=None, playback=playback)
        try:
            info = await asyncio.to_thread(self._ytdlp.probe, url)
            self._check(info)
            path = await asyncio.to_thread(self._ytdlp.download, url, dest_dir)
        except IngestionError:
            raise
        except YoutubeDLError as exc:
            raise _download_error(exc) from None
        except OSError:
            raise IngestionError(ErrorCode.URL_UNRESOLVABLE, _CANNOT_DOWNLOAD) from None
        if self._max_bytes is not None and path.stat().st_size > self._max_bytes:
            path.unlink(missing_ok=True)
            raise IngestionError(ErrorCode.FILE_TOO_LARGE, _TOO_LARGE)
        title = safe_title(str(info.get("title") or ""))
        artist = info.get("uploader") or info.get("channel")
        return ResolvedMedia(
            path=path, title=title, artist=str(artist) if artist else None, playback=playback
        )

    def _check(self, info: dict[str, Any]) -> None:
        if (
            info.get("entries") is not None
            or info.get("_type") == "playlist"
            or info.get("is_live")
        ):
            raise IngestionError(
                ErrorCode.URL_UNRESOLVABLE, "playlists and live streams are not supported"
            )
        duration = info.get("duration")
        if not isinstance(duration, int | float) or duration <= 0:
            raise IngestionError(ErrorCode.URL_UNRESOLVABLE, "the link has no known duration")
        if duration * 1000 > self._max_duration_ms:
            raise IngestionError(ErrorCode.DURATION_TOO_LONG, "the video is too long")
        # yt-dlp silently skips a file over max_filesize, so refuse it here with the right error.
        size = info.get("filesize") or info.get("filesize_approx")
        if self._max_bytes is not None and isinstance(size, int | float) and size > self._max_bytes:
            raise IngestionError(ErrorCode.FILE_TOO_LARGE, _TOO_LARGE)


def _download_error(exc: YoutubeDLError) -> IngestionError:
    text = str(exc).lower()
    if "sign in" in text or "not a bot" in text:
        return IngestionError(
            ErrorCode.URL_UNRESOLVABLE,
            "YouTube asked for verification; try again later or upload the file",
        )
    if "max-filesize" in text:
        return IngestionError(ErrorCode.FILE_TOO_LARGE, _TOO_LARGE)
    return IngestionError(ErrorCode.URL_UNRESOLVABLE, _CANNOT_DOWNLOAD)
