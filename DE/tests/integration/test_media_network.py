import os
import tempfile
from pathlib import Path

import pytest

from src.ingestion.infrastructure.media import YtDlpClient

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(
        os.environ.get("RUN_NETWORK_TESTS") != "1", reason="set RUN_NETWORK_TESTS=1 to run"
    ),
]

YOUTUBE_SHORT = "https://www.youtube.com/watch?v=jNQXAC9IVRw"  # "Me at the zoo", 19 s
SOUNDCLOUD_TRACK = os.environ.get(
    "NETWORK_SOUNDCLOUD_URL", "https://soundcloud.com/forss/flickermood"
)


@pytest.mark.parametrize("url", [YOUTUBE_SHORT, SOUNDCLOUD_TRACK])
def test_real_download(url):
    client = YtDlpClient(max_bytes=20 * 1024 * 1024)
    with tempfile.TemporaryDirectory() as tmp:
        info = client.probe(url)
        assert info["duration"] > 0
        path = Path(client.download(url, Path(tmp)))
        assert path.stat().st_size > 0
