"""The fingerprint of an upload: SHA-256 of its raw bytes (the analysis cache's first key)."""

import hashlib
from pathlib import Path

_BLOCK = 1 << 20


def new_digest() -> "hashlib._Hash":
    return hashlib.sha256()


def file_fingerprint(path: Path) -> str:
    """Same value ``submit_file`` computes while streaming the same bytes."""
    digest = new_digest()
    with path.open("rb") as handle:
        while block := handle.read(_BLOCK):
            digest.update(block)
    return digest.hexdigest()
