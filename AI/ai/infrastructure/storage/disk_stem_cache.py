from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

from ai.application.ports.data_repository import AbstractStemCache
from ai.config import STEM_CACHE_DIR


class DiskStemCache(AbstractStemCache):
    def __init__(self, cache_dir: Path = STEM_CACHE_DIR):
        self.cache_dir = Path(cache_dir)

    def path_for_file(self, filepath: Path, demucs_model: str, target_sr: int = 24000) -> Path:
        st = filepath.stat()
        sig = f"{filepath.name}|{st.st_size}|{st.st_mtime_ns}|{demucs_model}|{target_sr}"
        digest = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:12]
        safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", filepath.stem)[:40]
        return self.cache_dir / f"{safe_stem}_{demucs_model}_{digest}.npy"

    def path_for_bytes(self, data: bytes, demucs_model: str, target_sr: int = 24000) -> Path:
        digest = hashlib.sha1(data).hexdigest()[:16]
        return self.cache_dir / f"bytes_{demucs_model}_{target_sr}_{digest}.npy"

    def get_by_file(
        self, filepath: Path, demucs_model: str, target_sr: int = 24000
    ) -> np.ndarray | None:
        p = self.path_for_file(filepath, demucs_model, target_sr)
        if p.exists():
            return np.load(p)
        return None

    def put_by_file(
        self, filepath: Path, demucs_model: str, audio: np.ndarray, target_sr: int = 24000
    ) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(self.path_for_file(filepath, demucs_model, target_sr), audio)
        except Exception:
            pass

    def get_by_bytes(
        self, data: bytes, demucs_model: str, target_sr: int = 24000
    ) -> np.ndarray | None:
        p = self.path_for_bytes(data, demucs_model, target_sr)
        if p.exists():
            return np.load(p)
        return None

    def put_by_bytes(
        self, data: bytes, demucs_model: str, audio: np.ndarray, target_sr: int = 24000
    ) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(self.path_for_bytes(data, demucs_model, target_sr), audio)
        except Exception:
            pass
