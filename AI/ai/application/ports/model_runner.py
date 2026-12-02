from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class AbstractModelRunner(ABC):
    is_v5: bool = False
    is_v6: bool = False
    is_frame_level: bool = False
    crf_stride: int = 4
    context_dim: int = 256
    cqt_bins: int = 60
    combo_mask: np.ndarray | None = None
    v5_meta: dict[str, Any] = {}

    @abstractmethod
    def predict(self, wav_float32: np.ndarray) -> Any:
        raise NotImplementedError

    def predict_frame_probs(
        self, wav_float32: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        raise NotImplementedError

    def encode_chunk_v5(self, wav_float32: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def encode_chunk_v5_full(
        self, wav_float32: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        raise NotImplementedError

    def encode_chunks_batch_v5(
        self, wav_batch_f32: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        raise NotImplementedError

    def decode_song_v5(
        self,
        song_emb: np.ndarray,
        frame_rms_db: np.ndarray,
        song_cqt: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def decode_song_v6(
        self,
        song_emb: np.ndarray,
        frame_rms_db: np.ndarray,
        song_cqt: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        raise NotImplementedError
