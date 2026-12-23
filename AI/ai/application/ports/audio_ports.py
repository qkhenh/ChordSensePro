from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from ai.domain.entities import AudioBuffer


class AbstractAudioDecoder(ABC):
    @abstractmethod
    def decode_bytes(self, data: bytes, filename: str = "") -> AudioBuffer:
        raise NotImplementedError

    def decode_file(self, filepath: Path) -> AudioBuffer:
        path = Path(filepath)
        return self.decode_bytes(path.read_bytes(), filename=path.name)

    @abstractmethod
    def resample_mono(self, wav_mono: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def to_int16_mono(self, wav_mono: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        raise NotImplementedError


class AbstractStemSeparator(ABC):
    @abstractmethod
    def separate_waveform(
        self,
        wav_float: np.ndarray,
        sr: int,
        target_sr: int,
        progress_cb: Any | None = None,
        show_progress: bool = True,
    ) -> np.ndarray:
        raise NotImplementedError


class AbstractStemRouter(ABC):
    @abstractmethod
    def is_solo_clean(self, wav_stereo_or_mono: np.ndarray, sr: int) -> bool:
        raise NotImplementedError

    @abstractmethod
    def route_dynamic(
        self,
        wav_stereo_or_mono: np.ndarray,
        sr: int,
        target_sr: int,
        separator: AbstractStemSeparator | None,
        window_s: float = 4.0,
        xfade_ms: float = 250.0,
        precomputed_stems: np.ndarray | None = None,
    ) -> np.ndarray:
        raise NotImplementedError
