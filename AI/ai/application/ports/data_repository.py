from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


class AbstractStemCache(ABC):
    @abstractmethod
    def get_by_file(
        self, filepath: Path, demucs_model: str, target_sr: int = 24000
    ) -> np.ndarray | None:
        raise NotImplementedError

    @abstractmethod
    def put_by_file(
        self, filepath: Path, demucs_model: str, audio: np.ndarray, target_sr: int = 24000
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_by_bytes(
        self, data: bytes, demucs_model: str, target_sr: int = 24000
    ) -> np.ndarray | None:
        raise NotImplementedError

    @abstractmethod
    def put_by_bytes(
        self, data: bytes, demucs_model: str, audio: np.ndarray, target_sr: int = 24000
    ) -> None:
        raise NotImplementedError


class AbstractModelRegistry(ABC):
    @abstractmethod
    def resolve_model_path(self, explicit_path: str | None = None) -> str:
        raise NotImplementedError

    @abstractmethod
    def resolve_classes_json(self, explicit_path: str | None = None) -> str:
        raise NotImplementedError


class AbstractTrainingEngine(ABC):
    @abstractmethod
    def run(
        self,
        cfg_path: str,
        resume: str | None = None,
        warm_ckpt: str | None = None,
        phase1_ckpt: str | None = None,
        phase2_ckpt: str | None = None,
    ) -> None:
        raise NotImplementedError


class AbstractEvaluationEngine(ABC):
    @abstractmethod
    def evaluate_split(
        self,
        cfg_path: str,
        checkpoint_path: str,
        split: str = "test",
        output_json: str | None = None,
    ) -> dict[str, float]:
        raise NotImplementedError


class AbstractOnnxExporter(ABC):
    @abstractmethod
    def export(
        self,
        cfg_path: str,
        checkpoint_path: str,
        output_path: str = "results/model.onnx",
        opset: int = 17,
        benchmark: bool = False,
    ) -> Any:
        raise NotImplementedError
