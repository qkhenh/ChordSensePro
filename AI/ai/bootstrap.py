from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from ai.application.use_cases.evaluate_use_case import EvaluateUseCase
from ai.application.use_cases.export_use_case import ExportUseCase
from ai.application.use_cases.predict_use_case import PredictUseCase
from ai.application.use_cases.train_use_case import TrainUseCase
from ai.config import (
    CLASSES_JSON,
    DEMUCS_MODEL,
    DEMUCS_SEGMENT,
    MODEL_PATH,
    STEM_CACHE_ENABLED,
)
from ai.infrastructure.audio.decoder import SoundfileAudioDecoder
from ai.infrastructure.audio.demucs_separator import HarmonicSeparator
from ai.infrastructure.audio.hpss_router import HPSSStemRouter
from ai.infrastructure.models.onnx_exporter import TorchOnnxExporter
from ai.infrastructure.models.onnx_runner import ONNXPredictor
from ai.infrastructure.models.pytorch_runner import PyTorchEvaluationEngine
from ai.infrastructure.models.trainer import PyTorchTrainingEngine
from ai.infrastructure.storage.disk_stem_cache import DiskStemCache
from ai.infrastructure.storage.model_registry import LocalModelRegistry


class ApplicationContainer:
    def __init__(
        self,
        model_path: str | None = None,
        classes_json: str | None = None,
    ):
        self.registry = LocalModelRegistry()
        self.model_path = self.registry.resolve_model_path(model_path or MODEL_PATH)
        self.classes_json = self.registry.resolve_classes_json(classes_json or CLASSES_JSON)
        self.decoder = SoundfileAudioDecoder()
        self.router = HPSSStemRouter()
        self.stem_cache = DiskStemCache() if STEM_CACHE_ENABLED else None
        self._predictor: ONNXPredictor | None = None
        self._separators: dict[str, HarmonicSeparator] = {}
        self._lock = threading.Lock()

    def configure_model(self, model_path: str, classes_json: str | None = None) -> None:
        with self._lock:
            self.model_path = model_path
            if classes_json is not None:
                self.classes_json = classes_json
            self._predictor = None

    def get_predictor(self, autoload: bool = True) -> ONNXPredictor | None:
        if self._predictor is None and autoload:
            if not Path(self.model_path).exists():
                raise FileNotFoundError(f"Model not found: {self.model_path}")
            self._predictor = ONNXPredictor(self.model_path, self.classes_json)
        return self._predictor

    def preload_predictor(self) -> ONNXPredictor:
        pred = self.get_predictor(autoload=True)
        assert pred is not None
        return pred

    def release_predictor(self) -> None:
        self._predictor = None

    def get_separator(self, model_name: str = DEMUCS_MODEL) -> HarmonicSeparator:
        if model_name not in self._separators:
            self._separators[model_name] = HarmonicSeparator(
                model_name=model_name,
                segment=DEMUCS_SEGMENT,
            )
        return self._separators[model_name]

    def build_predict_use_case(self, autoload_predictor: bool = False) -> PredictUseCase:
        return PredictUseCase(
            model_runner_provider=lambda: self._require_predictor(autoload_predictor),
            audio_decoder=self.decoder,
            stem_router=self.router,
            separator_provider=self.get_separator,
            stem_cache=self.stem_cache,
        )

    def _require_predictor(self, autoload: bool) -> ONNXPredictor:
        pred = self.get_predictor(autoload=autoload)
        if pred is None:
            raise RuntimeError("Model not loaded")
        return pred

    def build_train_use_case(self) -> TrainUseCase:
        return TrainUseCase(PyTorchTrainingEngine())

    def build_evaluate_use_case(self) -> EvaluateUseCase:
        return EvaluateUseCase(PyTorchEvaluationEngine())

    def build_export_use_case(self) -> ExportUseCase:
        return ExportUseCase(TorchOnnxExporter())


_default_container: ApplicationContainer | None = None


def get_container() -> ApplicationContainer:
    global _default_container
    if _default_container is None:
        _default_container = ApplicationContainer()
    return _default_container


def reset_container(model_path: str | None = None, classes_json: str | None = None) -> ApplicationContainer:
    global _default_container
    _default_container = ApplicationContainer(model_path=model_path, classes_json=classes_json)
    return _default_container
