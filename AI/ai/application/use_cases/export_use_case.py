from __future__ import annotations

from typing import Any

from ai.application.dtos import ExportOnnxRequest
from ai.application.ports.data_repository import AbstractOnnxExporter


class ExportUseCase:
    def __init__(self, exporter: AbstractOnnxExporter):
        self._exporter = exporter

    def execute(self, req: ExportOnnxRequest) -> Any:
        return self._exporter.export(
            cfg_path=req.config_path,
            checkpoint_path=req.checkpoint_path,
            output_path=req.output_path,
            opset=req.opset,
            benchmark=req.benchmark,
        )
