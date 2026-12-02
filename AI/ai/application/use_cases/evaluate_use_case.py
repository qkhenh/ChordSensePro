from __future__ import annotations

from ai.application.dtos import EvaluateRequest
from ai.application.ports.data_repository import AbstractEvaluationEngine


class EvaluateUseCase:
    def __init__(self, engine: AbstractEvaluationEngine):
        self._engine = engine

    def execute(self, req: EvaluateRequest) -> dict[str, float]:
        return self._engine.evaluate_split(
            cfg_path=req.config_path,
            checkpoint_path=req.checkpoint_path,
            split=req.split,
            output_json=req.output_json,
        )
