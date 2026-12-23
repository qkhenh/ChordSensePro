from __future__ import annotations

from ai.application.dtos import TrainRequest
from ai.application.ports.data_repository import AbstractTrainingEngine


class TrainUseCase:
    def __init__(self, engine: AbstractTrainingEngine):
        self._engine = engine

    def execute(self, req: TrainRequest) -> None:
        self._engine.run(
            cfg_path=req.config_path,
            resume=req.resume,
            warm_ckpt=req.warm_ckpt,
            phase1_ckpt=req.phase1_ckpt,
            phase2_ckpt=req.phase2_ckpt,
        )
