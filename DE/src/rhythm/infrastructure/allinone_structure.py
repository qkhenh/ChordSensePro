"""All-In-One (allin1) adapter implementing ``StructureModel``."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np

from src.rhythm.domain import RawSection, StructureModel


class AllInOneStructure(StructureModel):
    """All-In-One structure segmenter."""

    def __init__(self, model: str | None = None, device: str = "cpu") -> None:
        try:
            import allin1_infer as _allin1
        except ImportError:
            import allin1 as _allin1  # type: ignore[no-redef]

        self._model = model or os.getenv("RHYTHM_ALLIN1_MODEL", "harmonix-all")
        self.name = (
            "allinone-harmonix" if self._model == "harmonix-all" else f"allinone-{self._model}"
        )
        self._device = device
        self._analyze = _allin1.analyze
        self._scratch = Path(tempfile.mkdtemp(prefix="allin1-"))

    def segment(
        self, audio_path: str, beats_s: np.ndarray, downbeats_s: np.ndarray
    ) -> list[RawSection]:
        result = self._analyze(
            str(audio_path),
            model=self._model,
            device=self._device,
            demix_dir=self._scratch / "demix",
            spec_dir=self._scratch / "spec",
            multiprocess=False,
        )
        if isinstance(result, list):
            result = result[0]
        return [
            RawSection(
                start_s=float(s.start),
                end_s=float(s.end),
                label=str(s.label),
                confidence=None,
            )
            for s in getattr(result, "segments", ())
        ]
