from __future__ import annotations

from pathlib import Path

from ai.application.ports.data_repository import AbstractModelRegistry
from ai.config import (
    CLASSES_JSON,
    MODEL_PRIORITY,
    RESULTS_DIR,
    SONGS_DIR,
    resolve_default_classes_json,
    resolve_default_serve_model,
)


def resolve_latest_model(results_dir: Path = RESULTS_DIR) -> str:
    for name in MODEL_PRIORITY:
        p = results_dir / name
        if p.exists():
            return str(p)
    onnx_files = sorted(
        (f for f in results_dir.glob("*.onnx") if not f.stem.endswith("_decoder")),
        key=lambda f: f.stat().st_mtime,
        reverse=True,
    )
    if onnx_files:
        return str(onnx_files[0])
    raise FileNotFoundError(f"No .onnx model found in {results_dir}/")


def list_models(results_dir: Path = RESULTS_DIR) -> list[dict]:
    if not results_dir.exists():
        return []
    priority_rank = {name: i for i, name in enumerate(MODEL_PRIORITY)}
    onnx_files = [f for f in results_dir.glob("*.onnx") if not f.stem.endswith("_decoder")]
    onnx_files.sort(key=lambda f: (priority_rank.get(f.name, len(MODEL_PRIORITY)), -f.stat().st_mtime))
    return [{"name": f.stem, "filename": f.name, "path": str(f)} for f in onnx_files]


def list_songs(songs_dir: Path = SONGS_DIR) -> list[dict]:
    if not songs_dir.exists():
        return []
    exts = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
    songs = []
    for f in sorted(songs_dir.iterdir()):
        if f.suffix.lower() in exts:
            songs.append({"name": f.stem, "filename": f.name, "path": str(f)})
    return songs


class LocalModelRegistry(AbstractModelRegistry):
    def __init__(self, results_dir: Path = RESULTS_DIR):
        self.results_dir = Path(results_dir)

    def resolve_model_path(self, explicit_path: str | None = None) -> str:
        if explicit_path:
            return explicit_path
        return resolve_default_serve_model()

    def resolve_classes_json(self, explicit_path: str | None = None) -> str:
        if explicit_path:
            return explicit_path
        resolved = resolve_default_classes_json()
        return resolved if resolved else CLASSES_JSON
