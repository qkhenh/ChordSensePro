from __future__ import annotations

import argparse
import logging
from pathlib import Path

import uvicorn

from ai.bootstrap import get_container
from ai.config import CLASSES_JSON, HOST, MODEL_PATH, PORT, STEP_S, USE_DEMUCS_DEFAULT
from ai.interfaces.api.fastapi_app import create_app

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    parser = argparse.ArgumentParser(description="ChordSense Pro — ONNX Inference Server")
    parser.add_argument("--model", default=MODEL_PATH, help="Path to .onnx model file")
    parser.add_argument("--classes_json", default=CLASSES_JSON)
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--step_s", type=float, default=STEP_S)
    parser.add_argument("--no-demucs-preload", action="store_true", help="Lazy-load htdemucs_ft on first request")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    if not Path(args.model).exists():
        raise FileNotFoundError(f"Model not found: {args.model}")

    container = get_container()
    container.configure_model(args.model, args.classes_json)

    log.info(f"Loading ONNX model: {args.model}")
    container.preload_predictor()
    if USE_DEMUCS_DEFAULT and not args.no_demucs_preload:
        container.get_separator()
    log.info("Model loaded. Starting server...")

    app = create_app(container)
    uvicorn.run(app, host=args.host, port=args.port, workers=args.workers)


if __name__ == "__main__":
    main()
