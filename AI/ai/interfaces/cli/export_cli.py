from __future__ import annotations

import argparse
import logging

from ai.application.dtos import ExportOnnxRequest
from ai.bootstrap import get_container


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="results/model.onnx")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    req = ExportOnnxRequest(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        opset=args.opset,
        benchmark=args.benchmark,
    )
    get_container().build_export_use_case().execute(req)


if __name__ == "__main__":
    main()
