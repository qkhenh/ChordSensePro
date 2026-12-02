from __future__ import annotations

import argparse
import logging

from ai.application.dtos import EvaluateRequest
from ai.bootstrap import get_container


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description="Evaluate ChordSense model on val/test split")
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test", "train"])
    ap.add_argument("--output_json", "--output", dest="output_json", default=None, help="Optional path to save JSON report")
    args = ap.parse_args()

    req = EvaluateRequest(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        split=args.split,
        output_json=args.output_json,
    )
    get_container().build_evaluate_use_case().execute(req)


if __name__ == "__main__":
    main()
