from __future__ import annotations

import argparse
import logging

from ai.application.dtos import TrainRequest
from ai.bootstrap import get_container


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--resume", default=None, help="Resume checkpoint")
    parser.add_argument("--phase1_ckpt", default=None, help="Phase 1 best.pt to init Phase 2")
    parser.add_argument("--phase2_ckpt", default=None, help="Phase 2 best.pt to init Phase 3 full-song polish")
    parser.add_argument("--warm_ckpt", default=None, help="Optional prior checkpoint to warm-start MERT & matching layers")
    args = parser.parse_args()

    req = TrainRequest(
        config_path=args.config,
        resume=args.resume,
        warm_ckpt=args.warm_ckpt,
        phase1_ckpt=args.phase1_ckpt,
        phase2_ckpt=args.phase2_ckpt,
    )
    get_container().build_train_use_case().execute(req)


if __name__ == "__main__":
    main()
