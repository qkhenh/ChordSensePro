from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from ai.application.dtos import PredictArrayRequest, PredictAudioRequest
from ai.bootstrap import get_container
from ai.config import (
    CONFIDENCE_THRESHOLD,
    DEMUCS_MODE_DEFAULT,
    RMS_THRESHOLD_DB,
    SAMPLE_RATE,
    STEP_S,
    load_config,
)
from ai.infrastructure.models.architectures import build_model
from ai.infrastructure.models.pytorch_runner import infer_song, load_combo_mask
from ai.infrastructure.models.trainer import load_checkpoint

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    parser = argparse.ArgumentParser(description="ChordSense Pro — Offline Inference CLI")
    parser.add_argument("--audio", required=True, help="Path to audio file (.wav/.mp3/.flac) or .npy int16 mono audio")
    parser.add_argument("--config", default="configs/v6_fullsong_p3.yaml")
    parser.add_argument("--checkpoint", default=None, help="Optional PyTorch checkpoint (.pt)")
    parser.add_argument("--onnx", default=None, help="Optional ONNX encoder path")
    parser.add_argument("--classes_json", default=None)
    parser.add_argument("--step_s", type=float, default=STEP_S)
    parser.add_argument("--rms_db", type=float, default=RMS_THRESHOLD_DB)
    parser.add_argument("--conf_threshold", type=float, default=CONFIDENCE_THRESHOLD)
    parser.add_argument("--include_silence", "--show-silence", dest="include_silence", action="store_true")
    parser.add_argument("--no_demucs", action="store_true")
    parser.add_argument("--demucs_mode", default=DEMUCS_MODE_DEFAULT)
    parser.add_argument("--output_json", "--output", dest="output_json", default=None)
    args = parser.parse_args()

    audio_path = Path(args.audio)
    if args.checkpoint:
        cfg = load_config(args.config)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model(cfg.model, sample_rate=cfg.sample_rate)
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        if any("lora_A" in k for k in state.keys()):
            model.apply_lora(cfg.lora)
        load_checkpoint(Path(args.checkpoint), model, strict=True)
        model = model.to(device).eval()

        combo_mask = load_combo_mask(args.classes_json or str(Path(cfg.data_dir) / "classes.json"))
        if combo_mask is not None:
            combo_mask = combo_mask.to(device)

        if audio_path.suffix.lower() == ".npy":
            audio = np.load(audio_path)
        else:
            container = get_container()
            buf = container.decoder.decode_file(audio_path)
            audio = container.decoder.to_int16_mono(buf.mono_f32(), buf.sample_rate, cfg.sample_rate)

        log.info(f"Audio length: {len(audio) / cfg.sample_rate:.1f}s")
        results = infer_song(
            model,
            audio,
            cfg,
            device,
            step_s=args.step_s,
            rms_threshold_db=args.rms_db,
            confidence_threshold=args.conf_threshold,
            combo_mask=combo_mask,
            include_silence=args.include_silence,
        )
    else:
        container = get_container()
        if args.onnx:
            container.configure_model(args.onnx, args.classes_json)
        elif args.classes_json:
            container.configure_model(container.model_path, args.classes_json)
        use_case = container.build_predict_use_case(autoload_predictor=True)
        if audio_path.suffix.lower() == ".npy":
            audio = np.load(audio_path)
            resp = use_case.execute_array(
                PredictArrayRequest(
                    audio_int16=audio,
                    sample_rate=SAMPLE_RATE,
                    step_s=args.step_s,
                    rms_threshold_db=args.rms_db,
                    confidence_threshold=args.conf_threshold,
                    include_silence=args.include_silence,
                )
            )
        else:
            resp = use_case.execute_bytes(
                PredictAudioRequest(
                    filepath=audio_path,
                    filename=audio_path.name,
                    sample_rate=SAMPLE_RATE,
                    step_s=args.step_s,
                    rms_threshold_db=args.rms_db,
                    confidence_threshold=args.conf_threshold,
                    separate=not args.no_demucs,
                    demucs_mode="off" if args.no_demucs else args.demucs_mode,
                    include_silence=args.include_silence,
                )
            )
        results = resp.chords

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        log.info(f"Saved {len(results)} segments to {args.output_json}")
    else:
        for r in results:
            log.info(
                f"{r['start_ms'] / 1000:6.2f}s - {r['end_ms'] / 1000:6.2f}s | "
                f"{r['chord']:<12} | conf={r['confidence']:.3f}"
            )


if __name__ == "__main__":
    main()
