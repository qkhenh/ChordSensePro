from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import autocast
from torch.utils.data import DataLoader

from ai.application.ports.data_repository import AbstractEvaluationEngine
from ai.application.ports.model_runner import AbstractModelRunner
from ai.config import Config, load_config
from ai.domain.metrics import compute_metrics, compute_v6_metrics, format_report
from ai.domain.music_theory import (
    N_SKELETONS,
    N_SKELETONS_V6,
    N_TENSIONS_V6,
    REL_PITCH_INDEX,
    ROOT_SILENCE_ID,
    SKEL14_BASE_QE,
    SKEL_TYPE_MASK,
    TYPE_TENSION_REL_MASK,
    TYPE_TO_QE,
    canonicalize_chord_tuple,
    chord_name,
    weighted_chord_conf,
)
from ai.domain.postprocess import (
    MERT_HOP_SAMPLES,
    _compute_song_frame_rms_db,
    _filter_no_chord_segments,
    _normalize,
    _prune_short_segments,
    _smooth_jitter,
    _triangle_weights,
    apply_key_spelling,
    mert_output_length,
)
from ai.infrastructure.models.architectures import build_model
from ai.infrastructure.models.losses import ChordLoss, ChordLossV5, ChordLossV6
from ai.infrastructure.storage.dataset_repo import ChordDataset

log = logging.getLogger(__name__)


@torch.no_grad()
def decode_v5_batch(
    outputs: dict[str, torch.Tensor],
    crf_module: torch.nn.Module,
    crf_stride: int = 4,
    slash_bass_threshold: float = 0.45,
) -> dict[str, torch.Tensor]:
    crf_emissions = outputs["crf_emissions"]
    type_logits_by_root = outputs["type_logits_by_root"]
    bass_logits = outputs["bass_logits"]
    key_logits = outputs["key_logits"]
    sustain_env = outputs["sustain_env"]

    bsz, seq_len = type_logits_by_root.shape[:2]
    dev = type_logits_by_root.device

    crf_states_ds = crf_module.decode(crf_emissions)
    if crf_stride > 1:
        crf_states = crf_states_ds.repeat_interleave(crf_stride, dim=1)[:, :seq_len]
        if crf_states.shape[1] < seq_len:
            crf_states = F.pad(crf_states, (0, seq_len - crf_states.shape[1]), value=0)
    else:
        crf_states = crf_states_ds[:, :seq_len]

    is_silence = crf_states <= 0
    active_idx = (crf_states - 1).clamp(min=0)
    root_pred = torch.where(
        is_silence,
        torch.full_like(crf_states, ROOT_SILENCE_ID),
        active_idx // N_SKELETONS,
    )
    skel_pred = torch.where(
        is_silence,
        torch.full_like(crf_states, -1),
        active_idx % N_SKELETONS,
    )

    safe_r = root_pred.clamp(0, 11)
    safe_s = skel_pred.clamp(0, N_SKELETONS - 1)
    b_idx = torch.arange(bsz, device=dev)[:, None].expand(bsz, seq_len)
    t_idx = torch.arange(seq_len, device=dev)[None, :].expand(bsz, seq_len)
    chosen_type_logits = type_logits_by_root[b_idx, t_idx, safe_r].float()

    rel_idx_t = torch.tensor(REL_PITCH_INDEX, dtype=torch.long, device=dev)
    tens_mask_t = torch.tensor(TYPE_TENSION_REL_MASK, dtype=torch.float32, device=dev)
    has_tension = tens_mask_t.sum(dim=-1) > 0.5
    rel_sust = sustain_env.float()[b_idx, t_idx][:, :, rel_idx_t]
    chosen_rel_sust = rel_sust[b_idx, t_idx, safe_r]
    tens_sustain = torch.matmul(chosen_rel_sust, tens_mask_t.T) / tens_mask_t.sum(dim=-1).clamp(min=1.0)
    weak_tension = (tens_sustain < 0.14) & has_tension[None, None, :]
    chosen_type_logits = torch.where(weak_tension, chosen_type_logits - 0.45, chosen_type_logits)

    skel_mask_t = torch.tensor(SKEL_TYPE_MASK, dtype=torch.bool, device=dev)
    allowed_types = skel_mask_t[safe_s]
    masked_type_logits = chosen_type_logits.masked_fill(~allowed_types, -1e9)
    best_type = masked_type_logits.argmax(dim=-1)

    type_to_qe_t = torch.tensor(TYPE_TO_QE, dtype=torch.long, device=dev)
    qual_pred = torch.where(is_silence, torch.full_like(best_type, -1), type_to_qe_t[best_type, 0])
    ext_pred = torch.where(is_silence, torch.full_like(best_type, -1), type_to_qe_t[best_type, 1])

    bass_prob = F.softmax(bass_logits.float(), dim=-1)
    if "true_bass_logits" in outputs:
        tb_prob = F.softmax(outputs["true_bass_logits"].float(), dim=-1)
        true_bass_pred = torch.where(
            is_silence,
            torch.full_like(root_pred, ROOT_SILENCE_ID),
            tb_prob[:, :, :12].argmax(dim=-1),
        )
        tb_13 = F.pad(tb_prob[:, :, :12], (0, 1))
        bass_prob_mix = 0.65 * bass_prob + 0.35 * tb_13
    else:
        true_bass_pred = torch.where(
            is_silence,
            torch.full_like(root_pred, ROOT_SILENCE_ID),
            safe_r,
        )
        bass_prob_mix = bass_prob

    root_bass_p = bass_prob_mix.gather(-1, safe_r.unsqueeze(-1)).squeeze(-1)
    bass_prob_adj = bass_prob_mix.clone()
    bass_prob_adj.scatter_(-1, safe_r.unsqueeze(-1), 0.0)
    bass_prob_adj[:, :, 12] = bass_prob_adj[:, :, 12] + root_bass_p

    slash_p, slash_id = bass_prob_adj[:, :, :12].max(dim=-1)
    use_slash = (~is_silence) & (slash_p >= slash_bass_threshold) & (slash_p > bass_prob_adj[:, :, 12])
    bass_pred = torch.where(use_slash, slash_id, torch.full_like(slash_id, 12))

    key_pred = key_logits.argmax(dim=-1)
    return {
        "root": root_pred,
        "quality": qual_pred,
        "ext": ext_pred,
        "bass": bass_pred,
        "true_bass": true_bass_pred,
        "skel": skel_pred,
        "key": key_pred,
    }


@torch.no_grad()
def decode_v6_batch(
    outputs: dict[str, torch.Tensor],
    crf_module: torch.nn.Module,
    crf_stride: int = 2,
    slash_bass_threshold: float = 0.45,
    tension_threshold: float = 0.45,
) -> dict[str, torch.Tensor]:
    crf_emissions = outputs["crf_emissions"]
    boundary_prob_crf = outputs.get("boundary_prob_crf")
    tension_logits_by_root = outputs["tension_logits_by_root"]
    inv_logits_by_root = outputs["inv_logits_by_root"]
    bass_logits = outputs["bass_logits"]
    true_bass_logits = outputs["true_bass_logits"]
    boundary_logits = outputs["boundary_logits"]
    key_logits = outputs["key_logits"]

    bsz, seq_len = tension_logits_by_root.shape[:2]
    dev = tension_logits_by_root.device

    crf_states_ds = crf_module.decode(crf_emissions, boundary_prob=boundary_prob_crf)
    if crf_stride > 1:
        crf_states = crf_states_ds.repeat_interleave(crf_stride, dim=1)[:, :seq_len]
        if crf_states.shape[1] < seq_len:
            crf_states = F.pad(crf_states, (0, seq_len - crf_states.shape[1]), value=0)
    else:
        crf_states = crf_states_ds[:, :seq_len]

    is_silence = crf_states <= 0
    active_idx = (crf_states - 1).clamp(min=0)
    root_pred = torch.where(is_silence, torch.full_like(crf_states, ROOT_SILENCE_ID), active_idx // N_SKELETONS_V6)
    skel14_pred = torch.where(is_silence, torch.full_like(crf_states, -1), active_idx % N_SKELETONS_V6)

    safe_r = root_pred.clamp(0, 11)
    b_idx = torch.arange(bsz, device=dev)[:, None].expand(bsz, seq_len)
    t_idx = torch.arange(seq_len, device=dev)[None, :].expand(bsz, seq_len)

    t_prob = torch.sigmoid(tension_logits_by_root[b_idx, t_idx, safe_r].float())
    tension_bits = (t_prob >= tension_threshold) & (~is_silence.unsqueeze(-1))

    inv_pred = torch.where(
        is_silence,
        torch.full_like(root_pred, -1),
        inv_logits_by_root[b_idx, t_idx, safe_r].argmax(dim=-1),
    )

    tb_prob = F.softmax(true_bass_logits.float(), dim=-1)
    true_bass_pred = torch.where(
        is_silence,
        torch.full_like(root_pred, ROOT_SILENCE_ID),
        tb_prob[:, :, :12].argmax(dim=-1),
    )

    bass_prob = F.softmax(bass_logits.float(), dim=-1)
    bass_prob_mix = 0.65 * bass_prob + 0.35 * F.pad(tb_prob[:, :, :12], (0, 1))
    root_bp = bass_prob_mix.gather(-1, safe_r.unsqueeze(-1)).squeeze(-1)
    bass_adj = bass_prob_mix.clone()
    bass_adj.scatter_(-1, safe_r.unsqueeze(-1), 0.0)
    bass_adj[:, :, 12] = bass_adj[:, :, 12] + root_bp
    slash_p, slash_id = bass_adj[:, :, :12].max(dim=-1)
    use_slash = (~is_silence) & (slash_p >= slash_bass_threshold) & (slash_p > bass_adj[:, :, 12])
    bass_pred = torch.where(use_slash, slash_id, torch.full_like(slash_id, 12))

    sk_qe = torch.tensor(SKEL14_BASE_QE, dtype=torch.long, device=dev)
    safe_sk = skel14_pred.clamp(0, N_SKELETONS_V6 - 1)
    qual_pred = torch.where(is_silence, torch.full_like(root_pred, -1), sk_qe[safe_sk, 0])
    ext_pred = torch.where(is_silence, torch.full_like(root_pred, -1), sk_qe[safe_sk, 1])

    return {
        "root": root_pred,
        "skel14": skel14_pred,
        "quality": qual_pred,
        "ext": ext_pred,
        "tension_bits": tension_bits.to(torch.int64),
        "inversion": inv_pred,
        "bass": bass_pred,
        "true_bass": true_bass_pred,
        "boundary_prob": torch.sigmoid(boundary_logits[:, :, 0].float()),
        "key": key_logits.argmax(dim=-1),
    }


def _load_ckpt_weights(path: Path, model: torch.nn.Module) -> None:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)


def evaluate_split(
    cfg_path: str,
    checkpoint_path: str,
    split: str = "test",
    output_json: str | None = None,
) -> dict[str, float]:
    cfg = load_config(cfg_path)
    arch = getattr(cfg.model, "arch_version", 4)
    is_v6 = arch >= 6
    is_v5 = arch >= 5
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = ChordDataset(cfg, split=split)
    loader = DataLoader(
        ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.train.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(cfg.model, sample_rate=cfg.sample_rate)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    if any("lora_A" in k for k in state.keys()):
        model.apply_lora(cfg.lora)
    _load_ckpt_weights(Path(checkpoint_path), model)
    model = model.to(device).eval()

    use_amp = cfg.train.fp16 and device.type == "cuda"

    if is_v6:
        criterion_v6 = ChordLossV6(
            weights=cfg.train.loss_weights,
            focal_gamma=cfg.train.focal_gamma,
            label_smoothing=float(getattr(cfg.train, "label_smoothing", 0.08)),
            crf_stride=cfg.model.crf_stride,
            crf_prior_reg=float(getattr(cfg.train, "crf_prior_reg", 1e-3)),
        ).to(device)
        all_rp, all_rt = [], []
        all_sp, all_st = [], []
        all_tp, all_tt, all_tv = [], [], []
        all_ip, all_it = [], []
        all_bp, all_bt = [], []
        all_tbp, all_tbt = [], []
        all_kp, all_kt = [], []
        all_bndp, all_bndt = [], []
        all_dur = []
        total_loss = 0.0
        n_batches = 0

        with torch.no_grad():
            for batch in loader:
                gpu_batch = {
                    k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch.items()
                }
                with autocast("cuda", enabled=use_amp):
                    outputs = model(gpu_batch["wav"], frame_rms_db=gpu_batch["frame_rms_db"])
                    loss, _ = criterion_v6(outputs, gpu_batch, model.crf)

                preds = decode_v6_batch(outputs, model.crf, crf_stride=cfg.model.crf_stride)
                seq_len = min(preds["root"].shape[1], gpu_batch["root"].shape[1])

                total_loss += float(loss.item())
                n_batches += 1
                all_rp.append(preds["root"][:, :seq_len].cpu())
                all_rt.append(gpu_batch["root"][:, :seq_len].cpu())
                all_sp.append(preds["skel14"][:, :seq_len].cpu())
                all_st.append(gpu_batch["skel14"][:, :seq_len].cpu())
                all_tp.append(preds["tension_bits"][:, :seq_len].cpu())
                all_tt.append(gpu_batch["tension_bits"][:, :seq_len].cpu())
                all_tv.append(gpu_batch["tension_valid"][:, :seq_len].cpu())
                all_ip.append(preds["inversion"][:, :seq_len].cpu())
                all_it.append(gpu_batch["inversion"][:, :seq_len].cpu())
                all_bp.append(preds["bass"][:, :seq_len].cpu())
                all_bt.append(gpu_batch["bass"][:, :seq_len].cpu())
                all_tbp.append(preds["true_bass"][:, :seq_len].cpu())
                all_tbt.append(gpu_batch["true_bass"][:, :seq_len].cpu())
                all_kp.append(preds["key"][:, :seq_len].cpu())
                all_kt.append(gpu_batch["local_key"][:, :seq_len].cpu())
                all_bndp.append(preds["boundary_prob"][:, :seq_len].cpu())
                all_bndt.append(gpu_batch["boundary_chord"][:, :seq_len].cpu())
                all_dur.append(gpu_batch["chord_dur_ms"][:, :seq_len].cpu())

        metrics = compute_v6_metrics(
            torch.cat(all_rp).reshape(-1).numpy(),
            torch.cat(all_rt).reshape(-1).numpy(),
            torch.cat(all_sp).reshape(-1).numpy(),
            torch.cat(all_st).reshape(-1).numpy(),
            torch.cat(all_tp).reshape(-1, N_TENSIONS_V6).numpy(),
            torch.cat(all_tt).reshape(-1, N_TENSIONS_V6).numpy(),
            torch.cat(all_tv).reshape(-1).numpy(),
            torch.cat(all_ip).reshape(-1).numpy(),
            torch.cat(all_it).reshape(-1).numpy(),
            torch.cat(all_bp).reshape(-1).numpy(),
            torch.cat(all_bt).reshape(-1).numpy(),
            torch.cat(all_tbp).reshape(-1).numpy(),
            torch.cat(all_tbt).reshape(-1).numpy(),
            key_pred=torch.cat(all_kp).reshape(-1).numpy(),
            key_true=torch.cat(all_kt).reshape(-1).numpy(),
            bnd_prob=torch.cat(all_bndp).reshape(-1).numpy(),
            bnd_true=torch.cat(all_bndt).reshape(-1).numpy(),
            chord_dur_ms=torch.cat(all_dur).reshape(-1).numpy(),
        )
    elif is_v5:
        criterion_v5 = ChordLossV5(
            weights=cfg.train.loss_weights,
            focal_gamma=cfg.train.focal_gamma,
            crf_stride=cfg.model.crf_stride,
        ).to(device)
        all_rp, all_rt = [], []
        all_qp, all_qt = [], []
        all_ep, all_et = [], []
        all_bp, all_bt = [], []
        all_sp, all_st = [], []
        all_kp, all_kt = [], []
        all_tbp, all_tbt = [], []
        total_loss = 0.0
        n_batches = 0

        with torch.no_grad():
            for batch in loader:
                gpu_batch = {
                    k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch.items()
                }
                with autocast("cuda", enabled=use_amp):
                    outputs = model(gpu_batch["wav"], frame_rms_db=gpu_batch["frame_rms_db"])
                    loss, _ = criterion_v5(outputs, gpu_batch, model.crf)

                preds = decode_v5_batch(outputs, model.crf, crf_stride=cfg.model.crf_stride)
                seq_len = min(preds["root"].shape[1], gpu_batch["root"].shape[1])

                total_loss += float(loss.item())
                n_batches += 1
                all_rp.append(preds["root"][:, :seq_len].cpu())
                all_rt.append(gpu_batch["root"][:, :seq_len].cpu())
                all_qp.append(preds["quality"][:, :seq_len].cpu())
                all_qt.append(gpu_batch["quality"][:, :seq_len].cpu())
                all_ep.append(preds["ext"][:, :seq_len].cpu())
                all_et.append(gpu_batch["ext"][:, :seq_len].cpu())
                all_bp.append(preds["bass"][:, :seq_len].cpu())
                all_bt.append(gpu_batch["bass"][:, :seq_len].cpu())
                all_sp.append(preds["skel"][:, :seq_len].cpu())
                all_st.append(gpu_batch["skel_id"][:, :seq_len].cpu())
                all_kp.append(preds["key"][:, :seq_len].cpu())
                all_kt.append(gpu_batch["local_key"][:, :seq_len].cpu())
                if "true_bass" in gpu_batch:
                    all_tbp.append(preds["true_bass"][:, :seq_len].cpu())
                    all_tbt.append(gpu_batch["true_bass"][:, :seq_len].cpu())

        metrics = compute_metrics(
            torch.cat(all_rp).reshape(-1).numpy(),
            torch.cat(all_rt).reshape(-1).numpy(),
            torch.cat(all_qp).reshape(-1).numpy(),
            torch.cat(all_qt).reshape(-1).numpy(),
            torch.cat(all_ep).reshape(-1).numpy(),
            torch.cat(all_et).reshape(-1).numpy(),
            torch.cat(all_bp).reshape(-1).numpy(),
            torch.cat(all_bt).reshape(-1).numpy(),
            skel_pred=torch.cat(all_sp).reshape(-1).numpy(),
            skel_true=torch.cat(all_st).reshape(-1).numpy(),
            key_pred=torch.cat(all_kp).reshape(-1).numpy(),
            key_true=torch.cat(all_kt).reshape(-1).numpy(),
            true_bass_pred=torch.cat(all_tbp).reshape(-1).numpy() if all_tbp else None,
            true_bass_true=torch.cat(all_tbt).reshape(-1).numpy() if all_tbt else None,
        )
    else:
        combo_mask = None
        classes_path = Path(cfg.data_dir) / "classes.json"
        if classes_path.exists():
            meta = json.loads(classes_path.read_text(encoding="utf-8"))
            if "valid_combo_mask" in meta:
                combo_mask = torch.tensor(meta["valid_combo_mask"], dtype=torch.bool, device=device)

        criterion = ChordLoss(weights=cfg.train.loss_weights, focal_gamma=cfg.train.focal_gamma).to(device)
        all_rp, all_rt = [], []
        all_qp, all_qt = [], []
        all_ep, all_et = [], []
        all_bp, all_bt = [], []
        total_loss = 0.0
        n_batches = 0

        with torch.no_grad():
            for batch in loader:
                wav = batch["wav"].to(device)
                rt = batch["root"].to(device)
                qt = batch["quality"].to(device)
                et = batch["ext"].to(device)
                bt = batch["bass"].to(device)

                with autocast("cuda", enabled=use_amp):
                    r, q, e, b = model(wav)
                    loss, _ = criterion(r, q, e, b, rt, qt, et, bt)

                if r.dim() == 3:
                    seq_len = min(r.shape[1], rt.shape[1])
                    r, q, e, b = r[:, :seq_len], q[:, :seq_len], e[:, :seq_len], b[:, :seq_len]
                    rt, qt, et, bt = rt[:, :seq_len], qt[:, :seq_len], et[:, :seq_len], bt[:, :seq_len]

                r, q, e, b = r.float(), q.float(), e.float(), b.float()
                rp = r.argmax(-1)
                qp = q.argmax(-1)
                if combo_mask is not None:
                    valid_ext = combo_mask[qp]
                    e_masked = e.masked_fill(~valid_ext, -1e4)
                    ep = e_masked.argmax(-1)
                else:
                    ep = e.argmax(-1)
                bp = b.argmax(-1)

                total_loss += loss.item()
                n_batches += 1
                all_rp.append(rp.cpu())
                all_rt.append(rt.cpu())
                all_qp.append(qp.cpu())
                all_qt.append(qt.cpu())
                all_ep.append(ep.cpu())
                all_et.append(et.cpu())
                all_bp.append(bp.cpu())
                all_bt.append(bt.cpu())

        metrics = compute_metrics(
            torch.cat(all_rp).reshape(-1).numpy(),
            torch.cat(all_rt).reshape(-1).numpy(),
            torch.cat(all_qp).reshape(-1).numpy(),
            torch.cat(all_qt).reshape(-1).numpy(),
            torch.cat(all_ep).reshape(-1).numpy(),
            torch.cat(all_et).reshape(-1).numpy(),
            torch.cat(all_bp).reshape(-1).numpy(),
            torch.cat(all_bt).reshape(-1).numpy(),
        )

    metrics[f"{split}_loss"] = total_loss / max(n_batches, 1)
    metrics["n_songs"] = len(ds._valid_songs)
    metrics["n_tiles"] = len(ds)

    print(f"\n=== Evaluation on '{split}' ({len(ds._valid_songs)} songs, {len(ds)} tiles) ===")
    print(format_report(metrics))

    if output_json:
        out_p = Path(output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        log.info(f"Saved evaluation metrics to {out_p}")

    return metrics


class PyTorchEvaluationEngine(AbstractEvaluationEngine):
    def evaluate_split(
        self,
        cfg_path: str,
        checkpoint_path: str,
        split: str = "test",
        output_json: str | None = None,
    ) -> dict[str, float]:
        return evaluate_split(cfg_path, checkpoint_path, split=split, output_json=output_json)


def load_combo_mask(classes_json: str | None) -> torch.Tensor | None:
    candidates = [classes_json] if classes_json else []
    candidates.extend([
        "../DE/data/export/v3/classes.json",
        "../DE/data/export/v2/classes.json",
        "DE/data/export/v3/classes.json",
    ])
    for cand in candidates:
        if cand and Path(cand).exists():
            data = json.loads(Path(cand).read_text(encoding="utf-8"))
            if "valid_combo_mask" in data:
                return torch.tensor(data["valid_combo_mask"], dtype=torch.bool)
    return None


def sliding_window(
    audio: np.ndarray,
    sr: int,
    crop_samples: int,
    step_samples: int,
) -> list[tuple[int, np.ndarray]]:
    windows = []
    audio_len = len(audio)
    if audio_len < crop_samples:
        pad = np.zeros(crop_samples, dtype=audio.dtype)
        pad[:audio_len] = audio
        windows.append((0, pad))
        return windows

    pos = 0
    while pos + crop_samples <= audio_len:
        windows.append((pos, audio[pos: pos + crop_samples]))
        pos += step_samples

    if pos < audio_len and pos + crop_samples > audio_len:
        last_start = audio_len - crop_samples
        if last_start != pos - step_samples:
            windows.append((last_start, audio[last_start: last_start + crop_samples]))

    return windows


def rms_gate(crop: np.ndarray, threshold_db: float = -45.0) -> bool:
    rms = np.sqrt(np.mean(crop.astype(np.float32) ** 2) + 1e-10)
    rms_db = 20 * np.log10(rms / 32768.0 + 1e-10)
    return rms_db >= threshold_db


def merge_consecutive_cli(results: list[dict]) -> list[dict]:
    if not results:
        return results
    merged = [results[0].copy()]
    for r in results[1:]:
        prev = merged[-1]
        if (
            r["root"] == prev["root"]
            and r["quality"] == prev["quality"]
            and r["ext"] == prev["ext"]
            and r.get("bass", 12) == prev.get("bass", 12)
        ):
            prev["end_ms"] = r["end_ms"]
            prev["confidence"] = max(prev["confidence"], r["confidence"])
        else:
            merged.append(r.copy())
    return merged


class PyTorchModelRunner(AbstractModelRunner):
    def __init__(self, model: torch.nn.Module, cfg: Config, device: torch.device, combo_mask: torch.Tensor | None = None):
        self.model = model
        self.cfg = cfg
        self.device = device
        self.use_amp = device.type == "cuda"
        self.is_v6 = getattr(cfg.model, "arch_version", 4) >= 6
        self.is_v5 = getattr(cfg.model, "arch_version", 4) >= 5
        self.is_frame_level = bool(cfg.model.frame_level or self.is_v5)
        self.crf_stride = int(cfg.model.crf_stride)
        self.context_dim = int(cfg.model.context_dim)
        self.cqt_bins = int(getattr(model, "cqt_bins", getattr(cfg.model, "cqt_bins", 60)))
        self.combo_mask = combo_mask.cpu().numpy() if combo_mask is not None else None
        self.supports_frame_probs = False

    @torch.no_grad()
    def encode_chunks_batch_v5(self, wav_batch_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        t = torch.from_numpy(wav_batch_f32.astype(np.float32, copy=False)).to(self.device)
        with autocast("cuda", enabled=self.use_amp):
            emb = self.model.encode_chunks(t).float().cpu().numpy()
            cqt_t = self.model.encode_cqt(t) if hasattr(self.model, "encode_cqt") else None
            cqt = cqt_t.float().cpu().numpy() if cqt_t is not None else None
        return emb, cqt

    @torch.no_grad()
    def decode_song_v5(
        self,
        song_emb: np.ndarray,
        frame_rms_db: np.ndarray,
        song_cqt: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        emb_t = torch.from_numpy(song_emb).unsqueeze(0).to(self.device)
        rms_t = torch.from_numpy(frame_rms_db).unsqueeze(0).to(self.device)
        cqt_t = torch.from_numpy(song_cqt).unsqueeze(0).to(self.device) if song_cqt is not None else None
        with autocast("cuda", enabled=self.use_amp):
            outs = self.model.decode_context(emb_t, frame_rms_db=rms_t, cqt=cqt_t)
        res = {
            "crf_emissions": outs["crf_emissions"][0].float().cpu().numpy(),
            "crf_transitions": self.model.crf.transitions.detach().float().cpu().numpy(),
            "crf_start": self.model.crf.start_transitions.detach().float().cpu().numpy(),
            "crf_end": self.model.crf.end_transitions.detach().float().cpu().numpy(),
            "type_logits_by_root": outs["type_logits_by_root"][0].float().cpu().numpy(),
            "bass_logits": outs["bass_logits"][0].float().cpu().numpy(),
            "key_logits": outs["key_logits"][0].float().cpu().numpy(),
            "sustain_env": outs["sustain_env"][0].float().cpu().numpy(),
        }
        if "true_bass_logits" in outs:
            res["true_bass_logits"] = outs["true_bass_logits"][0].float().cpu().numpy()
        return res

    @torch.no_grad()
    def decode_song_v6(
        self,
        song_emb: np.ndarray,
        frame_rms_db: np.ndarray,
        song_cqt: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        emb_t = torch.from_numpy(song_emb).unsqueeze(0).to(self.device)
        rms_t = torch.from_numpy(frame_rms_db).unsqueeze(0).to(self.device)
        cqt_t = torch.from_numpy(song_cqt).unsqueeze(0).to(self.device) if song_cqt is not None else None
        with autocast("cuda", enabled=self.use_amp):
            outs = self.model.decode_context(emb_t, frame_rms_db=rms_t, cqt=cqt_t)
        stay_s, boost = self.model.crf._effective_params()
        return {
            "crf_emissions": outs["crf_emissions"][0].float().cpu().numpy(),
            "crf_transitions": self.model.crf.transitions.detach().float().cpu().numpy(),
            "crf_start": self.model.crf.start_transitions.detach().float().cpu().numpy(),
            "crf_end": self.model.crf.end_transitions.detach().float().cpu().numpy(),
            "crf_dyn_params": np.array([float(stay_s.item()), float(boost.item())], dtype=np.float32),
            "tension_logits_by_root": outs["tension_logits_by_root"][0].float().cpu().numpy(),
            "inv_logits_by_root": outs["inv_logits_by_root"][0].float().cpu().numpy(),
            "bass_logits": outs["bass_logits"][0].float().cpu().numpy(),
            "true_bass_logits": outs["true_bass_logits"][0].float().cpu().numpy(),
            "boundary_logits": outs["boundary_logits"][0].float().cpu().numpy(),
            "key_logits": outs["key_logits"][0].float().cpu().numpy(),
            "sustain_env": outs["sustain_env"][0].float().cpu().numpy(),
            "fast_chord_env": outs["fast_chord_env"][0].float().cpu().numpy(),
        }

    @torch.no_grad()
    def predict(self, wav_float32: np.ndarray) -> Any:
        wav_t = torch.from_numpy(wav_float32).unsqueeze(0).to(self.device)
        with autocast("cuda", enabled=self.use_amp):
            r, q, e, b = self.model(wav_t)
        rp = F.softmax(r[0].float(), dim=-1).cpu().numpy()
        qp = F.softmax(q[0].float(), dim=-1).cpu().numpy()
        ep = F.softmax(e[0].float(), dim=-1).cpu().numpy()
        bp = F.softmax(b[0].float(), dim=-1).cpu().numpy()
        if self.is_frame_level:
            res = []
            for t in range(len(rp)):
                rid = int(rp[t].argmax())
                qid = int(qp[t].argmax())
                ep_t = ep[t].copy()
                if self.combo_mask is not None:
                    ep_t *= self.combo_mask[qid]
                    if ep_t.sum() > 0:
                        ep_t /= ep_t.sum()
                eid = int(ep_t.argmax())
                bid = int(bp[t].argmax())
                conf = float(weighted_chord_conf(float(rp[t, rid]), float(qp[t, qid]), float(ep_t[eid])))
                res.append((rid, qid, eid, bid, conf))
            return res
        rid = int(rp.argmax())
        qid = int(qp.argmax())
        if self.combo_mask is not None:
            ep = ep * self.combo_mask[qid]
            if ep.sum() > 0:
                ep /= ep.sum()
        eid = int(ep.argmax())
        bid = int(bp.argmax())
        conf = float(weighted_chord_conf(float(rp[rid]), float(qp[qid]), float(ep[eid])))
        return rid, qid, eid, bid, conf


@torch.no_grad()
def infer_song(
    model: torch.nn.Module,
    audio: np.ndarray,
    cfg: Config,
    device: torch.device,
    step_s: float = 2.5,
    rms_threshold_db: float = -45.0,
    confidence_threshold: float = 0.30,
    combo_mask: torch.Tensor | None = None,
    include_silence: bool = False,
) -> list[dict]:
    sr = cfg.sample_rate
    use_amp = device.type == "cuda"
    is_v5 = getattr(cfg.model, "arch_version", 4) >= 5

    if is_v5:
        chunk_samples = cfg.chunk_samples
        step_samples = max(MERT_HOP_SAMPLES, int(round(step_s * sr / MERT_HOP_SAMPLES)) * MERT_HOP_SAMPLES)
        windows = sliding_window(audio, sr, chunk_samples, step_samples)
        audio_len = len(audio)
        duration_ms = round(audio_len / sr * 1000.0, 1)
        total_frames = max(1, mert_output_length(max(audio_len, chunk_samples)))
        if audio_len < chunk_samples:
            total_frames = max(1, int(np.ceil(audio_len / MERT_HOP_SAMPLES)))

        acc_emb = np.zeros((total_frames, cfg.model.context_dim), dtype=np.float32)
        acc_cqt: np.ndarray | None = None
        acc_w = np.zeros(total_frames, dtype=np.float32)

        for pos, crop in windows:
            wav = _normalize(crop)
            wav_t = torch.from_numpy(wav).unsqueeze(0).to(device)
            with autocast("cuda", enabled=use_amp):
                emb = model.encode_chunks(wav_t)[0].float().cpu().numpy()
                cqt_t = model.encode_cqt(wav_t) if hasattr(model, "encode_cqt") else None
                cqt_np = cqt_t[0].float().cpu().numpy() if cqt_t is not None else None
            n_f = len(emb)
            tw = _triangle_weights(n_f)
            start_f = int(round(pos / float(MERT_HOP_SAMPLES)))
            end_f = min(total_frames, start_f + n_f)
            span = end_f - start_f
            if span <= 0:
                continue
            acc_emb[start_f:end_f] += emb[:span] * tw[:span, None]
            if cqt_np is not None:
                if acc_cqt is None:
                    acc_cqt = np.zeros((total_frames, cqt_np.shape[-1]), dtype=np.float32)
                acc_cqt[start_f:end_f] += cqt_np[:span] * tw[:span, None]
            acc_w[start_f:end_f] += tw[:span]

        inv_w = 1.0 / np.maximum(acc_w[:, None], 1e-6)
        song_emb = torch.from_numpy(acc_emb * inv_w).unsqueeze(0).to(device)
        song_cqt = torch.from_numpy(acc_cqt * inv_w).unsqueeze(0).to(device) if acc_cqt is not None else None
        raw_rms_np = _compute_song_frame_rms_db(audio, total_frames)
        peak_lin = float(np.max(np.abs(audio.astype(np.float32))) / 32768.0) if len(audio) else 0.0
        gain_offset_db = float(np.clip(-1.0 - 20.0 * np.log10(max(peak_lin, 1e-4)), 0.0, 15.0))
        frame_rms_np = raw_rms_np + gain_offset_db
        frame_rms_t = torch.from_numpy(frame_rms_np).unsqueeze(0).to(device)

        with autocast("cuda", enabled=use_amp):
            outs = model.decode_context(song_emb, frame_rms_db=frame_rms_t, cqt=song_cqt)

        is_v6 = getattr(cfg.model, "arch_version", 4) >= 6
        if is_v6:
            decoded = decode_v6_batch(outs, model.crf, crf_stride=cfg.model.crf_stride)
        else:
            decoded = decode_v5_batch(outs, model.crf, crf_stride=cfg.model.crf_stride)
        rp = decoded["root"][0].cpu().numpy()
        qp = decoded["quality"][0].cpu().numpy()
        ep = decoded["ext"][0].cpu().numpy()
        bp = decoded["bass"][0].cpu().numpy()

        frame_ms = MERT_HOP_SAMPLES / float(sr) * 1000.0
        frames = []
        for g in range(total_frames):
            silent = bool(rp[g] >= 12 or rp[g] < 0 or frame_rms_np[g] < rms_threshold_db)
            if silent:
                r_id, q_id, e_id, b_id, conf = -1, -1, -1, 12, 0.0
            else:
                r_id, q_id, e_id, b_id = canonicalize_chord_tuple(
                    int(rp[g]), int(qp[g]), int(ep[g]), int(bp[g])
                )
                conf = 0.85
            s_ms = round(g * frame_ms, 1)
            e_ms = duration_ms if g == total_frames - 1 else round((g + 1) * frame_ms, 1)
            frames.append({
                "start_ms": s_ms,
                "end_ms": e_ms,
                "root_id": r_id,
                "quality_id": q_id,
                "ext_id": e_id,
                "bass_id": b_id,
                "chord": chord_name(r_id, q_id, e_id, b_id),
                "confidence": conf,
                "silent": silent,
            })

        merged = apply_key_spelling(_prune_short_segments(frames, min_duration_ms=300.0))
        if not include_silence:
            merged = _filter_no_chord_segments(merged)
        return [
            {
                "start_ms": m["start_ms"],
                "end_ms": m["end_ms"],
                "root": m["root_id"],
                "quality": m["quality_id"],
                "ext": m["ext_id"],
                "bass": m["bass_id"],
                "chord": m["chord"],
                "confidence": m["confidence"],
                "is_silence": m["silent"],
            }
            for m in merged
        ]

    crop_samples = cfg.crop_samples
    if cfg.model.frame_level:
        step_samples = max(MERT_HOP_SAMPLES, int(round(step_s * sr / MERT_HOP_SAMPLES)) * MERT_HOP_SAMPLES)
        windows = sliding_window(audio, sr, crop_samples, step_samples)
        audio_len = len(audio)
        duration_ms = round(audio_len / sr * 1000.0, 1)
        total_frames = max(1, mert_output_length(max(audio_len, crop_samples)))
        if audio_len < crop_samples:
            total_frames = max(1, int(np.ceil(audio_len / MERT_HOP_SAMPLES)))

        acc_r = np.zeros((total_frames, cfg.model.n_root), dtype=np.float32)
        acc_q = np.zeros((total_frames, cfg.model.n_quality), dtype=np.float32)
        acc_e = np.zeros((total_frames, cfg.model.n_ext), dtype=np.float32)
        acc_b = np.zeros((total_frames, cfg.model.n_bass), dtype=np.float32)
        acc_w = np.zeros(total_frames, dtype=np.float32)

        for pos, crop in windows:
            if not rms_gate(crop, rms_threshold_db):
                continue
            wav = _normalize(crop)
            wav_t = torch.from_numpy(wav).unsqueeze(0).to(device)
            with autocast("cuda", enabled=use_amp):
                r, q, e, b = model(wav_t)
            rp = F.softmax(r[0].float(), dim=-1).cpu().numpy()
            qp = F.softmax(q[0].float(), dim=-1).cpu().numpy()
            ep = F.softmax(e[0].float(), dim=-1).cpu().numpy()
            bp = F.softmax(b[0].float(), dim=-1).cpu().numpy()

            n_f = len(rp)
            tw = _triangle_weights(n_f)
            start_f = int(round(pos / float(MERT_HOP_SAMPLES)))
            end_f = min(total_frames, start_f + n_f)
            span = end_f - start_f
            if span <= 0:
                continue
            w_col = tw[:span, None]
            acc_r[start_f:end_f] += rp[:span] * w_col
            acc_q[start_f:end_f] += qp[:span] * w_col
            acc_e[start_f:end_f] += ep[:span] * w_col
            acc_b[start_f:end_f] += bp[:span] * w_col
            acc_w[start_f:end_f] += tw[:span]

        combo_np = combo_mask.cpu().numpy() if combo_mask is not None else None
        frame_ms = MERT_HOP_SAMPLES / float(sr) * 1000.0
        frames = []
        for g in range(total_frames):
            if acc_w[g] <= 0:
                r_id, q_id, e_id, b_id, conf, silent = -1, -1, -1, 12, 0.0, True
            else:
                rp_g = acc_r[g] / acc_w[g]
                qp_g = acc_q[g] / acc_w[g]
                ep_g = acc_e[g] / acc_w[g]
                bp_g = acc_b[g] / acc_w[g]
                r_id = int(rp_g.argmax())
                q_id = int(qp_g.argmax())
                if combo_np is not None:
                    em = ep_g.copy()
                    em[~combo_np[q_id]] = 0.0
                    s = em.sum()
                    if s > 0:
                        em /= s
                    e_id = int(em.argmax())
                    e_conf = float(em[e_id])
                else:
                    e_id = int(ep_g.argmax())
                    e_conf = float(ep_g[e_id])
                b_id = int(bp_g.argmax())
                conf = float(weighted_chord_conf(float(rp_g[r_id]), float(qp_g[q_id]), e_conf))
                if conf < confidence_threshold:
                    r_id, q_id, e_id, b_id = -1, -1, -1, 12
                silent = r_id < 0

            s_ms = round(g * frame_ms, 1)
            e_ms = duration_ms if g == total_frames - 1 else round((g + 1) * frame_ms, 1)
            frames.append({
                "start_ms": s_ms,
                "end_ms": e_ms,
                "root_id": r_id,
                "quality_id": q_id,
                "ext_id": e_id,
                "bass_id": b_id,
                "chord": chord_name(r_id, q_id, e_id, b_id),
                "confidence": round(conf, 4),
                "silent": silent,
            })

        min_frames = max(1, int(round(160.0 / frame_ms)))
        smoothed = _smooth_jitter(frames, max_jitter_frames=min_frames)
        if not include_silence:
            smoothed = _filter_no_chord_segments(smoothed)
        compact = [
            {
                "start_ms": f["start_ms"],
                "end_ms": f["end_ms"],
                "root": f["root_id"],
                "quality": f["quality_id"],
                "ext": f["ext_id"],
                "bass": f["bass_id"],
                "chord": f["chord"],
                "confidence": f["confidence"],
                "is_silence": f["silent"],
            }
            for f in smoothed
        ]
        return merge_consecutive_cli(compact)

    step_samples = int(step_s * sr)
    windows = sliding_window(audio, sr, crop_samples, step_samples)
    results = []

    for pos, crop in windows:
        if not rms_gate(crop, rms_threshold_db):
            results.append({
                "start_ms": pos / sr * 1000,
                "end_ms": (pos + crop_samples) / sr * 1000,
                "root": -1,
                "quality": -1,
                "ext": -1,
                "bass": 12,
                "chord": "N",
                "confidence": 0.0,
                "is_silence": True,
            })
            continue

        wav = _normalize(crop)
        wav_t = torch.from_numpy(wav).unsqueeze(0).to(device)

        with autocast("cuda", enabled=use_amp):
            r, q, e, b = model(wav_t)

        root_prob = F.softmax(r.float(), dim=-1)
        qual_prob = F.softmax(q.float(), dim=-1)
        ext_prob = F.softmax(e.float(), dim=-1)
        bass_prob = F.softmax(b.float(), dim=-1)

        root_id = root_prob.argmax(-1).item()
        root_conf = root_prob[0, root_id].item()

        qual_id = qual_prob.argmax(-1).item()
        qual_conf = qual_prob[0, qual_id].item()
        bass_id = bass_prob.argmax(-1).item()

        if combo_mask is not None:
            masked_ext_prob = ext_prob.clone()
            valid = combo_mask[qual_id]
            masked_ext_prob[0, ~valid] = 0.0
            s = masked_ext_prob.sum()
            if s > 0:
                masked_ext_prob /= s
            ext_id = masked_ext_prob.argmax(-1).item()
            ext_conf = masked_ext_prob[0, ext_id].item()
        else:
            ext_id = ext_prob.argmax(-1).item()
            ext_conf = ext_prob[0, ext_id].item()

        avg_conf = float(weighted_chord_conf(root_conf, qual_conf, ext_conf))

        if avg_conf < confidence_threshold:
            root_id = -1
            qual_id = -1
            ext_id = -1
            bass_id = 12

        results.append({
            "start_ms": pos / sr * 1000,
            "end_ms": (pos + crop_samples) / sr * 1000,
            "root": root_id,
            "quality": qual_id,
            "ext": ext_id,
            "bass": bass_id,
            "chord": chord_name(root_id, qual_id, ext_id, bass_id),
            "confidence": round(avg_conf, 4),
            "is_silence": root_id < 0,
        })

    merged = merge_consecutive_cli(results)
    if not include_silence:
        merged = [m for m in merged if not m.get("is_silence", False) and m.get("chord", "N") != "N"]
    return merged
