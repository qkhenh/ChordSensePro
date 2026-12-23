from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai.infrastructure.audio.augment import Augmenter, apply_cqt_spec_augment, apply_high_register_piano_hpf
from ai.config import AugmentCfg, Config, LoRACfg, ModelCfg, TrainCfg
from ai.infrastructure.models.architectures.conformer import BiConformerEncoderV6, DualScalePassingSustainLayer, FullSongCrossSectionAttention
from ai.infrastructure.models.architectures.crf_layer import DynamicBoundaryCRF, viterbi_dynamic_crf_numpy
from ai.infrastructure.storage.dataset_repo import CachedSequenceDataset, ChordDataset
from ai.domain.metrics import compute_v6_metrics
from ai.infrastructure.models.pytorch_runner import decode_v6_batch, evaluate_split
from ai.infrastructure.models.onnx_exporter import companion_decoder_path, companion_meta_path, export_onnx
from ai.infrastructure.models.losses import ChordLossV6
from ai.domain.postprocess import mert_output_length
from ai.infrastructure.models.architectures import (
    BassPedalHoldLayerV6,
    ChordModelV6,
    HarmonicCQTFilterbankV6,
    OctavePitchBassModuleV6,
    build_model,
)
from ai.domain.music_theory import (
    N_CRF_STATES_V6,
    N_INVERSIONS_V6,
    N_SKELETONS_V6,
    N_TENSIONS_V6,
    ROOT_SILENCE_ID,
    TENSION_BIT_V6,
    TONNETZ_MATRIX,
    assemble_v6_chord_name,
    build_functional_crf_prior_v6,
    chord_chroma_targets_v6,
    decode_crf_skeleton_state_v6,
    encode_crf_skeleton_state_v6,
    parse_v6_label_targets,
)
from ai.application.use_cases.predict_use_case import infer_audio
from ai.domain.postprocess import _is_valid_harmonic_passing, _prune_short_segments_v6
from ai.infrastructure.audio.hpss_router import route_audio_stems_dynamic
from ai.infrastructure.models.onnx_runner import ONNXPredictor
from ai.infrastructure.models.trainer import (
    ModelEMA,
    ensure_phase3_embedding_cache,
    save_checkpoint,
    train_one_epoch,
    validate,
)


@dataclass
class _FakeMERTOut:
    hidden_states: tuple
    last_hidden_state: torch.Tensor = None


class _FakeMERT(torch.nn.Module):
    def __init__(self, n_layers: int = 25, hidden_dim: int = 64):
        super().__init__()
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim
        self.proj = torch.nn.Linear(16, hidden_dim)

    def forward(self, wav):
        bsz, length = wav.shape
        t = mert_output_length(length)
        frames = wav[:, : t * 320].reshape(bsz, t, 20, 16).mean(dim=2)
        base = self.proj(frames)
        hs = tuple(base for _ in range(self.n_layers))
        return _FakeMERTOut(hidden_states=hs, last_hidden_state=base)


def test_v6_taxonomy_6th_rescue_and_chord_assembly():
    assert N_SKELETONS_V6 == 14
    assert N_CRF_STATES_V6 == 169
    assert N_TENSIONS_V6 == 7
    assert N_INVERSIONS_V6 == 5
    assert TONNETZ_MATRIX.shape == (12, 6)

    t_c6 = parse_v6_label_targets("C:maj6")
    assert t_c6["root_id"] == 0 and t_c6["skel14_id"] == 1 and t_c6["tension_valid"] is True
    assert assemble_v6_chord_name(0, 1, t_c6["tension_mask"]) == "C6"

    t_bm6 = parse_v6_label_targets("B:min6")
    assert t_bm6["root_id"] == 11 and t_bm6["skel14_id"] == 6 and t_bm6["tension_valid"] is True
    assert assemble_v6_chord_name(11, 6, t_bm6["tension_mask"]) == "Bm6"

    t_69 = parse_v6_label_targets("F:maj6(9)")
    assert t_69["skel14_id"] == 1 and (t_69["tension_mask"] & TENSION_BIT_V6["9"])
    assert assemble_v6_chord_name(5, 1, t_69["tension_mask"]) == "F6/9"

    t_3513 = parse_v6_label_targets("G:(3,5,13)")
    assert t_3513["root_id"] == 7 and t_3513["skel14_id"] == 1
    assert assemble_v6_chord_name(7, 1, t_3513["tension_mask"]) == "G6"

    t_slash = parse_v6_label_targets("D:maj/3")
    assert t_slash["root_id"] == 2 and t_slash["bass_id"] == 6 and t_slash["inversion_id"] == 1
    assert assemble_v6_chord_name(2, 0, 0, bass_id=6) == "D/F#"

    t_add4 = parse_v6_label_targets("C:(3,5,11)")
    assert t_add4["skel14_id"] == 0 and assemble_v6_chord_name(0, 0, t_add4["tension_mask"]) == "Cadd4"

    t_madd4 = parse_v6_label_targets("A:(b3,5,11)")
    assert t_madd4["skel14_id"] == 5 and assemble_v6_chord_name(9, 5, t_madd4["tension_mask"]) == "Amadd4"

    t_13b9 = parse_v6_label_targets("G:7(b9,13)")
    assert t_13b9["skel14_id"] == 4 and assemble_v6_chord_name(7, 4, t_13b9["tension_mask"]) == "G13b9"

    t_7s9 = parse_v6_label_targets("D#:7(#9)")
    assert t_7s9["skel14_id"] == 4 and assemble_v6_chord_name(3, 4, t_7s9["tension_mask"]) == "D#7#9"

    banned_suffixes = ("maj11", "11", "m7b9", "m7#11", "m7b13", "b5", "7sus2")
    for sk in range(N_SKELETONS_V6):
        for mask in range(128):
            name = assemble_v6_chord_name(0, sk, mask)
            suffix = name[1:]
            if suffix in ("m11", "m7b5", "m11b5", "7b5", "7(b5,b9)", "7(b5,#9)"):
                continue
            assert suffix not in banned_suffixes, f"Banned chord emitted: {name} (sk={sk}, mask={mask})"

        prior = build_functional_crf_prior_v6(stay_bonus=2.4)
        assert prior.shape == (169, 169)
        s_g7 = encode_crf_skeleton_state_v6(7, 3)
        s_cmaj7 = encode_crf_skeleton_state_v6(0, 2)
        s_fsharp = encode_crf_skeleton_state_v6(6, 0)
        s_csharp = encode_crf_skeleton_state_v6(1, 0)
        assert prior[s_g7, s_cmaj7] > prior[s_g7, s_fsharp] > prior[s_g7, s_csharp]
        assert decode_crf_skeleton_state_v6(s_g7) == (7, 3)
        assert decode_crf_skeleton_state_v6(0) == (ROOT_SILENCE_ID, -1)

    sh, fu = chord_chroma_targets_v6(0, 1, TENSION_BIT_V6["6_13"])
    assert sh[0] == 1.0 and sh[4] == 1.0 and sh[7] == 1.0 and sh[9] == 1.0


def test_cqt96_separates_fsharp2_and_g2_and_bass_hold_v6_4sec_reset():
    sr = 24000
    cqt_bank = HarmonicCQTFilterbankV6(sample_rate=sr).eval()
    n = sr * 5
    t = np.arange(n, dtype=np.float32) / sr
    wav_fs2 = torch.from_numpy(np.sin(2.0 * np.pi * 92.4986 * t)).unsqueeze(0)
    wav_g2 = torch.from_numpy(np.sin(2.0 * np.pi * 97.9989 * t)).unsqueeze(0)
    with torch.no_grad():
        c_fs2 = cqt_bank(wav_fs2)[0, 100:250].mean(dim=0)
        c_g2 = cqt_bank(wav_g2)[0, 100:250].mean(dim=0)
    assert c_fs2.shape == (96,)
    assert int(c_fs2.argmax().item()) == 36
    assert int(c_g2.argmax().item()) == 38

    hold = BassPedalHoldLayerV6(block_frames=12, n_taps=25, tau_frames=195.0).eval()
    phys_logits = torch.full((1, 320, 12), -6.0)
    reset_prob = torch.zeros((1, 320, 1))
    phys_logits[0, 0:10, 7] = 5.0
    phys_logits[0, 260:275, 6] = 5.0
    reset_prob[0, 260:266, 0] = 0.99

    with torch.no_grad():
        bh = hold(phys_logits, bass_reset_prob=reset_prob)

    assert float(bh[0, 240, 7].item()) > 0.25
    assert float(bh[0, 268, 6].item()) > 0.85
    assert float(bh[0, 268, 7].item()) < 0.15


def test_dual_scale_passing_sustain_polyphonic_vs_single_melody():
    layer = DualScalePassingSustainLayer(short_frames=9, sustain_frames=39).eval()
    logits = torch.full((1, 150, 12), -5.0)
    logits[0, 50:68, [0, 4, 7]] = 4.0
    harm_1 = torch.zeros((1, 150, 1))
    harm_1[0, 50:54, 0] = 0.8
    harm_3 = torch.zeros((1, 150, 1))
    harm_3[0, 50:54, 0] = 3.0
    bass_chg = torch.zeros((1, 150, 1))
    bass_chg[0, 50:54, 0] = 0.95

    with torch.no_grad():
        _, fast_mel, gate_mel = layer(logits, harm_onset_count=harm_1)
        _, fast_poly, gate_poly = layer(logits, harm_onset_count=harm_3)
        _, fast_bass, gate_bass = layer(logits, harm_onset_count=harm_1, p_bass_chg=bass_chg)

    assert float(gate_mel[0, 52, 0].item()) < 0.15
    assert float(fast_mel[0, 52, 4].item()) < 0.15
    assert float(gate_poly[0, 52, 0].item()) > 0.90
    assert float(fast_poly[0, 52, 4].item()) > 0.70
    assert float(gate_bass[0, 52, 0].item()) > 0.90
    assert float(fast_bass[0, 52, 4].item()) > 0.70


def test_dynamic_boundary_crf_pytorch_vs_numpy_parity_and_boundary_switch():
    torch.manual_seed(7)
    prior = build_functional_crf_prior_v6(stay_bonus=2.4)
    crf = DynamicBoundaryCRF(num_tags=169, stay_bonus=2.4, prior_matrix=prior).eval()

    em = torch.randn(2, 40, 169) * 0.6
    bnd = torch.zeros(2, 40)
    bnd[:, 15] = 0.95
    bnd[:, 28] = 0.90

    targets = torch.randint(0, 169, (2, 40))
    targets[:, 5:10] = -100
    loss = crf(em, targets, boundary_prob=bnd)
    assert torch.isfinite(loss) and float(loss.item()) >= 0.0
    assert float(crf.prior_reg_loss().item()) == pytest.approx(0.0, abs=1e-6)

    path_pt = crf.decode(em, boundary_prob=bnd).numpy()
    stay_s, boost = crf._effective_params()
    for b_i in range(2):
        path_np = viterbi_dynamic_crf_numpy(
            em[b_i].numpy(),
            crf.transitions.detach().numpy(),
            crf.start_transitions.detach().numpy(),
            crf.end_transitions.detach().numpy(),
            boundary_prob=bnd[b_i].numpy(),
            boundary_stay_scale=float(stay_s.item()),
            boundary_trans_boost=float(boost.item()),
        )
        np.testing.assert_array_equal(path_pt[b_i], path_np)


def test_harmonic_gated_passing_filter_keeps_ii_v_i_and_slash_drops_jitter():
    segs = [
        {"start_ms": 0.0, "end_ms": 2000.0, "root_id": 2, "quality_id": 1, "ext_id": 4, "bass_id": 12,
         "chord": "Dm7", "confidence": 0.65, "silent": False, "_bnd_peak": 0.8, "_bass_chg": True},
        {"start_ms": 2000.0, "end_ms": 2550.0, "root_id": 7, "quality_id": 2, "ext_id": 5, "bass_id": 12,
         "chord": "G7", "confidence": 0.37, "silent": False, "_bnd_peak": 0.62, "_bass_chg": True},
        {"start_ms": 2550.0, "end_ms": 4500.0, "root_id": 0, "quality_id": 0, "ext_id": 3, "bass_id": 12,
         "chord": "Cmaj7", "confidence": 0.70, "silent": False, "_bnd_peak": 0.85, "_bass_chg": True},
        {"start_ms": 4500.0, "end_ms": 4620.0, "root_id": 1, "quality_id": 0, "ext_id": 0, "bass_id": 12,
         "chord": "C#", "confidence": 0.50, "silent": False, "_bnd_peak": 0.20, "_bass_chg": False},
        {"start_ms": 4620.0, "end_ms": 6500.0, "root_id": 0, "quality_id": 0, "ext_id": 3, "bass_id": 12,
         "chord": "Cmaj7", "confidence": 0.72, "silent": False, "_bnd_peak": 0.10, "_bass_chg": False},
    ]
    pruned = _prune_short_segments_v6(segs, min_duration_ms=300.0)
    chords = [s["chord"] for s in pruned]
    assert chords == ["Dm7", "G7", "Cmaj7"]

    slash_segs = [
        {"start_ms": 0.0, "end_ms": 1800.0, "root_id": 7, "quality_id": 0, "ext_id": 0, "bass_id": 12,
         "chord": "G", "confidence": 0.75, "silent": False, "_bnd_peak": 0.9, "_bass_chg": True},
        {"start_ms": 1800.0, "end_ms": 2080.0, "root_id": 2, "quality_id": 0, "ext_id": 0, "bass_id": 6,
         "chord": "D/F#", "confidence": 0.42, "silent": False, "_bnd_peak": 0.55, "_bass_chg": True},
        {"start_ms": 2080.0, "end_ms": 4000.0, "root_id": 4, "quality_id": 1, "ext_id": 4, "bass_id": 12,
         "chord": "Em7", "confidence": 0.78, "silent": False, "_bnd_peak": 0.82, "_bass_chg": True},
    ]
    assert _is_valid_harmonic_passing(slash_segs[0], slash_segs[1], slash_segs[2]) is True
    pruned_slash = _prune_short_segments_v6(slash_segs, min_duration_ms=300.0)
    assert [s["chord"] for s in pruned_slash] == ["G", "D/F#", "Em7"]


def test_route_audio_stems_dynamic_blends_solo_and_band():
    sr = 24000
    wav = np.zeros(sr * 12, dtype=np.float32)
    wav[: sr * 4] = 0.25
    wav[sr * 4 :] = 0.25

    class _FakeSep:
        def separate_waveform(self, wav_float, sr, target_sr):
            return np.full(target_sr * 12, int(0.8 * 32767), dtype=np.int16)

    with patch("ai.infrastructure.audio.hpss_router.detect_solo_clean_audio", side_effect=[True, False, False]):
        out = route_audio_stems_dynamic(wav, sr=sr, target_sr=sr, separator=_FakeSep(), window_s=4.0, xfade_ms=200.0)

    out_f = out.astype(np.float32) / 32767.0
    assert float(out_f[sr * 1 : sr * 3].mean()) == pytest.approx(0.25, abs=0.03)
    assert float(out_f[sr * 6 : sr * 11].mean()) == pytest.approx(0.80, abs=0.03)


def test_v6_end_to_end_dataset_train_ema_onnx_export_and_serve(tmp_path: Path):
    sr = 24000
    data_dir = tmp_path / "v4_mini"
    for split in ("train", "val"):
        audio_dir = data_dir / split / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for s_idx in range(2):
            sid = f"{split}_song_{s_idx}"
            t = np.arange(sr * 10, dtype=np.float32) / sr
            wav = (0.3 * np.sin(2.0 * np.pi * 196.0 * t) + 0.2 * np.sin(2.0 * np.pi * 246.94 * t))
            np.save(audio_dir / f"{sid}.npy", (wav * 32767.0).astype(np.int16))
            rows.extend([
                {
                    "song_id": sid, "start_ms": 0, "end_ms": 3000, "label_raw": "G:maj6",
                    "root_id": 7, "quality_id": 0, "ext_id": None, "bass_id": 12,
                    "skel14_id": 1, "tension_mask": 64, "tension_valid": True,
                    "inversion_id": 0, "missing_third": False, "is_synthetic_rare": False,
                },
                {
                    "song_id": sid, "start_ms": 3000, "end_ms": 3600, "label_raw": "D:maj/3",
                    "root_id": 2, "quality_id": 0, "ext_id": 0, "bass_id": 6,
                    "skel14_id": 0, "tension_mask": 0, "tension_valid": True,
                    "inversion_id": 1, "missing_third": False, "is_synthetic_rare": False,
                },
                {
                    "song_id": sid, "start_ms": 3600, "end_ms": 10000, "label_raw": "E:min7",
                    "root_id": 4, "quality_id": 1, "ext_id": 4, "bass_id": 12,
                    "skel14_id": 7, "tension_mask": 0, "tension_valid": True,
                    "inversion_id": 0, "missing_third": False, "is_synthetic_rare": False,
                },
            ])
        pd.DataFrame(rows).to_parquet(data_dir / split / "chords.parquet", index=False)

    cfg = Config(
        data_dir=str(data_dir),
        crop_s=10,
        sample_rate=sr,
        model=ModelCfg(
            name="dummy",
            arch_version=6,
            n_layers=25,
            hidden_dim=64,
            n_root=13,
            n_skeletons=14,
            n_tensions=7,
            n_inversions=5,
            context_dim=64,
            conformer_layers=2,
            conformer_heads=2,
            conformer_conv_kernel=9,
            drop_path=0.1,
            global_ctx_stride=15,
            crf_stride=2,
            chunk_s=5,
            cqt_bins=96,
            dropout=0.1,
            frame_level=True,
        ),
        train=TrainCfg(
            phase=1,
            epochs=1,
            batch_size=2,
            lr_head=1e-3,
            ema_decay=0.99,
            fp16=False,
            num_workers=0,
            loss_weights=[0.28, 0.16, 0.18, 0.16, 0.10, 0.07, 0.05],
        ),
        augment=AugmentCfg(enabled=True, pitch_shift_range=[0, 0], high_reg_piano_prob=0.5, cqt_spec_aug_prob=0.5),
    )

    with patch("ai.infrastructure.models.architectures.backbone_mert.AutoModel.from_pretrained", return_value=_FakeMERT(hidden_dim=64)):
        model = build_model(cfg.model, sample_rate=sr)
        assert isinstance(model, ChordModelV6)

        ds_tr = ChordDataset(cfg, split="train", augment_fn=Augmenter(cfg.augment))
        ds_va = ChordDataset(cfg, split="val")
        loader_tr = torch.utils.data.DataLoader(ds_tr, batch_size=2, shuffle=False)
        loader_va = torch.utils.data.DataLoader(ds_va, batch_size=2, shuffle=False)

        crit = ChordLossV6(weights=cfg.train.loss_weights, crf_stride=2)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        ema = ModelEMA(model, decay=0.99)

        tr_m = train_one_epoch(model, loader_tr, crit, opt, scaler, torch.device("cpu"), cfg, ema=ema)
        assert np.isfinite(tr_m["train_loss"]) and ema.num_updates >= 1

        ema.apply_shadow(model)
        va_m = validate(model, loader_va, crit, torch.device("cpu"), cfg)
        assert "composite_val_score" in va_m and "short_passing_chord_f1" in va_m and "sixth_chord_f1" in va_m

        cache_dir = tmp_path / "cache"
        ensure_phase3_embedding_cache(model, ds_va, cache_dir / "val", torch.device("cpu"), use_amp=False)
        cds = CachedSequenceDataset(ds_va, cache_dir / "val", max_seq_s=10)
        item = cds[0]
        assert item["cqt"].shape[-1] == 96
        assert item["tension_bits"].shape[-1] == 7

        ckpt_p = tmp_path / "v6_best.pt"
        save_checkpoint(model, opt, None, scaler, 1, va_m, ckpt_p, ema=ema)
        ema.restore(model)

        class _PyTorchV6Predictor:
            is_frame_level = True
            is_v5 = True
            is_v6 = True
            crf_stride = 2
            context_dim = 64
            cqt_bins = 96

            def __init__(self, m: ChordModelV6):
                self.m = m.eval()

            @torch.no_grad()
            def encode_chunks_batch_v5(self, wav_batch_f32: np.ndarray):
                t_wav = torch.from_numpy(wav_batch_f32)
                return self.m._encode_single_chunk_batch(t_wav).numpy(), self.m.cqt_bank(t_wav).numpy()

            @torch.no_grad()
            def decode_song_v6(self, song_emb: np.ndarray, frame_rms_db: np.ndarray, song_cqt: np.ndarray | None = None):
                out = self.m.decode_context(
                    torch.from_numpy(song_emb).unsqueeze(0),
                    frame_rms_db=torch.from_numpy(frame_rms_db).unsqueeze(0),
                    cqt=torch.from_numpy(song_cqt).unsqueeze(0) if song_cqt is not None else None,
                )
                stay_s, boost = self.m.crf._effective_params()
                return {
                    "crf_emissions": out["crf_emissions"][0].numpy(),
                    "crf_transitions": self.m.crf.transitions.detach().numpy(),
                    "crf_start": self.m.crf.start_transitions.detach().numpy(),
                    "crf_end": self.m.crf.end_transitions.detach().numpy(),
                    "crf_dyn_params": np.array([float(stay_s.item()), float(boost.item())], dtype=np.float32),
                    "tension_logits_by_root": out["tension_logits_by_root"][0].numpy(),
                    "inv_logits_by_root": out["inv_logits_by_root"][0].numpy(),
                    "bass_logits": out["bass_logits"][0].numpy(),
                    "true_bass_logits": out["true_bass_logits"][0].numpy(),
                    "boundary_logits": out["boundary_logits"][0].numpy(),
                    "key_logits": out["key_logits"][0].numpy(),
                    "sustain_env": out["sustain_env"][0].numpy(),
                    "fast_chord_env": out["fast_chord_env"][0].numpy(),
                }

        audio_i16 = np.load(data_dir / "val" / "audio" / "val_song_0.npy")
        segs_pt = infer_audio(_PyTorchV6Predictor(model), audio_i16, sample_rate=sr, include_silence=True)
        assert len(segs_pt) >= 1 and segs_pt[0]["start_ms"] == 0.0

        try:
            import onnx
            has_onnx = True
        except ImportError:
            has_onnx = False

        if has_onnx:
            cfg_yaml = tmp_path / "v6_test.yaml"
            import yaml
            cfg_yaml.write_text(yaml.dump({
                "data_dir": str(data_dir),
                "crop_s": 10,
                "sample_rate": sr,
                "model": cfg.model.__dict__,
                "train": cfg.train.__dict__,
                "lora": cfg.lora.__dict__,
                "augment": cfg.augment.__dict__,
            }), encoding="utf-8")

            onnx_p = tmp_path / "model_v6_test.onnx"
            export_onnx(str(cfg_yaml), str(ckpt_p), str(onnx_p))
            assert onnx_p.exists()
            assert companion_decoder_path(onnx_p).exists()
            assert companion_meta_path(onnx_p).exists()

            pred = ONNXPredictor(str(onnx_p))
            assert pred.is_v6 is True and pred.cqt_bins == 96 and pred.crf_stride == 2
            segs = infer_audio(pred, audio_i16, sample_rate=sr, include_silence=True)
            assert len(segs) >= 1 and segs[0]["start_ms"] == 0.0
