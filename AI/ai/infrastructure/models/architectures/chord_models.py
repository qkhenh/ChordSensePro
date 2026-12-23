from __future__ import annotations

import re as _re

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai.config import ModelCfg
from ai.domain.music_theory import (
    N_BASS_CLASSES,
    N_CRF_STATES,
    N_CRF_STATES_V6,
    N_INVERSIONS_V6,
    N_KEYS,
    N_ROOTS,
    N_ROOT_CLASSES_V5,
    N_SKELETONS,
    N_SKELETONS_V6,
    N_TENSIONS_V6,
    N_TYPES,
    REL_PITCH_INDEX,
    SKEL_TYPE_MASK,
    TONNETZ_MATRIX,
    build_functional_crf_prior_v6,
)
from ai.domain.postprocess import MERT_HOP_SAMPLES
from ai.infrastructure.models.architectures import backbone_mert
from ai.infrastructure.models.architectures.backbone_mert import ChordModel, _MERTBackboneMixin
from ai.infrastructure.models.architectures.conformer import (
    BiConformerEncoder,
    BiConformerEncoderV6,
    DualScalePassingSustainLayer,
    FullSongCrossSectionAttention,
    MultiScaleSustainLayer,
)
from ai.infrastructure.models.architectures.cqt_bass import (
    BassPedalHoldLayer,
    BassPedalHoldLayerV6,
    HarmonicCQTFilterbank,
    HarmonicCQTFilterbankV6,
    OctavePitchBassModule,
    OctavePitchBassModuleV6,
)
from ai.infrastructure.models.architectures.crf_layer import (
    DynamicBoundaryCRF,
    MarginalLinearChainCRF,
)


class ChordModelV5(_MERTBackboneMixin, nn.Module):
    def __init__(self, cfg: ModelCfg, sample_rate: int = 24000):
        super().__init__()
        self.cfg = cfg
        self.sample_rate = sample_rate
        self.chunk_samples = cfg.chunk_s * sample_rate
        self.bass_first = bool(getattr(cfg, "bass_first", True))
        self.cqt_bins = int(getattr(cfg, "cqt_bins", 60))

        self.mert = backbone_mert.AutoModel.from_pretrained(cfg.name, trust_remote_code=True)
        for p in self.mert.parameters():
            p.requires_grad = False

        self._captured: list[torch.Tensor] = []
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._register_hooks()

        self.layer_weights = nn.Parameter(torch.zeros(cfg.n_layers))

        c_dim = cfg.context_dim
        self.input_proj = nn.Sequential(
            nn.Linear(cfg.hidden_dim, c_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.LayerNorm(c_dim),
        )

        self.head_chroma_low = nn.Sequential(
            nn.Linear(c_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 12),
        )
        self.head_chroma_full = nn.Sequential(
            nn.Linear(c_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 12),
        )
        self.sustain_layer = MultiScaleSustainLayer(short_frames=7, sustain_frames=39)

        cqt_ctx_dim = 64
        if self.bass_first:
            self.cqt_bank = HarmonicCQTFilterbank(
                sample_rate=sample_rate,
                hop_length=MERT_HOP_SAMPLES,
                n_bins=self.cqt_bins,
            )
            self.bass_hold_layer = BassPedalHoldLayer()
            self.oct_bass = OctavePitchBassModule(
                n_octaves=self.cqt_bins // 12,
                cqt_ctx_dim=cqt_ctx_dim,
                dropout=min(cfg.dropout, 0.15),
            )
            conf_in_dim = c_dim + cqt_ctx_dim + 36
        else:
            conf_in_dim = c_dim + 36

        self.conf_fusion = nn.Sequential(
            nn.Linear(conf_in_dim, c_dim),
            nn.LayerNorm(c_dim),
        )
        self.conformer = BiConformerEncoder(
            dim=c_dim,
            n_layers=cfg.conformer_layers,
            n_heads=cfg.conformer_heads,
            conv_kernel=cfg.conformer_conv_kernel,
            dropout=min(cfg.dropout, 0.2),
        )

        self.head_key = nn.Sequential(
            nn.Linear(c_dim, 128),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(128, N_KEYS),
        )

        root_ctx_dim = 128
        self.root_ctx_proj = nn.Linear(c_dim, root_ctx_dim)
        self.root_emb = nn.Embedding(N_ROOTS, root_ctx_dim)

        if self.bass_first:
            tb_in_dim = c_dim + 12 + 12 + 12 + 1
            self.head_true_bass = nn.Sequential(
                nn.Linear(tb_in_dim, cfg.bass_head_hidden),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.bass_head_hidden, N_ROOT_CLASSES_V5),
            )
            self.phys_bass_res_scale = nn.Parameter(torch.tensor(0.5))

            root_in_dim = c_dim + N_ROOT_CLASSES_V5 + 12 + 12 + 12 + 12 + N_KEYS + 1
            self.head_root = nn.Sequential(
                nn.Linear(root_in_dim, cfg.head_hidden),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.head_hidden, N_ROOT_CLASSES_V5),
            )

            type_in_dim = root_ctx_dim + 7 * 12
            self.head_root_rel = nn.Sequential(
                nn.Linear(type_in_dim, 64),
                nn.SiLU(),
                nn.Linear(64, 1),
            )
            nn.init.normal_(self.head_root_rel[-1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.head_root_rel[-1].bias)

            self.head_type = nn.Sequential(
                nn.Linear(type_in_dim, cfg.type_head_hidden),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.type_head_hidden, 96),
                nn.SiLU(),
                nn.Linear(96, N_TYPES),
            )

            bass_in_dim = c_dim + N_ROOT_CLASSES_V5 + 12 + 12 + N_ROOT_CLASSES_V5 + N_SKELETONS
            self.head_bass = nn.Sequential(
                nn.Linear(bass_in_dim, cfg.bass_head_hidden),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.bass_head_hidden, N_BASS_CLASSES),
            )
        else:
            root_in_dim = c_dim + 12 + 12 + 12 + N_KEYS + 1
            self.head_root = nn.Sequential(
                nn.Linear(root_in_dim, cfg.head_hidden),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.head_hidden, N_ROOT_CLASSES_V5),
            )
            type_in_dim = root_ctx_dim + 5 * 12
            self.head_type = nn.Sequential(
                nn.Linear(type_in_dim, cfg.type_head_hidden),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.type_head_hidden, 96),
                nn.SiLU(),
                nn.Linear(96, N_TYPES),
            )
            bass_in_dim = c_dim + 12 + N_ROOT_CLASSES_V5 + N_SKELETONS
            self.head_bass = nn.Sequential(
                nn.Linear(bass_in_dim, cfg.bass_head_hidden),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.bass_head_hidden, N_BASS_CLASSES),
            )

        self.crf = MarginalLinearChainCRF(num_tags=N_CRF_STATES, stay_bonus=2.4)

        self.register_buffer("rel_idx", torch.tensor(REL_PITCH_INDEX, dtype=torch.long), persistent=False)
        self.register_buffer("skel_type_mask", torch.tensor(SKEL_TYPE_MASK, dtype=torch.bool), persistent=False)

    def _encode_single_chunk_batch(self, wav_chunk: torch.Tensor) -> torch.Tensor:
        hidden_states = self._collect_mert_hidden_states(wav_chunk)
        w = F.softmax(self.layer_weights, dim=0).to(hidden_states.dtype)
        h = (w[:, None, None, None] * hidden_states).sum(0)
        return self.input_proj(h)

    def encode_chunks(self, wav: torch.Tensor) -> torch.Tensor:
        bsz, total_samples = wav.shape
        if total_samples > self.chunk_samples and total_samples % self.chunk_samples == 0:
            n_chunks = total_samples // self.chunk_samples
            flat = wav.reshape(bsz * n_chunks, self.chunk_samples)
            emb_flat = self._encode_single_chunk_batch(flat)
            return emb_flat.reshape(bsz, n_chunks * emb_flat.shape[1], emb_flat.shape[2])
        return self._encode_single_chunk_batch(wav)

    def encode_cqt(self, wav: torch.Tensor) -> torch.Tensor | None:
        if not self.bass_first:
            return None
        bsz, total_samples = wav.shape
        if total_samples > self.chunk_samples and total_samples % self.chunk_samples == 0:
            n_chunks = total_samples // self.chunk_samples
            flat = wav.reshape(bsz * n_chunks, self.chunk_samples)
            cqt_flat = self.cqt_bank(flat)
            return cqt_flat.reshape(bsz, n_chunks * cqt_flat.shape[1], cqt_flat.shape[2])
        return self.cqt_bank(wav)

    def decode_context(
        self,
        emb: torch.Tensor,
        frame_rms_db: torch.Tensor | None = None,
        cqt: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, seq_len, _ = emb.shape
        if frame_rms_db is None:
            frame_rms_db = torch.full((bsz, seq_len), -20.0, device=emb.device, dtype=torch.float32)

        low_chroma_logits = self.head_chroma_low(emb)
        full_chroma_logits = self.head_chroma_full(emb)
        c_low = torch.sigmoid(low_chroma_logits.float()).to(emb.dtype)
        c_full = torch.sigmoid(full_chroma_logits.float()).to(emb.dtype)
        sustain_env = self.sustain_layer(full_chroma_logits)

        phys_bass_logits: torch.Tensor | None = None
        phys_bass_prob: torch.Tensor | None = None
        bass_hold: torch.Tensor | None = None

        if self.bass_first:
            if cqt is None:
                cqt_in = torch.zeros((bsz, seq_len, self.cqt_bins), device=emb.device, dtype=emb.dtype)
            else:
                cqt_in = cqt.to(device=emb.device, dtype=emb.dtype)
            phys_bass_logits, phys_bass_prob, bass_hold, cqt_ctx = self.oct_bass(cqt_in, self.bass_hold_layer)
            conf_in = self.conf_fusion(torch.cat([emb, cqt_ctx, c_low, c_full, sustain_env], dim=-1))
        else:
            conf_in = self.conf_fusion(torch.cat([emb, c_low, c_full, sustain_env], dim=-1))

        z = self.conformer(conf_in)

        k_win = 301
        k_pad = k_win // 2
        z_key = F.avg_pool1d(
            z.float().transpose(1, 2), kernel_size=k_win, stride=1, padding=k_pad, count_include_pad=False
        ).transpose(1, 2).to(z.dtype)
        key_logits = self.head_key(z_key)
        key_prob = F.softmax(key_logits.float(), dim=-1).to(z.dtype)

        norm_rms = ((frame_rms_db.float().clamp(-80.0, 0.0) + 40.0) / 20.0).unsqueeze(-1).to(z.dtype)
        idx = self.rel_idx
        rel_c_low = c_low[:, :, idx]
        rel_c_full = c_full[:, :, idx]
        rel_sustain = sustain_env[:, :, idx]
        rel_k_maj = key_prob[:, :, :12][:, :, idx]
        rel_k_min = key_prob[:, :, 12:][:, :, idx]
        z_r = self.root_ctx_proj(z).unsqueeze(2) + self.root_emb.weight[None, None, :, :]

        true_bass_logits: torch.Tensor | None = None
        if self.bass_first and phys_bass_logits is not None and phys_bass_prob is not None and bass_hold is not None:
            tb_in = torch.cat([z, phys_bass_prob, bass_hold, c_low, norm_rms], dim=-1)
            tb_raw = self.head_true_bass(tb_in)
            tb_res = F.pad((self.phys_bass_res_scale.float() * phys_bass_logits.float()).to(tb_raw.dtype), (0, 1))
            true_bass_logits = tb_raw + tb_res
            true_bass_prob = F.softmax(true_bass_logits.float(), dim=-1).to(z.dtype)

            rel_tb = true_bass_prob[:, :, :12][:, :, idx]
            rel_bh = bass_hold[:, :, idx]
            u = torch.cat([z_r, rel_tb, rel_bh, rel_c_low, rel_c_full, rel_sustain, rel_k_maj, rel_k_min], dim=-1)

            root_in = torch.cat([z, true_bass_prob, bass_hold, c_low, c_full, sustain_env, key_prob, norm_rms], dim=-1)
            r_rel = F.pad(self.head_root_rel(u).squeeze(-1), (0, 1))
            root_logits = self.head_root(root_in) + r_rel
            type_logits_by_root = self.head_type(u)
        else:
            root_in = torch.cat([z, c_low, c_full, sustain_env, key_prob, norm_rms], dim=-1)
            root_logits = self.head_root(root_in)
            u = torch.cat([z_r, rel_c_low, rel_c_full, rel_sustain, rel_k_maj, rel_k_min], dim=-1)
            type_logits_by_root = self.head_type(u)

        root_logp = F.log_softmax(root_logits.float(), dim=-1)
        type_logp = F.log_softmax(type_logits_by_root.float(), dim=-1)
        joint_chord_logp = root_logp[:, :, :12, None] + type_logp

        masked_joint = joint_chord_logp.unsqueeze(3).masked_fill(
            ~self.skel_type_mask[None, None, None, :, :], -1e9
        )
        skel_logp_by_root = torch.logsumexp(masked_joint, dim=-1)
        frame_skel_emissions = torch.cat(
            [root_logp[:, :, 12:13], skel_logp_by_root.reshape(bsz, seq_len, 144)],
            dim=-1,
        )

        stride = max(1, int(self.cfg.crf_stride))
        if stride > 1:
            crf_emissions = F.avg_pool1d(
                frame_skel_emissions.transpose(1, 2),
                kernel_size=stride,
                stride=stride,
                ceil_mode=True,
            ).transpose(1, 2)
        else:
            crf_emissions = frame_skel_emissions

        root_prob_13 = root_logp.exp().to(z.dtype)
        skel_prob_12 = torch.logsumexp(skel_logp_by_root, dim=2).exp().to(z.dtype)
        if self.bass_first and true_bass_logits is not None and bass_hold is not None:
            tb_prob_13 = F.softmax(true_bass_logits.float(), dim=-1).to(z.dtype)
            bass_in = torch.cat([z, tb_prob_13, bass_hold, c_low, root_prob_13, skel_prob_12], dim=-1)
        else:
            bass_in = torch.cat([z, c_low, root_prob_13, skel_prob_12], dim=-1)
        bass_logits = self.head_bass(bass_in)

        out_dict: dict[str, torch.Tensor] = {
            "root_logits": root_logits,
            "type_logits_by_root": type_logits_by_root,
            "joint_chord_logp": joint_chord_logp,
            "frame_skel_emissions": frame_skel_emissions,
            "crf_emissions": crf_emissions,
            "bass_logits": bass_logits,
            "key_logits": key_logits,
            "low_chroma_logits": low_chroma_logits,
            "full_chroma_logits": full_chroma_logits,
            "sustain_env": sustain_env,
        }
        if true_bass_logits is not None:
            out_dict["true_bass_logits"] = true_bass_logits
        if phys_bass_logits is not None:
            out_dict["phys_bass_logits"] = phys_bass_logits
        return out_dict

    def forward(
        self,
        wav: torch.Tensor,
        frame_rms_db: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        emb = self.encode_chunks(wav)
        cqt = self.encode_cqt(wav)
        if frame_rms_db is not None and frame_rms_db.shape[1] != emb.shape[1]:
            seq_len = emb.shape[1]
            if frame_rms_db.shape[1] > seq_len:
                frame_rms_db = frame_rms_db[:, :seq_len]
            else:
                frame_rms_db = F.pad(frame_rms_db, (0, seq_len - frame_rms_db.shape[1]), value=-80.0)
        return self.decode_context(emb, frame_rms_db=frame_rms_db, cqt=cqt)

    def apply_lora(self, lora_cfg) -> None:
        from peft import LoraConfig, get_peft_model

        self._clear_hooks()
        peft_config = LoraConfig(
            r=lora_cfg.r,
            lora_alpha=lora_cfg.alpha,
            target_modules=lora_cfg.target_modules,
            lora_dropout=lora_cfg.dropout,
            bias="none",
        )
        self.mert = get_peft_model(self.mert, peft_config)
        for name, p in self.mert.named_parameters():
            if "lora_" in name:
                p.requires_grad = True
        self._register_hooks()


class ChordModelV6(_MERTBackboneMixin, nn.Module):
    def __init__(self, cfg: ModelCfg, sample_rate: int = 24000):
        super().__init__()
        self.cfg = cfg
        self.sample_rate = sample_rate
        self.chunk_samples = cfg.chunk_s * sample_rate
        self.cqt_bins = 96

        self.mert = backbone_mert.AutoModel.from_pretrained(cfg.name, trust_remote_code=True)
        for p in self.mert.parameters():
            p.requires_grad = False

        self._captured: list[torch.Tensor] = []
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._register_hooks()

        self.layer_weights = nn.Parameter(torch.zeros(cfg.n_layers))

        c_dim = cfg.context_dim
        self.input_proj = nn.Sequential(
            nn.Linear(cfg.hidden_dim, c_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.LayerNorm(c_dim),
        )

        self.head_chroma_low = nn.Sequential(nn.Linear(c_dim, 128), nn.SiLU(), nn.Linear(128, 12))
        self.head_chroma_full = nn.Sequential(nn.Linear(c_dim, 128), nn.SiLU(), nn.Linear(128, 12))
        self.passing_sustain = DualScalePassingSustainLayer(short_frames=9, sustain_frames=39)
        self.register_buffer("tonnetz_mat", torch.tensor(TONNETZ_MATRIX, dtype=torch.float32), persistent=False)

        cqt_ctx_dim = 64
        self.cqt_bank = HarmonicCQTFilterbankV6(sample_rate=sample_rate, hop_length=MERT_HOP_SAMPLES)
        self.bass_hold_layer = BassPedalHoldLayerV6(block_frames=12, n_taps=25, tau_frames=195.0)
        self.oct_bass = OctavePitchBassModuleV6(cqt_ctx_dim=cqt_ctx_dim, dropout=min(cfg.dropout, 0.15))

        conf_in_dim = c_dim + cqt_ctx_dim + 12 * 5 + 1
        self.conf_fusion = nn.Sequential(
            nn.Linear(conf_in_dim, c_dim),
            nn.LayerNorm(c_dim),
        )

        drop_path = float(getattr(cfg, "drop_path", 0.15))
        self.conformer = BiConformerEncoderV6(
            dim=c_dim,
            n_layers=cfg.conformer_layers,
            n_heads=cfg.conformer_heads,
            k_short=3,
            k_long=cfg.conformer_conv_kernel,
            dropout=min(cfg.dropout, 0.2),
            drop_path=drop_path,
        )
        self.global_ctx = FullSongCrossSectionAttention(
            dim=c_dim,
            stride=int(getattr(cfg, "global_ctx_stride", 15)),
            n_heads=cfg.conformer_heads,
            n_layers=2,
            dropout=min(cfg.dropout, 0.2),
            drop_path=drop_path * 0.67,
        )

        bnd_in_dim = c_dim + c_dim + cqt_ctx_dim + 1 + 1 + 1
        self.head_boundary = nn.Sequential(
            nn.Linear(bnd_in_dim, 128),
            nn.SiLU(),
            nn.Dropout(min(cfg.dropout, 0.2)),
            nn.Linear(128, 2),
        )
        nn.init.constant_(self.head_boundary[-1].bias, -2.5)

        self.head_key = nn.Sequential(
            nn.Linear(c_dim, 128),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(128, N_KEYS),
        )
        self.key_fusion_gate = nn.Sequential(
            nn.Linear(2 * c_dim + 1, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

        root_ctx_dim = 128
        self.root_ctx_proj = nn.Linear(c_dim, root_ctx_dim)
        self.root_emb = nn.Embedding(N_ROOTS, root_ctx_dim)

        tb_in_dim = c_dim + 12 + 12 + 12 + 1 + 1
        self.head_true_bass = nn.Sequential(
            nn.Linear(tb_in_dim, cfg.bass_head_hidden),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.bass_head_hidden, N_ROOT_CLASSES_V5),
        )
        self.phys_bass_res_scale = nn.Parameter(torch.tensor(0.5))

        root_in_dim = c_dim + N_ROOT_CLASSES_V5 + 12 + 12 + 12 + 12 + 12 + N_KEYS + 1
        self.head_root = nn.Sequential(
            nn.Linear(root_in_dim, cfg.head_hidden),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.head_hidden, N_ROOT_CLASSES_V5),
        )

        rel_dim = root_ctx_dim + 8 * 12 + 12
        self.head_root_rel = nn.Sequential(
            nn.Linear(rel_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.normal_(self.head_root_rel[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head_root_rel[-1].bias)

        self.head_skel14 = nn.Sequential(
            nn.Linear(rel_dim, cfg.type_head_hidden),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.type_head_hidden, 96),
            nn.SiLU(),
            nn.Linear(96, N_SKELETONS_V6),
        )
        self.head_inversion = nn.Sequential(
            nn.Linear(rel_dim, 96),
            nn.SiLU(),
            nn.Dropout(min(cfg.dropout, 0.25)),
            nn.Linear(96, N_INVERSIONS_V6),
        )
        self.head_tension = nn.Sequential(
            nn.Linear(rel_dim + N_SKELETONS_V6, 128),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(128, N_TENSIONS_V6),
        )

        bass_in_dim = c_dim + N_ROOT_CLASSES_V5 + 12 + 12 + N_ROOT_CLASSES_V5 + N_SKELETONS_V6 + N_INVERSIONS_V6
        self.head_bass = nn.Sequential(
            nn.Linear(bass_in_dim, cfg.bass_head_hidden),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.bass_head_hidden, N_BASS_CLASSES),
        )

        prior_mat = build_functional_crf_prior_v6(stay_bonus=2.4)
        self.crf = DynamicBoundaryCRF(num_tags=N_CRF_STATES_V6, stay_bonus=2.4, prior_matrix=prior_mat)
        self.register_buffer("rel_idx", torch.tensor(REL_PITCH_INDEX, dtype=torch.long), persistent=False)

    def _encode_single_chunk_batch(self, wav_chunk: torch.Tensor) -> torch.Tensor:
        hidden_states = self._collect_mert_hidden_states(wav_chunk)
        w = F.softmax(self.layer_weights, dim=0).to(hidden_states.dtype)
        h = (w[:, None, None, None] * hidden_states).sum(0)
        return self.input_proj(h)

    def encode_chunks(self, wav: torch.Tensor) -> torch.Tensor:
        bsz, total_samples = wav.shape
        if total_samples > self.chunk_samples and total_samples % self.chunk_samples == 0:
            n_chunks = total_samples // self.chunk_samples
            flat = wav.reshape(bsz * n_chunks, self.chunk_samples)
            if not self._mert_is_trainable() and not torch.onnx.is_in_onnx_export() and flat.shape[0] > 8:
                parts = [self._encode_single_chunk_batch(flat[i : i + 8]) for i in range(0, flat.shape[0], 8)]
                emb_flat = torch.cat(parts, dim=0)
            else:
                emb_flat = self._encode_single_chunk_batch(flat)
            return emb_flat.reshape(bsz, n_chunks * emb_flat.shape[1], emb_flat.shape[2])
        return self._encode_single_chunk_batch(wav)

    def encode_cqt(self, wav: torch.Tensor) -> torch.Tensor:
        bsz, total_samples = wav.shape
        if total_samples > self.chunk_samples and total_samples % self.chunk_samples == 0:
            n_chunks = total_samples // self.chunk_samples
            flat = wav.reshape(bsz * n_chunks, self.chunk_samples)
            cqt_flat = self.cqt_bank(flat)
            return cqt_flat.reshape(bsz, n_chunks * cqt_flat.shape[1], cqt_flat.shape[2])
        return self.cqt_bank(wav)

    def decode_context(
        self,
        emb: torch.Tensor,
        frame_rms_db: torch.Tensor | None = None,
        cqt: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, seq_len, _ = emb.shape
        if frame_rms_db is None:
            frame_rms_db = torch.full((bsz, seq_len), -20.0, device=emb.device, dtype=torch.float32)

        low_chroma_logits = self.head_chroma_low(emb)
        full_chroma_logits = self.head_chroma_full(emb)
        c_low = torch.sigmoid(low_chroma_logits.float()).to(emb.dtype)
        c_full = torch.sigmoid(full_chroma_logits.float()).to(emb.dtype)

        if cqt is None:
            cqt_in = torch.zeros((bsz, seq_len, self.cqt_bins), device=emb.device, dtype=emb.dtype)
        else:
            cqt_in = cqt.to(device=emb.device, dtype=emb.dtype)

        (
            phys_bass_logits,
            phys_bass_prob,
            bass_hold,
            bass_reset_logit,
            harm_onset_count,
            cqt_ctx,
        ) = self.oct_bass(cqt_in, self.bass_hold_layer)

        bass_reset_prob = torch.sigmoid(bass_reset_logit.float()).to(emb.dtype)
        sustain_env, fast_chord_env, passing_gate = self.passing_sustain(
            full_chroma_logits,
            harm_onset_count=harm_onset_count,
            p_bass_chg=bass_reset_prob,
        )

        t_mat = self.tonnetz_mat.to(dtype=emb.dtype)
        ton_full = torch.matmul(c_full, t_mat)
        ton_sus = torch.matmul(sustain_env, t_mat)
        tonnetz_12 = torch.cat([ton_full, ton_sus], dim=-1)

        conf_in = self.conf_fusion(
            torch.cat(
                [emb, cqt_ctx, c_low, c_full, sustain_env, fast_chord_env, tonnetz_12, passing_gate],
                dim=-1,
            )
        )
        z_local = self.conformer(conf_in)
        z = self.global_ctx(z_local)

        z_delta = torch.abs(z - F.pad(z[:, :-1, :], (0, 0, 1, 0)))
        bnd_in = torch.cat([z, z_delta, cqt_ctx, bass_reset_prob, harm_onset_count, passing_gate], dim=-1)
        boundary_logits = self.head_boundary(bnd_in)

        norm_rms = ((frame_rms_db.float().clamp(-80.0, 0.0) + 40.0) / 20.0).unsqueeze(-1).to(z.dtype)
        k_win = 301
        z_key_local = F.avg_pool1d(
            z.float().transpose(1, 2), kernel_size=k_win, stride=1, padding=k_win // 2, count_include_pad=False
        ).transpose(1, 2).to(z.dtype)
        clarity_w = (
            torch.sigmoid(norm_rms.float()) * (0.25 + c_full.float().amax(dim=-1, keepdim=True))
        ).clamp(min=1e-4)
        z_key_global_vec = (z.float() * clarity_w).sum(dim=1, keepdim=True) / clarity_w.sum(dim=1, keepdim=True).clamp(min=1e-4)
        z_key_global = z_key_global_vec.expand(-1, seq_len, -1).to(z.dtype)

        key_logits_local = self.head_key(z_key_local)
        key_logits_global = self.head_key(z_key_global)
        g_key = torch.sigmoid(
            self.key_fusion_gate(torch.cat([z_key_local, z_key_global, norm_rms], dim=-1)).float()
        ).to(z.dtype)
        key_logits = (1.0 - g_key) * key_logits_local + g_key * key_logits_global
        key_prob = F.softmax(key_logits.float(), dim=-1).to(z.dtype)

        tb_in = torch.cat([z, phys_bass_prob, bass_hold, c_low, bass_reset_prob, norm_rms], dim=-1)
        tb_raw = self.head_true_bass(tb_in)
        tb_res = F.pad((self.phys_bass_res_scale.float() * phys_bass_logits.float()).to(tb_raw.dtype), (0, 1))
        true_bass_logits = tb_raw + tb_res
        true_bass_prob = F.softmax(true_bass_logits.float(), dim=-1).to(z.dtype)

        idx = self.rel_idx
        rel_tb = true_bass_prob[:, :, :12][:, :, idx]
        rel_bh = bass_hold[:, :, idx]
        rel_c_low = c_low[:, :, idx]
        rel_c_full = c_full[:, :, idx]
        rel_sus = sustain_env[:, :, idx]
        rel_fast = fast_chord_env[:, :, idx]
        rel_k_maj = key_prob[:, :, :12][:, :, idx]
        rel_k_min = key_prob[:, :, 12:][:, :, idx]
        z_r = self.root_ctx_proj(z).unsqueeze(2) + self.root_emb.weight[None, None, :, :]
        ton_exp = tonnetz_12.unsqueeze(2).expand(-1, -1, N_ROOTS, -1)

        u = torch.cat(
            [z_r, rel_tb, rel_bh, rel_c_low, rel_c_full, rel_sus, rel_fast, rel_k_maj, rel_k_min, ton_exp],
            dim=-1,
        )

        root_in = torch.cat(
            [z, true_bass_prob, bass_hold, c_low, c_full, sustain_env, fast_chord_env, key_prob, norm_rms],
            dim=-1,
        )
        r_rel = F.pad(self.head_root_rel(u).squeeze(-1), (0, 1))
        root_logits = self.head_root(root_in) + r_rel
        skel14_logits_by_root = self.head_skel14(u)
        inv_logits_by_root = self.head_inversion(u)

        skel14_prob_by_root = F.softmax(skel14_logits_by_root.float(), dim=-1).to(u.dtype)
        tension_logits_by_root = self.head_tension(torch.cat([u, skel14_prob_by_root], dim=-1))

        root_logp = F.log_softmax(root_logits.float(), dim=-1)
        skel14_logp = F.log_softmax(skel14_logits_by_root.float(), dim=-1)
        joint_skel_logp = root_logp[:, :, :12, None] + skel14_logp
        frame_skel_emissions = torch.cat(
            [root_logp[:, :, 12:13], joint_skel_logp.reshape(bsz, seq_len, N_ROOTS * N_SKELETONS_V6)],
            dim=-1,
        )

        stride = max(1, int(self.cfg.crf_stride))
        chord_bnd_prob = torch.sigmoid(boundary_logits[:, :, 0].float())
        if stride > 1:
            crf_emissions = F.avg_pool1d(
                frame_skel_emissions.transpose(1, 2),
                kernel_size=stride,
                stride=stride,
                ceil_mode=True,
            ).transpose(1, 2)
            boundary_prob_crf = F.max_pool1d(
                chord_bnd_prob.unsqueeze(1),
                kernel_size=stride,
                stride=stride,
                ceil_mode=True,
            ).squeeze(1)
        else:
            crf_emissions = frame_skel_emissions
            boundary_prob_crf = chord_bnd_prob

        root_prob_13 = root_logp.exp().to(z.dtype)
        skel_prob_14 = torch.logsumexp(joint_skel_logp, dim=2).exp().to(z.dtype)
        inv_prob_by_root = F.softmax(inv_logits_by_root.float(), dim=-1)
        inv_prob_5 = (root_logp[:, :, :12].exp().unsqueeze(-1) * inv_prob_by_root).sum(dim=2).to(z.dtype)
        bass_in = torch.cat([z, true_bass_prob, bass_hold, c_low, root_prob_13, skel_prob_14, inv_prob_5], dim=-1)
        bass_logits = self.head_bass(bass_in)

        return {
            "root_logits": root_logits,
            "skel14_logits_by_root": skel14_logits_by_root,
            "tension_logits_by_root": tension_logits_by_root,
            "inv_logits_by_root": inv_logits_by_root,
            "joint_skel_logp": joint_skel_logp,
            "frame_skel_emissions": frame_skel_emissions,
            "crf_emissions": crf_emissions,
            "boundary_logits": boundary_logits,
            "boundary_prob_crf": boundary_prob_crf,
            "bass_logits": bass_logits,
            "true_bass_logits": true_bass_logits,
            "phys_bass_logits": phys_bass_logits,
            "key_logits": key_logits,
            "low_chroma_logits": low_chroma_logits,
            "full_chroma_logits": full_chroma_logits,
            "sustain_env": sustain_env,
            "fast_chord_env": fast_chord_env,
            "passing_gate": passing_gate,
            "bass_reset_logit": bass_reset_logit,
        }

    def forward(
        self,
        wav: torch.Tensor,
        frame_rms_db: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        emb = self.encode_chunks(wav)
        cqt = self.encode_cqt(wav)
        if frame_rms_db is not None and frame_rms_db.shape[1] != emb.shape[1]:
            seq_len = emb.shape[1]
            if frame_rms_db.shape[1] > seq_len:
                frame_rms_db = frame_rms_db[:, :seq_len]
            else:
                frame_rms_db = F.pad(frame_rms_db, (0, seq_len - frame_rms_db.shape[1]), value=-80.0)
        return self.decode_context(emb, frame_rms_db=frame_rms_db, cqt=cqt)

    def apply_lora(self, lora_cfg) -> None:
        from peft import LoraConfig, get_peft_model

        self._clear_hooks()
        layer_range = getattr(lora_cfg, "layer_range", None)
        lora_kwargs: dict = dict(
            r=lora_cfg.r,
            lora_alpha=lora_cfg.alpha,
            target_modules=lora_cfg.target_modules,
            lora_dropout=lora_cfg.dropout,
            bias="none",
        )
        if layer_range and len(layer_range) == 2:
            lo, hi = int(layer_range[0]), int(layer_range[1])
            lora_kwargs["layers_to_transform"] = list(range(lo, hi + 1))
            lora_kwargs["layers_pattern"] = "layers"

        try:
            peft_config = LoraConfig(**lora_kwargs)
            self.mert = get_peft_model(self.mert, peft_config)
        except Exception:
            lora_kwargs.pop("layers_to_transform", None)
            lora_kwargs.pop("layers_pattern", None)
            peft_config = LoraConfig(**lora_kwargs)
            self.mert = get_peft_model(self.mert, peft_config)

        for name, p in self.mert.named_parameters():
            if "lora_" in name:
                if layer_range and len(layer_range) == 2:
                    m = _re.search(r"layers\.(\d+)\.", name)
                    if m is not None:
                        l_idx = int(m.group(1))
                        p.requires_grad = int(layer_range[0]) <= l_idx <= int(layer_range[1])
                    else:
                        p.requires_grad = True
                else:
                    p.requires_grad = True
        self._register_hooks()


def build_model(cfg: ModelCfg, sample_rate: int = 24000) -> nn.Module:
    arch = getattr(cfg, "arch_version", 4)
    if arch >= 6:
        return ChordModelV6(cfg, sample_rate=sample_rate)
    if arch >= 5:
        return ChordModelV5(cfg, sample_rate=sample_rate)
    return ChordModel(cfg)
