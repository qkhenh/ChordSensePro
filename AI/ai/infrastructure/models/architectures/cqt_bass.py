from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ai.domain.music_theory import REL_PITCH_INDEX
from ai.domain.postprocess import MERT_HOP_SAMPLES, MERT_RECEPTIVE_SAMPLES


def _build_cqt_bank_weights(
    sample_rate: int,
    kernel_size: int,
    freqs: np.ndarray,
    q_factors: np.ndarray,
) -> torch.Tensor:
    n_bins = len(freqs)
    kernels_cos = np.zeros((n_bins, 1, kernel_size), dtype=np.float32)
    kernels_sin = np.zeros((n_bins, 1, kernel_size), dtype=np.float32)
    center = (kernel_size - 1) / 2.0
    t_idx = np.arange(kernel_size, dtype=np.float64) - center

    for i, (f_hz, q_val) in enumerate(zip(freqs, q_factors)):
        win_len = int(min(kernel_size, max(256, round(q_val * sample_rate / f_hz))))
        half = win_len / 2.0
        mask = np.abs(t_idx) <= half
        local_n = (t_idx[mask] + half) / max(win_len, 1)
        win = 0.5 - 0.5 * np.cos(2.0 * np.pi * local_n)
        win = win / (np.sum(win) + 1e-8) * 2.0
        phase = 2.0 * np.pi * f_hz * t_idx[mask] / sample_rate
        kernels_cos[i, 0, mask] = (win * np.cos(phase)).astype(np.float32)
        kernels_sin[i, 0, mask] = (win * np.sin(phase)).astype(np.float32)

    weight = np.concatenate([kernels_cos, kernels_sin], axis=0)
    return torch.from_numpy(weight)


class TemporalContextBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 5, groups: int = 16, dropout: float = 0.1):
        super().__init__()
        eff_groups = groups if dim % groups == 0 else 1
        self.conv = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=eff_groups,
        )
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        y = self.conv(x.transpose(1, 2)).transpose(1, 2)
        y = self.proj(self.drop(self.act(y)))
        return self.norm(residual + self.drop(y))


class ChordHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ExtensionHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int, mid: int, out_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, mid),
            nn.ReLU(),
            nn.Linear(mid, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HarmonicCQTFilterbank(nn.Module):
    def __init__(
        self,
        sample_rate: int = 24000,
        hop_length: int = MERT_HOP_SAMPLES,
        receptive_samples: int = MERT_RECEPTIVE_SAMPLES,
        kernel_size: int = 6144,
        n_bins: int = 60,
        q_factor: float = 24.0,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.kernel_size = kernel_size
        self.n_bins = n_bins
        self.pad_left = (kernel_size - receptive_samples) // 2
        self.pad_right = kernel_size - receptive_samples - self.pad_left

        midi = np.arange(24, 24 + n_bins, dtype=np.float64)
        freqs = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
        q_factors = np.full(n_bins, q_factor, dtype=np.float64)
        self.register_buffer("weight", _build_cqt_bank_weights(sample_rate, kernel_size, freqs, q_factors), persistent=False)
        self._log_norm = float(np.log1p(15.0))

    def forward(self, wav_chunk: torch.Tensor) -> torch.Tensor:
        x = F.pad(wav_chunk.float().unsqueeze(1), (self.pad_left, self.pad_right))
        spec = F.conv1d(x, self.weight, stride=self.hop_length)
        real = spec[:, : self.n_bins, :]
        imag = spec[:, self.n_bins :, :]
        mag = torch.sqrt(real * real + imag * imag + 1e-12).transpose(1, 2)
        ref = mag.amax(dim=-1, keepdim=True).clamp(min=2e-3)
        cqt_log = torch.log1p((mag / ref) * 15.0) / self._log_norm
        return cqt_log.clamp(0.0, 1.0)


class BassPedalHoldLayer(nn.Module):
    def __init__(self, block_frames: int = 8, n_taps: int = 16, tau_frames: float = 86.0):
        super().__init__()
        self.block_frames = block_frames
        self.n_taps = n_taps
        self.decays = tuple(float(np.exp(-(block_frames * i) / float(tau_frames))) for i in range(n_taps))

    def forward(self, phys_bass_logits: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(phys_bass_logits.float())
        x = prob.transpose(1, 2)
        p_blk = F.max_pool1d(F.pad(x, (self.block_frames - 1, 0)), kernel_size=self.block_frames, stride=1)
        taps = [x]
        for i in range(1, self.n_taps):
            shift = self.block_frames * i
            shifted = F.pad(p_blk, (shift, 0))[:, :, :-shift] * self.decays[i]
            taps.append(shifted)
        hold = torch.stack(taps, dim=0).amax(dim=0).transpose(1, 2)
        return hold.clamp(0.0, 1.0).to(phys_bass_logits.dtype)


class OctavePitchBassModule(nn.Module):
    def __init__(self, n_octaves: int = 5, cqt_ctx_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.n_octaves = n_octaves
        in_per_pc = n_octaves * 12 + n_octaves
        self.phys_mlp = nn.Sequential(
            nn.Linear(in_per_pc, 64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.cqt_proj = nn.Sequential(
            nn.Linear(n_octaves * 12 + 12 + 12, cqt_ctx_dim),
            nn.GELU(),
            nn.LayerNorm(cqt_ctx_dim),
        )
        self.register_buffer("rel_idx", torch.tensor(REL_PITCH_INDEX, dtype=torch.long), persistent=False)

    def forward(
        self, cqt: torch.Tensor, hold_layer: BassPedalHoldLayer
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = cqt.shape
        cqt_f = cqt.float()
        flux = F.pad(F.relu(cqt_f[:, 1:, :] - cqt_f[:, :-1, :]), (0, 0, 1, 0))

        cqt_5x12 = cqt_f.reshape(bsz, seq_len, self.n_octaves, 12)
        flux_5x12 = flux.reshape(bsz, seq_len, self.n_octaves, 12)

        rel_cqt = cqt_5x12[:, :, :, self.rel_idx].permute(0, 1, 3, 2, 4).reshape(bsz, seq_len, 12, self.n_octaves * 12)
        flux_f0 = flux_5x12.permute(0, 1, 3, 2)

        phys_in = torch.cat([rel_cqt, flux_f0], dim=-1).to(cqt.dtype)
        phys_bass_logits = self.phys_mlp(phys_in).squeeze(-1)
        phys_bass_prob = torch.sigmoid(phys_bass_logits.float()).to(cqt.dtype)
        bass_hold = hold_layer(phys_bass_logits)

        cqt_ctx = self.cqt_proj(torch.cat([cqt, phys_bass_prob, bass_hold], dim=-1))
        return phys_bass_logits, phys_bass_prob, bass_hold, cqt_ctx


class HarmonicCQTFilterbankV6(nn.Module):
    def __init__(
        self,
        sample_rate: int = 24000,
        hop_length: int = MERT_HOP_SAMPLES,
        receptive_samples: int = MERT_RECEPTIVE_SAMPLES,
        kernel_size: int = 6144,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.kernel_size = kernel_size
        self.n_bins = 96
        self.pad_left = (kernel_size - receptive_samples) // 2
        self.pad_right = kernel_size - receptive_samples - self.pad_left

        midi_low = 24.0 + 0.5 * np.arange(72, dtype=np.float64)
        midi_high = 60.0 + np.arange(24, dtype=np.float64)
        midi = np.concatenate([midi_low, midi_high], axis=0)
        q_factors = np.concatenate([np.full(72, 32.0), np.full(24, 24.0)], axis=0)
        freqs = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
        self.register_buffer("weight", _build_cqt_bank_weights(sample_rate, kernel_size, freqs, q_factors), persistent=False)
        self._log_norm = float(np.log1p(15.0))

    def forward(self, wav_chunk: torch.Tensor) -> torch.Tensor:
        x = F.pad(wav_chunk.float().unsqueeze(1), (self.pad_left, self.pad_right))
        spec = F.conv1d(x, self.weight, stride=self.hop_length)
        real = spec[:, : self.n_bins, :]
        imag = spec[:, self.n_bins :, :]
        mag = torch.sqrt(real * real + imag * imag + 1e-12).transpose(1, 2)
        ref = mag.amax(dim=-1, keepdim=True).clamp(min=2e-3)
        cqt_log = torch.log1p((mag / ref) * 15.0) / self._log_norm
        return cqt_log.clamp(0.0, 1.0)


class BassPedalHoldLayerV6(nn.Module):
    def __init__(self, block_frames: int = 12, n_taps: int = 25, tau_frames: float = 195.0):
        super().__init__()
        self.block_frames = block_frames
        self.n_taps = n_taps
        self.decays = tuple(float(np.exp(-(block_frames * i) / float(tau_frames))) for i in range(n_taps))

    def forward(
        self,
        phys_bass_logits: torch.Tensor,
        bass_reset_prob: torch.Tensor | None = None,
    ) -> torch.Tensor:
        prob = torch.sigmoid(phys_bass_logits.float())
        x = prob.transpose(1, 2)
        p_blk = F.max_pool1d(F.pad(x, (self.block_frames - 1, 0)), kernel_size=self.block_frames, stride=1)

        r_blk: torch.Tensor | None = None
        if bass_reset_prob is not None:
            r = bass_reset_prob.float().clamp(0.0, 1.0).transpose(1, 2)
            r_blk = F.max_pool1d(F.pad(r, (self.block_frames - 1, 0)), kernel_size=self.block_frames, stride=1)

        taps = [x]
        running_reset = r_blk
        for i in range(1, self.n_taps):
            shift = self.block_frames * i
            shifted = F.pad(p_blk, (shift, 0))[:, :, :-shift] * self.decays[i]
            if r_blk is not None and running_reset is not None:
                if i > 1:
                    prev_shift = self.block_frames * (i - 1)
                    r_shifted = F.pad(r_blk, (prev_shift, 0))[:, :, :-prev_shift]
                    running_reset = torch.maximum(running_reset, r_shifted)
                shifted = shifted * (1.0 - 0.92 * running_reset)
            taps.append(shifted)

        hold = torch.stack(taps, dim=0).amax(dim=0).transpose(1, 2)
        return hold.clamp(0.0, 1.0).to(phys_bass_logits.dtype)


class OctavePitchBassModuleV6(nn.Module):
    def __init__(self, cqt_ctx_dim: int = 64, dropout: float = 0.15):
        super().__init__()
        in_per_pc = 60 + 60 + 5
        self.phys_mlp = nn.Sequential(
            nn.Linear(in_per_pc, 80),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(80, 1),
        )
        self.bass_reset_mlp = nn.Sequential(
            nn.Linear(48, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.constant_(self.bass_reset_mlp[-1].bias, -2.2)

        self.cqt_proj = nn.Sequential(
            nn.Linear(96 + 12 + 12 + 1, cqt_ctx_dim),
            nn.GELU(),
            nn.LayerNorm(cqt_ctx_dim),
        )
        self.register_buffer("rel_idx", torch.tensor(REL_PITCH_INDEX, dtype=torch.long), persistent=False)
        inv_norm = 1.0 / torch.arange(1, 61, dtype=torch.float32).clamp(min=1.0)
        self.register_buffer("eb_norm", inv_norm, persistent=False)

    def forward(
        self, cqt96: torch.Tensor, hold_layer: BassPedalHoldLayerV6
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = cqt96.shape
        c96 = cqt96.float()

        low_36 = c96[:, :, :72].reshape(bsz, seq_len, 36, 2).amax(dim=-1)
        c60 = torch.cat([low_36, c96[:, :, 72:]], dim=-1)

        e_below = ((torch.cumsum(c60, dim=-1) - c60) * self.eb_norm.view(1, 1, 60) * 3.0).clamp(0.0, 1.0)

        prev_c60 = F.pad(c60[:, :-1, :], (0, 0, 1, 0))
        raw_flux = F.relu(c60 - prev_c60)
        ov_oct = F.pad(prev_c60[:, :, :-12], (12, 0))
        ov_5th = F.pad(prev_c60[:, :, :-19], (19, 0))
        harm_flux = F.relu(raw_flux - 0.55 * ov_oct - 0.35 * ov_5th)

        chord_reg_flux = harm_flux[:, :, 12:44]
        harm_onset_count = torch.sigmoid(14.0 * (chord_reg_flux - 0.14)).sum(dim=-1, keepdim=True)

        floor_flux = harm_flux[:, :, :48] * (1.0 - e_below[:, :, :48]).clamp(0.0, 1.0)
        bass_reset_logit = self.bass_reset_mlp(floor_flux)
        phys_reset_peak = floor_flux.amax(dim=-1, keepdim=True)
        bass_reset_prob = torch.sigmoid(bass_reset_logit + 4.0 * F.relu(phys_reset_peak - 0.22))

        cqt_5x12 = c60.reshape(bsz, seq_len, 5, 12)
        eb_5x12 = e_below.reshape(bsz, seq_len, 5, 12)
        flux_5x12 = harm_flux.reshape(bsz, seq_len, 5, 12)

        rel_cqt = cqt_5x12[:, :, :, self.rel_idx].permute(0, 1, 3, 2, 4).reshape(bsz, seq_len, 12, 60)
        rel_eb = eb_5x12[:, :, :, self.rel_idx].permute(0, 1, 3, 2, 4).reshape(bsz, seq_len, 12, 60)
        flux_f0 = flux_5x12.permute(0, 1, 3, 2)

        phys_in = torch.cat([rel_cqt, rel_eb, flux_f0], dim=-1).to(cqt96.dtype)
        phys_bass_logits = self.phys_mlp(phys_in).squeeze(-1)
        phys_bass_prob = torch.sigmoid(phys_bass_logits.float()).to(cqt96.dtype)
        bass_hold = hold_layer(phys_bass_logits, bass_reset_prob=bass_reset_prob)

        cqt_ctx = self.cqt_proj(
            torch.cat([cqt96, phys_bass_prob, bass_hold, bass_reset_prob.to(cqt96.dtype)], dim=-1)
        )
        return (
            phys_bass_logits,
            phys_bass_prob,
            bass_hold,
            bass_reset_logit.to(cqt96.dtype),
            harm_onset_count.to(cqt96.dtype),
            cqt_ctx,
        )
