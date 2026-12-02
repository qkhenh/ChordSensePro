from __future__ import annotations

import logging

import numpy as np

from ai.application.ports.audio_ports import AbstractStemRouter, AbstractStemSeparator
from ai.infrastructure.audio.decoder import resample_mono_waveform

log = logging.getLogger(__name__)


def _reflect_indices(length: int, pad: int) -> np.ndarray:
    if length <= 1:
        return np.zeros(length + 2 * pad, dtype=np.int64)
    idx = np.arange(-pad, length + pad, dtype=np.int64)
    period = 2 * (length - 1)
    idx = np.mod(idx, period)
    return np.where(idx >= length, period - idx, idx)


def _hpss_medians_batch(mag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        import torch

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = torch.from_numpy(np.ascontiguousarray(mag, dtype=np.float32)).to(dev)
        if m.ndim == 2:
            m = m.unsqueeze(0)
        b, f_bins, t_frames = m.shape
        t_idx = torch.from_numpy(_reflect_indices(t_frames, 8)).to(dev)
        f_idx = torch.from_numpy(_reflect_indices(f_bins, 8)).to(dev)
        harm = m[:, :, t_idx].unfold(2, 17, 1).median(dim=-1).values
        perc = m[:, f_idx, :].unfold(1, 17, 1).median(dim=-1).values
        return harm.cpu().numpy(), perc.cpu().numpy()
    except Exception:
        from scipy.ndimage import median_filter

        if mag.ndim == 2:
            return median_filter(mag, size=(1, 17)), median_filter(mag, size=(17, 1))
        harm = np.empty_like(mag)
        perc = np.empty_like(mag)
        for i in range(mag.shape[0]):
            harm[i] = median_filter(mag[i], size=(1, 17))
            perc[i] = median_filter(mag[i], size=(17, 1))
        return harm, perc


def _select_loudest_window(mono: np.ndarray, sr: int) -> np.ndarray:
    win_len = min(len(mono), sr * 8)
    if len(mono) <= win_len:
        return mono
    hop_scan = max(1, sr)
    n_blocks = len(mono) // hop_scan
    if n_blocks >= 8:
        trimmed = mono[: n_blocks * hop_scan].reshape(n_blocks, hop_scan)
        block_e = np.mean(trimmed * trimmed, axis=1)
        win_blocks = max(1, win_len // hop_scan)
        if win_blocks <= len(block_e):
            cs = np.concatenate(([0.0], np.cumsum(block_e, dtype=np.float64)))
            best_b = int(np.argmax(cs[win_blocks:] - cs[:-win_blocks]))
            best_pos = best_b * hop_scan
            return mono[best_pos : best_pos + win_len]
    best_pos, best_e = 0, -1.0
    for p in range(0, len(mono) - win_len + 1, hop_scan):
        e = float(np.mean(mono[p : p + win_len] ** 2))
        if e > best_e:
            best_e = e
            best_pos = p
    return mono[best_pos : best_pos + win_len]


def detect_solo_clean_audio(wav_stereo_or_mono: np.ndarray, sr: int) -> bool:
    try:
        from scipy.signal import stft

        mono = wav_stereo_or_mono.mean(axis=0) if wav_stereo_or_mono.ndim > 1 else wav_stereo_or_mono
        mono = mono.astype(np.float32)
        if len(mono) < sr * 2:
            return False

        clip = _select_loudest_window(mono, sr)
        if float(np.max(np.abs(clip))) < 1e-3:
            return True

        freqs, _, zxx = stft(clip, fs=sr, nperseg=2048, noverlap=1536)
        mag = np.abs(zxx)
        harm, perc = _hpss_medians_batch(mag)
        harm_sum = float(harm.sum())
        perc_sum = float(perc.sum())
        perc_mag = perc_sum / float(harm_sum + perc_sum + 1e-8)

        hf_mask = (freqs >= 4500.0) & (freqs <= min(10000.0, sr * 0.48))
        hf_mag = float(mag[hf_mask].sum()) / float(mag.sum() + 1e-8) if hf_mask.any() else 0.0

        return bool(perc_mag < 0.34 and hf_mag < 0.008)
    except Exception as exc:
        log.debug(f"detect_solo_clean_audio fallback ({exc})")
        return False


_DEFAULT_SOLO_DETECTOR = detect_solo_clean_audio


def _classify_windows_batched(raw_24k: np.ndarray, target_sr: int, win_n: int, n_wins: int) -> np.ndarray:
    n_tot = len(raw_24k)
    win_is_solo = np.zeros(n_wins, dtype=bool)

    if detect_solo_clean_audio is not _DEFAULT_SOLO_DETECTOR:
        for wi in range(n_wins):
            s0 = wi * win_n
            s1 = min(n_tot, s0 + win_n)
            seg = raw_24k[s0:s1]
            if len(seg) < target_sr:
                win_is_solo[wi] = win_is_solo[wi - 1] if wi > 0 else True
            else:
                win_is_solo[wi] = detect_solo_clean_audio(seg, target_sr)
        return win_is_solo

    n_full = n_tot // win_n
    if n_full > 0:
        from scipy.signal import stft

        full_wins = raw_24k[: n_full * win_n].reshape(n_full, win_n)
        max_abs = np.max(np.abs(full_wins), axis=1)
        active_idx = np.nonzero(max_abs >= 1e-3)[0]
        win_is_solo[:n_full] = max_abs < 1e-3

        if len(active_idx) > 0:
            sub = full_wins[active_idx]
            win_sub = min(sub.shape[1], target_sr * 8)
            if sub.shape[1] > win_sub:
                sub = np.stack([_select_loudest_window(row, target_sr) for row in sub], axis=0)
            freqs, _, zxx = stft(sub, fs=target_sr, nperseg=2048, noverlap=1536, axis=-1)
            mag = np.abs(zxx)
            harm, perc = _hpss_medians_batch(mag)
            harm_s = harm.sum(axis=(1, 2))
            perc_s = perc.sum(axis=(1, 2))
            perc_mag = perc_s / (harm_s + perc_s + 1e-8)
            hf_mask = (freqs >= 4500.0) & (freqs <= min(10000.0, target_sr * 0.48))
            if hf_mask.any():
                hf_mag = mag[:, hf_mask, :].sum(axis=(1, 2)) / (mag.sum(axis=(1, 2)) + 1e-8)
            else:
                hf_mag = np.zeros(len(active_idx), dtype=np.float32)
            win_is_solo[active_idx] = (perc_mag < 0.34) & (hf_mag < 0.008)

    if n_wins > n_full:
        s0 = n_full * win_n
        seg = raw_24k[s0:n_tot]
        if len(seg) < target_sr:
            win_is_solo[n_full] = win_is_solo[n_full - 1] if n_full > 0 else True
        else:
            win_is_solo[n_full] = detect_solo_clean_audio(seg, target_sr)

    return win_is_solo


def route_audio_stems_dynamic(
    wav_stereo_or_mono: np.ndarray,
    sr: int,
    target_sr: int,
    separator: AbstractStemSeparator | None,
    window_s: float = 4.0,
    xfade_ms: float = 250.0,
    precomputed_stems: np.ndarray | None = None,
) -> np.ndarray:
    mono_raw = wav_stereo_or_mono.mean(axis=0) if wav_stereo_or_mono.ndim > 1 else wav_stereo_or_mono
    mono_raw = mono_raw.astype(np.float32)

    raw_24k = resample_mono_waveform(mono_raw, sr, target_sr)
    if (separator is None and precomputed_stems is None) or len(raw_24k) < target_sr * 2:
        return (np.clip(raw_24k, -1.0, 1.0) * 32767.0).astype(np.int16)

    win_n = max(target_sr * 2, int(round(window_s * target_sr)))
    n_tot = len(raw_24k)
    n_wins = max(1, int(np.ceil(n_tot / float(win_n))))
    win_is_solo = _classify_windows_batched(raw_24k, target_sr, win_n, n_wins)

    if bool(np.all(win_is_solo)):
        log.info("Windowed router: 100% clean solo instrument - bypassing Demucs")
        return (np.clip(raw_24k, -1.0, 1.0) * 32767.0).astype(np.int16)

    demucs_i16 = (
        precomputed_stems
        if precomputed_stems is not None
        else separator.separate_waveform(wav_stereo_or_mono, sr=sr, target_sr=target_sr)
    )
    if not bool(np.any(win_is_solo)):
        return demucs_i16

    demucs_f = demucs_i16.astype(np.float32) / 32768.0
    m_len = min(len(raw_24k), len(demucs_f))
    raw_24k = raw_24k[:m_len]
    demucs_f = demucs_f[:m_len]

    raw_w = np.zeros(m_len, dtype=np.float32)
    for wi in range(n_wins):
        if win_is_solo[wi]:
            s0 = wi * win_n
            s1 = min(m_len, s0 + win_n)
            raw_w[s0:s1] = 1.0

    xf = max(1, int(round(xfade_ms / 1000.0 * target_sr)))
    if xf > 1 and m_len > xf:
        kernel = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.linspace(0.0, 1.0, xf, dtype=np.float32))
        kernel /= max(float(kernel.sum()), 1e-8)
        raw_w = np.convolve(np.pad(raw_w, (xf // 2, xf - 1 - xf // 2), mode="edge"), kernel, mode="valid")[:m_len]

    blended = raw_w * raw_24k + (1.0 - raw_w) * demucs_f
    solo_pct = 100.0 * float(win_is_solo.mean())
    log.info(f"Windowed router: blended {solo_pct:.1f}% solo-raw + {100.0 - solo_pct:.1f}% htdemucs_ft")
    return (np.clip(blended, -1.0, 1.0) * 32767.0).astype(np.int16)


class HPSSStemRouter(AbstractStemRouter):
    def is_solo_clean(self, wav_stereo_or_mono: np.ndarray, sr: int) -> bool:
        return detect_solo_clean_audio(wav_stereo_or_mono, sr)

    def route_dynamic(
        self,
        wav_stereo_or_mono: np.ndarray,
        sr: int,
        target_sr: int,
        separator: AbstractStemSeparator | None,
        window_s: float = 4.0,
        xfade_ms: float = 250.0,
        precomputed_stems: np.ndarray | None = None,
    ) -> np.ndarray:
        return route_audio_stems_dynamic(
            wav_stereo_or_mono=wav_stereo_or_mono,
            sr=sr,
            target_sr=target_sr,
            separator=separator,
            window_s=window_s,
            xfade_ms=xfade_ms,
            precomputed_stems=precomputed_stems,
        )
