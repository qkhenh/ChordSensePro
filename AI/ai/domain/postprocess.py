from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from ai.config import (
    AUTO_KEY_SPELLING,
    BASS_SWITCH_PENALTY,
    CONFIDENCE_THRESHOLD,
    EXT_SWITCH_PENALTY,
    MIN_DURATION_MS,
    MIN_EXT_DURATION_MS,
    RARE_EXT_THRESHOLD,
    RMS_THRESHOLD_DB,
    SLASH_BASS_THRESHOLD,
)
from ai.domain.music_theory.harmonics import (
    FLAT_KEY_IDS,
    resolve_jazz_chord_theory,
    resolve_power_chord_quality_by_key,
)
from ai.domain.music_theory.v6_taxonomy import assemble_v6_chord_name
from ai.domain.music_theory.vocabulary import (
    DEPRECATED_TYPE_MASK,
    N_SKELETONS,
    N_SKELETONS_V6,
    REL_PITCH_INDEX,
    SKEL14_BASE_QE,
    SKEL_BASE_TYPE,
    SKEL_TYPE_MASK,
    TYPE_TENSION_REL_MASK,
    TYPE_TO_QE,
    ULTRA_RARE_EXT_IDS,
    canonical_bass_id,
    canonicalize_chord_tuple,
    chord_name,
    weighted_chord_conf,
)
from ai.domain.viterbi import (
    _viterbi_root_quality,
    _viterbi_sticky_1d,
    viterbi_crf_numpy,
    viterbi_dynamic_crf_numpy,
)

MERT_CONV_KERNELS: tuple[int, ...] = (10, 3, 3, 3, 3, 2, 2)
MERT_CONV_STRIDES: tuple[int, ...] = (5, 2, 2, 2, 2, 2, 2)
MERT_HOP_SAMPLES: int = 320
MERT_RECEPTIVE_SAMPLES: int = 400
NORM_STD_FLOOR: float = 1.8e-3

_KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)
_FLAT_MAJOR_ROOTS = {5, 10, 3, 8, 1}
_FLAT_MINOR_ROOTS = {2, 7, 0, 5, 10}
_QUALITY_INTERVALS: dict[int, tuple[int, ...]] = {
    0: (0, 4, 7),
    1: (0, 3, 7),
    2: (0, 4, 7),
    3: (0, 3, 6),
    4: (0, 2, 7),
    5: (0, 5, 7),
}


def mert_output_length(
    input_length: int,
    conv_kernels: tuple[int, ...] = MERT_CONV_KERNELS,
    conv_strides: tuple[int, ...] = MERT_CONV_STRIDES,
) -> int:
    length = int(input_length)
    for k, s in zip(conv_kernels, conv_strides):
        length = (length - k) // s + 1
    return max(0, length)


def mert_frame_times_ms(
    crop_start_ms: float,
    n_frames: int,
    sr: int = 24000,
) -> np.ndarray:
    center_samples = np.arange(n_frames, dtype=np.float64) * MERT_HOP_SAMPLES + (MERT_RECEPTIVE_SAMPLES / 2.0)
    return crop_start_ms + center_samples * (1000.0 / float(sr))


def mert_chunked_frame_times_ms(
    crop_start_ms: float,
    n_chunks: int,
    chunk_samples: int,
    sr: int = 24000,
) -> np.ndarray:
    frames_per_chunk = mert_output_length(chunk_samples)
    chunk_ms = chunk_samples * (1000.0 / float(sr))
    parts = [
        mert_frame_times_ms(crop_start_ms + k * chunk_ms, frames_per_chunk, sr=sr)
        for k in range(n_chunks)
    ]
    return np.concatenate(parts, axis=0) if parts else np.empty(0, dtype=np.float64)


def compute_chunked_frame_rms_db(
    wav_float: np.ndarray,
    n_chunks: int,
    chunk_samples: int,
) -> np.ndarray:
    frames_per_chunk = mert_output_length(chunk_samples)
    out = np.full(n_chunks * frames_per_chunk, -80.0, dtype=np.float32)
    for k in range(n_chunks):
        seg = wav_float[k * chunk_samples: (k + 1) * chunk_samples]
        needed = frames_per_chunk * MERT_HOP_SAMPLES
        if len(seg) < needed:
            seg = np.pad(seg, (0, needed - len(seg)))
        frames = seg[:needed].reshape(frames_per_chunk, MERT_HOP_SAMPLES).astype(np.float32)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        rms_smooth = np.convolve(
            np.pad(rms, (1, 1), mode="edge"),
            np.array([0.25, 0.5, 0.25], dtype=np.float32),
            mode="valid",
        )
        out[k * frames_per_chunk: (k + 1) * frames_per_chunk] = 20.0 * np.log10(np.maximum(rms_smooth, 1e-6))
    return out


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def _rms_gate(crop: np.ndarray, threshold_db: float) -> bool:
    rms = float(np.sqrt(np.mean(crop.astype(np.float32) ** 2) + 1e-10))
    rms_db = 20 * np.log10(rms / 32768.0 + 1e-10)
    return rms_db >= threshold_db


def _normalize(wav: np.ndarray) -> np.ndarray:
    wav_f = wav.astype(np.float32) / 32768.0
    denom = max(float(wav_f.std()), NORM_STD_FLOOR)
    return ((wav_f - float(wav_f.mean())) / denom).astype(np.float32)


def normalize_batch(crops: np.ndarray) -> np.ndarray:
    wav_b = crops.astype(np.float32) / 32768.0
    means = wav_b.mean(axis=1, keepdims=True)
    stds = np.maximum(wav_b.std(axis=1, keepdims=True), np.float32(NORM_STD_FLOOR))
    return ((wav_b - means) / stds).astype(np.float32)


def compute_waveform_peaks(samples_f32_or_i16: np.ndarray, n_peaks: int = 1000) -> list[float]:
    arr = np.asarray(samples_f32_or_i16)
    if arr.ndim > 1:
        arr = arr[0] if arr.shape[0] <= 2 else arr[:, 0]
    if arr.dtype == np.int16:
        arr = arr.astype(np.float32) / 32768.0
    else:
        arr = arr.astype(np.float32)
    total = len(arr)
    if total == 0 or n_peaks <= 0:
        return [0.0] * max(0, n_peaks)
    bucket = max(1, total // n_peaks)
    n_full = min(n_peaks, total // bucket)
    peaks = np.zeros(n_peaks, dtype=np.float32)
    if n_full > 0:
        abs_full = np.abs(arr[: n_full * bucket]).reshape(n_full, bucket)
        peaks[:n_full] = abs_full.max(axis=1)
    for i in range(n_full, n_peaks):
        start = i * bucket
        if start >= total:
            break
        peaks[i] = float(np.max(np.abs(arr[start:])))
    return peaks.tolist()


def _compute_song_frame_rms_db(audio_int16: np.ndarray, n_frames: int) -> np.ndarray:
    if n_frames <= 0:
        return np.empty(0, dtype=np.float32)
    needed = n_frames * MERT_HOP_SAMPLES
    wav = audio_int16[:needed].astype(np.float32) / 32768.0
    if len(wav) < needed:
        wav = np.pad(wav, (0, needed - len(wav)))
    frames = wav.reshape(n_frames, MERT_HOP_SAMPLES)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    rms_s = np.convolve(np.pad(rms, (1, 1), mode="edge"), np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="valid")
    return 20.0 * np.log10(np.maximum(rms_s, 1e-6))


def _compute_decay_lock_scale(
    rms_db_crf: np.ndarray,
    sustain_crf: np.ndarray | None = None,
) -> np.ndarray:
    n = len(rms_db_crf)
    if n <= 2:
        return np.ones(n, dtype=np.float32)
    scale = np.ones(n, dtype=np.float32)
    peak_db = float(rms_db_crf[0])
    for t in range(1, n):
        cur = float(rms_db_crf[t])
        diff = cur - float(rms_db_crf[t - 1])
        chroma_flux = 0.0
        if sustain_crf is not None and t < len(sustain_crf):
            prev_idx = max(0, t - 2)
            chroma_flux = float(np.linalg.norm(np.maximum(0.0, sustain_crf[t] - sustain_crf[prev_idx])))
        if diff > 1.8 or chroma_flux > 0.34:
            peak_db = cur
            scale[t] = 1.0
        else:
            peak_db = max(peak_db, cur)
            drop_db = peak_db - cur
            if diff <= 0.3 and drop_db >= 6.0:
                scale[t] = min(2.5, 1.0 + (drop_db - 6.0) / 9.0)
    return scale


def _calibrate_v5_crf_and_bass(
    crf_em: np.ndarray,
    bass_logits: np.ndarray,
    sustain_env: np.ndarray,
    tb_logits: np.ndarray | None,
    stride: int,
    key_logits: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_crf = len(crf_em)
    total_frames = len(sustain_env)
    em_adj = crf_em.copy()
    b_adj = bass_logits.copy()

    sustain_crf = np.array(
        [
            sustain_env[i * stride: min(total_frames, (i + 1) * stride)].mean(axis=0)
            for i in range(n_crf)
        ],
        dtype=np.float32,
    )

    if tb_logits is not None and len(tb_logits) == total_frames:
        tb_prob_f = _softmax(tb_logits, axis=-1)
        tb_crf = np.array(
            [
                tb_prob_f[i * stride: min(total_frames, (i + 1) * stride)].mean(axis=0)
                for i in range(n_crf)
            ],
            dtype=np.float32,
        )
    else:
        tb_crf = None

    raw_prob_crf = _softmax(crf_em, axis=-1)

    for r in range(12):
        base = 1 + r * N_SKELETONS
        s_b3 = sustain_crf[:, (r + 3) % 12]
        s_3 = sustain_crf[:, (r + 4) % 12]
        s_4 = sustain_crf[:, (r + 5) % 12]
        s_b5 = sustain_crf[:, (r + 6) % 12]
        s_9 = sustain_crf[:, (r + 2) % 12]
        s_13 = sustain_crf[:, (r + 9) % 12]
        s_b7 = sustain_crf[:, (r + 10) % 12]
        s_maj7 = sustain_crf[:, (r + 11) % 12]

        m_min_only = (raw_prob_crf[:, base + 2] >= 0.08) & (s_b3 >= 0.48) & (s_3 < 0.15) & (s_b5 < 0.35)
        if m_min_only.any():
            em_adj[m_min_only, base + 2] -= 2.10
            em_adj[m_min_only, base + 4] += 0.65
            m_min7 = m_min_only & (s_b7 >= 0.35)
            em_adj[m_min7, base + 5] += 1.95

        m_dom_over_maj7 = (s_maj7 < 0.12) & (s_3 >= 0.48) & (s_9 >= 0.48) & (s_13 >= 0.48)
        if m_dom_over_maj7.any():
            em_adj[m_dom_over_maj7, base + 1] -= 1.20
            em_adj[m_dom_over_maj7, base + 2] += 1.15

        m_sus4 = (s_4 >= 0.55) & (s_3 < 0.18) & (s_b3 < 0.22) & (s_b7 >= 0.38)
        if m_sus4.any():
            em_adj[m_sus4, base + 11] += 0.85
            em_adj[m_sus4, base + 2] -= 0.65

        m_no_b7 = (s_b7 < 0.16) & (s_3 >= 0.45) & (s_9 < 0.42)
        if m_no_b7.any():
            em_adj[m_no_b7, base + 2] -= 0.65

    if key_logits is not None and len(key_logits) == total_frames:
        kp_f = _softmax(key_logits, axis=-1)
        global_kp = kp_f.mean(axis=0)
        for i_c in range(n_crf):
            loc_kp = kp_f[i_c * stride: min(total_frames, (i_c + 1) * stride)].mean(axis=0)
            k_id = int((0.55 * loc_kp + 0.45 * global_kp).argmax())
            for r in range(12):
                s_b3_i = float(sustain_crf[i_c, (r + 3) % 12])
                s_3_i = float(sustain_crf[i_c, (r + 4) % 12])
                s_5_i = float(sustain_crf[i_c, (r + 7) % 12])
                if s_3_i < 0.18 and s_b3_i < 0.18 and abs(s_3_i - s_b3_i) < 0.10 and s_5_i >= 0.30:
                    q_pref = resolve_power_chord_quality_by_key(r, k_id, default_qual=-1)
                    base_r = 1 + r * N_SKELETONS
                    if q_pref == 0:
                        em_adj[i_c, base_r + 0] += 0.55
                        em_adj[i_c, base_r + 4] -= 0.45
                    elif q_pref == 1:
                        em_adj[i_c, base_r + 4] += 0.55
                        em_adj[i_c, base_r + 0] -= 0.45

    if tb_crf is not None:
        for y in range(12):
            bass_strong = tb_crf[:, y] >= 0.62

            x = (y + 8) % 12
            s_x = sustain_crf[:, x]
            s_x5 = sustain_crf[:, (y + 3) % 12]
            s_y5 = sustain_crf[:, (y + 7) % 12]
            s_yb7 = sustain_crf[:, (y + 10) % 12]
            m_inv1 = (
                bass_strong
                & (raw_prob_crf[:, 1 + x * N_SKELETONS + 0] >= 0.04)
                & (s_x >= 0.52)
                & (s_x5 >= 0.52)
                & (s_x > s_y5 + 0.15)
                & (s_yb7 < 0.30)
            )
            if m_inv1.any():
                em_adj[m_inv1, 1 + x * N_SKELETONS + 0] += 1.25
                em_adj[m_inv1, 1 + y * N_SKELETONS + 4] -= 0.75
                em_adj[m_inv1, 1 + y * N_SKELETONS + 5] -= 0.80
                f_mask = np.repeat(m_inv1, stride)[:total_frames]
                b_adj[f_mask, y] += 1.60

            x2 = (y + 2) % 12
            m_inv3 = (
                (tb_crf[:, y] >= 0.58)
                & (sustain_crf[:, x2] >= 0.58)
                & (sustain_crf[:, (y + 6) % 12] >= 0.48)
                & (sustain_crf[:, (y + 9) % 12] >= 0.48)
                & (sustain_crf[:, (y + 7) % 12] < 0.25)
            )
            if m_inv3.any():
                em_adj[m_inv3, 1 + x2 * N_SKELETONS + 0] += 1.55
                em_adj[m_inv3, 1 + y * N_SKELETONS + 1] -= 1.20
                f_mask3 = np.repeat(m_inv3, stride)[:total_frames]
                b_adj[f_mask3, y] += 1.65

            rel_min = (y + 9) % 12
            m_dom13 = (
                (tb_crf[:, y] >= 0.65)
                & (sustain_crf[:, (y + 4) % 12] >= 0.52)
                & (sustain_crf[:, rel_min] >= 0.55)
                & ((sustain_crf[:, (y + 10) % 12] >= 0.32) | (sustain_crf[:, (y + 2) % 12] >= 0.52))
            )
            if m_dom13.any():
                em_adj[m_dom13, 1 + y * N_SKELETONS + 2] += 1.20
                em_adj[m_dom13, 1 + rel_min * N_SKELETONS + 4] -= 0.80
                em_adj[m_dom13, 1 + rel_min * N_SKELETONS + 5] -= 0.80

    return em_adj, b_adj, sustain_crf


def _triangle_weights(n: int) -> np.ndarray:
    if n <= 1:
        return np.ones(max(1, n), dtype=np.float32)
    mid = (n - 1) / 2.0
    w = 1.0 - np.abs(np.arange(n, dtype=np.float32) - mid) / (mid + 1.0)
    return np.maximum(w, 0.1)


def _smooth_prob_sequence(prob: np.ndarray, kernel_frames: int = 7) -> np.ndarray:
    n = len(prob)
    if n <= 2 or kernel_frames <= 1:
        return prob.copy()
    k = min(kernel_frames, n if n % 2 == 1 else max(1, n - 1))
    if k <= 1:
        return prob.copy()
    half = k // 2
    kernel = half + 1 - np.abs(np.arange(k, dtype=np.float32) - half)
    kernel /= kernel.sum()
    padded = np.pad(prob, ((half, half), (0, 0)), mode="edge")
    out = np.empty_like(prob, dtype=np.float32)
    for c in range(prob.shape[1]):
        out[:, c] = np.convolve(padded[:, c], kernel, mode="valid")
    s = out.sum(axis=-1, keepdims=True)
    return np.where(s > 0, out / np.maximum(s, 1e-12), prob)


def _compute_onset_weights(audio: np.ndarray, n_frames: int) -> np.ndarray:
    if n_frames <= 0 or len(audio) == 0:
        return np.ones(max(1, n_frames), dtype=np.float32)
    hop = MERT_HOP_SAMPLES
    needed = n_frames * hop
    wav = audio[:needed].astype(np.float32) / 32768.0
    if len(wav) < needed:
        wav = np.pad(wav, (0, needed - len(wav)))
    frames = wav.reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
    flux = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    p90 = float(np.percentile(flux, 90)) if len(flux) > 4 else float(flux.max())
    norm_flux = np.clip(flux / max(p90, 1e-5), 0.0, 1.5)
    attack_env = np.zeros(n_frames, dtype=np.float32)
    cur = 0.0
    decay = 0.88
    for i in range(n_frames):
        cur = max(float(norm_flux[i]), cur * decay)
        attack_env[i] = cur
    return 1.0 + attack_env


def decode_musical_sequence(
    root_prob: np.ndarray,
    qual_prob: np.ndarray,
    ext_prob: np.ndarray,
    bass_prob: np.ndarray,
    combo_mask: np.ndarray | None = None,
    onset_weights: np.ndarray | None = None,
    frame_ms: float = 13.333,
    min_ext_duration_ms: float = MIN_EXT_DURATION_MS,
    slash_bass_threshold: float = SLASH_BASS_THRESHOLD,
    rare_ext_threshold: float = RARE_EXT_THRESHOLD,
    root_switch_penalty: float = 5.5,
    qual_switch_penalty: float = 3.5,
    bass_switch_penalty: float = BASS_SWITCH_PENALTY,
    ext_switch_penalty: float = EXT_SWITCH_PENALTY,
) -> np.ndarray:
    n = len(root_prob)
    if n == 0:
        return np.zeros((0, 5), dtype=np.float32)

    rp_s = _smooth_prob_sequence(root_prob, kernel_frames=7)
    qp_s = _smooth_prob_sequence(qual_prob, kernel_frames=7)
    ep_s = _smooth_prob_sequence(ext_prob, kernel_frames=7)
    bp_s = _smooth_prob_sequence(bass_prob, kernel_frames=7)

    ow = onset_weights if (onset_weights is not None and len(onset_weights) == n) else np.ones(n, dtype=np.float32)
    hop_scale = 13.333 / max(frame_ms, 1.0)

    root_ids, qual_ids = _viterbi_root_quality(
        rp_s,
        qp_s,
        root_switch_penalty=root_switch_penalty * hop_scale,
        qual_switch_penalty=qual_switch_penalty * hop_scale,
    )

    bass_ids = np.full(n, 12, dtype=np.int64)
    ext_ids = np.zeros(n, dtype=np.int64)
    ext_confs = np.zeros(n, dtype=np.float32)

    min_ext_frames = max(1, int(round(min_ext_duration_ms / max(frame_ms, 1.0))))

    span_start = 0
    while span_start < n:
        r_cur = int(root_ids[span_start])
        q_cur = int(qual_ids[span_start])
        span_end = span_start + 1
        while span_end < n and root_ids[span_end] == r_cur and qual_ids[span_end] == q_cur:
            span_end += 1

        bp_seg = bp_s[span_start:span_end].copy()
        if bp_seg.shape[-1] >= 13:
            bp_seg[:, 12] += bp_seg[:, r_cur]
            bp_seg[:, r_cur] = 0.0
            s_sum = bp_seg.sum(axis=-1, keepdims=True)
            bp_seg = np.where(s_sum > 0, bp_seg / np.maximum(s_sum, 1e-12), bp_seg)

            log_bp = np.log(np.clip(bp_seg, 1e-7, 1.0))
            slash_max = bp_seg[:, :12].max(axis=-1)
            weak_slash = slash_max < slash_bass_threshold
            log_bp[weak_slash, 12] += 0.75
            b_path = _viterbi_sticky_1d(log_bp, bass_switch_penalty * hop_scale)

            b_pos = 0
            seg_len = span_end - span_start
            while b_pos < seg_len:
                b_val = int(b_path[b_pos])
                b_end = b_pos + 1
                while b_end < seg_len and b_path[b_end] == b_val:
                    b_end += 1
                if b_val < 12:
                    mean_slash_p = float(bp_seg[b_pos:b_end, b_val].mean())
                    mean_rq_p = 0.5 * float(
                        rp_s[span_start + b_pos: span_start + b_end, r_cur].mean()
                        + qp_s[span_start + b_pos: span_start + b_end, q_cur].mean()
                    )
                    if mean_slash_p < slash_bass_threshold or mean_rq_p < 0.45:
                        b_path[b_pos:b_end] = 12
                b_pos = b_end
            bass_ids[span_start:span_end] = b_path

        span_start = span_end

    span_start = 0
    while span_start < n:
        r_cur = int(root_ids[span_start])
        q_cur = int(qual_ids[span_start])
        b_cur = int(bass_ids[span_start])
        span_end = span_start + 1
        while (
            span_end < n
            and root_ids[span_end] == r_cur
            and qual_ids[span_end] == q_cur
            and bass_ids[span_end] == b_cur
        ):
            span_end += 1

        ep_seg = ep_s[span_start:span_end].copy()
        ow_seg = ow[span_start:span_end]
        if combo_mask is not None:
            valid_e = combo_mask[q_cur]
            ep_seg[:, ~valid_e] = 0.0
            s_e = ep_seg.sum(axis=-1, keepdims=True)
            ep_seg = np.where(s_e > 0, ep_seg / np.maximum(s_e, 1e-12), ep_seg)

        w_sum = max(float(ow_seg.sum()), 1e-8)
        mean_ep = (ep_seg * ow_seg[:, None]).sum(axis=0) / w_sum

        gated = ep_seg.copy()
        for u_id in ULTRA_RARE_EXT_IDS:
            if u_id < gated.shape[1] and mean_ep[u_id] < rare_ext_threshold:
                gated[:, u_id] = 0.0
        row_sums = gated.sum(axis=-1, keepdims=True)
        if np.all(row_sums > 1e-8):
            ep_seg = gated / row_sums
            mean_ep = (ep_seg * ow_seg[:, None]).sum(axis=0) / w_sum

        dom_ext = int(mean_ep.argmax())
        seg_len = span_end - span_start
        if seg_len < 2 * min_ext_frames:
            e_path = np.full(seg_len, dom_ext, dtype=np.int64)
        else:
            log_ep = np.log(np.clip(ep_seg, 1e-7, 1.0))
            e_path = _viterbi_sticky_1d(log_ep, ext_switch_penalty * hop_scale)
            changed = True
            while changed:
                changed = False
                runs: list[list[int]] = []
                p = 0
                while p < seg_len:
                    q_end = p + 1
                    while q_end < seg_len and e_path[q_end] == e_path[p]:
                        q_end += 1
                    runs.append([p, q_end, int(e_path[p])])
                    p = q_end
                if len(runs) <= 1:
                    break
                shortest_i = min(range(len(runs)), key=lambda idx_r: runs[idx_r][1] - runs[idx_r][0])
                sh_s, sh_e, _ = runs[shortest_i]
                if (sh_e - sh_s) < min_ext_frames:
                    if shortest_i == 0:
                        rep_ext = runs[1][2]
                    elif shortest_i == len(runs) - 1:
                        rep_ext = runs[-2][2]
                    else:
                        left_len = runs[shortest_i - 1][1] - runs[shortest_i - 1][0]
                        right_len = runs[shortest_i + 1][1] - runs[shortest_i + 1][0]
                        rep_ext = runs[shortest_i - 1][2] if left_len >= right_len else runs[shortest_i + 1][2]
                    e_path[sh_s:sh_e] = rep_ext
                    changed = True

        ext_ids[span_start:span_end] = e_path
        ext_confs[span_start:span_end] = ep_seg[np.arange(seg_len), e_path]
        span_start = span_end

    idx_all = np.arange(n)
    root_confs = rp_s[idx_all, root_ids]
    qual_confs = qp_s[idx_all, qual_ids]
    avg_confs = weighted_chord_conf(root_confs, qual_confs, ext_confs)

    for t in range(n):
        r_c, q_c, e_c, b_c = canonicalize_chord_tuple(
            int(root_ids[t]), int(qual_ids[t]), int(ext_ids[t]), int(bass_ids[t])
        )
        root_ids[t], qual_ids[t], ext_ids[t], bass_ids[t] = r_c, q_c, e_c, b_c

    return np.column_stack([root_ids, qual_ids, ext_ids, bass_ids, avg_confs])


def detect_prefer_flats(segments: list[dict[str, Any]]) -> bool:
    pc_hist = np.zeros(12, dtype=np.float64)
    for seg in segments:
        r = int(seg.get("root_id", -1))
        q = int(seg.get("quality_id", -1))
        if r < 0 or r >= 12 or seg.get("silent", False):
            continue
        dur = max(0.0, float(seg["end_ms"]) - float(seg["start_ms"]))
        w = dur * max(float(seg.get("confidence", 0.5)), 0.1)
        pc_hist[r] += 1.5 * w
        for iv in _QUALITY_INTERVALS.get(q, (0, 4, 7)):
            pc_hist[(r + iv) % 12] += w

    if pc_hist.sum() <= 1e-6:
        return False

    best_score = -1e18
    best_is_flat = False
    for tonic in range(12):
        rot = np.roll(pc_hist, -tonic)
        maj_score = float(np.dot(rot, _KK_MAJOR))
        if maj_score > best_score:
            best_score = maj_score
            best_is_flat = tonic in _FLAT_MAJOR_ROOTS
        min_score = float(np.dot(rot, _KK_MINOR))
        if min_score > best_score:
            best_score = min_score
            best_is_flat = tonic in _FLAT_MINOR_ROOTS
    return best_is_flat


def apply_key_spelling(
    segments: list[dict[str, Any]], prefer_flats: bool | None = None
) -> list[dict[str, Any]]:
    if not segments:
        return segments
    use_flats = detect_prefer_flats(segments) if prefer_flats is None else bool(prefer_flats)
    out = []
    for seg in segments:
        s = seg.copy()
        sfx = s.pop("_suffix_override", None)
        r, q, e, b = canonicalize_chord_tuple(
            int(s["root_id"]),
            int(s["quality_id"]),
            int(s["ext_id"]),
            int(s.get("bass_id", 12)),
        )
        s["root_id"], s["quality_id"], s["ext_id"], s["bass_id"] = r, q, e, b
        s["chord"] = chord_name(r, q, e, b, prefer_flats=use_flats, suffix_override=sfx)
        out.append(s)
    return out


def _chord_key(r: dict) -> tuple[int, int, int, int, str]:
    rc, qc, ec, bc = canonicalize_chord_tuple(
        int(r["root_id"]),
        int(r["quality_id"]),
        int(r["ext_id"]),
        int(r.get("bass_id", 12)),
    )
    return rc, qc, ec, bc, str(r.get("_suffix_override") or "")


def _smooth_jitter(results: list[dict], max_jitter_frames: int = 1) -> list[dict]:
    if len(results) < 3 or max_jitter_frames < 1:
        return [r.copy() for r in results]

    out = [r.copy() for r in results]
    n = len(out)
    i = 1
    while i < n - 1:
        run_end = i
        while run_end + 1 < n and _chord_key(out[run_end + 1]) == _chord_key(out[i]):
            run_end += 1
        run_len = run_end - i + 1

        if run_len <= max_jitter_frames and run_end + 1 < n and _chord_key(out[i]) != _chord_key(out[i - 1]):
            if _chord_key(out[i - 1]) == _chord_key(out[run_end + 1]):
                ref = out[i - 1]
            else:
                ref = out[i - 1] if out[i - 1].get("confidence", 0.0) >= out[run_end + 1].get("confidence", 0.0) else out[run_end + 1]
            for k in range(i, run_end + 1):
                out[k]["root_id"] = ref["root_id"]
                out[k]["quality_id"] = ref["quality_id"]
                out[k]["ext_id"] = ref["ext_id"]
                out[k]["bass_id"] = canonical_bass_id(ref["root_id"], ref.get("bass_id", 12))
                out[k]["chord"] = ref["chord"]
                out[k]["silent"] = ref["silent"]
        i = run_end + 1

    return out


def _merge_consecutive(results: list[dict]) -> list[dict]:
    if not results:
        return results
    first = results[0].copy()
    r0, q0, e0, b0, sfx0 = _chord_key(first)
    first["root_id"], first["quality_id"], first["ext_id"], first["bass_id"] = r0, q0, e0, b0
    if r0 >= 0 and first.get("chord") in (None, "", "N"):
        first["chord"] = chord_name(r0, q0, e0, b0, suffix_override=(sfx0 or None))
    merged = [first]

    for r in results[1:]:
        prev = merged[-1]
        rc, qc, ec, bc, sfxc = _chord_key(r)
        prev_sfx = str(prev.get("_suffix_override") or "")
        same = (rc, qc, ec, bc, sfxc) == (prev["root_id"], prev["quality_id"], prev["ext_id"], prev.get("bass_id", 12), prev_sfx)
        if same and bool(r.get("silent", False)) == bool(prev.get("silent", False)):
            w_prev = max(float(prev["end_ms"]) - float(prev["start_ms"]), 1.0)
            w_cur = max(float(r["end_ms"]) - float(r["start_ms"]), 1.0)
            prev["confidence"] = round(
                (float(prev["confidence"]) * w_prev + float(r["confidence"]) * w_cur) / (w_prev + w_cur),
                4,
            )
            prev["end_ms"] = r["end_ms"]
        else:
            item = r.copy()
            item["root_id"], item["quality_id"], item["ext_id"], item["bass_id"] = rc, qc, ec, bc
            merged.append(item)
    return merged


def _prune_short_segments(
    segments: list[dict[str, Any]],
    min_duration_ms: float = MIN_DURATION_MS,
    prune_low_conf: bool = False,
) -> list[dict[str, Any]]:
    if len(segments) <= 1 or min_duration_ms <= 0:
        out = _merge_consecutive(segments)
        for s in out:
            s.pop("_bnd_peak", None)
            s.pop("_bass_chg", None)
            s.pop("_suffix_override", None)
        return out

    cur = _merge_consecutive(segments)
    while len(cur) > 1:
        candidates = []
        for i, seg in enumerate(cur):
            dur = float(seg["end_ms"]) - float(seg["start_ms"])
            if dur < min_duration_ms:
                candidates.append(i)
            elif prune_low_conf and not seg.get("silent", False) and 0 < i < len(cur) - 1:
                l_seg, r_seg = cur[i - 1], cur[i + 1]
                if not l_seg.get("silent", False) and not r_seg.get("silent", False):
                    conf_i = float(seg.get("confidence", 1.0))
                    same_root_tail = (dur < 460.0) and (seg["root_id"] == l_seg["root_id"] or seg["root_id"] == r_seg["root_id"])
                    weak_glitch = (
                        dur < 820.0
                        and conf_i < 0.44
                        and float(l_seg.get("confidence", 0.0)) >= conf_i + 0.08
                        and float(r_seg.get("confidence", 0.0)) >= conf_i + 0.08
                    )
                    if same_root_tail or weak_glitch:
                        candidates.append(i)
        if not candidates:
            break

        idx = min(candidates, key=lambda i: float(cur[i]["end_ms"]) - float(cur[i]["start_ms"]))
        seg = cur[idx]

        left = cur[idx - 1] if idx > 0 else None
        right = cur[idx + 1] if idx + 1 < len(cur) else None

        target: dict[str, Any] | None = None
        if left is not None and right is not None:
            left_active = not left.get("silent", False) and 0 <= left["root_id"] < 12
            right_active = not right.get("silent", False) and 0 <= right["root_id"] < 12
            if left_active and not right_active:
                target = left
            elif right_active and not left_active:
                target = right
            else:
                same_l = 0 <= seg["root_id"] < 12 and left["root_id"] == seg["root_id"]
                same_r = 0 <= seg["root_id"] < 12 and right["root_id"] == seg["root_id"]
                if same_l and not same_r:
                    target = left
                elif same_r and not same_l:
                    target = right
                else:
                    l_score = (float(left["end_ms"]) - float(left["start_ms"])) * max(float(left["confidence"]), 0.05)
                    r_score = (float(right["end_ms"]) - float(right["start_ms"])) * max(float(right["confidence"]), 0.05)
                    target = left if l_score >= r_score else right
        elif left is not None:
            target = left
        else:
            target = right

        if target is None:
            break

        rep_seg: dict[str, Any] = {
            "start_ms": seg["start_ms"],
            "end_ms": seg["end_ms"],
            "root_id": target["root_id"],
            "quality_id": target["quality_id"],
            "ext_id": target["ext_id"],
            "bass_id": target.get("bass_id", 12),
            "chord": target["chord"],
            "confidence": target["confidence"],
            "silent": target["silent"],
        }
        if "_suffix_override" in target:
            rep_seg["_suffix_override"] = target["_suffix_override"]
        cur[idx] = rep_seg
        cur = _merge_consecutive(cur)

    return cur


def _is_valid_harmonic_passing(
    left: dict[str, Any],
    mid: dict[str, Any],
    right: dict[str, Any],
) -> bool:
    r_l, r_m, r_r = int(left.get("root_id", -1)), int(mid.get("root_id", -1)), int(right.get("root_id", -1))
    if not (0 <= r_l < 12 and 0 <= r_m < 12 and 0 <= r_r < 12):
        return False

    b_l = int(left.get("bass_id", 12))
    b_m = int(mid.get("bass_id", 12))
    b_r = int(right.get("bass_id", 12))
    eff_bl = b_l if 0 <= b_l < 12 else r_l
    eff_bm = b_m if 0 <= b_m < 12 else r_m
    eff_br = b_r if 0 <= b_r < 12 else r_r

    step_lm = (eff_bm - eff_bl) % 12
    step_mr = (eff_br - eff_bm) % 12
    if step_lm in (1, 2, 10, 11) and step_mr in (1, 2, 10, 11) and eff_bm != eff_bl and eff_bm != eff_br:
        return True

    if (r_r - r_m) % 12 == 5:
        return True
    if (r_m - r_l) % 12 == 5 and (r_r - r_m) % 12 in (5, 2, 11):
        return True

    if (r_r - r_m) % 12 == 11 and int(mid.get("quality_id", -1)) in (2, 3, 5):
        return True

    if r_m == r_l and int(left.get("quality_id", -1)) == 0 and int(mid.get("quality_id", -1)) == 1:
        return True

    return False


def _prune_short_segments_v6(
    segments: list[dict[str, Any]],
    min_duration_ms: float = MIN_DURATION_MS,
) -> list[dict[str, Any]]:
    if len(segments) <= 1 or min_duration_ms <= 0:
        out = _merge_consecutive(segments)
        for s in out:
            s.pop("_bnd_peak", None)
            s.pop("_bass_chg", None)
            s.pop("_suffix_override", None)
        return out

    cur = _merge_consecutive(segments)
    hard_min_ms = min(240.0, float(min_duration_ms))

    while len(cur) > 1:
        candidates: list[int] = []
        for i, seg in enumerate(cur):
            dur = float(seg["end_ms"]) - float(seg["start_ms"])
            if dur < hard_min_ms:
                candidates.append(i)
                continue

            if seg.get("silent", False):
                if dur < min_duration_ms:
                    candidates.append(i)
                continue

            bnd_p = float(seg.get("_bnd_peak", 0.0))
            bass_chg = bool(seg.get("_bass_chg", False))
            conf_i = float(seg.get("confidence", 1.0))

            if 0 < i < len(cur) - 1 and not cur[i - 1].get("silent", False) and not cur[i + 1].get("silent", False):
                l_seg, r_seg = cur[i - 1], cur[i + 1]
                is_harmonic_pass = (bnd_p >= 0.45 or bass_chg) and _is_valid_harmonic_passing(l_seg, seg, r_seg)

                if dur < min_duration_ms:
                    if not (is_harmonic_pass and conf_i >= 0.34):
                        candidates.append(i)
                elif dur < 750.0 and not is_harmonic_pass:
                    same_root_tail = (dur < 460.0) and (
                        seg["root_id"] == l_seg["root_id"] or seg["root_id"] == r_seg["root_id"]
                    ) and (not bass_chg) and (bnd_p < 0.45)
                    weak_non_harmonic = (
                        conf_i < 0.38
                        and bnd_p < 0.38
                        and float(l_seg.get("confidence", 0.0)) >= conf_i + 0.10
                        and float(r_seg.get("confidence", 0.0)) >= conf_i + 0.10
                    )
                    if same_root_tail or weak_non_harmonic:
                        candidates.append(i)
            elif dur < min_duration_ms:
                candidates.append(i)

        if not candidates:
            break

        idx = min(candidates, key=lambda i: float(cur[i]["end_ms"]) - float(cur[i]["start_ms"]))
        seg = cur[idx]
        left = cur[idx - 1] if idx > 0 else None
        right = cur[idx + 1] if idx + 1 < len(cur) else None

        if left is not None and right is not None:
            l_act = not left.get("silent", False) and 0 <= left["root_id"] < 12
            r_act = not right.get("silent", False) and 0 <= right["root_id"] < 12
            if l_act and not r_act:
                target = left
            elif r_act and not l_act:
                target = right
            else:
                l_score = (float(left["end_ms"]) - float(left["start_ms"])) * max(float(left["confidence"]), 0.05)
                r_score = (float(right["end_ms"]) - float(right["start_ms"])) * max(float(right["confidence"]), 0.05)
                target = left if l_score >= r_score else right
        else:
            target = left if left is not None else right

        if target is None:
            break

        rep = target.copy()
        rep["start_ms"] = seg["start_ms"]
        rep["end_ms"] = seg["end_ms"]
        cur[idx] = rep
        cur = _merge_consecutive(cur)

    for s in cur:
        s.pop("_bnd_peak", None)
        s.pop("_bass_chg", None)
        s.pop("_suffix_override", None)
    return cur


def _filter_no_chord_segments(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        s for s in segments
        if not s.get("silent", False)
        and 0 <= int(s.get("root_id", -1)) < 12
        and s.get("chord", "N") != "N"
    ]


def _vote_and_merge(
    raw_preds: list[dict],
    audio_len: int,
    sample_rate: int,
    step_samples: int,
    crop_samples: int,
) -> list[dict[str, Any]]:
    if not raw_preds:
        return []

    total_frames = max(p["pos"] for p in raw_preds) // step_samples + 1
    votes: list[list[tuple[int, int, int, int, float, bool]]] = [[] for _ in range(total_frames)]

    for pred in raw_preds:
        frame_start = pred["pos"] // step_samples
        frames_covered = (crop_samples + step_samples - 1) // step_samples
        b_id = canonical_bass_id(pred["root_id"], pred.get("bass_id", 12))
        for fi in range(frame_start, min(frame_start + frames_covered, total_frames)):
            votes[fi].append((pred["root_id"], pred["quality_id"], pred["ext_id"], b_id, pred["conf"], pred["silent"]))

    frame_results: list[dict[str, Any]] = []
    for fi, frame_votes in enumerate(votes):
        if not frame_votes:
            continue
        pos = fi * step_samples
        start_ms = round(pos / sample_rate * 1000, 1)
        end_ms = round((pos + step_samples) / sample_rate * 1000, 1)

        silent_count = sum(1 for v in frame_votes if v[5])
        if silent_count > len(frame_votes) / 2:
            frame_results.append({
                "start_ms": start_ms,
                "end_ms": end_ms,
                "root_id": -1,
                "quality_id": -1,
                "ext_id": -1,
                "bass_id": 12,
                "chord": "N",
                "confidence": 0.0,
                "silent": True,
            })
            continue

        active = [(r, q, e, b, c) for r, q, e, b, c, s in frame_votes if not s]
        combo_counts: Counter = Counter((r, q, e, b) for r, q, e, b, c in active)
        best_combo, _ = combo_counts.most_common(1)[0]
        best_conf = max(c for r, q, e, b, c in active if (r, q, e, b) == best_combo)
        root_id, qual_id, ext_id, bass_id = best_combo

        frame_results.append({
            "start_ms": start_ms,
            "end_ms": end_ms,
            "root_id": root_id,
            "quality_id": qual_id,
            "ext_id": ext_id,
            "bass_id": bass_id,
            "chord": chord_name(root_id, qual_id, ext_id, bass_id),
            "confidence": round(best_conf, 4),
            "silent": False,
        })

    smoothed = _smooth_jitter(frame_results, max_jitter_frames=1)
    return _merge_consecutive(smoothed)


def assemble_v5_song_segments(
    dec: dict[str, np.ndarray],
    frame_rms_db: np.ndarray,
    total_frames: int,
    duration_ms: float,
    stride: int,
    sample_rate: int,
    rms_threshold_db: float = RMS_THRESHOLD_DB,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    min_duration_ms: float = MIN_DURATION_MS,
) -> list[dict[str, Any]]:
    crf_em = dec["crf_emissions"].copy()
    crf_trans = dec["crf_transitions"]
    crf_start = dec["crf_start"]
    crf_end = dec["crf_end"]
    type_logits = dec["type_logits_by_root"]
    bass_logits = dec["bass_logits"]
    key_logits = dec["key_logits"]
    sustain_env = dec["sustain_env"]

    n_crf = len(crf_em)
    tb_logits_raw = dec.get("true_bass_logits")
    crf_em, bass_logits, sustain_crf = _calibrate_v5_crf_and_bass(
        crf_em, bass_logits, sustain_env, tb_logits_raw, stride, key_logits=key_logits
    )

    rms_crf = np.array(
        [
            float(frame_rms_db[i * stride: min(total_frames, (i + 1) * stride)].mean())
            for i in range(n_crf)
        ],
        dtype=np.float32,
    )
    active_rms = frame_rms_db[frame_rms_db > -58.0]
    p95_db = float(np.percentile(active_rms, 95)) if len(active_rms) > 8 else float(frame_rms_db.max())
    true_silence_db = min(float(rms_threshold_db), -50.0)
    dynamic_sil_floor = max(true_silence_db, p95_db - 40.0)

    quiet_steps = rms_crf < dynamic_sil_floor
    crf_em[quiet_steps, 0] += 5.0

    decay_scale = _compute_decay_lock_scale(rms_crf, sustain_crf=sustain_crf)
    crf_path_ds = viterbi_crf_numpy(
        crf_em,
        crf_trans,
        start_transitions=crf_start,
        end_transitions=crf_end,
        decay_lock_scale=decay_scale,
    )
    crf_path = np.repeat(crf_path_ds, stride)[:total_frames]
    if len(crf_path) < total_frames:
        crf_path = np.pad(crf_path, (0, total_frames - len(crf_path)), mode="edge")
    crf_path[frame_rms_db < true_silence_db] = 0

    frame_ms = MERT_HOP_SAMPLES / float(sample_rate) * 1000.0
    min_tension_frames = max(1, int(round(MIN_EXT_DURATION_MS / max(frame_ms, 1.0))))
    hop_scale = 13.333 / max(frame_ms, 1.0)

    crf_frame_prob = _softmax(np.repeat(crf_em, stride, axis=0)[:total_frames], axis=-1)
    bass_prob_all = _softmax(bass_logits, axis=-1)
    tb_prob_all: np.ndarray | None = None
    if tb_logits_raw is not None:
        tb_prob_all = _softmax(tb_logits_raw, axis=-1)
        tb_pad = np.pad(tb_prob_all[:, :12], ((0, 0), (0, 1)))
        bass_prob_all = 0.65 * bass_prob_all + 0.35 * tb_pad
    key_prob_all = _softmax(key_logits, axis=-1)
    active_key_frames = crf_path > 0
    global_key_prob = (
        key_prob_all[active_key_frames].mean(axis=0)
        if active_key_frames.any()
        else key_prob_all.mean(axis=0)
    )
    has_tension_type = TYPE_TENSION_REL_MASK.sum(axis=-1) > 0.5

    root_ids = np.full(total_frames, -1, dtype=np.int64)
    qual_ids = np.full(total_frames, -1, dtype=np.int64)
    ext_ids = np.full(total_frames, -1, dtype=np.int64)
    bass_ids = np.full(total_frames, 12, dtype=np.int64)
    suffix_overrides: list[str | None] = [None] * total_frames
    confs = np.zeros(total_frames, dtype=np.float32)
    prefer_flats_frame = np.zeros(total_frames, dtype=bool)

    span_s = 0
    while span_s < total_frames:
        st_cur = int(crf_path[span_s])
        span_e = span_s + 1
        while span_e < total_frames and crf_path[span_e] == st_cur:
            span_e += 1

        if st_cur <= 0:
            span_s = span_e
            continue

        r_cur = (st_cur - 1) // N_SKELETONS
        sk_cur = (st_cur - 1) % N_SKELETONS
        seg_len = span_e - span_s

        mean_k = key_prob_all[span_s:span_e].mean(axis=0)
        eff_key_id = int((0.55 * mean_k + 0.45 * global_key_prob).argmax())
        best_key_id = int(mean_k.argmax())
        prefer_flats_frame[span_s:span_e] = best_key_id in FLAT_KEY_IDS

        bp_seg = bass_prob_all[span_s:span_e].copy()
        bp_seg[:, 12] += bp_seg[:, r_cur]
        bp_seg[:, r_cur] = 0.0
        bp_sum = bp_seg.sum(axis=-1, keepdims=True)
        bp_seg = np.where(bp_sum > 0, bp_seg / np.maximum(bp_sum, 1e-12), bp_seg)
        log_bp = np.log(np.clip(bp_seg, 1e-7, 1.0))
        log_bp[bp_seg[:, :12].max(axis=-1) < SLASH_BASS_THRESHOLD, 12] += 0.75
        b_path = _viterbi_sticky_1d(log_bp, BASS_SWITCH_PENALTY * hop_scale)
        bass_ids[span_s:span_e] = b_path

        allowed = SKEL_TYPE_MASK[sk_cur] & (~DEPRECATED_TYPE_MASK)
        allowed_idx = np.nonzero(allowed)[0]
        if len(allowed_idx) == 1:
            chosen_types = np.full(seg_len, int(allowed_idx[0]), dtype=np.int64)
            type_confs = np.ones(seg_len, dtype=np.float32)
        else:
            t_log = type_logits[span_s:span_e, r_cur, :].copy()
            rel_s = sustain_env[span_s:span_e][:, REL_PITCH_INDEX[r_cur]]
            tens_s = (rel_s @ TYPE_TENSION_REL_MASK.T) / np.maximum(TYPE_TENSION_REL_MASK.sum(axis=-1), 1.0)
            weak_t = (tens_s < 0.16) & has_tension_type[None, :]
            t_log = np.where(weak_t, t_log - 0.60, t_log)
            t_log[:, ~allowed] = -1e9
            t_prob = _softmax(t_log, axis=-1)

            if seg_len < 2 * min_tension_frames:
                mean_tp = t_prob.mean(axis=0)
                best_t = int(mean_tp.argmax())
                q_cand, e_cand = TYPE_TO_QE[best_t]
                if int(e_cand) in ULTRA_RARE_EXT_IDS and float(mean_tp[best_t]) < RARE_EXT_THRESHOLD:
                    best_t = int(SKEL_BASE_TYPE[sk_cur])
                chosen_types = np.full(seg_len, best_t, dtype=np.int64)
            else:
                log_sub = np.log(np.clip(t_prob[:, allowed_idx], 1e-7, 1.0))
                sub_path = _viterbi_sticky_1d(log_sub, EXT_SWITCH_PENALTY * 0.75 * hop_scale)
                chosen_types = allowed_idx[sub_path]
                changed = True
                while changed:
                    changed = False
                    runs: list[list[int]] = []
                    p = 0
                    while p < seg_len:
                        qe_i = p + 1
                        while qe_i < seg_len and chosen_types[qe_i] == chosen_types[p]:
                            qe_i += 1
                        runs.append([p, qe_i, int(chosen_types[p])])
                        p = qe_i
                    if len(runs) <= 1:
                        break
                    sh_i = min(range(len(runs)), key=lambda idx_r: runs[idx_r][1] - runs[idx_r][0])
                    rs, re, _ = runs[sh_i]
                    if (re - rs) < min_tension_frames:
                        if sh_i == 0:
                            rep_t = runs[1][2]
                        elif sh_i == len(runs) - 1:
                            rep_t = runs[-2][2]
                        else:
                            l_len = runs[sh_i - 1][1] - runs[sh_i - 1][0]
                            r_len = runs[sh_i + 1][1] - runs[sh_i + 1][0]
                            rep_t = runs[sh_i - 1][2] if l_len >= r_len else runs[sh_i + 1][2]
                        chosen_types[rs:re] = rep_t
                        changed = True

            type_confs = t_prob[np.arange(seg_len), chosen_types]

        r_lo = 1 + r_cur * N_SKELETONS
        r_hi = r_lo + N_SKELETONS
        root_confs = crf_frame_prob[span_s:span_e, r_lo:r_hi].sum(axis=-1)
        cond_skel_confs = crf_frame_prob[span_s:span_e, st_cur] / np.maximum(root_confs, 1e-6)
        raw_q = TYPE_TO_QE[chosen_types, 0]
        raw_e = TYPE_TO_QE[chosen_types, 1]

        sub_s = 0
        while sub_s < seg_len:
            sub_e = sub_s + 1
            while (
                sub_e < seg_len
                and raw_q[sub_e] == raw_q[sub_s]
                and raw_e[sub_e] == raw_e[sub_s]
                and bass_ids[span_s + sub_e] == bass_ids[span_s + sub_s]
            ):
                sub_e += 1
            fs_abs, fe_abs = span_s + sub_s, span_s + sub_e
            mean_rel_s = sustain_env[fs_abs:fe_abs][:, REL_PITCH_INDEX[r_cur]].mean(axis=0)
            mean_tb = tb_prob_all[fs_abs:fe_abs].mean(axis=0) if tb_prob_all is not None else None
            nr, nq, ne, nb, sfx = resolve_jazz_chord_theory(
                r_cur,
                int(raw_q[sub_s]),
                int(raw_e[sub_s]),
                int(bass_ids[fs_abs]),
                mean_rel_s,
                tb_prob=mean_tb,
                key_id=eff_key_id,
            )
            if nr == r_cur and nq == 2 and ne == 5 and nb == 12 and sfx is None:
                p_maj = float(crf_frame_prob[fs_abs:fe_abs, 1 + r_cur * N_SKELETONS + 0].mean())
                p_dom = float(crf_frame_prob[fs_abs:fe_abs, 1 + r_cur * N_SKELETONS + 2].mean())
                b7_pc = (r_cur + 10) % 12
                b7_decaying = (
                    (fe_abs - fs_abs) >= 6
                    and float(sustain_env[max(fs_abs, fe_abs - 4):fe_abs, b7_pc].mean())
                    < float(sustain_env[fs_abs:min(fe_abs, fs_abs + 4), b7_pc].mean()) - 0.08
                )
                prev_same_sus = fs_abs > 0 and int(root_ids[fs_abs - 1]) == r_cur and int(qual_ids[fs_abs - 1]) == 5
                if p_maj > p_dom * 1.02 and (float(mean_rel_s[10]) < 0.34 or b7_decaying or prev_same_sus):
                    nq, ne = 0, 0
            if nq == 2 and ne == 5 and 0 <= nb < 12 and nb == (nr + 10) % 12 and sfx is None:
                nq, ne = 0, 0
            root_ids[fs_abs:fe_abs] = nr
            qual_ids[fs_abs:fe_abs] = nq
            ext_ids[fs_abs:fe_abs] = ne
            bass_ids[fs_abs:fe_abs] = nb
            if sfx is not None:
                for k_f in range(fs_abs, fe_abs):
                    suffix_overrides[k_f] = sfx
            sub_s = sub_e

        confs[span_s:span_e] = np.clip(
            weighted_chord_conf(root_confs, cond_skel_confs, type_confs), 0.0, 1.0
        )
        span_s = span_e

    frame_results: list[dict[str, Any]] = []
    for g in range(total_frames):
        r_g = int(root_ids[g])
        silent = r_g < 0 or r_g >= 12
        sfx_g = suffix_overrides[g]
        if silent:
            r_c, q_c, e_c, b_c, c_val, sfx_g = -1, -1, -1, 12, 0.0, None
        else:
            r_c, q_c, e_c, b_c = canonicalize_chord_tuple(
                r_g, int(qual_ids[g]), int(ext_ids[g]), int(bass_ids[g])
            )
            c_val = float(confs[g])
            if c_val < confidence_threshold:
                r_c, q_c, e_c, b_c, sfx_g = -1, -1, -1, 12, None
                silent = True

        s_ms = round(g * frame_ms, 1)
        e_ms = duration_ms if g == total_frames - 1 else round((g + 1) * frame_ms, 1)
        use_flats = bool(prefer_flats_frame[g]) if AUTO_KEY_SPELLING else False
        rec: dict[str, Any] = {
            "start_ms": s_ms,
            "end_ms": e_ms,
            "root_id": r_c,
            "quality_id": q_c,
            "ext_id": e_c,
            "bass_id": b_c,
            "chord": chord_name(r_c, q_c, e_c, b_c, prefer_flats=use_flats, suffix_override=sfx_g),
            "confidence": round(c_val, 4),
            "silent": silent,
        }
        if sfx_g is not None:
            rec["_suffix_override"] = sfx_g
        frame_results.append(rec)

    merged = _prune_short_segments(frame_results, min_duration_ms=min_duration_ms, prune_low_conf=True)
    if AUTO_KEY_SPELLING:
        merged = apply_key_spelling(merged)
    else:
        for m_seg in merged:
            m_seg.pop("_suffix_override", None)
    if merged:
        merged[0]["start_ms"] = 0.0
        merged[-1]["end_ms"] = duration_ms
    return merged


def assemble_v6_song_segments(
    dec: dict[str, np.ndarray],
    frame_rms_db: np.ndarray,
    total_frames: int,
    duration_ms: float,
    stride: int,
    sample_rate: int,
    rms_threshold_db: float = RMS_THRESHOLD_DB,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    min_duration_ms: float = MIN_DURATION_MS,
) -> list[dict[str, Any]]:
    crf_em = dec["crf_emissions"].copy()
    crf_trans = dec["crf_transitions"]
    crf_start = dec["crf_start"]
    crf_end = dec["crf_end"]
    crf_dyn = dec["crf_dyn_params"]
    stay_scale = float(crf_dyn[0]) if len(crf_dyn) >= 1 else 0.85
    trans_boost = float(crf_dyn[1]) if len(crf_dyn) >= 2 else 1.25

    tens_logits = dec["tension_logits_by_root"]
    inv_logits = dec["inv_logits_by_root"]
    bass_logits = dec["bass_logits"]
    tb_logits = dec["true_bass_logits"]
    bnd_logits = dec["boundary_logits"]
    key_logits = dec["key_logits"]
    sustain_env = dec["sustain_env"]

    n_crf = len(crf_em)
    bnd_probs = 1.0 / (1.0 + np.exp(-np.clip(bnd_logits.astype(np.float64), -20.0, 20.0)))
    bnd_chord_f = bnd_probs[:, 0].astype(np.float32)
    bnd_bass_f = bnd_probs[:, 1].astype(np.float32)

    bnd_crf = np.array(
        [float(bnd_chord_f[i * stride: min(total_frames, (i + 1) * stride)].max()) for i in range(n_crf)],
        dtype=np.float32,
    )
    rms_crf = np.array(
        [float(frame_rms_db[i * stride: min(total_frames, (i + 1) * stride)].mean()) for i in range(n_crf)],
        dtype=np.float32,
    )
    sustain_crf = np.array(
        [sustain_env[i * stride: min(total_frames, (i + 1) * stride)].mean(axis=0) for i in range(n_crf)],
        dtype=np.float32,
    )

    active_rms = frame_rms_db[frame_rms_db > -58.0]
    p95_db = float(np.percentile(active_rms, 95)) if len(active_rms) > 8 else float(frame_rms_db.max())
    true_silence_db = min(float(rms_threshold_db), -50.0)
    dynamic_sil_floor = max(true_silence_db, p95_db - 40.0)
    crf_em[rms_crf < dynamic_sil_floor, 0] += 5.0

    decay_scale = _compute_decay_lock_scale(rms_crf, sustain_crf=sustain_crf)
    crf_path_ds = viterbi_dynamic_crf_numpy(
        crf_em,
        crf_trans,
        start_transitions=crf_start,
        end_transitions=crf_end,
        boundary_prob=bnd_crf,
        boundary_stay_scale=stay_scale,
        boundary_trans_boost=trans_boost,
        decay_lock_scale=decay_scale,
    )
    crf_path = np.repeat(crf_path_ds, stride)[:total_frames]
    if len(crf_path) < total_frames:
        crf_path = np.pad(crf_path, (0, total_frames - len(crf_path)), mode="edge")
    crf_path[frame_rms_db < true_silence_db] = 0

    frame_ms = MERT_HOP_SAMPLES / float(sample_rate) * 1000.0
    hop_scale = 13.333 / max(frame_ms, 1.0)
    crf_frame_prob = _softmax(np.repeat(crf_em, stride, axis=0)[:total_frames], axis=-1)
    bass_prob_all = _softmax(bass_logits, axis=-1)
    tb_prob_all = _softmax(tb_logits, axis=-1)
    bass_prob_mix = 0.60 * bass_prob_all + 0.40 * np.pad(tb_prob_all[:, :12], ((0, 0), (0, 1)))
    key_prob_all = _softmax(key_logits, axis=-1)
    active_k = crf_path > 0
    global_key_prob = key_prob_all[active_k].mean(axis=0) if active_k.any() else key_prob_all.mean(axis=0)
    global_key_id = int(global_key_prob.argmax())
    global_prefer_flats = global_key_id in FLAT_KEY_IDS

    segments_raw: list[dict[str, Any]] = []
    span_s = 0
    prev_eff_bass = -1

    while span_s < total_frames:
        st_cur = int(crf_path[span_s])
        span_e = span_s + 1
        while span_e < total_frames and crf_path[span_e] == st_cur:
            span_e += 1

        s_ms = round(span_s * frame_ms, 1)
        e_ms = duration_ms if span_e == total_frames else round(span_e * frame_ms, 1)

        if st_cur <= 0:
            segments_raw.append({
                "start_ms": s_ms,
                "end_ms": e_ms,
                "root_id": -1,
                "quality_id": -1,
                "ext_id": -1,
                "bass_id": 12,
                "chord": "N",
                "confidence": 0.0,
                "silent": True,
                "_bnd_peak": 0.0,
                "_bass_chg": False,
            })
            prev_eff_bass = -1
            span_s = span_e
            continue

        r_cur = (st_cur - 1) // N_SKELETONS_V6
        sk_cur = (st_cur - 1) % N_SKELETONS_V6
        q_base, e_base = SKEL14_BASE_QE[sk_cur]

        mean_k = key_prob_all[span_s:span_e].mean(axis=0)
        eff_key_id = int((0.55 * mean_k + 0.45 * global_key_prob).argmax())
        use_flats = (eff_key_id in FLAT_KEY_IDS) if AUTO_KEY_SPELLING else False
        if AUTO_KEY_SPELLING:
            use_flats = global_prefer_flats

        inv_p_seg = _softmax(inv_logits[span_s:span_e, r_cur, :], axis=-1)
        p_non_root_inv = 1.0 - inv_p_seg[:, 0]
        bp_seg = bass_prob_mix[span_s:span_e].copy()
        bp_seg[:, 12] += bp_seg[:, r_cur]
        bp_seg[:, r_cur] = 0.0
        bp_sum = bp_seg.sum(axis=-1, keepdims=True)
        bp_seg = np.where(bp_sum > 0, bp_seg / np.maximum(bp_sum, 1e-12), bp_seg)
        log_bp = np.log(np.clip(bp_seg, 1e-7, 1.0))
        slash_max = bp_seg[:, :12].max(axis=-1)
        weak_slash = (slash_max < SLASH_BASS_THRESHOLD) & (p_non_root_inv < 0.48)
        log_bp[weak_slash, 12] += 0.70
        b_path = _viterbi_sticky_1d(log_bp, BASS_SWITCH_PENALTY * hop_scale)

        r_lo = 1 + r_cur * N_SKELETONS_V6
        r_hi = r_lo + N_SKELETONS_V6
        root_confs = crf_frame_prob[span_s:span_e, r_lo:r_hi].sum(axis=-1)
        cond_skel_confs = crf_frame_prob[span_s:span_e, st_cur] / np.maximum(root_confs, 1e-6)

        sub_s = 0
        seg_len = span_e - span_s
        while sub_s < seg_len:
            b_val = int(b_path[sub_s])
            sub_e = sub_s + 1
            while sub_e < seg_len and int(b_path[sub_e]) == b_val:
                sub_e += 1
            fs_abs, fe_abs = span_s + sub_s, span_s + sub_e
            sub_s_ms = round(fs_abs * frame_ms, 1)
            sub_e_ms = duration_ms if fe_abs == total_frames else round(fe_abs * frame_ms, 1)

            mean_tens_log = tens_logits[fs_abs:fe_abs, r_cur, :].mean(axis=0)
            tens_prob = (1.0 / (1.0 + np.exp(-np.clip(mean_tens_log.astype(np.float64), -20.0, 20.0)))).astype(np.float32)
            mean_rel_s = sustain_env[fs_abs:fe_abs][:, REL_PITCH_INDEX[r_cur]].mean(axis=0)

            c_name = assemble_v6_chord_name(
                r_cur,
                sk_cur,
                tens_prob,
                bass_id=b_val,
                prefer_flats=use_flats,
                threshold=0.45,
                rel_sustain=mean_rel_s,
                key_id=eff_key_id,
            )

            t_conf = float(np.maximum(tens_prob, 1.0 - tens_prob).mean())
            c_val = float(np.clip(
                weighted_chord_conf(
                    float(root_confs[sub_s:sub_e].mean()),
                    float(cond_skel_confs[sub_s:sub_e].mean()),
                    t_conf,
                ),
                0.0,
                1.0,
            ))

            b_lo = max(0, fs_abs - 3)
            b_hi = min(total_frames, fs_abs + 5)
            bnd_peak = float(bnd_chord_f[b_lo:b_hi].max()) if b_hi > b_lo else 0.0
            bass_peak = float(bnd_bass_f[b_lo:b_hi].max()) if b_hi > b_lo else 0.0
            eff_bass = b_val if (0 <= b_val < 12) else r_cur
            bass_changed = (prev_eff_bass >= 0 and eff_bass != prev_eff_bass) or (bass_peak >= 0.48)
            prev_eff_bass = eff_bass

            if c_val < confidence_threshold:
                segments_raw.append({
                    "start_ms": sub_s_ms,
                    "end_ms": sub_e_ms,
                    "root_id": -1,
                    "quality_id": -1,
                    "ext_id": -1,
                    "bass_id": 12,
                    "chord": "N",
                    "confidence": round(c_val, 4),
                    "silent": True,
                    "_bnd_peak": bnd_peak,
                    "_bass_chg": False,
                })
            else:
                segments_raw.append({
                    "start_ms": sub_s_ms,
                    "end_ms": sub_e_ms,
                    "root_id": int(r_cur),
                    "quality_id": int(q_base),
                    "ext_id": int(e_base),
                    "bass_id": int(b_val if (0 <= b_val < 12 and b_val != r_cur) else 12),
                    "chord": c_name,
                    "confidence": round(c_val, 4),
                    "silent": False,
                    "_suffix_override": c_name,
                    "_bnd_peak": bnd_peak,
                    "_bass_chg": bass_changed,
                })
            sub_s = sub_e

        span_s = span_e

    merged = _prune_short_segments_v6(segments_raw, min_duration_ms=min_duration_ms)
    if merged:
        merged[0]["start_ms"] = 0.0
        merged[-1]["end_ms"] = duration_ms
    return merged
