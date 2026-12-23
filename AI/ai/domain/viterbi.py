from __future__ import annotations

import numpy as np

from ai.config import QUAL_SWITCH_PENALTY, ROOT_SWITCH_PENALTY


def viterbi_crf_numpy(
    emissions: np.ndarray,
    transitions: np.ndarray,
    start_transitions: np.ndarray | None = None,
    end_transitions: np.ndarray | None = None,
    decay_lock_scale: np.ndarray | None = None,
) -> np.ndarray:
    seq_len, num_tags = emissions.shape
    if seq_len == 0:
        return np.empty(0, dtype=np.int64)

    em = emissions.astype(np.float64)
    trans = np.ascontiguousarray(transitions, dtype=np.float64)
    diag_idx = np.arange(num_tags)

    dp = em[0].copy()
    if start_transitions is not None:
        dp += start_transitions.astype(np.float64)

    scores_buf = np.empty((num_tags, num_tags), dtype=np.float64)
    backptr = np.empty((seq_len, num_tags), dtype=np.int32)

    for t in range(1, seq_len):
        np.add(dp[:, None], trans, out=scores_buf)
        if decay_lock_scale is not None and decay_lock_scale[t] > 1.0:
            extra_pen = float(decay_lock_scale[t] - 1.0) * 2.5
            scores_buf[:, 0] += extra_pen
            scores_buf[diag_idx, diag_idx] += extra_pen
            scores_buf[0, 0] -= extra_pen
            best_prev = scores_buf.argmax(axis=0)
            backptr[t] = best_prev
            dp = scores_buf[best_prev, diag_idx] + (em[t] - extra_pen)
        else:
            best_prev = scores_buf.argmax(axis=0)
            backptr[t] = best_prev
            dp = scores_buf[best_prev, diag_idx] + em[t]

    if end_transitions is not None:
        dp += end_transitions.astype(np.float64)

    path = np.empty(seq_len, dtype=np.int64)
    path[-1] = int(dp.argmax())
    for t in range(seq_len - 1, 0, -1):
        path[t - 1] = backptr[t, path[t]]
    return path


def viterbi_dynamic_crf_numpy(
    emissions: np.ndarray,
    transitions: np.ndarray,
    start_transitions: np.ndarray | None = None,
    end_transitions: np.ndarray | None = None,
    boundary_prob: np.ndarray | None = None,
    boundary_stay_scale: float = 0.85,
    boundary_trans_boost: float = 1.25,
    decay_lock_scale: np.ndarray | None = None,
) -> np.ndarray:
    seq_len, num_tags = emissions.shape
    if seq_len == 0:
        return np.empty(0, dtype=np.int64)

    em = emissions.astype(np.float64)
    trans = np.ascontiguousarray(transitions, dtype=np.float64)
    diag_idx = np.arange(num_tags)
    diag_vals = trans[diag_idx, diag_idx].copy()
    stay_s = float(np.clip(boundary_stay_scale, 0.20, 0.98))
    boost = float(np.clip(boundary_trans_boost, 0.0, 3.0))

    dp = em[0].copy()
    if start_transitions is not None:
        dp += start_transitions.astype(np.float64)

    scores_buf = np.empty((num_tags, num_tags), dtype=np.float64)
    backptr = np.empty((seq_len, num_tags), dtype=np.int32)

    for t in range(1, seq_len):
        np.add(dp[:, None], trans, out=scores_buf)
        bt = float(np.clip(boundary_prob[t], 0.0, 1.0)) if boundary_prob is not None else 0.0
        has_decay = decay_lock_scale is not None and float(decay_lock_scale[t]) > 1.0 and bt < 0.35

        if bt > 1e-4 or has_decay:
            b_boost = (boost * bt) if bt > 1e-4 else 0.0
            extra_pen = (float(decay_lock_scale[t] - 1.0) * 2.5) if has_decay else 0.0
            c_off = b_boost - extra_pen
            if extra_pen != 0.0:
                scores_buf[:, 0] += extra_pen
            if bt > 1e-4:
                scores_buf[diag_idx, diag_idx] -= c_off + stay_s * bt * diag_vals
            else:
                scores_buf[diag_idx, diag_idx] -= c_off
            if extra_pen != 0.0:
                scores_buf[0, 0] -= extra_pen
            best_prev = scores_buf.argmax(axis=0)
            backptr[t] = best_prev
            dp = scores_buf[best_prev, diag_idx] + (c_off + em[t])
        else:
            best_prev = scores_buf.argmax(axis=0)
            backptr[t] = best_prev
            dp = scores_buf[best_prev, diag_idx] + em[t]

    if end_transitions is not None:
        dp += end_transitions.astype(np.float64)

    path = np.empty(seq_len, dtype=np.int64)
    path[-1] = int(dp.argmax())
    for t in range(seq_len - 1, 0, -1):
        path[t - 1] = backptr[t, path[t]]
    return path


def _viterbi_root_quality(
    root_prob: np.ndarray,
    qual_prob: np.ndarray,
    root_switch_penalty: float = ROOT_SWITCH_PENALTY,
    qual_switch_penalty: float = QUAL_SWITCH_PENALTY,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(root_prob)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    log_r = np.log(np.clip(root_prob, 1e-7, 1.0))
    log_q = np.log(np.clip(qual_prob, 1e-7, 1.0))
    log_obs = (log_r[:, :, None] + 0.85 * log_q[:, None, :]).reshape(n, 72)

    pen_r = max(float(root_switch_penalty), float(qual_switch_penalty), 0.0)
    pen_q = max(float(qual_switch_penalty), 0.0)

    backptr = np.zeros((n, 72), dtype=np.int32)
    dp = log_obs[0].astype(np.float64)
    states_72 = np.arange(72, dtype=np.int32)
    root_base = np.arange(12, dtype=np.int32) * 6

    for t in range(1, n):
        best_score = dp.copy()
        best_idx = states_72.copy()

        dp_rq = dp.reshape(12, 6)
        best_q_in_r = dp_rq.argmax(axis=1)
        same_r_idx = np.repeat(root_base + best_q_in_r, 6)
        same_r_score = dp[same_r_idx] - pen_q
        use_same_r = same_r_score > best_score
        best_score = np.where(use_same_r, same_r_score, best_score)
        best_idx = np.where(use_same_r, same_r_idx, best_idx)

        g_best = int(dp.argmax())
        g_score = dp[g_best] - pen_r
        use_g = g_score > best_score
        best_score = np.where(use_g, g_score, best_score)
        best_idx = np.where(use_g, g_best, best_idx)

        backptr[t] = best_idx
        dp = best_score + log_obs[t]

    path = np.empty(n, dtype=np.int32)
    path[-1] = int(dp.argmax())
    for t in range(n - 1, 0, -1):
        path[t - 1] = backptr[t, path[t]]

    return (path // 6).astype(np.int64), (path % 6).astype(np.int64)


def _viterbi_sticky_1d(log_obs: np.ndarray, switch_penalty: float) -> np.ndarray:
    n, k = log_obs.shape
    if n == 0:
        return np.empty(0, dtype=np.int64)
    pen = max(float(switch_penalty), 0.0)
    backptr = np.zeros((n, k), dtype=np.int32)
    dp = log_obs[0].astype(np.float64)
    states = np.arange(k, dtype=np.int32)

    for t in range(1, n):
        g_best = int(dp.argmax())
        g_score = dp[g_best] - pen
        use_switch = g_score > dp
        backptr[t] = np.where(use_switch, g_best, states)
        dp = np.where(use_switch, g_score, dp) + log_obs[t]

    path = np.empty(n, dtype=np.int64)
    path[-1] = int(dp.argmax())
    for t in range(n - 1, 0, -1):
        path[t - 1] = backptr[t, path[t]]
    return path
