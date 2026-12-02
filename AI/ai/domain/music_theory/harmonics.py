from __future__ import annotations

import re

import numpy as np

from ai.domain.music_theory.vocabulary import (
    N_CRF_STATES_V6,
    N_ROOTS,
    N_SKELETONS,
    N_SKELETONS_V6,
    QE_TO_TYPE,
    QUALITY_FALLBACK_SKEL,
    ROOT_SILENCE_ID,
    SKEL_BASE_TYPE,
    TYPE_FULL_REL_MASK,
    TYPE_SHELL_REL_MASK,
    TYPE_TO_SKEL,
    _DEGREE_SEMITONES,
)

_PAREN_RE = re.compile(r"\(([^()]*)\)")

_KK_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KK_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)
_KK_MAJ = (_KK_MAJ - _KK_MAJ.mean()) / _KK_MAJ.std()
_KK_MIN = (_KK_MIN - _KK_MIN.mean()) / _KK_MIN.std()

_DIATONIC_MAJ_BONUS: dict[tuple[int, int], float] = {
    (0, 0): 2.5,
    (2, 1): 1.5,
    (4, 1): 1.2,
    (5, 0): 1.8,
    (7, 0): 2.0, (7, 2): 2.2, (7, 5): 1.5,
    (9, 1): 1.6,
    (11, 3): 1.2,
}
_DIATONIC_MIN_BONUS: dict[tuple[int, int], float] = {
    (0, 1): 2.5,
    (2, 3): 1.6,
    (3, 0): 1.5,
    (5, 1): 1.7,
    (7, 1): 1.4, (7, 2): 2.2, (7, 0): 1.6,
    (8, 0): 1.5,
    (10, 0): 1.4, (10, 2): 1.4,
    (11, 3): 1.3,
}

FLAT_KEY_IDS: frozenset[int] = frozenset({
    5, 10, 3, 8, 1,
    14, 19, 12, 17, 22, 15,
})


def chord_chroma_targets(
    root_id: int,
    quality_id: int,
    ext_id: int,
    bass_id: int = 12,
    label_raw: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    shell = np.zeros(12, dtype=np.float32)
    full = np.zeros(12, dtype=np.float32)
    if root_id < 0 or root_id >= 12:
        return shell, full

    tid = QE_TO_TYPE[quality_id, ext_id] if (0 <= quality_id < 6 and 0 <= ext_id < 15) else -1
    if tid >= 0:
        shell = np.roll(TYPE_SHELL_REL_MASK[tid], root_id)
        full = np.roll(TYPE_FULL_REL_MASK[tid], root_id)
    elif 0 <= quality_id < 6:
        fb_tid = int(SKEL_BASE_TYPE[QUALITY_FALLBACK_SKEL[quality_id]])
        shell = np.roll(TYPE_SHELL_REL_MASK[fb_tid], root_id)
        full = shell.copy()
    else:
        shell[root_id] = 1.0
        full[root_id] = 1.0

    if 0 <= bass_id < 12:
        shell[bass_id] = 1.0
        full[bass_id] = 1.0

    if label_raw:
        raw_head = label_raw.split("/")[0]
        if "6" in raw_head:
            full[(root_id + 9) % 12] = 1.0
        m = _PAREN_RE.search(raw_head)
        if m:
            for tok in m.group(1).split(","):
                tok = tok.strip()
                if tok in _DEGREE_SEMITONES:
                    full[(root_id + _DEGREE_SEMITONES[tok]) % 12] = 1.0

    return shell, full


def encode_crf_skeleton_state(root_id: int, quality_id: int, ext_id: int) -> tuple[int, int, int]:
    if root_id == ROOT_SILENCE_ID:
        return -100, -100, 0
    if root_id < 0 or root_id >= 12 or quality_id < 0 or quality_id >= 6:
        return -100, -100, -100

    if 0 <= ext_id < 15:
        tid = int(QE_TO_TYPE[quality_id, ext_id])
        if tid >= 0:
            sid = int(TYPE_TO_SKEL[tid])
            return tid, sid, 1 + root_id * N_SKELETONS + sid

    sid = int(QUALITY_FALLBACK_SKEL[quality_id])
    return -100, sid, 1 + root_id * N_SKELETONS + sid


def decode_crf_skeleton_state(crf_state: int) -> tuple[int, int]:
    if crf_state <= 0:
        return ROOT_SILENCE_ID, -1
    idx = int(crf_state) - 1
    return idx // N_SKELETONS, idx % N_SKELETONS


def estimate_local_keys(
    starts_ms: np.ndarray,
    ends_ms: np.ndarray,
    roots: np.ndarray,
    quals: np.ndarray,
    exts: np.ndarray,
    half_window_ms: float = 8000.0,
) -> np.ndarray:
    n = len(starts_ms)
    if n == 0:
        return np.empty(0, dtype=np.int64)

    mids = 0.5 * (starts_ms + ends_ms)
    durs = np.maximum(100.0, ends_ms - starts_ms) / 1000.0

    event_pcs = np.zeros((n, 12), dtype=np.float64)
    for i in range(n):
        r, q, e = int(roots[i]), int(quals[i]), int(exts[i])
        if r < 0 or r >= 12:
            continue
        sh, _ = chord_chroma_targets(r, q, e)
        event_pcs[i] = sh
        event_pcs[i, r] += 0.75

    out_keys = np.zeros(n, dtype=np.int64)
    for i in range(n):
        dist = np.abs(mids - mids[i])
        w = durs * np.exp(-0.5 * (dist / max(half_window_ms, 1000.0)) ** 2)
        pc_hist = (w[:, None] * event_pcs).sum(axis=0)
        if pc_hist.sum() <= 1e-8:
            out_keys[i] = 0
            continue
        pc_norm = (pc_hist - pc_hist.mean()) / (pc_hist.std() + 1e-8)

        best_k = 0
        best_s = -1e18
        near = np.nonzero(w > 0.05 * w.max())[0]
        for tonic in range(12):
            rot = np.roll(pc_norm, -tonic)
            s_maj = float(np.dot(rot, _KK_MAJ))
            s_min = float(np.dot(rot, _KK_MIN))
            d_maj = 0.0
            d_min = 0.0
            w_sum = float(w[near].sum()) + 1e-8
            for j in near:
                rj, qj = int(roots[j]), int(quals[j])
                if 0 <= rj < 12 and 0 <= qj < 6:
                    rel_r = (rj - tonic) % 12
                    d_maj += w[j] * _DIATONIC_MAJ_BONUS.get((rel_r, qj), -0.35)
                    d_min += w[j] * _DIATONIC_MIN_BONUS.get((rel_r, qj), -0.35)
            s_maj += d_maj / w_sum
            s_min += d_min / w_sum
            if s_maj > best_s:
                best_s = s_maj
                best_k = tonic
            if s_min > best_s:
                best_s = s_min
                best_k = 12 + tonic
        out_keys[i] = best_k

    return out_keys


def resolve_power_chord_quality_by_key(
    root_id: int,
    key_id: int | None,
    default_qual: int = 0,
) -> int:
    if key_id is None or key_id < 0 or key_id >= 24 or root_id < 0 or root_id >= 12:
        return int(default_qual)
    if key_id < 12:
        deg = (int(root_id) - int(key_id)) % 12
        if deg in (0, 5, 7, 3, 8, 10):
            return 0
        if deg in (2, 4, 9):
            return 1
        return int(default_qual)
    tonic_min = int(key_id) - 12
    deg = (int(root_id) - tonic_min) % 12
    if deg in (0, 5, 7):
        return 1
    if deg in (3, 8, 10):
        return 0
    return int(default_qual)


def resolve_jazz_chord_theory(
    root_id: int,
    quality_id: int,
    ext_id: int,
    bass_id: int,
    rel_sustain: np.ndarray,
    tb_prob: np.ndarray | None = None,
    key_id: int | None = None,
) -> tuple[int, int, int, int, str | None]:
    r, q, e, b = int(root_id), int(quality_id), int(ext_id), int(bass_id)
    if r < 0 or r >= 12:
        return r, q, e, b, None

    s_1 = float(rel_sustain[0])
    s_b9 = float(rel_sustain[1])
    s_9 = float(rel_sustain[2])
    s_b3 = float(rel_sustain[3])
    s_3 = float(rel_sustain[4])
    s_4 = float(rel_sustain[5])
    s_b5 = float(rel_sustain[6])
    s_5 = float(rel_sustain[7])
    s_sharp5 = float(rel_sustain[8])
    s_13 = float(rel_sustain[9])
    s_b7 = float(rel_sustain[10])
    s_maj7 = float(rel_sustain[11])

    if q == 0 and e == 1:
        e = 2 if s_sharp5 >= 0.35 else 0
    elif q == 1 and e in (7, 11, 13):
        e = 4
    elif q == 4 and e == 5:
        if s_b7 >= 0.35 and s_4 >= 0.35:
            return r, 5, 8, b, None
        e = 0
    elif q == 0 and e == 10:
        if s_maj7 >= 0.30:
            if s_b5 >= 0.40 and s_9 >= 0.36:
                return r, 0, 11, b, "maj9#11"
            return r, 0, (8 if s_9 >= 0.36 else 3), b, None
        if s_4 >= 0.42 and s_3 >= 0.30:
            return r, 0, 0, b, "add4"
        return r, 0, (6 if s_9 >= 0.42 else 0), b, None
    elif q == 2 and e == 10:
        if s_b3 >= 0.48 and s_3 < 0.14 and s_b5 < 0.35:
            return r, 1, 10, b, None
        if s_3 < 0.30 and s_b3 < 0.28:
            return r, 5, (8 if s_9 >= 0.28 else 5), b, None
        e = 8 if s_9 >= 0.36 else 5

    if q in (0, 1) and e == 0 and (b == 12 or b == r):
        if s_3 < 0.18 and s_b3 < 0.18 and abs(s_3 - s_b3) < 0.10 and (s_5 >= 0.28 or s_1 >= 0.35):
            q_diatonic = resolve_power_chord_quality_by_key(r, key_id, default_qual=q)
            return r, q_diatonic, 0, b, None

    y_m6 = (r + 3) % 12
    if q == 3 and e == 4:
        if b == y_m6:
            return y_m6, 1, 0, 12, "m6"
        if b == 12 and tb_prob is not None:
            if float(tb_prob[r]) < 0.12 and float(tb_prob[y_m6]) >= 0.22 and s_b3 >= 0.50:
                return y_m6, 1, 0, 12, "m6"

    if q == 5 and e in (0, 5):
        if e == 0 and s_3 > s_4 + 0.12 and s_3 >= 0.38:
            return r, 0, 0, b, None
        if s_b7 >= 0.34 and s_9 >= 0.36 and s_4 >= 0.40:
            return r, 5, 8, b, None

    if q == 0 and e in (0, 6):
        if s_3 >= 0.38 and s_4 >= 0.54 and s_maj7 < 0.18 and s_b7 < 0.20 and s_4 > s_9 + 0.12:
            return r, 0, 0, b, "add4"
        if (
            (b == 12 or b == r)
            and (tb_prob is None or float(tb_prob[r]) >= 0.58)
            and s_3 >= 0.45
            and s_5 >= 0.38
            and s_13 >= 0.60
            and s_maj7 < 0.14
            and s_b7 < 0.16
        ):
            if s_9 >= 0.50:
                return r, 0, 6, 12, "6/9"
            return r, 0, 0, 12, "6"

    if q == 0 and e in (3, 8, 11, 12):
        if s_3 >= 0.32 and s_maj7 >= 0.28 and s_9 >= 0.44 and s_b5 >= 0.44 and s_4 < 0.28:
            return r, 0, 11, b, "maj9#11"

    if q == 1 and e in (0, 6):
        if s_b3 >= 0.42 and s_4 >= 0.55 and s_b7 < 0.20 and s_4 > s_9 + 0.12 and s_13 < 0.45:
            return r, 1, 0, b, "madd4"
        if (
            (b == 12 or b == r)
            and (tb_prob is None or float(tb_prob[r]) >= 0.50)
            and s_b3 >= 0.45
            and s_13 >= 0.56
            and s_b7 < 0.22
        ):
            return r, 1, 0, 12, "m6"

    if q == 2:
        if e == 7 and s_sharp5 < 0.35:
            third_pc = (r + 4) % 12
            if b == third_pc:
                return third_pc, 3, 5, 12, None
            if tb_prob is not None and float(tb_prob[third_pc]) > float(tb_prob[r]) + 0.12 and float(tb_prob[r]) < 0.35:
                return third_pc, 3, 5, 12, None

        if s_b3 >= 0.48 and s_3 < 0.14 and s_b5 < 0.35:
            return r, 1, (10 if s_4 >= 0.55 else 4), b, None

        if e in (5, 8) and s_4 >= 0.48 and s_3 < 0.20 and s_b3 < 0.24 and s_4 > s_3 + 0.25:
            return r, 5, (8 if s_9 >= 0.34 else 5), b, None

        if s_3 >= 0.30:
            if s_b9 >= 0.38 and s_13 >= 0.48 and s_sharp5 < 0.35:
                return r, 2, 7, b, "13b9"
            if s_b5 >= 0.44 and s_13 >= 0.48 and s_b9 < 0.22 and s_4 < 0.30:
                return r, 2, 11, b, "13#11"
            if s_9 >= 0.44 and s_b5 >= 0.44 and s_13 < 0.45 and s_b9 < 0.22 and s_4 < 0.30:
                return r, 2, 11, b, "9#11"
            if e in (5, 7, 13, 14) and s_sharp5 >= 0.46 and s_5 < 0.22 and s_b9 < 0.20:
                return r, 2, 2, b, None
            if e in (5, 8, 12) and s_9 >= 0.46 and s_13 >= 0.46 and s_sharp5 < 0.35:
                return r, 2, 12, b, "9(13)"

    if q == 1 and e == 4:
        if (b == 12 or b == r) and s_b3 >= 0.45 and s_13 >= 0.58 and s_b7 < 0.24:
            return r, 1, 0, 12, "m6"
        if s_4 >= 0.58 and s_4 > s_9 + 0.15:
            return r, 1, 10, b, None
        if s_13 >= 0.62 and s_b7 >= 0.40:
            return r, 1, 12, b, None

    return r, q, e, b, None


def _build_tonnetz_matrix() -> np.ndarray:
    phi = np.zeros((12, 6), dtype=np.float32)
    r1, r2, r3 = 1.0, 1.0, 0.5
    for l in range(12):
        phi[l, 0] = r1 * np.sin(l * 7.0 * np.pi / 6.0)
        phi[l, 1] = r1 * np.cos(l * 7.0 * np.pi / 6.0)
        phi[l, 2] = r2 * np.sin(l * 3.0 * np.pi / 2.0)
        phi[l, 3] = r2 * np.cos(l * 3.0 * np.pi / 2.0)
        phi[l, 4] = r3 * np.sin(l * 2.0 * np.pi / 3.0)
        phi[l, 5] = r3 * np.cos(l * 2.0 * np.pi / 3.0)
    return phi


TONNETZ_MATRIX: np.ndarray = _build_tonnetz_matrix()


def encode_crf_skeleton_state_v6(root_id: int, skel14_id: int) -> int:
    if root_id == ROOT_SILENCE_ID:
        return 0
    if 0 <= root_id < 12 and 0 <= skel14_id < N_SKELETONS_V6:
        return 1 + root_id * N_SKELETONS_V6 + skel14_id
    return -100


def decode_crf_skeleton_state_v6(crf_state: int) -> tuple[int, int]:
    if crf_state <= 0:
        return ROOT_SILENCE_ID, -1
    idx = int(crf_state) - 1
    return idx // N_SKELETONS_V6, idx % N_SKELETONS_V6


def build_functional_crf_prior_v6(stay_bonus: float = 2.4) -> np.ndarray:
    prior = np.zeros((N_CRF_STATES_V6, N_CRF_STATES_V6), dtype=np.float32)

    dom_like = (3, 4, 13)
    predom_like = (5, 7, 9)
    tonic_like = (0, 1, 2, 5, 6, 7, 8)
    maj_like = (0, 1, 2)

    for r in range(N_ROOTS):
        base = 1 + r * N_SKELETONS_V6

        prior[base : base + N_SKELETONS_V6, base : base + N_SKELETONS_V6] += 0.30
        for s_dst in (0, 1, 2, 3, 4):
            prior[base + 13, base + s_dst] += 0.25
        for s_src in maj_like:
            for s_dst in (5, 6):
                prior[base + s_src, base + s_dst] += 0.20

        r_down5 = (r + 5) % 12
        b_down5 = 1 + r_down5 * N_SKELETONS_V6
        for s_src in dom_like:
            for s_dst in tonic_like:
                prior[base + s_src, b_down5 + s_dst] = max(prior[base + s_src, b_down5 + s_dst], 0.55)
        for s_src in predom_like:
            for s_dst in dom_like:
                prior[base + s_src, b_down5 + s_dst] = max(prior[base + s_src, b_down5 + s_dst], 0.40)
        for s_src in (0, 2, 5, 7):
            for s_dst in (0, 2, 5, 7):
                prior[base + s_src, b_down5 + s_dst] = max(prior[base + s_src, b_down5 + s_dst], 0.20)

        r_tri = (r + 11) % 12
        b_tri = 1 + r_tri * N_SKELETONS_V6
        for s_src in (3, 4):
            for s_dst in tonic_like:
                prior[base + s_src, b_tri + s_dst] = max(prior[base + s_src, b_tri + s_dst], 0.35)

        r_plagal = (r + 7) % 12
        b_plagal = 1 + r_plagal * N_SKELETONS_V6
        for s_src in (0, 2, 5, 6):
            for s_dst in maj_like:
                prior[base + s_src, b_plagal + s_dst] = max(prior[base + s_src, b_plagal + s_dst], 0.25)
        prior[base + 6, b_plagal + 0] = max(prior[base + 6, b_plagal + 0], 0.40)
        prior[base + 6, b_plagal + 2] = max(prior[base + 6, b_plagal + 2], 0.40)

        for delta in (-2, -1, 1, 2):
            r_step = (r + delta) % 12
            b_step = 1 + r_step * N_SKELETONS_V6
            block = prior[base : base + N_SKELETONS_V6, b_step : b_step + N_SKELETONS_V6]
            np.maximum(block, 0.12, out=block)

    np.fill_diagonal(prior, float(stay_bonus))
    return prior
