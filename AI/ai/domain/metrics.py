from __future__ import annotations

import numpy as np

from ai.domain.music_theory.vocabulary import (
    N_INVERSIONS_V6,
    N_SKELETONS_V6,
    N_TENSIONS_V6,
    ROOT_SILENCE_ID,
)

ROOT_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
QUALITY_NAMES = ["major", "minor", "dominant", "diminished", "sus2", "sus4"]
EXT_NAMES = [
    "none", "b5", "#5", "maj7", "min7", "dom7", "add9", "b9", "nat9",
    "#9", "nat11", "#11", "nat13", "b13", "alt",
]
BASS_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B", "none"]

_DIATONIC_MAJ_SET = {
    (0, 0), (2, 1), (4, 1), (5, 0), (7, 0), (7, 2), (7, 4), (7, 5),
    (9, 1), (11, 3), (0, 4), (0, 5), (5, 4),
}
_DIATONIC_MIN_SET = {
    (0, 1), (2, 3), (3, 0), (5, 1), (7, 1), (7, 2), (7, 0), (8, 0),
    (10, 0), (10, 2), (11, 3),
}


def _masked(pred: np.ndarray, true: np.ndarray, ignore: int = -100):
    mask = true != ignore
    return pred[mask], true[mask]


def _accuracy_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(y_true == y_pred))


def _binary_f1_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    denom = 2 * tp + fp + fn
    return float((2.0 * tp) / denom) if denom > 0 else 0.0


def _macro_f1_np(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int] | None = None) -> float:
    if len(y_true) == 0:
        return 0.0
    if labels is None:
        lbls = sorted(set(np.unique(y_true).tolist()) | set(np.unique(y_pred).tolist()))
    else:
        lbls = labels
    if not lbls:
        return 0.0
    scores: list[float] = []
    for c in lbls:
        yt_c = y_true == c
        yp_c = y_pred == c
        tp = int(np.sum(yt_c & yp_c))
        fp = int(np.sum((~yt_c) & yp_c))
        fn = int(np.sum(yt_c & (~yp_c)))
        denom = 2 * tp + fp + fn
        scores.append((2.0 * tp) / denom if denom > 0 else 0.0)
    return float(np.mean(scores))


def compute_v6_metrics(
    root_pred: np.ndarray,
    root_true: np.ndarray,
    skel_pred: np.ndarray,
    skel_true: np.ndarray,
    tension_pred: np.ndarray,
    tension_true: np.ndarray,
    tension_valid: np.ndarray,
    inv_pred: np.ndarray,
    inv_true: np.ndarray,
    bass_pred: np.ndarray,
    bass_true: np.ndarray,
    true_bass_pred: np.ndarray,
    true_bass_true: np.ndarray,
    key_pred: np.ndarray | None = None,
    key_true: np.ndarray | None = None,
    bnd_prob: np.ndarray | None = None,
    bnd_true: np.ndarray | None = None,
    chord_dur_ms: np.ndarray | None = None,
) -> dict[str, float]:
    res: dict[str, float] = {}

    chord_mask = (root_true >= 0) & (root_true < 12)
    res["root_acc"] = _accuracy_score_np(root_true[chord_mask], root_pred[chord_mask]) if chord_mask.any() else 0.0

    sil_mask = root_true == ROOT_SILENCE_ID
    if sil_mask.any():
        res["silence_acc"] = float((root_pred[sil_mask] == ROOT_SILENCE_ID).mean())

    sk_mask = chord_mask & (skel_true >= 0) & (skel_true < N_SKELETONS_V6)
    if sk_mask.any():
        sk_ok = (root_pred[sk_mask] == root_true[sk_mask]) & (skel_pred[sk_mask] == skel_true[sk_mask])
        res["skel14_acc"] = float(sk_ok.mean())
        res["skeleton_acc"] = res["skel14_acc"]
        is_six_t = ((skel_true[sk_mask] == 1) | (skel_true[sk_mask] == 6)).astype(int)
        is_six_p = ((skel_pred[sk_mask] == 1) | (skel_pred[sk_mask] == 6)).astype(int)
        res["sixth_chord_f1"] = _binary_f1_np(is_six_t, is_six_p) if is_six_t.any() else 0.0
    else:
        res["skel14_acc"] = 0.0
        res["skeleton_acc"] = 0.0
        res["sixth_chord_f1"] = 0.0

    if chord_dur_ms is not None:
        short_mask = sk_mask & (chord_dur_ms > 0.0) & (chord_dur_ms <= 800.0)
        if short_mask.any():
            res["short_passing_chord_f1"] = float(
                ((root_pred[short_mask] == root_true[short_mask]) & (skel_pred[short_mask] == skel_true[short_mask])).mean()
            )
        else:
            res["short_passing_chord_f1"] = res["skel14_acc"]
    else:
        res["short_passing_chord_f1"] = res["skel14_acc"]

    tv = chord_mask & tension_valid.astype(bool)
    if tv.any():
        tp = (tension_pred[tv] > 0.5).astype(int)
        tt = (tension_true[tv] > 0.5).astype(int)
        per_t = [_binary_f1_np(tt[:, i], tp[:, i]) for i in range(N_TENSIONS_V6) if tt[:, i].any()]
        res["tension_macro_f1"] = float(np.mean(per_t)) if per_t else 0.0
    else:
        res["tension_macro_f1"] = 0.0

    tb_mask = (true_bass_true >= 0) & (true_bass_true < 12)
    res["true_bass_acc"] = _accuracy_score_np(true_bass_true[tb_mask], true_bass_pred[tb_mask]) if tb_mask.any() else 0.0

    bp, bt = _masked(bass_pred, bass_true)
    res["bass_acc"] = _accuracy_score_np(bt, bp) if len(bt) else 0.0
    slash_mask = (bass_true >= 0) & (bass_true < 12)
    if slash_mask.any():
        res["bass_slash_acc"] = _accuracy_score_np(bass_true[slash_mask], bass_pred[slash_mask])
        res["bass_slash_f1"] = _macro_f1_np(bass_true[slash_mask], bass_pred[slash_mask], labels=list(range(12)))
    else:
        res["bass_slash_acc"] = 0.0
        res["bass_slash_f1"] = 0.0

    inv_mask = (inv_true >= 0) & (inv_true < N_INVERSIONS_V6)
    if inv_mask.any():
        res["slash_inv1_f1"] = _binary_f1_np(
            (inv_true[inv_mask] == 1).astype(int), (inv_pred[inv_mask] == 1).astype(int)
        )
    else:
        res["slash_inv1_f1"] = 0.0

    if bnd_prob is not None and bnd_true is not None:
        bt_bin = (bnd_true >= 0.5).astype(int)
        bp_bin = (bnd_prob >= 0.45).astype(int)
        res["boundary_f1"] = _binary_f1_np(bt_bin, bp_bin) if bt_bin.any() else 0.0

    if key_pred is not None and key_true is not None:
        kp, kt = _masked(key_pred, key_true)
        if len(kt):
            exact_k = kp == kt
            rel_maj = (kt - 12 + 3) % 12
            rel_min = 12 + ((kt + 9) % 12)
            rel_eq = np.where(kt < 12, kp == rel_min, kp == rel_maj)
            res["key_acc"] = float(exact_k.mean())
            res["key_rel_acc"] = float((exact_k | rel_eq).mean())

    exact_mask = sk_mask & tv & (bass_true != -100)
    if exact_mask.any():
        tp_m = (tension_pred[exact_mask] > 0.5).astype(int)
        tt_m = (tension_true[exact_mask] > 0.5).astype(int)
        exact_ok = (
            (root_pred[exact_mask] == root_true[exact_mask])
            & (skel_pred[exact_mask] == skel_true[exact_mask])
            & np.all(tp_m == tt_m, axis=-1)
            & (bass_pred[exact_mask] == bass_true[exact_mask])
        )
        res["chord_acc"] = float(exact_ok.mean())
    else:
        res["chord_acc"] = res["skel14_acc"]

    res["composite_val_score"] = float(
        0.30 * res["skel14_acc"]
        + 0.25 * res["short_passing_chord_f1"]
        + 0.20 * res["bass_slash_f1"]
        + 0.15 * res["tension_macro_f1"]
        + 0.10 * res["sixth_chord_f1"]
    )
    return res


def compute_metrics(
    root_pred: np.ndarray,
    root_true: np.ndarray,
    qual_pred: np.ndarray,
    qual_true: np.ndarray,
    ext_pred: np.ndarray,
    ext_true: np.ndarray,
    bass_pred: np.ndarray | None = None,
    bass_true: np.ndarray | None = None,
    skel_pred: np.ndarray | None = None,
    skel_true: np.ndarray | None = None,
    key_pred: np.ndarray | None = None,
    key_true: np.ndarray | None = None,
    true_bass_pred: np.ndarray | None = None,
    true_bass_true: np.ndarray | None = None,
) -> dict[str, float]:
    results: dict[str, float] = {}

    chord_root_mask = (root_true >= 0) & (root_true < 12)
    if chord_root_mask.sum() > 0:
        rt_c, rp_c = root_true[chord_root_mask], root_pred[chord_root_mask]
        results["root_acc"] = _accuracy_score_np(rt_c, rp_c)
        results["root_f1_macro"] = _macro_f1_np(rt_c, rp_c, labels=list(range(12)))
    else:
        results["root_acc"] = 0.0
        results["root_f1_macro"] = 0.0

    sil_mask = root_true == ROOT_SILENCE_ID
    if sil_mask.sum() > 0:
        results["silence_acc"] = float((root_pred[sil_mask] == ROOT_SILENCE_ID).mean())

    qp, qt = _masked(qual_pred, qual_true)
    if len(qt) > 0:
        results["quality_acc"] = _accuracy_score_np(qt, qp)
        results["quality_f1_macro"] = _macro_f1_np(qt, qp, labels=list(range(6)))
    else:
        results["quality_acc"] = 0.0
        results["quality_f1_macro"] = 0.0

    ep, et = _masked(ext_pred, ext_true)
    if len(et) > 0:
        results["ext_acc"] = _accuracy_score_np(et, ep)
        results["ext_f1_macro"] = _macro_f1_np(et, ep, labels=list(range(15)))
    else:
        results["ext_acc"] = 0.0
        results["ext_f1_macro"] = 0.0

    if bass_pred is not None and bass_true is not None:
        bp, bt = _masked(bass_pred, bass_true)
        if len(bt) > 0:
            results["bass_acc"] = _accuracy_score_np(bt, bp)
            results["bass_f1_macro"] = _macro_f1_np(bt, bp, labels=None)
        else:
            results["bass_acc"] = 0.0
            results["bass_f1_macro"] = 0.0

        slash_mask = (bass_true >= 0) & (bass_true < 12)
        if slash_mask.sum() > 0:
            sp, st = bass_pred[slash_mask], bass_true[slash_mask]
            results["bass_slash_acc"] = _accuracy_score_np(st, sp)
            results["bass_slash_f1"] = _macro_f1_np(st, sp, labels=list(range(12)))
        else:
            results["bass_slash_acc"] = 0.0
            results["bass_slash_f1"] = 0.0

    if skel_pred is not None and skel_true is not None:
        sk_mask = (root_true >= 0) & (root_true < 12) & (skel_true >= 0)
        if sk_mask.sum() > 0:
            skel_ok = (root_pred[sk_mask] == root_true[sk_mask]) & (skel_pred[sk_mask] == skel_true[sk_mask])
            results["skeleton_acc"] = float(skel_ok.mean())

    if true_bass_pred is not None and true_bass_true is not None:
        tb_mask = (true_bass_true >= 0) & (true_bass_true < 12)
        if tb_mask.sum() > 0:
            results["true_bass_acc"] = _accuracy_score_np(true_bass_true[tb_mask], true_bass_pred[tb_mask])

    if key_pred is not None and key_true is not None:
        kp, kt = _masked(key_pred, key_true)
        if len(kt) > 0:
            exact_k = kp == kt
            rel_maj_for_min = (kt - 12 + 3) % 12
            rel_min_for_maj = 12 + ((kt + 9) % 12)
            rel_equiv = np.where(kt < 12, kp == rel_min_for_maj, kp == rel_maj_for_min)
            results["key_acc"] = float(exact_k.mean())
            results["key_rel_acc"] = float((exact_k | rel_equiv).mean())

        dia_mask = (root_true >= 0) & (root_true < 12) & (qual_true >= 0) & (key_true >= 0) & (root_pred >= 0) & (root_pred < 12) & (qual_pred >= 0)
        if dia_mask.sum() > 0:
            rt_d = root_true[dia_mask]
            qt_d = qual_true[dia_mask]
            rp_d = root_pred[dia_mask]
            qp_d = qual_pred[dia_mask]
            kt_d = key_true[dia_mask]
            tonic = kt_d % 12
            is_maj = kt_d < 12
            true_dia = np.zeros(len(rt_d), dtype=bool)
            pred_nondia = np.zeros(len(rt_d), dtype=bool)
            for idx_i in range(len(rt_d)):
                d_set = _DIATONIC_MAJ_SET if is_maj[idx_i] else _DIATONIC_MIN_SET
                true_dia[idx_i] = ((int(rt_d[idx_i] - tonic[idx_i]) % 12), int(qt_d[idx_i])) in d_set
                pred_nondia[idx_i] = ((int(rp_d[idx_i] - tonic[idx_i]) % 12), int(qp_d[idx_i])) not in d_set
            if true_dia.sum() > 0:
                results["out_of_key_hallucination"] = float(pred_nondia[true_dia].mean())

    mask_all = (root_true >= 0) & (root_true < 12) & (qual_true != -100) & (ext_true != -100)
    if bass_pred is not None and bass_true is not None:
        mask_all = mask_all & (bass_true != -100)
        if mask_all.sum() > 0:
            chord_correct = (
                (root_pred[mask_all] == root_true[mask_all])
                & (qual_pred[mask_all] == qual_true[mask_all])
                & (ext_pred[mask_all] == ext_true[mask_all])
                & (bass_pred[mask_all] == bass_true[mask_all])
            )
            results["chord_acc"] = float(chord_correct.mean())
            triad_ext_correct = (
                (root_pred[mask_all] == root_true[mask_all])
                & (qual_pred[mask_all] == qual_true[mask_all])
                & (ext_pred[mask_all] == ext_true[mask_all])
            )
            results["chord_no_bass_acc"] = float(triad_ext_correct.mean())
        else:
            results["chord_acc"] = 0.0
            results["chord_no_bass_acc"] = 0.0
    else:
        if mask_all.sum() > 0:
            chord_correct = (
                (root_pred[mask_all] == root_true[mask_all])
                & (qual_pred[mask_all] == qual_true[mask_all])
                & (ext_pred[mask_all] == ext_true[mask_all])
            )
            results["chord_acc"] = float(chord_correct.mean())
        else:
            results["chord_acc"] = 0.0

    return results


def per_class_recall(
    pred: np.ndarray, true: np.ndarray, n_classes: int, ignore: int = -100
) -> dict[int, float]:
    p, t = _masked(pred, true, ignore)
    recalls = {}
    for c in range(n_classes):
        mask_c = t == c
        if mask_c.sum() == 0:
            recalls[c] = float("nan")
        else:
            recalls[c] = float((p[mask_c] == c).mean())
    return recalls


def build_confusion_matrix(
    pred: np.ndarray, true: np.ndarray, n_classes: int, ignore: int = -100
) -> np.ndarray:
    p, t = _masked(pred, true, ignore)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    if len(t) == 0:
        return cm
    valid = (t >= 0) & (t < n_classes) & (p >= 0) & (p < n_classes)
    if valid.any():
        np.add.at(cm, (t[valid], p[valid]), 1)
    return cm


def format_report(metrics: dict[str, float]) -> str:
    lines = []
    for k in sorted(metrics):
        v = metrics[k]
        lines.append(f"{k:28s}: {v:.4f}")
    return "\n".join(lines)
