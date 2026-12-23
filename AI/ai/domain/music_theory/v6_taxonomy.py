from __future__ import annotations

import re

import numpy as np

from ai.domain.music_theory.harmonics import resolve_power_chord_quality_by_key
from ai.domain.music_theory.vocabulary import (
    BASS_NONE_ID,
    N_SKELETONS_V6,
    ROOT_NAMES,
    ROOT_NAMES_FLAT,
    ROOT_SILENCE_ID,
    SKEL14_CORE_INTERVALS,
    TENSION_BIT_V6,
    TENSION_SEMITONES_V6,
)

_V6_NOTE_TO_ID: dict[str, int] = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8,
    "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11,
}
_V6_NAT_PITCH: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_V6_NOTE_RE = re.compile(r"^([A-G])([#b]*)$")
_V6_REST_RE = re.compile(r"^([^()]*)(?:\(([^()]*)\))?$")
_V6_BASS_INTERVALS: dict[str, int] = {
    "1": 0, "b2": 1, "2": 2, "#2": 3, "b3": 3, "3": 4, "#3": 5,
    "4": 5, "#4": 6, "b5": 6, "5": 7, "#5": 8, "b6": 8, "6": 9, "#6": 10, "b7": 10, "7": 11,
}


def compute_inversion_id_v6(root_id: int, bass_id: int, skel14_id: int) -> int:
    if root_id < 0 or root_id >= 12:
        return -1
    if bass_id < 0 or bass_id >= 12 or bass_id == root_id:
        return 0
    iv = (bass_id - root_id) % 12
    if skel14_id in (0, 1, 2, 3, 4, 11) and iv == 4:
        return 1
    if skel14_id in (5, 6, 7, 8, 9, 10) and iv == 3:
        return 1
    if skel14_id == 12 and iv == 2:
        return 1
    if skel14_id == 13 and iv == 5:
        return 1
    if skel14_id in (9, 10) and iv == 6:
        return 2
    if skel14_id == 11 and iv == 8:
        return 2
    if skel14_id not in (9, 10, 11) and iv == 7:
        return 2
    if skel14_id == 4 and iv in (6, 8):
        return 2
    if skel14_id in (2, 8) and iv == 11:
        return 3
    if skel14_id in (3, 4, 7, 9, 13) and iv == 10:
        return 3
    if skel14_id in (1, 6, 10) and iv == 9:
        return 3
    return 4


def parse_v6_label_targets(
    label_raw: str | None,
    root_id: int | None = None,
    quality_id: int | None = None,
    ext_id: int | None = None,
    bass_id: int | None = None,
) -> dict[str, int | bool]:
    b_in = BASS_NONE_ID if bass_id is None else int(bass_id)

    def _fallback(r_fb: int | None) -> dict[str, int | bool]:
        if r_fb is None or r_fb < 0:
            return dict(root_id=-1, skel14_id=-1, tension_mask=0, tension_valid=False, bass_id=BASS_NONE_ID, inversion_id=-1, missing_third=False)
        if r_fb == ROOT_SILENCE_ID:
            return dict(root_id=12, skel14_id=-1, tension_mask=0, tension_valid=False, bass_id=BASS_NONE_ID, inversion_id=-1, missing_third=False)
        b_use = b_in if (0 <= b_in < 12 and b_in != r_fb) else BASS_NONE_ID
        if quality_id is None or quality_id < 0 or quality_id > 5:
            return dict(root_id=r_fb, skel14_id=-1, tension_mask=0, tension_valid=False, bass_id=b_use, inversion_id=compute_inversion_id_v6(r_fb, b_use, -1), missing_third=True)
        q, e = int(quality_id), (-1 if ext_id is None else int(ext_id))
        tm, valid = 0, True
        if q == 0:
            sk = {0: 0, 1: 0, 2: 11, 3: 2, 6: 0, 8: 2, 10: 0, 11: 2, 12: 2}.get(e, 0)
            if e == 6 or e == 8:
                tm = TENSION_BIT_V6["9"]
            elif e == 10:
                tm = TENSION_BIT_V6["4_11"]
            elif e == 11:
                tm = TENSION_BIT_V6["#11"]
            elif e == 12:
                tm = TENSION_BIT_V6["9"] | TENSION_BIT_V6["6_13"]
            elif e < 0:
                valid = False
        elif q == 1:
            sk = {0: 5, 3: 8, 4: 7, 6: 5, 7: 7, 8: 7, 10: 7, 11: 7, 12: 7, 13: 7}.get(e, 5)
            if e == 6 or e == 8:
                tm = TENSION_BIT_V6["9"]
            elif e == 10:
                tm = TENSION_BIT_V6["9"] | TENSION_BIT_V6["4_11"]
            elif e == 12:
                tm = TENSION_BIT_V6["9"] | TENSION_BIT_V6["6_13"]
            elif e < 0:
                valid = False
        elif q == 2:
            if e == 10:
                sk, tm = 13, TENSION_BIT_V6["9"] | TENSION_BIT_V6["4_11"]
            elif e in (1, 2, 7, 9, 13, 14):
                sk = 4
                tm = {
                    1: TENSION_BIT_V6["#11"],
                    2: TENSION_BIT_V6["b13_#5"],
                    7: TENSION_BIT_V6["b9"],
                    9: TENSION_BIT_V6["#9"],
                    13: TENSION_BIT_V6["b13_#5"],
                    14: TENSION_BIT_V6["b9"] | TENSION_BIT_V6["#9"] | TENSION_BIT_V6["b13_#5"],
                }[e]
            else:
                sk = 3
                if e == 8:
                    tm = TENSION_BIT_V6["9"]
                elif e == 11:
                    tm = TENSION_BIT_V6["#11"]
                elif e == 12:
                    tm = TENSION_BIT_V6["9"] | TENSION_BIT_V6["6_13"]
                elif e < 0:
                    valid = False
        elif q == 3:
            sk = 9 if e == 4 else 10
            valid = e >= 0
        elif q == 4:
            sk = 12
            valid = e >= 0
        else:
            sk = 13
            tm = TENSION_BIT_V6["4_11"] if e >= 0 else 0
            if e == 8:
                tm |= TENSION_BIT_V6["9"]
            elif e == 12:
                tm |= TENSION_BIT_V6["9"] | TENSION_BIT_V6["6_13"]
            elif e < 0:
                valid = False
        return dict(
            root_id=r_fb, skel14_id=sk, tension_mask=tm, tension_valid=valid,
            bass_id=b_use, inversion_id=compute_inversion_id_v6(r_fb, b_use, sk), missing_third=False,
        )

    if label_raw is None or (isinstance(label_raw, float) and np.isnan(label_raw)):
        return _fallback(root_id)
    raw = str(label_raw).strip()
    if raw in ("", "N", "X", "N.C.", "NC"):
        return dict(root_id=12, skel14_id=-1, tension_mask=0, tension_valid=False, bass_id=BASS_NONE_ID, inversion_id=-1, missing_third=False)

    head = raw
    bid = BASS_NONE_ID
    if "/" in raw:
        h_part, _, b_part = raw.rpartition("/")
        if ")" not in b_part:
            head = h_part
            b_tok = b_part.strip()
            root_tok_tmp = head.partition(":")[0].strip()
            m_rt = _V6_NOTE_RE.match(root_tok_tmp)
            if m_rt:
                r_tmp = (_V6_NAT_PITCH[m_rt.group(1)] + sum(1 if c == "#" else -1 for c in m_rt.group(2))) % 12
                if b_tok in _V6_BASS_INTERVALS:
                    iv = _V6_BASS_INTERVALS[b_tok]
                    bid = BASS_NONE_ID if iv == 0 else ((r_tmp + iv) % 12)
                elif b_tok in _V6_NOTE_TO_ID:
                    cand = _V6_NOTE_TO_ID[b_tok]
                    bid = BASS_NONE_ID if cand == r_tmp else cand

    root_tok, _, rest = head.partition(":")
    m_r = _V6_NOTE_RE.match(root_tok.strip())
    if not m_r:
        return _fallback(root_id)
    rid = (_V6_NAT_PITCH[m_r.group(1)] + sum(1 if c == "#" else -1 for c in m_r.group(2))) % 12
    if bid == BASS_NONE_ID and 0 <= b_in < 12 and b_in != rid:
        bid = b_in

    m = _V6_REST_RE.match(rest.strip())
    if not m:
        return _fallback(rid)
    sh = m.group(1).strip()
    degs = [d.strip() for d in (m.group(2) or "").split(",") if d.strip() and not d.strip().startswith("*")]
    dset = set(degs)

    if sh in ("5", "1") or (sh == "" and degs and dset <= {"1", "5"}):
        return dict(root_id=rid, skel14_id=-1, tension_mask=0, tension_valid=False, bass_id=bid, inversion_id=compute_inversion_id_v6(rid, bid, -1), missing_third=True)

    def _dt(tokens: list[str], minor: bool = False) -> int:
        tm = 0
        for tok in tokens:
            if tok in ("b9", "b2") and not minor:
                tm |= TENSION_BIT_V6["b9"]
            elif tok in ("9", "2"):
                tm |= TENSION_BIT_V6["9"]
            elif tok in ("#9", "#2") and not minor:
                tm |= TENSION_BIT_V6["#9"]
            elif tok in ("11", "4"):
                tm |= TENSION_BIT_V6["4_11"]
            elif tok in ("#11", "#4", "b5") and not minor:
                tm |= TENSION_BIT_V6["#11"]
            elif tok in ("b13", "#5", "b6") and not minor:
                tm |= TENSION_BIT_V6["b13_#5"]
            elif tok in ("13", "6"):
                tm |= TENSION_BIT_V6["6_13"]
        return tm

    def _ret(sk: int, tm: int) -> dict[str, int | bool]:
        return dict(root_id=rid, skel14_id=sk, tension_mask=tm, tension_valid=True, bass_id=bid, inversion_id=compute_inversion_id_v6(rid, bid, sk), missing_third=False)

    if sh in ("6", "maj6"):
        return _ret(1, TENSION_BIT_V6["6_13"] | _dt(degs, False))
    if sh == "min6":
        return _ret(6, TENSION_BIT_V6["6_13"] | _dt(degs, True))

    if sh == "" and degs:
        has_3, has_b3 = "3" in dset, "b3" in dset
        has_7, has_b7, has_bb7 = "7" in dset, "b7" in dset, "bb7" in dset
        has_b5, has_s5 = "b5" in dset, "#5" in dset
        has_4 = ("4" in dset) or ("11" in dset)
        has_2 = ("2" in dset) or ("9" in dset)
        has_6 = ("6" in dset) or ("13" in dset)
        if has_b3:
            if has_b5:
                return _ret(9, _dt([d for d in degs if d != "b5"], True)) if (has_b7 and not has_bb7) else _ret(10, 0)
            if has_7:
                return _ret(8, _dt(degs, True))
            if has_b7:
                return _ret(7, _dt(degs, True))
            if has_6:
                return _ret(6, TENSION_BIT_V6["6_13"] | _dt(degs, True))
            return _ret(5, _dt(degs, True))
        if has_3:
            if has_b7:
                if has_4 and not ({"b9", "#9", "#11", "b5", "#5", "b13"} & dset):
                    return _ret(13, TENSION_BIT_V6["4_11"] | (TENSION_BIT_V6["9"] if has_2 else 0) | (TENSION_BIT_V6["6_13"] if has_6 else 0))
                sk = 4 if ({"b9", "#9", "b5", "#5", "b13"} & dset) else 3
                return _ret(sk, _dt(degs, False))
            if has_7:
                return _ret(2, _dt([d for d in degs if d not in ("4", "11")], False))
            if has_6:
                return _ret(1, TENSION_BIT_V6["6_13"] | _dt(degs, False))
            if has_s5 and not has_b5:
                return _ret(11, 0)
            return _ret(0, _dt([d for d in degs if d not in ("b5", "#5", "b9", "#9", "b13")], False))
        if has_4:
            return _ret(13, TENSION_BIT_V6["4_11"] | _dt(degs, False))
        if has_2:
            return _ret(12, 0)

    if sh in ("", "maj"):
        if "b7" in dset:
            return _ret(4 if ({"b9", "#9", "b5", "#5", "b13"} & dset) else 3, _dt(degs, False))
        if "7" in dset:
            return _ret(2, _dt([d for d in degs if d not in ("4", "11")], False))
        if "6" in dset or "13" in dset:
            return _ret(1, TENSION_BIT_V6["6_13"] | _dt(degs, False))
        if "#5" in dset and "b5" not in dset:
            return _ret(11, 0)
        return _ret(0, _dt([d for d in degs if d not in ("b5", "#5", "b9", "#9", "b13")], False))
    if sh in ("min", "m"):
        if "b5" in dset:
            return _ret(9 if "b7" in dset else 10, _dt([d for d in degs if d != "b5"], True))
        if "7" in dset:
            return _ret(8, _dt(degs, True))
        if "b7" in dset:
            return _ret(7, _dt(degs, True))
        if "6" in dset or "13" in dset:
            return _ret(6, TENSION_BIT_V6["6_13"] | _dt(degs, True))
        return _ret(5, _dt(degs, True))
    if sh == "maj7":
        return _ret(2, _dt([d for d in degs if d not in ("4", "11")], False))
    if sh in ("maj9", "maj11"):
        return _ret(2, TENSION_BIT_V6["9"] | _dt([d for d in degs if d not in ("4", "11")], False))
    if sh == "maj13":
        return _ret(2, TENSION_BIT_V6["9"] | TENSION_BIT_V6["6_13"] | _dt([d for d in degs if d not in ("4", "11")], False))
    if sh == "min7":
        return _ret(9 if "b5" in dset else 7, _dt([d for d in degs if d != "b5"], True))
    if sh == "min9":
        return _ret(7, TENSION_BIT_V6["9"] | _dt(degs, True))
    if sh == "min11":
        return _ret(9 if "b5" in dset else 7, TENSION_BIT_V6["9"] | TENSION_BIT_V6["4_11"] | _dt([d for d in degs if d != "b5"], True))
    if sh == "min13":
        return _ret(7, TENSION_BIT_V6["9"] | TENSION_BIT_V6["6_13"] | _dt(degs, True))
    if sh == "minmaj7":
        return _ret(8, _dt(degs, True))
    if sh == "hdim7":
        return _ret(9, _dt(degs, True))
    if sh in ("dim", "dim7"):
        return _ret(10, 0)
    if sh == "aug":
        return _ret(11, 0)
    if sh == "aug7":
        return _ret(4, TENSION_BIT_V6["b13_#5"] | _dt(degs, False))
    if sh in ("7", "9", "13"):
        base_tm = TENSION_BIT_V6["9"] if sh == "9" else ((TENSION_BIT_V6["9"] | TENSION_BIT_V6["6_13"]) if sh == "13" else 0)
        tm = base_tm | _dt(degs, False)
        alt_bits = TENSION_BIT_V6["b9"] | TENSION_BIT_V6["#9"] | TENSION_BIT_V6["b13_#5"]
        return _ret(4 if ((tm & alt_bits) or ("b5" in dset)) else 3, tm)
    if sh == "11":
        return _ret(13, TENSION_BIT_V6["9"] | TENSION_BIT_V6["4_11"] | _dt(degs, False))
    if sh in ("sus2", "7sus2"):
        return _ret(12, 0)
    if sh in ("sus", "sus4", "7sus4", "9sus4"):
        base_tm = TENSION_BIT_V6["4_11"] | (TENSION_BIT_V6["9"] if sh == "9sus4" else 0)
        return _ret(13, base_tm | _dt(degs, False))

    return _fallback(rid)


def chord_chroma_targets_v6(
    root_id: int,
    skel14_id: int,
    tension_mask: int = 0,
    bass_id: int = BASS_NONE_ID,
) -> tuple[np.ndarray, np.ndarray]:
    shell = np.zeros(12, dtype=np.float32)
    full = np.zeros(12, dtype=np.float32)
    if root_id < 0 or root_id >= 12:
        return shell, full

    if 0 <= skel14_id < N_SKELETONS_V6:
        for iv in SKEL14_CORE_INTERVALS[skel14_id]:
            pc = (root_id + iv) % 12
            shell[pc] = 1.0
            full[pc] = 1.0
        if skel14_id == 13 and (tension_mask & (TENSION_BIT_V6["9"] | TENSION_BIT_V6["b9"] | TENSION_BIT_V6["6_13"])):
            shell[(root_id + 10) % 12] = 1.0
            full[(root_id + 10) % 12] = 1.0
        for b_idx, sem in enumerate(TENSION_SEMITONES_V6):
            if tension_mask & (1 << b_idx):
                full[(root_id + sem) % 12] = 1.0
    else:
        shell[root_id] = 1.0
        full[root_id] = 1.0
        full[(root_id + 7) % 12] = 1.0

    if 0 <= bass_id < 12:
        shell[bass_id] = 1.0
        full[bass_id] = 1.0

    return shell, full


def assemble_v6_chord_name(
    root_id: int,
    skel14_id: int,
    tensions: np.ndarray | int = 0,
    bass_id: int = BASS_NONE_ID,
    prefer_flats: bool = False,
    threshold: float = 0.45,
    rel_sustain: np.ndarray | None = None,
    key_id: int | None = None,
) -> str:
    if root_id < 0 or root_id >= 12 or skel14_id < 0 or skel14_id >= N_SKELETONS_V6:
        return "N"

    names = ROOT_NAMES_FLAT if prefer_flats else ROOT_NAMES
    r = int(root_id)
    sk = int(skel14_id)
    b = int(bass_id) if (0 <= int(bass_id) < 12 and int(bass_id) != r) else BASS_NONE_ID

    if isinstance(tensions, (int, np.integer)):
        mask = int(tensions)
        t_b9 = bool(mask & 1)
        t_9 = bool(mask & 2)
        t_s9 = bool(mask & 4)
        t_11 = bool(mask & 8)
        t_s11 = bool(mask & 16)
        t_b13 = bool(mask & 32)
        t_13 = bool(mask & 64)
    else:
        tp = np.asarray(tensions, dtype=np.float32)
        t_b9 = bool(tp[0] >= threshold)
        t_9 = bool(tp[1] >= threshold)
        t_s9 = bool(tp[2] >= threshold)
        t_11 = bool(tp[3] >= threshold)
        t_s11 = bool(tp[4] >= threshold)
        t_b13 = bool(tp[5] >= threshold)
        t_13 = bool(tp[6] >= threshold)

    if rel_sustain is not None and sk in (0, 5) and b == BASS_NONE_ID:
        s3, sb3, s5 = float(rel_sustain[4]), float(rel_sustain[3]), float(rel_sustain[7])
        if s3 < 0.16 and sb3 < 0.16 and abs(s3 - sb3) < 0.08 and s5 >= 0.30:
            q_dia = resolve_power_chord_quality_by_key(r, key_id, default_qual=(0 if sk == 0 else 1))
            sk = 0 if q_dia == 0 else 5

    if sk == 9 and b == (r + 3) % 12:
        r = b
        sk = 6
        b = BASS_NONE_ID

    suffix = ""
    if sk == 0:
        if t_11 and not t_9:
            suffix = "add4"
        elif t_9:
            suffix = "add9"
    elif sk == 1:
        suffix = "6/9" if t_9 else "6"
    elif sk == 2:
        if t_s11 and t_9:
            suffix = "maj9#11"
        elif t_s11:
            suffix = "maj7#11"
        elif t_13:
            suffix = "maj13"
        elif t_9:
            suffix = "maj9"
        else:
            suffix = "maj7"
    elif sk == 3:
        if t_s11 and t_13:
            suffix = "13#11"
        elif t_s11 and t_9:
            suffix = "9#11"
        elif t_s11:
            suffix = "7#11"
        elif t_13 and t_9:
            suffix = "9(13)"
        elif t_13:
            suffix = "13"
        elif t_9:
            suffix = "9"
        else:
            suffix = "7"
    elif sk == 4:
        alts: list[str] = []
        if t_s11:
            alts.append("b5")
        if t_b13:
            alts.append("#5")
        if t_b9:
            alts.append("b9")
        if t_s9:
            alts.append("#9")
        if t_b9 and t_13 and not t_b13 and not t_s9:
            suffix = "13b9"
        elif len(alts) >= 3:
            suffix = "7alt"
        elif len(alts) == 2:
            suffix = f"7({','.join(alts)})"
        elif len(alts) == 1:
            suffix = "7b13" if (alts[0] == "#5" and rel_sustain is not None and float(rel_sustain[7]) >= 0.35) else f"7{alts[0]}"
        else:
            suffix = "7alt"
    elif sk == 5:
        if t_11 and not t_9:
            suffix = "madd4"
        elif t_9:
            suffix = "madd9"
        else:
            suffix = "m"
    elif sk == 6:
        suffix = "m6/9" if t_9 else "m6"
    elif sk == 7:
        if t_13:
            suffix = "m13"
        elif t_11:
            suffix = "m11"
        elif t_9:
            suffix = "m9"
        else:
            suffix = "m7"
    elif sk == 8:
        suffix = "m(maj9)" if t_9 else "m(maj7)"
    elif sk == 9:
        suffix = "m11b5" if t_11 else "m7b5"
    elif sk == 10:
        if rel_sustain is not None and float(rel_sustain[9]) >= 0.42:
            suffix = "dim7"
        else:
            suffix = "dim"
    elif sk == 11:
        suffix = "aug"
    elif sk == 12:
        suffix = "sus2"
    elif sk == 13:
        if t_b9 and t_13:
            suffix = "13b9sus4"
        elif t_b9:
            suffix = "7b9sus4"
        elif t_13:
            suffix = "13sus4"
        elif t_9:
            suffix = "9sus4"
        elif rel_sustain is not None and float(rel_sustain[10]) >= 0.38:
            suffix = "7sus4"
        else:
            suffix = "sus4"

    chord_str = f"{names[r]}{suffix}"
    if b != BASS_NONE_ID:
        chord_str = f"{chord_str}/{names[b]}"
    return chord_str
