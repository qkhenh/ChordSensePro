from __future__ import annotations

import numpy as np

N_ROOTS: int = 12
ROOT_SILENCE_ID: int = 12
N_ROOT_CLASSES_V5: int = 13
BASS_NONE_ID: int = 12
N_BASS_CLASSES: int = 13
N_KEYS: int = 24

ROOT_NAMES: list[str] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
ROOT_NAMES_FLAT: list[str] = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
KEY_DISPLAY_NAMES: list[str] = [f"{n} major" for n in ROOT_NAMES_FLAT] + [f"{n}m" for n in ROOT_NAMES_FLAT]

QUALITY_NAMES: list[str] = ["maj", "min", "dom", "dim", "sus2", "sus4"]
EXT_NAMES: list[str] = ["", "b5", "#5", "maj7", "m7", "7", "add9", "b9", "9", "#9", "11", "#11", "13", "b13", "alt"]
ULTRA_RARE_EXT_IDS: tuple[int, ...] = (1, 7, 9, 10, 11, 12, 13, 14)

QUALITY_SUFFIX: dict[str, str] = {
    "maj": "",
    "min": "m",
    "dom": "",
    "dim": "dim",
    "sus2": "sus2",
    "sus4": "sus4",
}

EXT_SUFFIX: dict[str, str] = {
    "": "",
    "b5": "(b5)",
    "#5": "#5",
    "maj7": "maj7",
    "m7": "m7",
    "7": "7",
    "add9": "add9",
    "b9": "b9",
    "9": "9",
    "#9": "#9",
    "11": "11",
    "#11": "#11",
    "13": "13",
    "b13": "b13",
    "alt": "alt",
}

CHORD_SUFFIX: dict[tuple[int, int], str] = {
    (0, 0): "", (0, 1): "b5", (0, 2): "aug", (0, 3): "maj7", (0, 6): "add9",
    (0, 8): "maj9", (0, 10): "maj11", (0, 11): "maj7#11", (0, 12): "maj13",
    (1, 0): "m", (1, 3): "m(maj7)", (1, 4): "m7", (1, 6): "madd9", (1, 7): "m7b9",
    (1, 8): "m9", (1, 10): "m11", (1, 11): "m7#11", (1, 12): "m13", (1, 13): "m7b13",
    (2, 1): "7b5", (2, 2): "7#5", (2, 5): "7", (2, 7): "7b9", (2, 8): "9",
    (2, 9): "7#9", (2, 10): "11", (2, 11): "7#11", (2, 12): "13", (2, 13): "7b13", (2, 14): "7alt",
    (3, 0): "dim", (3, 4): "m7b5", (3, 5): "dim7",
    (4, 0): "sus2", (4, 3): "maj7sus2", (4, 5): "7sus2",
    (5, 0): "sus4", (5, 3): "maj7sus4", (5, 5): "7sus4", (5, 8): "9sus4", (5, 12): "13sus4",
}

_DEPRECATED_QE_FALLBACK: dict[tuple[int, int], tuple[int, int]] = {
    (0, 10): (0, 8),
    (2, 10): (5, 8),
    (1, 7): (1, 4),
    (1, 11): (1, 4),
    (1, 13): (1, 4),
    (0, 1): (0, 2),
    (4, 5): (4, 0),
}

VALID_COMBO_TUPLES: tuple[tuple[int, int], ...] = (
    (0, 0), (0, 1), (0, 2), (0, 3), (0, 6), (0, 8), (0, 10), (0, 11), (0, 12),
    (1, 0), (1, 3), (1, 4), (1, 6), (1, 7), (1, 8), (1, 10), (1, 11), (1, 12), (1, 13),
    (2, 1), (2, 2), (2, 5), (2, 7), (2, 8), (2, 9), (2, 10), (2, 11), (2, 12), (2, 13), (2, 14),
    (3, 0), (3, 4), (3, 5),
    (4, 0), (4, 3), (4, 5),
    (5, 0), (5, 3), (5, 5), (5, 8), (5, 12),
)
N_TYPES: int = len(VALID_COMBO_TUPLES)

QE_TO_TYPE: np.ndarray = np.full((6, 15), -1, dtype=np.int64)
TYPE_TO_QE: np.ndarray = np.zeros((N_TYPES, 2), dtype=np.int64)
for _tid, (_q, _e) in enumerate(VALID_COMBO_TUPLES):
    QE_TO_TYPE[_q, _e] = _tid
    TYPE_TO_QE[_tid, 0] = _q
    TYPE_TO_QE[_tid, 1] = _e

SKELETON_NAMES: tuple[str, ...] = (
    "MAJ_SHELL",
    "MAJ7_SHELL",
    "DOM7_NAT",
    "DOM7_ALT",
    "MIN_SHELL",
    "MIN7_SHELL",
    "MIN_MAJ7",
    "HDIM_SHELL",
    "DIM_SHELL",
    "AUG_SHELL",
    "SUS2_SHELL",
    "SUS4_SHELL",
)
N_SKELETONS: int = len(SKELETON_NAMES)
N_CRF_STATES: int = 1 + N_ROOTS * N_SKELETONS

_QE_TO_SKEL_MAP: dict[tuple[int, int], int] = {
    (0, 0): 0, (0, 6): 0,
    (0, 3): 1, (0, 8): 1, (0, 10): 1, (0, 11): 1, (0, 12): 1,
    (2, 5): 2, (2, 8): 2, (2, 10): 2, (2, 12): 2,
    (2, 1): 3, (2, 2): 3, (2, 7): 3, (2, 9): 3, (2, 11): 3, (2, 13): 3, (2, 14): 3,
    (1, 0): 4, (1, 6): 4,
    (1, 4): 5, (1, 7): 5, (1, 8): 5, (1, 10): 5, (1, 11): 5, (1, 12): 5, (1, 13): 5,
    (1, 3): 6,
    (3, 4): 7,
    (3, 0): 8, (3, 5): 8,
    (0, 1): 9, (0, 2): 9,
    (4, 0): 10, (4, 3): 10, (4, 5): 10,
    (5, 0): 11, (5, 3): 11, (5, 5): 11, (5, 8): 11, (5, 12): 11,
}

QUALITY_FALLBACK_SKEL: np.ndarray = np.array([0, 4, 2, 8, 10, 11], dtype=np.int64)

TYPE_TO_SKEL: np.ndarray = np.zeros(N_TYPES, dtype=np.int64)
SKEL_TYPE_MASK: np.ndarray = np.zeros((N_SKELETONS, N_TYPES), dtype=bool)
for _tid, _qe in enumerate(VALID_COMBO_TUPLES):
    _sid = _QE_TO_SKEL_MAP[_qe]
    TYPE_TO_SKEL[_tid] = _sid
    SKEL_TYPE_MASK[_sid, _tid] = True

BANNED_COMBO_TUPLES: tuple[tuple[int, int], ...] = (
    (0, 10),
    (2, 10),
    (1, 7),
    (1, 11),
    (1, 13),
    (0, 1),
    (4, 5),
)
DEPRECATED_TYPE_MASK: np.ndarray = np.zeros(N_TYPES, dtype=bool)
for _dq, _de in ((1, 7), (1, 11), (1, 13), (0, 1), (4, 5)):
    _dtid = int(QE_TO_TYPE[_dq, _de])
    if _dtid >= 0:
        DEPRECATED_TYPE_MASK[_dtid] = True

SKEL_BASE_TYPE: np.ndarray = np.array(
    [
        QE_TO_TYPE[0, 0],
        QE_TO_TYPE[0, 3],
        QE_TO_TYPE[2, 5],
        QE_TO_TYPE[2, 7],
        QE_TO_TYPE[1, 0],
        QE_TO_TYPE[1, 4],
        QE_TO_TYPE[1, 3],
        QE_TO_TYPE[3, 4],
        QE_TO_TYPE[3, 0],
        QE_TO_TYPE[0, 2],
        QE_TO_TYPE[4, 0],
        QE_TO_TYPE[5, 0],
    ],
    dtype=np.int64,
)

REL_PITCH_INDEX: np.ndarray = (np.arange(12)[:, None] + np.arange(12)[None, :]) % 12


def _build_relative_interval_masks() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shell = np.zeros((N_TYPES, 12), dtype=np.float32)
    full = np.zeros((N_TYPES, 12), dtype=np.float32)
    tension_only = np.zeros((N_TYPES, 12), dtype=np.float32)

    base_triads = {
        0: [0, 4, 7],
        1: [0, 3, 7],
        2: [0, 4, 7, 10],
        3: [0, 3, 6],
        4: [0, 2, 7],
        5: [0, 5, 7],
    }

    for tid, (q, e) in enumerate(VALID_COMBO_TUPLES):
        sh = set(base_triads[q])
        if e == 1:
            sh.discard(7)
            sh.add(6)
        elif e == 2:
            sh.discard(7)
            sh.add(8)
        elif e == 10 and q in (0, 2):
            sh.discard(4)
            sh.add(5)

        if e == 3:
            sh.add(11)
        elif e == 4:
            sh.add(10)
        elif e == 5:
            sh.add(9 if q == 3 else 10)
        elif e in (7, 8, 9, 10, 11, 12, 13, 14):
            if q == 0:
                sh.add(11)
            elif q in (1, 2, 5):
                sh.add(10)

        fu = set(sh)
        tens: set[int] = set()
        if e == 6:
            fu.add(2)
            tens.add(2)
        elif e == 7:
            fu.add(1)
            tens.add(1)
        elif e == 8:
            fu.add(2)
            tens.add(2)
        elif e == 9:
            fu.add(3)
            tens.add(3)
        elif e == 10:
            fu.update((2, 5))
            tens.update((5,) if q == 1 else (2, 5))
        elif e == 11:
            fu.update((2, 6))
            tens.add(6)
        elif e == 12:
            fu.update((2, 9))
            tens.add(9)
        elif e == 13:
            fu.add(8)
            tens.add(8)
        elif e == 14:
            fu.update((1, 3, 6, 8))
            tens.update((1, 3, 6, 8))

        for iv in sh:
            shell[tid, iv % 12] = 1.0
        for iv in fu:
            full[tid, iv % 12] = 1.0
        for iv in tens:
            tension_only[tid, iv % 12] = 1.0

    return shell, full, tension_only


TYPE_SHELL_REL_MASK, TYPE_FULL_REL_MASK, TYPE_TENSION_REL_MASK = _build_relative_interval_masks()

_DEGREE_SEMITONES: dict[str, int] = {
    "1": 0, "b2": 1, "2": 2, "#2": 3, "b3": 3, "3": 4, "4": 5, "#4": 6,
    "b5": 6, "5": 7, "#5": 8, "b6": 8, "6": 9, "bb7": 9, "b7": 10, "7": 11,
    "b9": 1, "9": 2, "#9": 3, "11": 5, "#11": 6, "b13": 8, "13": 9,
}

SKELETON_NAMES_V6: tuple[str, ...] = (
    "MAJ_SHELL",
    "MAJ6_SHELL",
    "MAJ7_SHELL",
    "DOM7_NAT",
    "DOM7_ALT",
    "MIN_SHELL",
    "MIN6_SHELL",
    "MIN7_SHELL",
    "MIN_MAJ7",
    "HDIM_SHELL",
    "DIM_SHELL",
    "AUG_SHELL",
    "SUS2_SHELL",
    "SUS4_SHELL",
)
N_SKELETONS_V6: int = len(SKELETON_NAMES_V6)
N_CRF_STATES_V6: int = 1 + N_ROOTS * N_SKELETONS_V6

TENSION_NAMES_V6: tuple[str, ...] = ("b9", "9", "#9", "4_11", "#11", "b13_#5", "6_13")
N_TENSIONS_V6: int = len(TENSION_NAMES_V6)
TENSION_BIT_V6: dict[str, int] = {name: 1 << i for i, name in enumerate(TENSION_NAMES_V6)}

INVERSION_NAMES_V6: tuple[str, ...] = ("root_pos", "inv1_3rd", "inv2_5th", "inv3_7th", "other_slash")
N_INVERSIONS_V6: int = len(INVERSION_NAMES_V6)

SKEL14_BASE_QE: tuple[tuple[int, int], ...] = (
    (0, 0),
    (0, 0),
    (0, 3),
    (2, 5),
    (2, 7),
    (1, 0),
    (1, 0),
    (1, 4),
    (1, 3),
    (3, 4),
    (3, 0),
    (0, 2),
    (4, 0),
    (5, 0),
)

SKEL14_CORE_INTERVALS: tuple[tuple[int, ...], ...] = (
    (0, 4, 7),
    (0, 4, 7, 9),
    (0, 4, 7, 11),
    (0, 4, 7, 10),
    (0, 4, 10),
    (0, 3, 7),
    (0, 3, 7, 9),
    (0, 3, 7, 10),
    (0, 3, 7, 11),
    (0, 3, 6, 10),
    (0, 3, 6),
    (0, 4, 8),
    (0, 2, 7),
    (0, 5, 7),
)

TENSION_SEMITONES_V6: tuple[int, ...] = (1, 2, 3, 5, 6, 8, 9)


def canonical_bass_id(root_id: int, bass_id: int) -> int:
    if root_id < 0 or root_id >= 12 or bass_id < 0 or bass_id >= 12 or bass_id == root_id:
        return 12
    return int(bass_id)


def canonicalize_chord_tuple(
    root_id: int, quality_id: int, ext_id: int, bass_id: int = 12
) -> tuple[int, int, int, int]:
    if root_id < 0 or root_id >= 12:
        return -1, -1, -1, 12
    q_c, e_c = _DEPRECATED_QE_FALLBACK.get((int(quality_id), int(ext_id)), (int(quality_id), int(ext_id)))
    b = canonical_bass_id(root_id, bass_id)
    if q_c == 3 and e_c == 5 and 0 <= b < 12 and (root_id - b) % 3 == 0:
        return b, 3, 5, 12
    return int(root_id), q_c, e_c, b


def chord_name(
    root_id: int,
    quality_id: int,
    ext_id: int,
    bass_id: int = 12,
    prefer_flats: bool = False,
    suffix_override: str | None = None,
) -> str:
    if root_id < 0 or root_id >= 12:
        return "N"
    names = ROOT_NAMES_FLAT if prefer_flats else ROOT_NAMES
    r = names[root_id]
    if suffix_override is not None:
        suffix = suffix_override
    else:
        suffix = CHORD_SUFFIX.get((quality_id, ext_id))
        if suffix is None:
            q = QUALITY_NAMES[quality_id]
            e = EXT_NAMES[ext_id]
            suffix = QUALITY_SUFFIX[q] + EXT_SUFFIX[e]
    name = r + suffix
    if 0 <= bass_id < 12 and bass_id != root_id:
        name += "/" + names[bass_id]
    return name


def weighted_chord_conf(
    root_conf: float | np.ndarray,
    qual_conf: float | np.ndarray,
    ext_conf: float | np.ndarray,
) -> float | np.ndarray:
    return 0.40 * root_conf + 0.35 * qual_conf + 0.25 * ext_conf
