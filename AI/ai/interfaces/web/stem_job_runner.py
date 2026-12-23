from __future__ import annotations

import gc
import math
import queue
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import yaml

from ai.bootstrap import ApplicationContainer
from ai.config import DEMUCS_SEGMENT, RESULTS_DIR
from ai.domain.postprocess import compute_waveform_peaks
from ai.infrastructure.audio.demucs_separator import HarmonicSeparator
from ai.infrastructure.audio.hpss_router import detect_solo_clean_audio

STEM_EVAL_CACHE_DIR = RESULTS_DIR / ".stem_eval_cache"
STEM_UPLOADS_DIR = STEM_EVAL_CACHE_DIR / "_uploads"

SUPPORTED_STEM_MODELS: list[dict[str, Any]] = [
    {
        "id": "htdemucs_ft",
        "label": "htdemucs_ft",
        "stems": 4,
        "kind": "demucs",
        "desc": "Hybrid Transformer v4 Fine-tuned (4-bag, chuẩn ChordSensePro)",
    },
    {
        "id": "htdemucs",
        "label": "htdemucs",
        "stems": 4,
        "kind": "demucs",
        "desc": "Hybrid Transformer v4 chuẩn (1 model, nhanh 4x)",
    },
    {
        "id": "htdemucs_6s",
        "label": "htdemucs_6s",
        "stems": 6,
        "kind": "demucs",
        "desc": "Hybrid Transformer v4 6 stems (+guitar, +piano)",
    },
    {
        "id": "hdemucs_mmi",
        "label": "hdemucs_mmi",
        "stems": 4,
        "kind": "demucs",
        "desc": "Hybrid Demucs v3 (MusDB HQ + MMI)",
    },
    {
        "id": "mdx_extra",
        "label": "mdx_extra",
        "stems": 4,
        "kind": "demucs",
        "desc": "MDX-Net Extra 4-bag (tách vocal Pop/Ballad sạch)",
    },
    {
        "id": "mdx",
        "label": "mdx",
        "stems": 4,
        "kind": "demucs",
        "desc": "MDX-Net Standard 4-bag",
    },
    {
        "id": "repro_mdx_a",
        "label": "repro_mdx_a",
        "stems": 4,
        "kind": "demucs",
        "desc": "Repro MDX-Net A 4-bag (MDX competition architecture)",
    },
    {
        "id": "hpss_fast",
        "label": "hpss_fast",
        "stems": 2,
        "kind": "dsp",
        "desc": "Lọc median STFT cục bộ (<2s, không cần tải weights)",
    },
]

SUPPORTED_STEM_MODEL_IDS = {m["id"] for m in SUPPORTED_STEM_MODELS}
DEMUCS_DOWNLOADABLE_MODELS = [m["id"] for m in SUPPORTED_STEM_MODELS if m["kind"] == "demucs"]

STEM_LABELS: dict[str, str] = {
    "harmonic": "Harmonic (other+bass..)",
    "other_bass": "Other + Bass (ChordSense)",
    "no_vocals": "Instrumental (No Vocals)",
    "vocals": "Vocals",
    "drums": "Drums",
    "bass": "Bass",
    "other": "Other",
    "guitar": "Guitar",
    "piano": "Piano",
}

STEM_ORDER = (
    "harmonic",
    "other_bass",
    "no_vocals",
    "vocals",
    "bass",
    "other",
    "guitar",
    "piano",
    "drums",
)


def _demucs_remote_dir() -> Path | None:
    try:
        import demucs
        return Path(demucs.__file__).resolve().parent / "remote"
    except Exception:
        return None


def is_model_cached(model_name: str) -> bool:
    if model_name == "hpss_fast":
        return True
    rdir = _demucs_remote_dir()
    if rdir is None:
        return False
    yaml_path = rdir / f"{model_name}.yaml"
    if not yaml_path.exists():
        return False
    try:
        cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        hashes = cfg.get("models") or []
    except Exception:
        return False
    if not hashes:
        return False
    ckpt_dir = Path(torch.hub.get_dir()) / "checkpoints"
    if not ckpt_dir.exists():
        return False
    for h in hashes:
        matches = [p for p in ckpt_dir.glob(f"{h}*") if p.is_file() and p.stat().st_size > 0]
        if not matches:
            return False
    return True


def list_models_with_status() -> list[dict[str, Any]]:
    out = []
    for m in SUPPORTED_STEM_MODELS:
        item = dict(m)
        item["cached"] = is_model_cached(m["id"])
        out.append(item)
    return out


def download_all_stem_models(model_ids: list[str] | None = None) -> None:
    from demucs.pretrained import get_model

    targets = [m for m in (model_ids or DEMUCS_DOWNLOADABLE_MODELS) if m != "hpss_fast"]
    total = len(targets)
    print(f"Downloading {total} stem separation models into {Path(torch.hub.get_dir()) / 'checkpoints'}")
    for idx, name in enumerate(targets, start=1):
        already = is_model_cached(name)
        tag = "cached" if already else "downloading"
        print(f"[{idx}/{total}] {name} ({tag})...")
        model = get_model(name)
        del model
        _clear_vram()
        print(f"   -> {name}: ready")
    print("All stem separation models ready.")


class StemJob:
    def __init__(self, job_id: str, filename: str):
        self.id = job_id
        self.filename = filename
        self.q: queue.Queue = queue.Queue()
        self.created_at = time.time()
        self.thread: threading.Thread | None = None
        self.job_dir = STEM_EVAL_CACHE_DIR / job_id
        self.stem_files: dict[str, dict[str, Path]] = {}
        self.stem_peaks: dict[str, dict[str, list[float]]] = {}
        self.raw_file: Path | None = None
        self.raw_peaks: list[float] = []


_stem_jobs: dict[str, StemJob] = {}
_stem_jobs_lock = threading.Lock()


def _prune_old_stem_caches(keep_ids: set[str], max_dirs: int = 4) -> None:
    if not STEM_EVAL_CACHE_DIR.exists():
        return
    dirs = [
        p for p in STEM_EVAL_CACHE_DIR.iterdir()
        if p.is_dir() and p.name != "_uploads" and p.name not in keep_ids
    ]
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for old_dir in dirs[max_dirs:]:
        shutil.rmtree(old_dir, ignore_errors=True)


def create_stem_job(filename: str) -> StemJob:
    job_id = str(uuid.uuid4())[:8]
    job = StemJob(job_id, filename)
    with _stem_jobs_lock:
        if len(_stem_jobs) > 12:
            oldest = sorted(_stem_jobs.items(), key=lambda kv: kv[1].created_at)[:6]
            for k, _ in oldest:
                old = _stem_jobs.pop(k, None)
                if old is not None and old.job_dir.exists():
                    shutil.rmtree(old.job_dir, ignore_errors=True)
        _stem_jobs[job_id] = job
        active_ids = set(_stem_jobs.keys())
    _prune_old_stem_caches(active_ids)
    return job


def get_stem_job(job_id: str) -> StemJob | None:
    with _stem_jobs_lock:
        return _stem_jobs.get(job_id)


def _clear_vram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _stereo_to_mono_int16(arr: np.ndarray) -> np.ndarray:
    mono = arr.mean(axis=0) if arr.ndim > 1 else arr
    return (np.clip(mono, -1.0, 1.0) * 32767.0).astype(np.int16)


def _write_stereo_wav(path: Path, stereo_ct: np.ndarray, sr: int) -> np.ndarray:
    data = stereo_ct.astype(np.float32)
    peak = float(np.abs(data).max()) if data.size else 0.0
    if peak > 0.99:
        data = data * (0.99 / peak)
    data = np.clip(data, -1.0, 1.0)
    sf.write(str(path), data.T, int(sr), subtype="PCM_16")
    return data


def _audio_stats(arr: np.ndarray, total_energy: float) -> dict[str, float]:
    sq = float(np.mean(arr.astype(np.float64) ** 2)) if arr.size else 0.0
    rms = math.sqrt(max(sq, 0.0))
    peak = float(np.abs(arr).max()) if arr.size else 0.0
    rms_db = round(20.0 * math.log10(max(rms, 1e-8)), 1)
    peak_db = round(20.0 * math.log10(max(peak, 1e-8)), 1)
    energy_sum = float(np.sum(arr.astype(np.float64) ** 2)) if arr.size else 0.0
    energy_pct = round(100.0 * energy_sum / max(total_energy, 1e-12), 1)
    return {
        "rms_dbfs": rms_db,
        "peak_dbfs": peak_db,
        "energy_pct": energy_pct,
    }


def _separate_hpss_fast(wav_stereo_ct: np.ndarray) -> dict[str, np.ndarray]:
    import librosa

    harm_ch0, perc_ch0 = librosa.effects.hpss(wav_stereo_ct[0])
    harm_ch1, perc_ch1 = librosa.effects.hpss(wav_stereo_ct[1])
    harmonic = np.stack([harm_ch0, harm_ch1], axis=0).astype(np.float32)
    percussive = np.stack([perc_ch0, perc_ch1], axis=0).astype(np.float32)
    return {
        "other": harmonic,
        "drums": percussive,
    }


def _sum_present(stems: dict[str, np.ndarray], keys: tuple[str, ...]) -> np.ndarray | None:
    acc: np.ndarray | None = None
    for k in keys:
        if k in stems:
            arr = stems[k]
            acc = arr.copy() if acc is None else (acc + arr)
    return acc


def _crop_audio_excerpt(
    wav_stereo_ct: np.ndarray,
    sr: int,
    clip_seconds: float,
    start_seconds: float | None,
) -> tuple[np.ndarray, float, float]:
    total_samples = wav_stereo_ct.shape[1]
    total_s = total_samples / float(sr)
    if clip_seconds <= 0.0 or clip_seconds >= total_s:
        return wav_stereo_ct, 0.0, total_s

    if start_seconds is not None and start_seconds >= 0.0:
        start_s = min(start_seconds, max(0.0, total_s - clip_seconds))
    else:
        start_s = max(0.0, (total_s - clip_seconds) * 0.5)

    end_s = min(total_s, start_s + clip_seconds)
    s_idx = max(0, int(round(start_s * sr)))
    e_idx = min(total_samples, max(s_idx + 1, int(round(end_s * sr))))
    return np.ascontiguousarray(wav_stereo_ct[:, s_idx:e_idx]), start_s, end_s


def _run_single_model_separation(
    model_name: str,
    segment: float,
    wav_stereo_ct: np.ndarray,
    orig_sr: int,
    job: StemJob,
    container: ApplicationContainer,
    emit_fn,
    pct_start: int,
    pct_end: int,
    batch_label: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    slot_dir = job.job_dir / model_name
    slot_dir.mkdir(parents=True, exist_ok=True)
    job.stem_files[model_name] = {}
    job.stem_peaks[model_name] = {}

    if model_name == "hpss_fast":
        emit_fn(pct_start + 1, f"{batch_label} [{model_name}] Đang lọc STFT Harmonic/Percussive...")
        raw_stems = _separate_hpss_fast(wav_stereo_ct)
        out_sr = int(orig_sr)
        base_sources = list(raw_stems.keys())
    else:
        container.release_predictor()
        _clear_vram()
        cached_flag = "cache" if is_model_cached(model_name) else "tải trọng số lần đầu"
        emit_fn(pct_start + 1, f"{batch_label} [{model_name}] Nạp model ({cached_flag})...")
        sep = HarmonicSeparator(model_name=model_name, segment=segment)
        last_pct = [pct_start + 2]

        def _demucs_progress(frac: float) -> None:
            cur = pct_start + 2 + int(frac * max(1, pct_end - pct_start - 3))
            if cur > last_pct[0]:
                last_pct[0] = cur
                emit_fn(cur, f"{batch_label} [{model_name}] Đang tách stems ({int(frac * 100)}%)...")

        try:
            raw_stems, out_sr = sep.separate_all_stems(
                wav_stereo_ct,
                sr=orig_sr,
                target_sr=None,
                progress_cb=_demucs_progress,
                show_progress=True,
            )
            base_sources = list(sep.sources)
        finally:
            del sep
            _clear_vram()

    rendered: dict[str, np.ndarray] = dict(raw_stems)
    harmonic_all = _sum_present(raw_stems, ("other", "bass", "guitar", "piano"))
    if harmonic_all is not None:
        rendered["harmonic"] = harmonic_all
    if any(k in raw_stems for k in ("guitar", "piano")):
        ob = _sum_present(raw_stems, ("other", "bass"))
        if ob is not None:
            rendered["other_bass"] = ob
    if "vocals" in raw_stems:
        non_vocals = tuple(k for k in raw_stems.keys() if k != "vocals")
        nv = _sum_present(raw_stems, non_vocals)
        if nv is not None:
            rendered["no_vocals"] = nv

    total_energy = sum(float(np.sum(v.astype(np.float64) ** 2)) for v in raw_stems.values())
    stem_metrics: dict[str, dict[str, float]] = {}
    available_stems: list[dict[str, Any]] = []

    ordered_keys = [k for k in STEM_ORDER if k in rendered] + [
        k for k in rendered.keys() if k not in STEM_ORDER
    ]

    for stem_key in ordered_keys:
        wav_path = slot_dir / f"{stem_key}.wav"
        clipped = _write_stereo_wav(wav_path, rendered[stem_key], out_sr)
        job.stem_files[model_name][stem_key] = wav_path
        peaks = compute_waveform_peaks(_stereo_to_mono_int16(clipped), n_peaks=900)
        job.stem_peaks[model_name][stem_key] = peaks
        stats = _audio_stats(rendered[stem_key], total_energy)
        stem_metrics[stem_key] = stats
        available_stems.append({
            "id": stem_key,
            "label": STEM_LABELS.get(stem_key, stem_key),
            "is_composite": stem_key in ("harmonic", "other_bass", "no_vocals"),
        })

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "model": model_name,
        "sources": base_sources,
        "sample_rate": out_sr,
        "elapsed_ms": elapsed_ms,
        "stems": available_stems,
        "metrics": stem_metrics,
        "error": None,
    }


def run_stem_job(
    job: StemJob,
    filepath: Path,
    models: list[str],
    clip_seconds: float,
    start_seconds: float | None,
    segment: float,
    container: ApplicationContainer,
    gpu_lock: threading.Lock,
) -> None:
    def emit(pct: int, msg: str) -> None:
        job.q.put({"pct": pct, "msg": msg})

    try:
        emit(2, f"Đang đọc {filepath.name}...")
        buf = container.decoder.decode_file(filepath)
        wav = buf.channels.astype(np.float32)
        if wav.ndim == 1:
            wav_stereo_ct = np.stack([wav, wav], axis=0)
        elif wav.shape[0] == 1:
            wav_stereo_ct = np.repeat(wav, 2, axis=0)
        else:
            wav_stereo_ct = wav[:2].copy()

        orig_sr = int(buf.sample_rate)
        song_duration_ms = round(wav_stereo_ct.shape[1] / float(orig_sr) * 1000.0, 1)

        excerpt_ct, clip_start_s, clip_end_s = _crop_audio_excerpt(
            wav_stereo_ct, orig_sr, clip_seconds, start_seconds
        )
        clip_duration_ms = round(excerpt_ct.shape[1] / float(orig_sr) * 1000.0, 1)

        job.job_dir.mkdir(parents=True, exist_ok=True)
        raw_wav_path = job.job_dir / "raw.wav"
        raw_clipped = _write_stereo_wav(raw_wav_path, excerpt_ct, orig_sr)
        job.raw_file = raw_wav_path
        job.raw_peaks = compute_waveform_peaks(_stereo_to_mono_int16(raw_clipped), n_peaks=900)

        solo_detected = bool(detect_solo_clean_audio(excerpt_ct, orig_sr))

        emit(6, f"Cắt đoạn giữa bài ({clip_start_s:.1f}s – {clip_end_s:.1f}s), chờ lượt GPU...")
        model_results: list[dict[str, Any]] = []
        n_models = max(1, len(models))

        with gpu_lock:
            for idx, model_name in enumerate(models):
                p0 = 8 + int(idx * 88 / n_models)
                p1 = 8 + int((idx + 1) * 88 / n_models)
                batch_label = f"({idx + 1}/{n_models})"
                try:
                    res = _run_single_model_separation(
                        model_name=model_name,
                        segment=segment,
                        wav_stereo_ct=excerpt_ct,
                        orig_sr=orig_sr,
                        job=job,
                        container=container,
                        emit_fn=emit,
                        pct_start=p0,
                        pct_end=p1,
                        batch_label=batch_label,
                    )
                except Exception as exc:
                    traceback.print_exc()
                    res = {
                        "model": model_name,
                        "sources": [],
                        "sample_rate": orig_sr,
                        "elapsed_ms": 0.0,
                        "stems": [],
                        "metrics": {},
                        "error": str(exc),
                    }
                model_results.append(res)

        emit(98, "Hoàn tất tổng hợp toàn bộ model...")
        result: dict[str, Any] = {
            "job_id": job.id,
            "filename": filepath.name,
            "song_duration_ms": song_duration_ms,
            "clip_duration_ms": clip_duration_ms,
            "clip_start_s": round(clip_start_s, 2),
            "clip_end_s": round(clip_end_s, 2),
            "sample_rate": orig_sr,
            "solo_detected": solo_detected,
            "raw_peaks": job.raw_peaks,
            "models": model_results,
            "peaks_by_model": job.stem_peaks,
        }
        job.q.put({"done": True, "result": result})

    except Exception as exc:
        traceback.print_exc()
        job.q.put({"error": str(exc)})
