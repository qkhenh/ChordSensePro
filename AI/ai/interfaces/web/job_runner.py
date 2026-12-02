from __future__ import annotations

import gc
import queue
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ai.application.dtos import PredictAudioRequest
from ai.application.ports.audio_ports import AbstractStemSeparator
from ai.application.use_cases.predict_use_case import PredictUseCase, infer_audio
from ai.bootstrap import ApplicationContainer
from ai.config import DEMUCS_MODEL
from ai.domain.postprocess import compute_waveform_peaks
from ai.infrastructure.models.onnx_runner import ONNXPredictor


class InferenceJob:
    def __init__(self, job_id: str, filename: str):
        self.id = job_id
        self.filename = filename
        self.q: queue.Queue = queue.Queue()
        self.created_at = time.time()
        self.thread: threading.Thread | None = None


_jobs: dict[str, InferenceJob] = {}
_jobs_lock = threading.Lock()


def create_job(filename: str) -> InferenceJob:
    job_id = str(uuid.uuid4())[:8]
    job = InferenceJob(job_id, filename)
    with _jobs_lock:
        if len(_jobs) > 20:
            oldest = sorted(_jobs.items(), key=lambda kv: kv[1].created_at)[:10]
            for k, _ in oldest:
                del _jobs[k]
        _jobs[job_id] = job
    return job


def get_job(job_id: str) -> InferenceJob | None:
    with _jobs_lock:
        return _jobs.get(job_id)


def _should_swap_vram() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        total_mem = torch.cuda.get_device_properties(0).total_memory
        return total_mem <= int(6.5 * (1024 ** 3))
    except Exception:
        return False


class _VramSwapSeparatorProxy(AbstractStemSeparator):
    def __init__(
        self,
        container: ApplicationContainer,
        model_name: str,
        emit_fn,
    ):
        self._container = container
        self._model_name = model_name
        self._emit = emit_fn

    def separate_waveform(
        self,
        wav_np: np.ndarray,
        sr: int,
        target_sr: int,
        progress_cb=None,
        show_progress: bool = True,
    ) -> np.ndarray:
        if _should_swap_vram():
            self._emit(20, f"Giải phóng VRAM cho Demucs ({self._model_name})...")
            self._container.release_predictor()
            gc.collect()
            torch.cuda.empty_cache()

        separator = self._container.get_separator(self._model_name)
        if progress_cb is not None:
            progress_cb(0.0)
        stems = separator.separate_waveform(
            wav_np,
            sr=sr,
            target_sr=target_sr,
            progress_cb=progress_cb,
            show_progress=show_progress,
        )
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
        return stems


def _clear_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_inference_job(
    job: InferenceJob,
    filepath: Path,
    use_demucs: bool,
    container: ApplicationContainer,
    gpu_lock: threading.Lock,
    demucs_model: str = DEMUCS_MODEL,
    compare_model_path: Path | None = None,
) -> None:
    def emit(pct: int, msg: str) -> None:
        job.q.put({"pct": pct, "msg": msg})

    try:
        t0 = time.perf_counter()
        emit(4, f"Đang đọc {filepath.name}...")
        emit(14, "Chờ lượt GPU...")

        with gpu_lock:
            def _separator_provider(model_name: str) -> AbstractStemSeparator:
                return _VramSwapSeparatorProxy(container, model_name, emit)

            def _model_provider():
                if container.get_predictor(autoload=False) is None:
                    emit(72, "Đang nạp lại ONNX model...")
                return container.preload_predictor()

            use_case = PredictUseCase(
                model_runner_provider=_model_provider,
                audio_decoder=container.decoder,
                stem_router=container.router,
                separator_provider=_separator_provider,
                stem_cache=container.stem_cache,
            )

            req = PredictAudioRequest(
                filepath=filepath,
                filename=filepath.name,
                separate=use_demucs,
                demucs_mode="auto" if use_demucs else "off",
                demucs_model=demucs_model,
                compute_peaks=True,
                n_peaks=1000,
            )

            if compare_model_path is None:
                resp = use_case.execute_bytes(req, progress_cb=emit)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                emit(94, "Đang hoàn thiện kết quả...")
                result: dict[str, Any] = {
                    "filename": filepath.name,
                    "model_a": Path(container.model_path).name,
                    "chords": resp.chords,
                    "total": resp.segments,
                    "elapsed_ms": elapsed_ms,
                    "duration_ms": resp.duration_ms,
                    "peaks": resp.peaks or [],
                }
            else:
                model_a_name = Path(container.model_path).name
                model_b_name = compare_model_path.name

                audio_i16 = use_case._prepare_audio_int16(req, progress_cb=emit)
                duration_ms = round(len(audio_i16) / float(req.sample_rate) * 1000.0, 1)
                peaks = compute_waveform_peaks(audio_i16, n_peaks=req.n_peaks)

                emit(72, f"Đang chạy Model A ({model_a_name})...")
                t_a = time.perf_counter()
                pred_a = _model_provider()
                chords_a = infer_audio(
                    pred_a,
                    audio_i16,
                    sample_rate=req.sample_rate,
                    crop_s=req.crop_s,
                    step_s=req.step_s,
                    rms_threshold_db=req.rms_threshold_db,
                    confidence_threshold=req.confidence_threshold,
                    min_duration_ms=req.min_duration_ms,
                    include_silence=req.include_silence,
                )
                elapsed_a_ms = round((time.perf_counter() - t_a) * 1000.0, 1)

                emit(82, f"Giải phóng VRAM & nạp Model B ({model_b_name})...")
                container.release_predictor()
                del pred_a
                _clear_cuda_cache()

                pred_b = ONNXPredictor(str(compare_model_path), container.classes_json)
                emit(86, f"Đang chạy Model B ({model_b_name})...")
                t_b = time.perf_counter()
                try:
                    chords_b = infer_audio(
                        pred_b,
                        audio_i16,
                        sample_rate=req.sample_rate,
                        crop_s=req.crop_s,
                        step_s=req.step_s,
                        rms_threshold_db=req.rms_threshold_db,
                        confidence_threshold=req.confidence_threshold,
                        min_duration_ms=req.min_duration_ms,
                        include_silence=req.include_silence,
                    )
                finally:
                    del pred_b
                    _clear_cuda_cache()
                elapsed_b_ms = round((time.perf_counter() - t_b) * 1000.0, 1)

                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                emit(94, "Đang tổng hợp kết quả so sánh...")
                result = {
                    "filename": filepath.name,
                    "model_a": model_a_name,
                    "model_b": model_b_name,
                    "chords": chords_a,
                    "chords_b": chords_b,
                    "total": len(chords_a),
                    "total_b": len(chords_b),
                    "elapsed_a_ms": elapsed_a_ms,
                    "elapsed_b_ms": elapsed_b_ms,
                    "elapsed_ms": elapsed_ms,
                    "duration_ms": duration_ms,
                    "peaks": peaks,
                }

        job.q.put({"done": True, "result": result})

    except Exception as exc:
        traceback.print_exc()
        job.q.put({"error": str(exc)})
