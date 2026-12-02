from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np

from ai.application.dtos import (
    PredictArrayRequest,
    PredictAudioRequest,
    PredictAudioResponse,
)
from ai.application.ports.audio_ports import (
    AbstractAudioDecoder,
    AbstractStemRouter,
    AbstractStemSeparator,
)
from ai.application.ports.data_repository import AbstractStemCache
from ai.application.ports.model_runner import AbstractModelRunner
from ai.config import (
    AUTO_KEY_SPELLING,
    CONFIDENCE_THRESHOLD,
    CROP_S,
    ENC_BATCH_SIZE,
    MIN_DURATION_MS,
    RMS_THRESHOLD_DB,
    SAMPLE_RATE,
    STEP_S,
)
from ai.domain.music_theory.vocabulary import canonicalize_chord_tuple, chord_name
from ai.domain.postprocess import (
    MERT_HOP_SAMPLES,
    _compute_onset_weights,
    _compute_song_frame_rms_db,
    _filter_no_chord_segments,
    _merge_consecutive,
    _normalize,
    _prune_short_segments,
    _rms_gate,
    _triangle_weights,
    _vote_and_merge,
    apply_key_spelling,
    assemble_v5_song_segments,
    assemble_v6_song_segments,
    compute_waveform_peaks,
    decode_musical_sequence,
    mert_output_length,
    normalize_batch,
)


def _build_windows(audio: np.ndarray, chunk_samples: int, step_samples: int) -> list[tuple[int, np.ndarray]]:
    audio_len = len(audio)
    windows: list[tuple[int, np.ndarray]] = []
    if audio_len < chunk_samples:
        pad = np.zeros(chunk_samples, dtype=np.int16)
        pad[:audio_len] = audio
        windows.append((0, pad))
    else:
        pos = 0
        while pos + chunk_samples <= audio_len:
            windows.append((pos, audio[pos : pos + chunk_samples]))
            pos += step_samples
        if pos < audio_len:
            last = audio_len - chunk_samples
            if last != pos - step_samples:
                windows.append((last, audio[last : last + chunk_samples]))
    return windows


def _encode_song_chunks(
    predictor: AbstractModelRunner,
    audio: np.ndarray,
    sample_rate: int,
    chunk_s: int,
    step_s: float,
    enc_batch_size: int = ENC_BATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, int, float]:
    chunk_samples = chunk_s * sample_rate
    step_samples = max(MERT_HOP_SAMPLES, int(round(step_s * sample_rate / MERT_HOP_SAMPLES)) * MERT_HOP_SAMPLES)
    audio_len = len(audio)
    duration_ms = round(audio_len / float(sample_rate) * 1000.0, 1)

    total_frames = max(1, mert_output_length(max(audio_len, chunk_samples)))
    if audio_len < chunk_samples:
        total_frames = max(1, int(np.ceil(audio_len / float(MERT_HOP_SAMPLES))))

    windows = _build_windows(audio, chunk_samples, step_samples)
    c_dim = getattr(predictor, "context_dim", 256)
    acc_emb = np.zeros((total_frames, c_dim), dtype=np.float32)
    acc_cqt: np.ndarray | None = None
    acc_w = np.zeros(total_frames, dtype=np.float32)

    has_batch_enc = hasattr(predictor, "encode_chunks_batch_v5")
    has_full_enc = hasattr(predictor, "encode_chunk_v5_full")

    def _accumulate(pos: int, emb: np.ndarray, cqt_c: np.ndarray | None) -> None:
        nonlocal acc_cqt
        n_f = len(emb)
        tw = _triangle_weights(n_f)
        start_f = int(round(pos / float(MERT_HOP_SAMPLES)))
        end_f = min(total_frames, start_f + n_f)
        span = end_f - start_f
        if span <= 0:
            return
        acc_emb[start_f:end_f] += emb[:span] * tw[:span, None]
        if cqt_c is not None:
            if acc_cqt is None:
                acc_cqt = np.zeros((total_frames, cqt_c.shape[-1]), dtype=np.float32)
            acc_cqt[start_f:end_f] += cqt_c[:span] * tw[:span, None]
        acc_w[start_f:end_f] += tw[:span]

    if has_batch_enc and len(windows) > 1:
        bs = max(1, int(enc_batch_size))
        for b0 in range(0, len(windows), bs):
            sub_w = windows[b0 : b0 + bs]
            crops_i16 = np.stack([crop for _, crop in sub_w], axis=0)
            wav_b = normalize_batch(crops_i16)
            emb_b, cqt_b = predictor.encode_chunks_batch_v5(wav_b)
            for idx_b, (pos, _) in enumerate(sub_w):
                _accumulate(pos, emb_b[idx_b], cqt_b[idx_b] if cqt_b is not None else None)
    else:
        for pos, crop in windows:
            wav = _normalize(crop)
            if has_batch_enc and len(windows) == 1:
                try:
                    emb_b, cqt_b = predictor.encode_chunks_batch_v5(wav[np.newaxis, :])
                    _accumulate(pos, emb_b[0], cqt_b[0] if cqt_b is not None else None)
                    continue
                except NotImplementedError:
                    pass
            if has_full_enc:
                emb, cqt_c = predictor.encode_chunk_v5_full(wav)
            else:
                emb = predictor.encode_chunk_v5(wav)
                cqt_c = None
            _accumulate(pos, emb, cqt_c)

    inv_acc_w = 1.0 / np.maximum(acc_w[:, None], 1e-6)
    song_emb = acc_emb * inv_acc_w
    song_cqt = (acc_cqt * inv_acc_w) if acc_cqt is not None else None

    raw_frame_rms_db = _compute_song_frame_rms_db(audio, total_frames)
    peak_lin = float(np.max(np.abs(audio.astype(np.float32))) / 32768.0) if audio_len else 0.0
    gain_offset_db = float(np.clip(-1.0 - 20.0 * np.log10(max(peak_lin, 1e-4)), 0.0, 15.0))
    frame_rms_db = raw_frame_rms_db + gain_offset_db

    return song_emb, song_cqt, frame_rms_db, total_frames, duration_ms


def _infer_v5_full_song(
    predictor: AbstractModelRunner,
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    crop_s: int = CROP_S,
    step_s: float = STEP_S,
    rms_threshold_db: float = RMS_THRESHOLD_DB,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    min_duration_ms: float = MIN_DURATION_MS,
) -> list[dict[str, Any]]:
    chunk_s = int(getattr(predictor, "v5_meta", {}).get("chunk_s", crop_s))
    song_emb, song_cqt, frame_rms_db, total_frames, duration_ms = _encode_song_chunks(
        predictor, audio, sample_rate, chunk_s, step_s
    )
    try:
        dec = predictor.decode_song_v5(song_emb, frame_rms_db, song_cqt=song_cqt)
    except TypeError:
        dec = predictor.decode_song_v5(song_emb, frame_rms_db)
    return assemble_v5_song_segments(
        dec=dec,
        frame_rms_db=frame_rms_db,
        total_frames=total_frames,
        duration_ms=duration_ms,
        stride=int(getattr(predictor, "crf_stride", 4)),
        sample_rate=sample_rate,
        rms_threshold_db=rms_threshold_db,
        confidence_threshold=confidence_threshold,
        min_duration_ms=min_duration_ms,
    )


def _infer_v6_full_song(
    predictor: AbstractModelRunner,
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    crop_s: int = CROP_S,
    step_s: float = STEP_S,
    rms_threshold_db: float = RMS_THRESHOLD_DB,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    min_duration_ms: float = MIN_DURATION_MS,
) -> list[dict[str, Any]]:
    song_emb, song_cqt, frame_rms_db, total_frames, duration_ms = _encode_song_chunks(
        predictor, audio, sample_rate, crop_s, step_s
    )
    dec = predictor.decode_song_v6(song_emb, frame_rms_db, song_cqt=song_cqt)
    return assemble_v6_song_segments(
        dec=dec,
        frame_rms_db=frame_rms_db,
        total_frames=total_frames,
        duration_ms=duration_ms,
        stride=int(getattr(predictor, "crf_stride", 2)),
        sample_rate=sample_rate,
        rms_threshold_db=rms_threshold_db,
        confidence_threshold=confidence_threshold,
        min_duration_ms=min_duration_ms,
    )


def _infer_frame_level(
    predictor: AbstractModelRunner,
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    crop_s: int = CROP_S,
    step_s: float = STEP_S,
    rms_threshold_db: float = RMS_THRESHOLD_DB,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    min_duration_ms: float = MIN_DURATION_MS,
) -> list[dict[str, Any]]:
    if getattr(predictor, "is_v6", False) is True:
        return _infer_v6_full_song(
            predictor,
            audio,
            sample_rate=sample_rate,
            crop_s=crop_s,
            step_s=step_s,
            rms_threshold_db=rms_threshold_db,
            confidence_threshold=confidence_threshold,
            min_duration_ms=min_duration_ms,
        )
    if getattr(predictor, "is_v5", False) is True:
        return _infer_v5_full_song(
            predictor,
            audio,
            sample_rate=sample_rate,
            crop_s=crop_s,
            step_s=step_s,
            rms_threshold_db=rms_threshold_db,
            confidence_threshold=confidence_threshold,
            min_duration_ms=min_duration_ms,
        )

    crop_samples = crop_s * sample_rate
    step_samples = max(MERT_HOP_SAMPLES, int(round(step_s * sample_rate / MERT_HOP_SAMPLES)) * MERT_HOP_SAMPLES)
    audio_len = len(audio)
    duration_ms = round(audio_len / sample_rate * 1000.0, 1)

    windows = _build_windows(audio, crop_samples, step_samples)
    expected_crop_frames = mert_output_length(crop_samples)
    total_frames = max(1, mert_output_length(max(audio_len, crop_samples)))
    if audio_len < crop_samples:
        total_frames = max(1, int(np.ceil(audio_len / MERT_HOP_SAMPLES)))

    use_prob_fusion = getattr(predictor, "supports_frame_probs", False) is True
    if use_prob_fusion:
        acc_r = np.zeros((total_frames, 12), dtype=np.float32)
        acc_q = np.zeros((total_frames, 6), dtype=np.float32)
        acc_e = np.zeros((total_frames, 15), dtype=np.float32)
        acc_b = np.zeros((total_frames, 13), dtype=np.float32)
        acc_w = np.zeros(total_frames, dtype=np.float32)

        for pos, crop in windows:
            if not _rms_gate(crop, rms_threshold_db):
                continue
            wav = _normalize(crop)
            rp, qp, ep, bp = predictor.predict_frame_probs(wav)
            n_f = len(rp)
            tw = _triangle_weights(n_f)
            start_f = int(round(pos / float(MERT_HOP_SAMPLES)))
            end_f = min(total_frames, start_f + n_f)
            span = end_f - start_f
            if span <= 0:
                continue
            w_col = tw[:span, None]
            acc_r[start_f:end_f] += rp[:span] * w_col
            acc_q[start_f:end_f] += qp[:span] * w_col
            acc_e[start_f:end_f] += ep[:span] * w_col
            acc_b[start_f:end_f] += bp[:span] * w_col
            acc_w[start_f:end_f] += tw[:span]

        frame_rms_db = _compute_song_frame_rms_db(audio, total_frames)
        active_mask = (acc_w > 0) & (frame_rms_db >= rms_threshold_db)
        frame_ms = MERT_HOP_SAMPLES / float(sample_rate) * 1000.0
        onset_weights = _compute_onset_weights(audio, total_frames)

        decoded = np.zeros((total_frames, 5), dtype=np.float32)
        decoded[:, 0:3] = -1
        decoded[:, 3] = 12

        f_idx = 0
        while f_idx < total_frames:
            if not active_mask[f_idx]:
                f_idx += 1
                continue
            f_end = f_idx + 1
            while f_end < total_frames and active_mask[f_end]:
                f_end += 1
            inv_w = 1.0 / acc_w[f_idx:f_end, None]
            decoded[f_idx:f_end] = decode_musical_sequence(
                acc_r[f_idx:f_end] * inv_w,
                acc_q[f_idx:f_end] * inv_w,
                acc_e[f_idx:f_end] * inv_w,
                acc_b[f_idx:f_end] * inv_w,
                combo_mask=getattr(predictor, "combo_mask", None),
                onset_weights=onset_weights[f_idx:f_end],
                frame_ms=frame_ms,
            )
            f_idx = f_end

        frame_results: list[dict[str, Any]] = []
        for g in range(total_frames):
            silent = not bool(active_mask[g])
            if silent:
                r, q, e, b, c = -1, -1, -1, 12, 0.0
            else:
                r, q, e, b, c = (
                    int(decoded[g, 0]),
                    int(decoded[g, 1]),
                    int(decoded[g, 2]),
                    int(decoded[g, 3]),
                    float(decoded[g, 4]),
                )
            s_ms = round(g * frame_ms, 1)
            e_ms = duration_ms if g == total_frames - 1 else round((g + 1) * frame_ms, 1)
            frame_results.append({
                "start_ms": s_ms,
                "end_ms": e_ms,
                "root_id": r,
                "quality_id": q,
                "ext_id": e,
                "bass_id": b,
                "chord": chord_name(r, q, e, b),
                "confidence": round(c, 4),
                "silent": silent,
            })

        merged = _prune_short_segments(frame_results, min_duration_ms=min_duration_ms)
        for seg in merged:
            if not seg["silent"] and seg["confidence"] < confidence_threshold:
                seg["root_id"] = -1
                seg["quality_id"] = -1
                seg["ext_id"] = -1
                seg["bass_id"] = 12
                seg["chord"] = "N"
        merged = _merge_consecutive(merged)
        if AUTO_KEY_SPELLING:
            merged = apply_key_spelling(merged)
        if merged:
            merged[0]["start_ms"] = 0.0
            merged[-1]["end_ms"] = duration_ms
        return merged

    frame_data: dict[int, dict[str, Any]] = {}
    observed_n_frames = expected_crop_frames

    for pos, crop in windows:
        silent = not _rms_gate(crop, rms_threshold_db)
        if silent:
            n_frames = observed_n_frames
            start_frame = int(round(pos / float(crop_samples) * n_frames))
            for t in range(n_frames):
                g = start_frame + t
                if g not in frame_data:
                    frame_data[g] = {
                        "root_id": -1,
                        "quality_id": -1,
                        "ext_id": -1,
                        "bass_id": 12,
                        "conf": 0.0,
                        "silent": True,
                    }
        else:
            wav = _normalize(crop)
            preds = predictor.predict(wav)
            n_frames = len(preds)
            observed_n_frames = n_frames
            start_frame = int(round(pos / float(crop_samples) * n_frames))
            for t in range(n_frames):
                g = start_frame + t
                r, q, e, b, c = preds[t]
                r, q, e, b = canonicalize_chord_tuple(int(r), int(q), int(e), int(b))
                c = float(c)
                if c < confidence_threshold:
                    r, q, e, b = -1, -1, -1, 12
                if g not in frame_data or frame_data[g]["silent"] or c > frame_data[g]["conf"]:
                    frame_data[g] = {
                        "root_id": r,
                        "quality_id": q,
                        "ext_id": e,
                        "bass_id": b,
                        "conf": c,
                        "silent": False,
                    }

    max_g = max(frame_data.keys()) + 1 if frame_data else expected_crop_frames
    step_ms = duration_ms / float(max(1, max_g))
    frame_results = []
    for g in range(max_g):
        fd = frame_data.get(g)
        if fd is None:
            r, q, e, b, c, s = -1, -1, -1, 12, 0.0, True
        else:
            r, q, e, b, c, s = fd["root_id"], fd["quality_id"], fd["ext_id"], fd["bass_id"], fd["conf"], fd["silent"]
        frame_results.append({
            "start_ms": round(g * step_ms, 1),
            "end_ms": duration_ms if g == max_g - 1 else round((g + 1) * step_ms, 1),
            "root_id": r,
            "quality_id": q,
            "ext_id": e,
            "bass_id": b,
            "chord": chord_name(r, q, e, b),
            "confidence": round(c, 4),
            "silent": s,
        })

    merged = _prune_short_segments(frame_results, min_duration_ms=min_duration_ms)
    if AUTO_KEY_SPELLING:
        merged = apply_key_spelling(merged)
    if merged:
        merged[0]["start_ms"] = 0.0
        merged[-1]["end_ms"] = duration_ms
    return merged


def infer_audio(
    predictor: AbstractModelRunner,
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    crop_s: int = CROP_S,
    step_s: float = STEP_S,
    rms_threshold_db: float = RMS_THRESHOLD_DB,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    min_duration_ms: float = MIN_DURATION_MS,
    include_silence: bool = False,
) -> list[dict[str, Any]]:
    if getattr(predictor, "is_frame_level", False):
        segments = _infer_frame_level(
            predictor,
            audio,
            sample_rate=sample_rate,
            crop_s=crop_s,
            step_s=step_s,
            rms_threshold_db=rms_threshold_db,
            confidence_threshold=confidence_threshold,
            min_duration_ms=min_duration_ms,
        )
        return segments if include_silence else _filter_no_chord_segments(segments)

    crop_samples = crop_s * sample_rate
    step_samples = int(step_s * sample_rate)
    audio_len = len(audio)
    windows = _build_windows(audio, crop_samples, step_samples)

    raw_preds: list[dict[str, Any]] = []
    for pos, crop in windows:
        silent = not _rms_gate(crop, rms_threshold_db)
        if silent:
            raw_preds.append({"pos": pos, "root_id": -1, "quality_id": -1, "ext_id": -1, "bass_id": 12, "conf": 0.0, "silent": True})
            continue
        wav = _normalize(crop)
        root_id, qual_id, ext_id, bass_id, conf = predictor.predict(wav)
        reliable = conf >= confidence_threshold
        if not reliable:
            root_id, qual_id, ext_id, bass_id = -1, -1, -1, 12
        raw_preds.append({"pos": pos, "root_id": root_id, "quality_id": qual_id, "ext_id": ext_id, "bass_id": bass_id, "conf": conf, "silent": False})

    segments = _vote_and_merge(raw_preds, audio_len, sample_rate, step_samples, crop_samples)
    return segments if include_silence else _filter_no_chord_segments(segments)


class PredictUseCase:
    def __init__(
        self,
        model_runner_provider: Callable[[], AbstractModelRunner],
        audio_decoder: AbstractAudioDecoder,
        stem_router: AbstractStemRouter | None = None,
        separator_provider: Callable[[str], AbstractStemSeparator | None] | None = None,
        stem_cache: AbstractStemCache | None = None,
    ):
        self._model_runner_provider = model_runner_provider
        self._audio_decoder = audio_decoder
        self._stem_router = stem_router
        self._separator_provider = separator_provider
        self._stem_cache = stem_cache

    def _prepare_audio_int16(
        self,
        req: PredictAudioRequest,
        progress_cb: Callable[[int, str], None] | None = None,
    ) -> np.ndarray:
        raw_bytes = req.raw_bytes
        filename = req.filename
        if raw_bytes is None and req.filepath is not None:
            raw_bytes = req.filepath.read_bytes()
            if not filename:
                filename = req.filepath.name
        if raw_bytes is None:
            raise ValueError("PredictAudioRequest requires either raw_bytes or filepath")

        buf = self._audio_decoder.decode_bytes(raw_bytes, filename=filename)
        mode = (req.demucs_mode or "auto").lower()
        use_sep = req.separate and mode != "off" and self._separator_provider is not None

        if not use_sep:
            if progress_cb is not None:
                progress_cb(45, "Decoding and resampling audio...")
            return self._audio_decoder.to_int16_mono(buf.mono_f32(), buf.sample_rate, req.sample_rate)

        if mode == "auto" and self._stem_router is not None and self._stem_router.is_solo_clean(buf.channels, buf.sample_rate):
            if progress_cb is not None:
                progress_cb(16, "Solo clean audio detected, bypassing Demucs")
            return self._audio_decoder.to_int16_mono(buf.mono_f32(), buf.sample_rate, req.sample_rate)

        stems_i16: np.ndarray | None = None
        if self._stem_cache is not None:
            if req.filepath is not None:
                stems_i16 = self._stem_cache.get_by_file(req.filepath, req.demucs_model, req.sample_rate)
            else:
                stems_i16 = self._stem_cache.get_by_bytes(raw_bytes, req.demucs_model, req.sample_rate)
            if stems_i16 is not None and progress_cb is not None:
                progress_cb(55, f"Loaded cached Demucs stems ({req.demucs_model})")

        if stems_i16 is None:
            separator = self._separator_provider(req.demucs_model) if self._separator_provider is not None else None
            if separator is None:
                return self._audio_decoder.to_int16_mono(buf.mono_f32(), buf.sample_rate, req.sample_rate)

            def _on_sep_pct(frac: float) -> None:
                if progress_cb is not None:
                    p_int = int(round(frac * 100))
                    ui_bar = 22 + int(round(frac * 46))
                    progress_cb(ui_bar, f"Demucs ({req.demucs_model}): {p_int}%")

            stems_i16 = separator.separate_waveform(
                buf.channels,
                sr=buf.sample_rate,
                target_sr=req.sample_rate,
                progress_cb=_on_sep_pct if progress_cb is not None else None,
                show_progress=(progress_cb is None),
            )
            if self._stem_cache is not None:
                if req.filepath is not None:
                    self._stem_cache.put_by_file(req.filepath, req.demucs_model, stems_i16, req.sample_rate)
                else:
                    self._stem_cache.put_by_bytes(raw_bytes, req.demucs_model, stems_i16, req.sample_rate)

        if (
            mode == "auto"
            and self._stem_router is not None
            and buf.channels.shape[-1] >= buf.sample_rate * 8
        ):
            if progress_cb is not None:
                progress_cb(69, "Running dynamic solo/full-band stem router...")
            return self._stem_router.route_dynamic(
                buf.channels,
                sr=buf.sample_rate,
                target_sr=req.sample_rate,
                separator=None,
                precomputed_stems=stems_i16,
            )

        return stems_i16

    def execute_bytes(
        self,
        req: PredictAudioRequest,
        progress_cb: Callable[[int, str], None] | None = None,
    ) -> PredictAudioResponse:
        t_start = time.perf_counter()
        audio_i16 = self._prepare_audio_int16(req, progress_cb=progress_cb)
        if progress_cb is not None:
            progress_cb(75, "Running chord recognition model...")
        runner = self._model_runner_provider()
        chords = infer_audio(
            runner,
            audio_i16,
            sample_rate=req.sample_rate,
            crop_s=req.crop_s,
            step_s=req.step_s,
            rms_threshold_db=req.rms_threshold_db,
            confidence_threshold=req.confidence_threshold,
            min_duration_ms=req.min_duration_ms,
            include_silence=req.include_silence,
        )
        peaks = compute_waveform_peaks(audio_i16, n_peaks=req.n_peaks) if req.compute_peaks else None
        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        return PredictAudioResponse(
            duration_ms=round(len(audio_i16) / float(req.sample_rate) * 1000.0, 1),
            separated=req.separate and req.demucs_mode.lower() != "off",
            demucs_mode=req.demucs_mode,
            segments=len(chords),
            elapsed_ms=elapsed_ms,
            chords=chords,
            peaks=peaks,
        )

    def execute_array(self, req: PredictArrayRequest) -> PredictAudioResponse:
        t_start = time.perf_counter()
        runner = self._model_runner_provider()
        chords = infer_audio(
            runner,
            req.audio_int16,
            sample_rate=req.sample_rate,
            crop_s=req.crop_s,
            step_s=req.step_s,
            rms_threshold_db=req.rms_threshold_db,
            confidence_threshold=req.confidence_threshold,
            min_duration_ms=req.min_duration_ms,
            include_silence=req.include_silence,
        )
        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        return PredictAudioResponse(
            duration_ms=round(len(req.audio_int16) / float(req.sample_rate) * 1000.0, 1),
            separated=False,
            demucs_mode="off",
            segments=len(chords),
            elapsed_ms=elapsed_ms,
            chords=chords,
        )
