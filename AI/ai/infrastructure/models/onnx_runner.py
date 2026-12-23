from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

from ai.application.ports.model_runner import AbstractModelRunner
from ai.domain.music_theory import (
    N_INVERSIONS_V6,
    N_SKELETONS,
    N_SKELETONS_V6,
    N_TENSIONS_V6,
    N_TYPES,
    canonicalize_chord_tuple,
    weighted_chord_conf,
)
from ai.domain.postprocess import _softmax, _triangle_weights

try:
    import torch as _torch
    _torch_lib = os.path.join(os.path.dirname(_torch.__file__), "lib")
    os.environ["PATH"] = _torch_lib + os.pathsep + os.environ.get("PATH", "")
except ImportError:
    pass

try:
    import onnxruntime as ort
    _ORT_AVAILABLE = True
except ImportError:
    _ORT_AVAILABLE = False

log = logging.getLogger(__name__)


class ONNXPredictor(AbstractModelRunner):
    def __init__(self, model_path: str, classes_json: str | None = None):
        if not _ORT_AVAILABLE:
            raise RuntimeError("onnxruntime not installed: pip install onnxruntime-gpu")

        providers: list[Any] = [
            ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}),
            "CPUExecutionProvider",
        ]
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=providers)

        active = self.session.get_providers()[0]
        log.info(f"ONNX model loaded: {model_path} | provider: {active}")

        self.input_name = self.session.get_inputs()[0].name
        outputs_meta = self.session.get_outputs()

        p = Path(model_path)
        meta_path = p.with_suffix(".meta.json")
        self.v5_meta: dict[str, Any] = {}
        if meta_path.exists():
            try:
                self.v5_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                self.v5_meta = {}

        dec_name = self.v5_meta.get("decoder_onnx", f"{p.stem}_decoder{p.suffix}")
        dec_path = p.with_name(dec_name)
        self.decoder_session = None
        self.is_v5 = False
        self.is_v6 = False
        self.supports_frame_probs = True
        if dec_path.exists():
            self.decoder_session = ort.InferenceSession(str(dec_path), sess_options=opts, providers=providers)
            self.is_v5 = True
            self.is_v6 = int(self.v5_meta.get("arch_version", 5)) >= 6
            self.is_frame_level = True
            self.crf_stride = int(self.v5_meta.get("crf_stride", 2 if self.is_v6 else 4))
            self.context_dim = int(self.v5_meta.get("context_dim", 256))
            self.cqt_bins = int(self.v5_meta.get("cqt_bins", 96 if self.is_v6 else 60))
            self.has_v5_cqt = bool(outputs_meta and len(outputs_meta) >= 2)
            self.dec_has_cqt = any(m.name == "cqt" for m in self.decoder_session.get_inputs())
            log.info(
                f"ONNX v{6 if self.is_v6 else 5} Full-Song Context Decoder loaded: {dec_path} "
                f"(cqt_bins={self.cqt_bins}, stride={self.crf_stride})"
            )
        else:
            self.is_frame_level = bool(
                outputs_meta and outputs_meta[0].shape and len(outputs_meta[0].shape) == 3
            )
            self.crf_stride = 4
            self.context_dim = 256
            self.cqt_bins = 60
            self.has_v5_cqt = False
            self.dec_has_cqt = False

        self.combo_mask: np.ndarray | None = None
        candidates = [classes_json] if classes_json else []
        candidates.extend([
            "../DE/data/export/v3/classes.json",
            "../DE/data/export/v2/classes.json",
            "DE/data/export/v3/classes.json",
            "DE/data/export/v2/classes.json",
        ])
        for cand in candidates:
            if cand and Path(cand).exists():
                data = json.loads(Path(cand).read_text(encoding="utf-8"))
                if "valid_combo_mask" in data:
                    self.combo_mask = np.array(data["valid_combo_mask"], dtype=bool)
                    log.info(f"Loaded valid_combo_mask from {cand}")
                    break

    def encode_chunk_v5(self, wav_float32: np.ndarray) -> np.ndarray:
        inp = wav_float32[np.newaxis, :].astype(np.float32)
        emb = self.session.run(None, {self.input_name: inp})[0]
        return emb[0]

    def encode_chunk_v5_full(self, wav_float32: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        inp = wav_float32[np.newaxis, :].astype(np.float32)
        outs = self.session.run(None, {self.input_name: inp})
        cqt = outs[1][0] if len(outs) >= 2 else None
        return outs[0][0], cqt

    def encode_chunks_batch_v5(self, wav_batch_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        outs = self.session.run(None, {self.input_name: wav_batch_f32.astype(np.float32, copy=False)})
        cqt_b = outs[1] if len(outs) >= 2 else None
        return outs[0], cqt_b

    def decode_song_v5(
        self,
        song_emb: np.ndarray,
        frame_rms_db: np.ndarray,
        song_cqt: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        if self.decoder_session is None:
            raise RuntimeError("v5 decoder_session is not initialized")

        total_frames, _ = song_emb.shape
        max_win_frames = 4500
        step_frames = 2252
        stride = self.crf_stride
        use_cqt = bool(getattr(self, "dec_has_cqt", False))
        if use_cqt and song_cqt is None:
            song_cqt = np.zeros((total_frames, getattr(self, "cqt_bins", 60)), dtype=np.float32)

        if total_frames <= int(max_win_frames * 1.25):
            feed: dict[str, np.ndarray] = {
                "emb": song_emb[np.newaxis, :, :].astype(np.float32),
                "frame_rms_db": frame_rms_db[np.newaxis, :].astype(np.float32),
            }
            if use_cqt and song_cqt is not None:
                feed["cqt"] = song_cqt[np.newaxis, :, :].astype(np.float32)
            outs = self.decoder_session.run(None, feed)
            res = {
                "crf_emissions": outs[0][0],
                "crf_transitions": outs[1],
                "crf_start": outs[2],
                "crf_end": outs[3],
                "type_logits_by_root": outs[4][0],
                "bass_logits": outs[5][0],
                "key_logits": outs[6][0],
                "sustain_env": outs[7][0],
            }
            if len(outs) >= 9:
                res["true_bass_logits"] = outs[8][0]
            return res

        total_crf = int(np.ceil(total_frames / float(stride)))
        acc_crf = np.zeros((total_crf, 1 + 12 * N_SKELETONS), dtype=np.float32)
        acc_w_crf = np.zeros(total_crf, dtype=np.float32)
        acc_type = np.zeros((total_frames, 12, N_TYPES), dtype=np.float32)
        acc_bass = np.zeros((total_frames, 13), dtype=np.float32)
        acc_tbass = np.zeros((total_frames, 13), dtype=np.float32)
        has_tbass = False
        acc_key = np.zeros((total_frames, 24), dtype=np.float32)
        acc_sust = np.zeros((total_frames, 12), dtype=np.float32)
        acc_w = np.zeros(total_frames, dtype=np.float32)

        crf_trans = crf_start = crf_end = None
        pos = 0
        starts = []
        while pos + max_win_frames <= total_frames:
            starts.append(pos)
            pos += step_frames
        if not starts or starts[-1] + max_win_frames < total_frames:
            last_s = max(0, ((total_frames - max_win_frames) // stride) * stride)
            if not starts or last_s != starts[-1]:
                starts.append(last_s)

        for s in starts:
            e = min(total_frames, s + max_win_frames)
            feed_w: dict[str, np.ndarray] = {
                "emb": song_emb[np.newaxis, s:e, :].astype(np.float32),
                "frame_rms_db": frame_rms_db[np.newaxis, s:e].astype(np.float32),
            }
            if use_cqt and song_cqt is not None:
                feed_w["cqt"] = song_cqt[np.newaxis, s:e, :].astype(np.float32)
            outs = self.decoder_session.run(None, feed_w)
            crf_em, crf_trans, crf_start, crf_end = outs[0][0], outs[1], outs[2], outs[3]
            tw = _triangle_weights(e - s)
            acc_type[s:e] += outs[4][0] * tw[:, None, None]
            acc_bass[s:e] += outs[5][0] * tw[:, None]
            acc_key[s:e] += outs[6][0] * tw[:, None]
            acc_sust[s:e] += outs[7][0] * tw[:, None]
            if len(outs) >= 9:
                acc_tbass[s:e] += outs[8][0] * tw[:, None]
                has_tbass = True
            acc_w[s:e] += tw

            cs = s // stride
            ce = min(total_crf, cs + len(crf_em))
            tw_c = _triangle_weights(ce - cs)
            acc_crf[cs:ce] += crf_em[: ce - cs] * tw_c[:, None]
            acc_w_crf[cs:ce] += tw_c

        inv_w = 1.0 / np.maximum(acc_w, 1e-6)
        inv_wc = 1.0 / np.maximum(acc_w_crf, 1e-6)
        res_ola = {
            "crf_emissions": acc_crf * inv_wc[:, None],
            "crf_transitions": crf_trans,
            "crf_start": crf_start,
            "crf_end": crf_end,
            "type_logits_by_root": acc_type * inv_w[:, None, None],
            "bass_logits": acc_bass * inv_w[:, None],
            "key_logits": acc_key * inv_w[:, None],
            "sustain_env": acc_sust * inv_w[:, None],
        }
        if has_tbass:
            res_ola["true_bass_logits"] = acc_tbass * inv_w[:, None]
        return res_ola

    def decode_song_v6(
        self,
        song_emb: np.ndarray,
        frame_rms_db: np.ndarray,
        song_cqt: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        if self.decoder_session is None:
            raise RuntimeError("v6 decoder_session is not initialized")

        total_frames, _ = song_emb.shape
        cqt_bins = int(getattr(self, "cqt_bins", 96))
        if song_cqt is None:
            song_cqt = np.zeros((total_frames, cqt_bins), dtype=np.float32)

        def _unpack(outs: list[np.ndarray]) -> dict[str, np.ndarray]:
            return {
                "crf_emissions": outs[0][0],
                "crf_transitions": outs[1],
                "crf_start": outs[2],
                "crf_end": outs[3],
                "crf_dyn_params": outs[4],
                "tension_logits_by_root": outs[5][0],
                "inv_logits_by_root": outs[6][0],
                "bass_logits": outs[7][0],
                "true_bass_logits": outs[8][0],
                "boundary_logits": outs[9][0],
                "key_logits": outs[10][0],
                "sustain_env": outs[11][0],
                "fast_chord_env": outs[12][0],
            }

        max_single_frames = 4800
        if total_frames <= max_single_frames:
            feed = {
                "emb": song_emb[np.newaxis, :, :].astype(np.float32),
                "frame_rms_db": frame_rms_db[np.newaxis, :].astype(np.float32),
                "cqt": song_cqt[np.newaxis, :, :].astype(np.float32),
            }
            return _unpack(self.decoder_session.run(None, feed))

        stride = self.crf_stride
        win_f = 4500
        step_f = 2250
        total_crf = int(np.ceil(total_frames / float(stride)))
        acc_crf = np.zeros((total_crf, 1 + 12 * N_SKELETONS_V6), dtype=np.float32)
        acc_wc = np.zeros(total_crf, dtype=np.float32)
        acc_tens = np.zeros((total_frames, 12, N_TENSIONS_V6), dtype=np.float32)
        acc_inv = np.zeros((total_frames, 12, N_INVERSIONS_V6), dtype=np.float32)
        acc_bass = np.zeros((total_frames, 13), dtype=np.float32)
        acc_tb = np.zeros((total_frames, 13), dtype=np.float32)
        acc_bnd = np.zeros((total_frames, 2), dtype=np.float32)
        acc_key = np.zeros((total_frames, 24), dtype=np.float32)
        acc_sus = np.zeros((total_frames, 12), dtype=np.float32)
        acc_fast = np.zeros((total_frames, 12), dtype=np.float32)
        acc_w = np.zeros(total_frames, dtype=np.float32)

        starts: list[int] = []
        pos = 0
        while pos + win_f <= total_frames:
            starts.append(pos)
            pos += step_f
        if not starts or starts[-1] + win_f < total_frames:
            last_s = max(0, ((total_frames - win_f) // stride) * stride)
            if not starts or last_s != starts[-1]:
                starts.append(last_s)

        crf_trans = crf_start = crf_end = crf_dyn = None
        for s in starts:
            e = min(total_frames, s + win_f)
            d = _unpack(self.decoder_session.run(None, {
                "emb": song_emb[np.newaxis, s:e, :].astype(np.float32),
                "frame_rms_db": frame_rms_db[np.newaxis, s:e].astype(np.float32),
                "cqt": song_cqt[np.newaxis, s:e, :].astype(np.float32),
            }))
            crf_trans, crf_start, crf_end, crf_dyn = (
                d["crf_transitions"], d["crf_start"], d["crf_end"], d["crf_dyn_params"]
            )
            tw = _triangle_weights(e - s)
            acc_tens[s:e] += d["tension_logits_by_root"] * tw[:, None, None]
            acc_inv[s:e] += d["inv_logits_by_root"] * tw[:, None, None]
            acc_bass[s:e] += d["bass_logits"] * tw[:, None]
            acc_tb[s:e] += d["true_bass_logits"] * tw[:, None]
            acc_bnd[s:e] += d["boundary_logits"] * tw[:, None]
            acc_key[s:e] += d["key_logits"] * tw[:, None]
            acc_sus[s:e] += d["sustain_env"] * tw[:, None]
            acc_fast[s:e] += d["fast_chord_env"] * tw[:, None]
            acc_w[s:e] += tw

            cs = s // stride
            ce = min(total_crf, cs + len(d["crf_emissions"]))
            tw_c = _triangle_weights(ce - cs)
            acc_crf[cs:ce] += d["crf_emissions"][: ce - cs] * tw_c[:, None]
            acc_wc[cs:ce] += tw_c

        inv_w = 1.0 / np.maximum(acc_w, 1e-6)
        inv_wc = 1.0 / np.maximum(acc_wc, 1e-6)
        return {
            "crf_emissions": acc_crf * inv_wc[:, None],
            "crf_transitions": crf_trans,
            "crf_start": crf_start,
            "crf_end": crf_end,
            "crf_dyn_params": crf_dyn,
            "tension_logits_by_root": acc_tens * inv_w[:, None, None],
            "inv_logits_by_root": acc_inv * inv_w[:, None, None],
            "bass_logits": acc_bass * inv_w[:, None],
            "true_bass_logits": acc_tb * inv_w[:, None],
            "boundary_logits": acc_bnd * inv_w[:, None],
            "key_logits": acc_key * inv_w[:, None],
            "sustain_env": acc_sus * inv_w[:, None],
            "fast_chord_env": acc_fast * inv_w[:, None],
        }

    def predict(self, wav_float32: np.ndarray) -> Any:
        inp = wav_float32[np.newaxis, :].astype(np.float32)
        outs = self.session.run(None, {self.input_name: inp})
        root_logits, qual_logits, ext_logits = outs[0], outs[1], outs[2]
        bass_logits = outs[3] if len(outs) > 3 else None

        if self.is_frame_level:
            root_prob = _softmax(root_logits[0], axis=-1)
            qual_prob = _softmax(qual_logits[0], axis=-1)
            ext_prob = _softmax(ext_logits[0], axis=-1)
            if bass_logits is not None:
                bass_prob = _softmax(bass_logits[0], axis=-1)
            else:
                bass_prob = np.zeros((len(root_prob), 13), dtype=np.float32)
                bass_prob[:, 12] = 1.0

            n_frames = len(root_prob)
            results: list[tuple[int, int, int, int, float]] = []
            for t in range(n_frames):
                root_id = int(np.argmax(root_prob[t]))
                root_conf = float(root_prob[t, root_id])

                qual_id = int(np.argmax(qual_prob[t]))
                qual_conf = float(qual_prob[t, qual_id])

                ep = ext_prob[t].copy()
                if self.combo_mask is not None:
                    ep = ep * self.combo_mask[qual_id]
                    if ep.sum() > 0:
                        ep /= ep.sum()
                ext_id = int(np.argmax(ep))
                ext_conf = float(ep[ext_id])

                bass_id = int(np.argmax(bass_prob[t])) if bass_prob is not None else 12
                if bass_id < 12 and bass_prob[t, bass_id] < 0.50:
                    bass_id = 12
                if bass_id == root_id:
                    bass_id = 12
                root_id, qual_id, ext_id, bass_id = canonicalize_chord_tuple(root_id, qual_id, ext_id, bass_id)
                avg_conf = float(weighted_chord_conf(root_conf, qual_conf, ext_conf))
                results.append((root_id, qual_id, ext_id, bass_id, avg_conf))
            return results

        root_prob = _softmax(root_logits[0], axis=-1)
        root_id = int(np.argmax(root_prob))
        root_conf = float(root_prob[root_id])

        qual_prob = _softmax(qual_logits[0], axis=-1)
        qual_id = int(np.argmax(qual_prob))
        qual_conf = float(qual_prob[qual_id])

        ext_prob = _softmax(ext_logits[0], axis=-1)
        if self.combo_mask is not None:
            ext_prob = ext_prob * self.combo_mask[qual_id]
            if ext_prob.sum() > 0:
                ext_prob /= ext_prob.sum()
        ext_id = int(np.argmax(ext_prob))
        ext_conf = float(ext_prob[ext_id])

        bass_id = 12
        if bass_logits is not None:
            bass_prob = _softmax(bass_logits[0], axis=-1)
            bass_id = int(np.argmax(bass_prob))
            if bass_id < 12 and bass_prob[bass_id] < 0.50:
                bass_id = 12
            if bass_id == root_id:
                bass_id = 12

        root_id, qual_id, ext_id, bass_id = canonicalize_chord_tuple(root_id, qual_id, ext_id, bass_id)
        avg_conf = float(weighted_chord_conf(root_conf, qual_conf, ext_conf))
        return root_id, qual_id, ext_id, bass_id, avg_conf

    def predict_frame_probs(
        self, wav_float32: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        inp = wav_float32[np.newaxis, :].astype(np.float32)
        outs = self.session.run(None, {self.input_name: inp})
        root_prob = _softmax(outs[0][0], axis=-1)
        qual_prob = _softmax(outs[1][0], axis=-1)
        ext_prob = _softmax(outs[2][0], axis=-1)
        if len(outs) > 3:
            bass_prob = _softmax(outs[3][0], axis=-1)
        else:
            bass_prob = np.zeros((len(root_prob), 13), dtype=np.float32)
            bass_prob[:, 12] = 1.0
        return root_prob, qual_prob, ext_prob, bass_prob
