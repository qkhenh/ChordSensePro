from __future__ import annotations

import logging
from typing import Any

import numpy as np

from ai.application.ports.audio_ports import AbstractStemSeparator
from ai.config import DEMUCS_MODEL, DEMUCS_SEGMENT, SAMPLE_RATE

log = logging.getLogger(__name__)

try:
    import torchaudio
    _TORCHAUDIO_AVAILABLE = True
except ImportError:
    _TORCHAUDIO_AVAILABLE = False


class HarmonicSeparator(AbstractStemSeparator):
    HARMONIC_STEMS = ("other", "bass", "guitar", "piano")

    def __init__(
        self,
        model_name: str = DEMUCS_MODEL,
        segment: float = DEMUCS_SEGMENT,
        device: str | None = None,
    ):
        import torch
        from demucs.pretrained import get_model

        self.model_name = model_name
        self.segment = segment
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = get_model(model_name)
        self.model.cpu()
        self.model.eval()
        self.samplerate = int(getattr(self.model, "samplerate", 44100))
        self.sources = list(getattr(self.model, "sources", ["drums", "bass", "other", "vocals"]))
        log.info(
            f"HarmonicSeparator ready: model={model_name}, sr={self.samplerate}, "
            f"segment={segment}s, target_device={self.device}"
        )

    def _resample_tensor(self, tensor_ct: Any, orig_sr: int, target_sr: int) -> Any:
        import torch

        if orig_sr == target_sr:
            return tensor_ct
        if _TORCHAUDIO_AVAILABLE:
            is_1d = tensor_ct.ndim == 1
            x = tensor_ct.unsqueeze(0) if is_1d else tensor_ct
            y = torchaudio.functional.resample(x, orig_sr, target_sr)
            return y.squeeze(0) if is_1d else y
        import librosa

        arr = tensor_ct.numpy()
        if arr.ndim == 1:
            return torch.from_numpy(librosa.resample(arr, orig_sr=orig_sr, target_sr=target_sr))
        chans = [librosa.resample(arr[c], orig_sr=orig_sr, target_sr=target_sr) for c in range(arr.shape[0])]
        return torch.from_numpy(np.stack(chans, axis=0))

    def _run_demucs_stems(
        self,
        wav_float: np.ndarray,
        sr: int,
        progress_cb: Any | None = None,
        show_progress: bool = True,
    ) -> Any:
        import torch
        from demucs.apply import apply_model

        if wav_float.ndim == 1:
            stereo = np.stack([wav_float, wav_float], axis=0).astype(np.float32)
        elif wav_float.shape[0] <= 2 and wav_float.shape[0] < wav_float.shape[-1]:
            stereo = wav_float[:2].astype(np.float32)
            if stereo.shape[0] == 1:
                stereo = np.repeat(stereo, 2, axis=0)
        else:
            stereo = wav_float.T[:2].astype(np.float32)
            if stereo.shape[0] == 1:
                stereo = np.repeat(stereo, 2, axis=0)

        wav_t = self._resample_tensor(torch.from_numpy(stereo), sr, self.samplerate)
        total_samples = int(wav_t.shape[-1])
        seg_samples = int(self.segment * self.samplerate)
        ref = wav_t.mean(0)
        ref_mean = ref.mean()
        ref_std = ref.std() + 1e-8
        wav_norm_cpu = ((wav_t - ref_mean) / ref_std).unsqueeze(0).cpu()

        def _demucs_cb(d: dict) -> None:
            if progress_cb is None or d.get("state") != "end":
                return
            try:
                n_m = max(1, int(d.get("models", 1)))
                m_i = int(d.get("model_idx_in_bag", 0))
                off = int(d.get("segment_offset", 0))
                sub_f = min(1.0, float(off + seg_samples) / max(total_samples, 1))
                progress_cb(min(1.0, (m_i + sub_f) / float(n_m)))
            except Exception:
                pass

        def _run_apply(dev: str):
            try:
                if dev == "cuda":
                    torch.cuda.empty_cache()
                self.model.to(dev)
                with torch.no_grad():
                    out = apply_model(
                        self.model,
                        wav_norm_cpu,
                        segment=self.segment,
                        split=True,
                        overlap=0.25,
                        device=dev,
                        progress=show_progress,
                        callback=(_demucs_cb if progress_cb is not None else None),
                    )[0]
                return out.cpu() * ref_std + ref_mean
            finally:
                self.model.cpu()
                if dev == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()

        try:
            return _run_apply(self.device)
        except RuntimeError as exc:
            if self.device == "cuda" and "out of memory" in str(exc).lower():
                log.warning("Demucs CUDA OOM on this call - retrying on CPU without disabling CUDA permanently")
                torch.cuda.empty_cache()
                return _run_apply("cpu")
            raise

    def separate_all_stems(
        self,
        wav_float: np.ndarray,
        sr: int,
        target_sr: int | None = None,
        progress_cb: Any | None = None,
        show_progress: bool = True,
    ) -> tuple[dict[str, np.ndarray], int]:
        stems = self._run_demucs_stems(
            wav_float,
            sr=sr,
            progress_cb=progress_cb,
            show_progress=show_progress,
        )
        out_sr = int(target_sr or self.samplerate)
        result: dict[str, np.ndarray] = {}
        for idx, stem_name in enumerate(self.sources):
            stem_t = self._resample_tensor(stems[idx], self.samplerate, out_sr)
            result[stem_name] = np.ascontiguousarray(stem_t.numpy(), dtype=np.float32)
        return result, out_sr

    def separate_waveform(
        self,
        wav_float: np.ndarray,
        sr: int,
        target_sr: int = SAMPLE_RATE,
        progress_cb: Any | None = None,
        show_progress: bool = True,
    ) -> np.ndarray:
        stems = self._run_demucs_stems(
            wav_float,
            sr=sr,
            progress_cb=progress_cb,
            show_progress=show_progress,
        )

        mix = None
        for stem_name in self.HARMONIC_STEMS:
            if stem_name in self.sources:
                idx = self.sources.index(stem_name)
                mix = stems[idx] if mix is None else (mix + stems[idx])

        if mix is None:
            raise RuntimeError(f"Demucs model {self.model_name} missing harmonic stems {self.HARMONIC_STEMS}")

        peak = float(mix.abs().max().item()) if mix.numel() else 0.0
        if peak > 0.99:
            mix = mix * (0.99 / peak)

        mono = self._resample_tensor(mix.mean(dim=0), self.samplerate, target_sr)
        return (np.clip(mono.numpy(), -1.0, 1.0) * 32767.0).astype(np.int16)

    def separate_int16(self, audio_int16: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
        wav_f = audio_int16.astype(np.float32) / 32768.0
        return self.separate_waveform(wav_f, sr=sr, target_sr=sr)
