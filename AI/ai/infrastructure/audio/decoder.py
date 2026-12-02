from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np

from ai.application.ports.audio_ports import (
    AbstractAudioDecoder,
    AbstractStemRouter,
    AbstractStemSeparator,
)
from ai.config import DEMUCS_MODE_DEFAULT
from ai.domain.entities import AudioBuffer

log = logging.getLogger(__name__)

try:
    import torchaudio
    _TORCHAUDIO_AVAILABLE = True
except ImportError:
    _TORCHAUDIO_AVAILABLE = False


def resample_mono_waveform(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32)
    if orig_sr == target_sr:
        return x
    if _TORCHAUDIO_AVAILABLE:
        import torch
        return torchaudio.functional.resample(
            torch.from_numpy(x).unsqueeze(0), orig_sr, target_sr
        ).squeeze(0).numpy().astype(np.float32)
    import librosa
    return librosa.resample(x, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)


def _decode_raw_waveform(data: bytes, filename: str = "") -> tuple[np.ndarray, int]:
    ext = Path(filename).suffix.lower() if filename else ""
    if ext in ("", ".wav", ".flac", ".ogg", ".mp3"):
        try:
            import soundfile as sf
            audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
            channels = audio.T
            if channels.shape[0] == 1:
                channels = np.repeat(channels, 2, axis=0)
            return np.ascontiguousarray(channels, dtype=np.float32), int(sr)
        except Exception as exc:
            log.debug(f"soundfile decode failed ({exc}), falling back to librosa")

    import librosa
    wav, sr_orig = librosa.load(io.BytesIO(data), sr=None, mono=False)
    if wav.ndim == 1:
        wav = np.stack([wav, wav], axis=0)
    return wav.astype(np.float32), int(sr_orig)


class SoundfileAudioDecoder(AbstractAudioDecoder):
    def decode_bytes(self, data: bytes, filename: str = "") -> AudioBuffer:
        channels, sr = _decode_raw_waveform(data, filename=filename)
        return AudioBuffer(channels=channels, sample_rate=sr, filename=filename)

    def resample_mono(self, wav_mono: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        return resample_mono_waveform(wav_mono, orig_sr, target_sr)

    def to_int16_mono(self, wav_mono: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        resampled = self.resample_mono(wav_mono, orig_sr, target_sr)
        return (np.clip(resampled, -1.0, 1.0) * 32767.0).astype(np.int16)


def load_audio_bytes(
    data: bytes,
    target_sr: int,
    filename: str = "",
    separate: bool = False,
    separator: AbstractStemSeparator | None = None,
    demucs_mode: str = DEMUCS_MODE_DEFAULT,
    router: AbstractStemRouter | None = None,
) -> np.ndarray:
    decoder = SoundfileAudioDecoder()
    mode = (demucs_mode or "auto").lower()
    if separate and mode != "off" and separator is not None:
        buf = decoder.decode_bytes(data, filename=filename)
        if mode == "auto":
            if router is not None:
                is_solo = router.is_solo_clean(buf.channels, buf.sample_rate)
            else:
                from ai.infrastructure.audio.hpss_router import detect_solo_clean_audio
                is_solo = detect_solo_clean_audio(buf.channels, buf.sample_rate)
            if is_solo:
                log.info("Auto-detected clean solo instrument (no drums/vocals) - bypassing Demucs")
                return decoder.to_int16_mono(buf.mono_f32(), buf.sample_rate, target_sr)

            if buf.channels.shape[-1] >= buf.sample_rate * 8:
                if router is not None:
                    return router.route_dynamic(buf.channels, sr=buf.sample_rate, target_sr=target_sr, separator=separator)
                from ai.infrastructure.audio.hpss_router import route_audio_stems_dynamic
                return route_audio_stems_dynamic(buf.channels, sr=buf.sample_rate, target_sr=target_sr, separator=separator)

        return separator.separate_waveform(buf.channels, sr=buf.sample_rate, target_sr=target_sr)

    buf = decoder.decode_bytes(data, filename=filename)
    return decoder.to_int16_mono(buf.mono_f32(), buf.sample_rate, target_sr)
