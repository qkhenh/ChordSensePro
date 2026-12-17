from __future__ import annotations

import shutil
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import torch

AI_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_ROOT))

from ai.bootstrap import ApplicationContainer
from ai.infrastructure.audio.decoder import SoundfileAudioDecoder
from ai.infrastructure.audio.demucs_separator import HarmonicSeparator
from ai.interfaces.web.stem_flask_app import create_stem_web_app
from ai.interfaces.web.stem_job_runner import (
    _crop_audio_excerpt,
    create_stem_job,
    is_model_cached,
    run_stem_job,
)


class _FakeDemucsModel:
    samplerate = 24000
    sources = ["drums", "bass", "other", "vocals", "guitar", "piano"]

    def cpu(self):
        return self

    def eval(self):
        return self

    def to(self, _device):
        return self


def test_harmonic_separator_separate_all_stems_and_waveform(monkeypatch):
    import demucs.apply
    import demucs.pretrained

    monkeypatch.setattr(demucs.pretrained, "get_model", lambda _name: _FakeDemucsModel())

    def _fake_apply_model(_model, wav_norm, **_kwargs):
        b, c, t = wav_norm.shape
        out = torch.zeros((b, 6, c, t), dtype=torch.float32)
        for i in range(6):
            out[:, i] = 0.05 * (i + 1)
        return out

    monkeypatch.setattr(demucs.apply, "apply_model", _fake_apply_model)

    sep = HarmonicSeparator(model_name="htdemucs_6s", segment=4.0, device="cpu")
    wav = np.random.randn(2, 24000).astype(np.float32) * 0.2

    stems, out_sr = sep.separate_all_stems(wav, sr=24000, show_progress=False)
    assert out_sr == 24000
    assert set(stems.keys()) == {"drums", "bass", "other", "vocals", "guitar", "piano"}
    for arr in stems.values():
        assert arr.shape == (2, 24000)
        assert arr.dtype == np.float32

    harmonic_i16 = sep.separate_waveform(wav, sr=24000, target_sr=24000, show_progress=False)
    assert harmonic_i16.shape == (24000,)
    assert harmonic_i16.dtype == np.int16


def test_crop_audio_excerpt_takes_middle_clip():
    sr = 1000
    wav = np.zeros((2, 100 * sr), dtype=np.float32)
    cropped, start_s, end_s = _crop_audio_excerpt(wav, sr, clip_seconds=35.0, start_seconds=None)
    assert cropped.shape == (2, 35 * sr)
    assert start_s == 32.5
    assert end_s == 67.5

    full_crop, f_start, f_end = _crop_audio_excerpt(wav, sr, clip_seconds=0.0, start_seconds=None)
    assert full_crop.shape == (2, 100 * sr)
    assert f_start == 0.0
    assert f_end == 100.0


def test_stem_web_app_routes():
    fake_container = MagicMock(spec=ApplicationContainer)
    web_app = create_stem_web_app(container=fake_container)
    client = web_app.test_client()

    r_index = client.get("/")
    assert r_index.status_code == 200
    html = r_index.get_data(as_text=True)
    assert "So Sánh Tất Cả Model Tách Tiếng" in html
    assert 'id="clipSecondsSelect"' in html
    assert 'id="modelChecklist"' in html

    r_models = client.get("/models")
    assert r_models.status_code == 200
    models = r_models.get_json()["models"]
    model_ids = {m["id"] for m in models}
    assert {
        "htdemucs_ft",
        "htdemucs",
        "htdemucs_6s",
        "hdemucs_mmi",
        "mdx_extra",
        "mdx",
        "repro_mdx_a",
        "hpss_fast",
    }.issubset(model_ids)
    assert is_model_cached("hpss_fast") is True

    r_songs = client.get("/songs")
    assert r_songs.status_code == 200
    assert "songs" in r_songs.get_json()

    r_missing = client.get("/analyze/__missing__.wav")
    assert r_missing.status_code == 404

    r_bad_stem = client.get("/stem_audio/missing/htdemucs/vocals")
    assert r_bad_stem.status_code == 404

    if (AI_ROOT / "songs" / "TestPIANO.wav").exists():
        r_bad_model = client.get("/analyze/TestPIANO.wav?models=htdemucs,not_a_real_model")
        assert r_bad_model.status_code == 400


def test_run_stem_job_batch_middle_clip_and_serves_all_models(tmp_path, monkeypatch):
    import soundfile as sf
    import ai.interfaces.web.stem_job_runner as runner

    sr = 22050
    dur_s = 6.0
    t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
    stereo = np.stack([0.25 * np.sin(2.0 * np.pi * 220.0 * t), 0.25 * np.sin(2.0 * np.pi * 330.0 * t)], axis=1)
    song_path = tmp_path / "sample_batch.wav"
    sf.write(str(song_path), stereo, sr, subtype="PCM_16")

    class _MockSep:
        def __init__(self, model_name: str, segment: float = 6.0):
            self.model_name = model_name
            self.segment = segment
            self.sources = ["drums", "bass", "other", "vocals"]

        def separate_all_stems(self, wav_float, sr, target_sr=None, progress_cb=None, show_progress=True):
            if progress_cb is not None:
                progress_cb(0.5)
                progress_cb(1.0)
            n = wav_float.shape[-1]
            scale = 0.2 if self.model_name == "htdemucs_ft" else 0.1
            stems = {
                "drums": np.full((2, n), 0.02 * scale, dtype=np.float32),
                "bass": np.full((2, n), 0.08 * scale, dtype=np.float32),
                "other": np.full((2, n), 0.15 * scale, dtype=np.float32),
                "vocals": np.full((2, n), 0.05 * scale, dtype=np.float32),
            }
            return stems, int(target_sr or sr)

    monkeypatch.setattr(runner, "HarmonicSeparator", _MockSep)

    fake_container = MagicMock(spec=ApplicationContainer)
    fake_container.decoder = SoundfileAudioDecoder()

    job = create_stem_job(song_path.name)
    try:
        run_stem_job(
            job=job,
            filepath=song_path,
            models=["htdemucs_ft", "htdemucs", "hpss_fast"],
            clip_seconds=2.4,
            start_seconds=None,
            segment=6.0,
            container=fake_container,
            gpu_lock=threading.Lock(),
        )

        events = []
        while not job.q.empty():
            events.append(job.q.get_nowait())
        done_ev = [e for e in events if e.get("done")]
        assert len(done_ev) == 1
        res = done_ev[0]["result"]
        assert res["clip_start_s"] == 1.8
        assert res["clip_end_s"] == 4.2
        assert [m["model"] for m in res["models"]] == ["htdemucs_ft", "htdemucs", "hpss_fast"]
        assert all(m["error"] is None for m in res["models"])
        assert "harmonic" in res["models"][0]["metrics"]
        assert "harmonic" in res["models"][2]["metrics"]

        app = create_stem_web_app(container=fake_container)
        client = app.test_client()
        r_raw = client.get(f"/stem_audio/{job.id}/raw/raw")
        assert r_raw.status_code == 200
        r_ft = client.get(f"/stem_audio/{job.id}/htdemucs_ft/harmonic")
        assert r_ft.status_code == 200
        r_hpss = client.get(f"/stem_audio/{job.id}/hpss_fast/drums?download=1")
        assert r_hpss.status_code == 200
        assert "attachment" in r_hpss.headers.get("Content-Disposition", "")
    finally:
        if job.job_dir.exists():
            shutil.rmtree(job.job_dir, ignore_errors=True)


def test_test_ui_compare_different_stem_cutters_same_chord_model(tmp_path):
    import soundfile as sf
    from ai.interfaces.web.flask_app import create_web_app
    from ai.interfaces.web.job_runner import create_job, run_inference_job

    sr = 24000
    t = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False, dtype=np.float32)
    stereo = np.stack([0.25 * np.sin(2.0 * np.pi * 220.0 * t), 0.25 * np.sin(2.0 * np.pi * 440.0 * t)], axis=1)
    song_path = tmp_path / "cmp_stems.wav"
    sf.write(str(song_path), stereo, sr, subtype="PCM_16")

    model_file = tmp_path / "model_same.onnx"
    model_file.write_bytes(b"fake")

    fake_pred = MagicMock()
    fake_pred.is_v6 = False
    fake_pred.is_v5 = False
    fake_pred.is_frame_level = True
    fake_pred.context_dim = 256
    fake_pred.encode_chunks_batch_v5 = None
    del fake_pred.encode_chunks_batch_v5
    del fake_pred.encode_chunk_v5_full

    preds = np.zeros((187, 5), dtype=np.float32)
    preds[:, 3] = 12
    preds[:, 4] = 0.9
    fake_pred.predict.return_value = preds

    fake_container = MagicMock(spec=ApplicationContainer)
    fake_container.model_path = str(model_file)
    fake_container.classes_json = str(AI_ROOT.parent / "DE" / "data" / "export" / "v4" / "classes.json")
    fake_container.decoder = SoundfileAudioDecoder()
    fake_container.router = None
    fake_container.stem_cache = None
    fake_container.get_predictor.return_value = fake_pred
    fake_container.preload_predictor.return_value = fake_pred

    app = create_web_app(container=fake_container)
    client = app.test_client()
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    html = r_idx.get_data(as_text=True)
    assert 'id="demucsModelSelect"' in html
    assert 'id="demucsModelSelectB"' in html

    if (AI_ROOT / "songs" / "TestPIANO.wav").exists():
        assert client.get("/analyze/TestPIANO.wav?demucs_model=invalid_cut").status_code == 400
        assert client.get("/analyze/TestPIANO.wav?demucs_model_b=invalid_cut").status_code == 400

    job = create_job(song_path.name)
    run_inference_job(
        job=job,
        filepath=song_path,
        use_demucs=True,
        container=fake_container,
        gpu_lock=threading.Lock(),
        demucs_model="hpss_fast",
        compare_model_path=model_file,
        demucs_model_b="off",
        use_demucs_b=False,
    )
    events = []
    while not job.q.empty():
        events.append(job.q.get_nowait())
    done_ev = [e for e in events if e.get("done")]
    assert len(done_ev) == 1
    res = done_ev[0]["result"]
    assert res["model_a"] == "model_same.onnx"
    assert res["model_b"] == "model_same.onnx"
    assert res["demucs_a"] == "hpss_fast"
    assert res["demucs_b"] == "off"
    assert len(res["chords"]) >= 1
    assert len(res["chords_b"]) >= 1
