from __future__ import annotations

import ast
import io
import json
import sys
import tokenize
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

AI_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_ROOT))

from ai.application.dtos import PredictAudioResponse
from ai.bootstrap import ApplicationContainer
from ai.domain.postprocess import compute_waveform_peaks
from ai.infrastructure.audio.decoder import SoundfileAudioDecoder
from ai.interfaces.api.fastapi_app import create_app
from ai.interfaces.web.flask_app import create_web_app

BASELINE_PATH = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\f2b2a002-556e-45a4-8c34-b0a356c4dc05\scratch\parity_baseline.json"
)


def _iter_ai_py_files() -> list[Path]:
    return sorted(AI_ROOT.rglob("*.py"))


def _imported_top_packages(py_path: Path) -> set[tuple[str, ...]]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    mods: set[tuple[str, ...]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(tuple(alias.name.split(".")))
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(tuple(node.module.split(".")))
    return mods


def test_legacy_src_removed_and_no_src_imports():
    assert not (AI_ROOT / "src").exists()
    offenders: list[tuple[str, tuple[str, ...]]] = []
    for p in _iter_ai_py_files():
        for mod in _imported_top_packages(p):
            if mod and mod[0] == "src":
                offenders.append((str(p), mod))
    assert offenders == []


def test_zero_comments_and_docstrings_across_ai():
    bad_comments: list[tuple[str, int, str]] = []
    bad_docstrings: list[tuple[str, int]] = []
    for p in _iter_ai_py_files():
        text = p.read_text(encoding="utf-8")
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                bad_comments.append((str(p), tok.start[0], tok.string))
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    bad_docstrings.append((str(p), node.body[0].lineno))
    assert bad_comments == []
    assert bad_docstrings == []


def test_clean_architecture_dependency_rule():
    stdlib_names = getattr(sys, "stdlib_module_names", set())
    domain_allowed_external = {"numpy"}
    forbidden_inner = {
        "torch",
        "torchaudio",
        "transformers",
        "peft",
        "onnxruntime",
        "onnx",
        "fastapi",
        "flask",
        "demucs",
        "soundfile",
        "librosa",
        "scipy",
        "sklearn",
        "pandas",
    }

    for p in sorted((AI_ROOT / "ai" / "domain").rglob("*.py")):
        for mod in _imported_top_packages(p):
            top = mod[0]
            assert top not in forbidden_inner, f"Domain imported forbidden library {top} in {p}"
            if top == "ai":
                assert len(mod) >= 2 and mod[1] in {"config", "domain"}, f"Domain imported {mod} in {p}"
            else:
                assert top in stdlib_names or top in domain_allowed_external, f"Unexpected domain dep {mod} in {p}"

    for p in sorted((AI_ROOT / "ai" / "application").rglob("*.py")):
        for mod in _imported_top_packages(p):
            top = mod[0]
            assert top not in forbidden_inner, f"Application imported forbidden library {top} in {p}"
            if top == "ai":
                assert len(mod) >= 2 and mod[1] in {"config", "domain", "application"}, f"Application imported {mod} in {p}"
            else:
                assert top in stdlib_names or top in domain_allowed_external, f"Unexpected application dep {mod} in {p}"


def test_fastapi_contract_and_cors():
    fake_container = MagicMock(spec=ApplicationContainer)
    fake_container.model_path = "results/model_v6_fullsong_p3.onnx"
    fake_pred = MagicMock()
    fake_pred.is_v6 = True
    fake_pred.is_v5 = True
    fake_container.get_predictor.return_value = fake_pred

    sample_segments = [
        {
            "start_ms": 0.0,
            "end_ms": 1500.0,
            "root_id": 0,
            "quality_id": 0,
            "ext_id": 0,
            "bass_id": 12,
            "chord": "C",
            "confidence": 0.91,
            "silent": False,
        }
    ]
    fake_use_case = MagicMock()
    fake_use_case.execute_bytes.return_value = PredictAudioResponse(
        duration_ms=1500.0,
        separated=False,
        demucs_mode="off",
        segments=1,
        elapsed_ms=12.5,
        chords=sample_segments,
    )
    fake_use_case.execute_array.return_value = PredictAudioResponse(
        duration_ms=1500.0,
        separated=False,
        demucs_mode="off",
        segments=1,
        elapsed_ms=8.0,
        chords=sample_segments,
    )
    fake_container.build_predict_use_case.return_value = fake_use_case

    app = create_app(container=fake_container)
    client = TestClient(app)

    r_health = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert r_health.status_code == 200
    assert r_health.headers.get("access-control-allow-origin") in ("*", "http://localhost:3000")
    health_json = r_health.json()
    assert set(health_json.keys()) == {"status", "model", "arch_version", "demucs_model", "demucs_mode"}
    assert health_json["status"] == "ok"
    assert health_json["arch_version"] == 6

    r_bad = client.post("/predict", files={"file": ("song.txt", b"abc", "text/plain")})
    assert r_bad.status_code == 400

    r_pred = client.post(
        "/predict?demucs_mode=off&separate=false",
        files={"file": ("song.wav", b"RIFF0000WAVE", "audio/wav")},
    )
    assert r_pred.status_code == 200
    pred_json = r_pred.json()
    assert set(pred_json.keys()) == {"duration_ms", "separated", "demucs_mode", "segments", "elapsed_ms", "chords"}
    assert pred_json["segments"] == 1
    assert pred_json["chords"][0]["chord"] == "C"

    raw_i16 = np.zeros(24000, dtype=np.int16).tobytes()
    r_npy = client.post("/predict_npy", files={"file": ("clip.npy", raw_i16, "application/octet-stream")})
    assert r_npy.status_code == 200
    assert r_npy.json() == {"segments": 1, "chords": sample_segments}


def test_flask_web_app_routes():
    fake_container = MagicMock(spec=ApplicationContainer)
    fake_container.model_path = "results/model_v6_fullsong_p3.onnx"
    fake_pred = MagicMock()
    fake_pred.is_v6 = True
    fake_pred.is_v5 = True
    fake_pred.is_frame_level = True
    fake_container.preload_predictor.return_value = fake_pred

    web_app = create_web_app(container=fake_container)
    client = web_app.test_client()

    r_index = client.get("/")
    assert r_index.status_code == 200
    html = r_index.get_data(as_text=True)
    assert "ChordSensePro Test UI" in html
    assert "model_v6_fullsong_p3.onnx" in html
    assert 'id="modelSelect"' in html
    assert 'id="compareModelSelect"' in html

    r_models = client.get("/models")
    assert r_models.status_code == 200
    models_json = r_models.get_json()
    assert "models" in models_json
    assert models_json["current"] == "model_v6_fullsong_p3.onnx"
    assert all(not m["filename"].endswith("_decoder.onnx") for m in models_json["models"])

    r_bad = client.post("/models/select", json={"filename": "../secret.onnx"})
    assert r_bad.status_code == 400

    r_dec = client.post("/models/select", json={"filename": "model_v6_fullsong_p3_decoder.onnx"})
    assert r_dec.status_code == 400

    if models_json["models"]:
        target_name = models_json["models"][0]["filename"]
        r_ok = client.post("/models/select", json={"filename": target_name})
        assert r_ok.status_code == 200
        assert r_ok.get_json()["model"] == target_name
        fake_container.release_predictor.assert_called_once()
        fake_container.configure_model.assert_called_once()
        fake_container.preload_predictor.assert_called_once()

    r_missing = client.get("/peaks/__does_not_exist__.wav")
    assert r_missing.status_code == 404

    if (AI_ROOT / "songs" / "TestPIANO.wav").exists():
        r_bad_cmp = client.get("/analyze/TestPIANO.wav?compare_model=../bad.onnx")
        assert r_bad_cmp.status_code == 400
        r_dec_cmp = client.get("/analyze/TestPIANO.wav?compare_model=model_v6_fullsong_p3_decoder.onnx")
        assert r_dec_cmp.status_code == 400


def test_compute_waveform_peaks_shape():
    wav = (np.sin(np.linspace(0, 50, 24000)) * 16000).astype(np.int16)
    peaks = compute_waveform_peaks(wav, n_peaks=200)
    assert len(peaks) == 200
    assert 0.0 <= min(peaks) <= max(peaks) <= 1.0


@pytest.mark.skipif(
    not (
        BASELINE_PATH.exists()
        and (AI_ROOT / "results" / "model_v6_fullsong_p3.onnx").exists()
        and (AI_ROOT / "songs" / "TestPIANO.wav").exists()
    ),
    reason="Real model/audio/baseline artifacts required for end-to-end parity check",
)
def test_onnx_v6_piano_30s_exact_parity():
    from ai.application.use_cases.predict_use_case import infer_audio
    from ai.infrastructure.models.onnx_runner import ONNXPredictor

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    expected = baseline["piano_30s_segments"]

    dec = SoundfileAudioDecoder()
    buf = dec.decode_file(AI_ROOT / "songs" / "TestPIANO.wav")
    audio_i16 = dec.to_int16_mono(buf.mono_f32(), buf.sample_rate, 24000)[: 24000 * 30]

    predictor = ONNXPredictor(
        str(AI_ROOT / "results" / "model_v6_fullsong_p3.onnx"),
        str(AI_ROOT.parent / "DE" / "data" / "export" / "v4" / "classes.json"),
    )
    actual = infer_audio(predictor, audio_i16, sample_rate=24000, crop_s=5, step_s=2.5)

    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert a["chord"] == e["chord"]
        assert a["start_ms"] == pytest.approx(e["start_ms"], abs=0.2)
        assert a["end_ms"] == pytest.approx(e["end_ms"], abs=0.2)
        assert a["confidence"] == pytest.approx(e["confidence"], abs=1e-3)
