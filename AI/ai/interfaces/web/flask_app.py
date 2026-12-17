from __future__ import annotations

import argparse
import gc
import json
import sys
import threading
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, send_file

from ai.bootstrap import ApplicationContainer, get_container
from ai.config import CLASSES_JSON, DEMUCS_MODEL, RESULTS_DIR, SONGS_DIR
from ai.domain.postprocess import compute_waveform_peaks
from ai.infrastructure.storage.model_registry import list_models, list_songs, resolve_latest_model
from ai.interfaces.web.job_runner import create_job, get_job, run_inference_job
from ai.interfaces.web.stem_job_runner import SUPPORTED_STEM_MODELS, SUPPORTED_STEM_MODEL_IDS

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

WEB_DIR = Path(__file__).resolve().parent
VALID_WEB_STEM_CHOICES = SUPPORTED_STEM_MODEL_IDS | {"off"}


def create_web_app(container: ApplicationContainer | None = None) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(WEB_DIR / "templates"),
        static_folder=str(WEB_DIR / "static"),
        static_url_path="/static",
    )
    active_container = container or get_container()
    gpu_lock = threading.Lock()
    app.config["CONTAINER"] = active_container
    app.config["GPU_LOCK"] = gpu_lock

    @app.route("/")
    def index():
        songs = list_songs()
        models = list_models()
        model_path = active_container.model_path
        model_name = Path(model_path).name if model_path else "unknown"
        return render_template(
            "index.html",
            songs=songs,
            models=models,
            model_name=model_name,
            stem_models=SUPPORTED_STEM_MODELS,
            default_demucs=DEMUCS_MODEL,
        )

    @app.route("/models")
    def get_models():
        model_path = active_container.model_path
        current = Path(model_path).name if model_path else ""
        return jsonify({"models": list_models(), "current": current, "stem_models": SUPPORTED_STEM_MODELS})

    def _resolve_valid_model_path(filename: str) -> tuple[Path | None, tuple[dict, int] | None]:
        if not filename or "/" in filename or "\\" in filename or ".." in filename:
            return None, ({"error": "Invalid model filename"}, 400)
        if not filename.endswith(".onnx") or filename.endswith("_decoder.onnx"):
            return None, ({"error": "Invalid ONNX encoder filename"}, 400)
        target_path = (RESULTS_DIR / filename).resolve()
        if target_path.parent != RESULTS_DIR.resolve() or not target_path.exists():
            return None, ({"error": "Model not found"}, 404)
        return target_path, None

    @app.route("/models/select", methods=["POST"])
    def select_model():
        payload = request.get_json(silent=True) or {}
        filename = str(payload.get("filename", "")).strip()
        target_path, err = _resolve_valid_model_path(filename)
        if err is not None:
            return jsonify(err[0]), err[1]
        assert target_path is not None

        try:
            with gpu_lock:
                active_container.release_predictor()
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                active_container.configure_model(str(target_path))
                pred = active_container.preload_predictor()
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

        arch_v = 6 if pred.is_v6 else (5 if pred.is_v5 else (4 if pred.is_frame_level else 3))
        return jsonify({"status": "ok", "model": target_path.name, "arch_version": arch_v})

    @app.route("/audio/<filename>")
    def serve_audio(filename: str):
        filepath = SONGS_DIR / filename
        if not filepath.exists():
            return "File not found", 404
        ext = filepath.suffix.lower()
        mimes = {
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".flac": "audio/flac",
            ".ogg": "audio/ogg",
            ".m4a": "audio/mp4",
        }
        return send_file(str(filepath), mimetype=mimes.get(ext, "application/octet-stream"))

    @app.route("/peaks/<filename>")
    def get_peaks(filename: str):
        filepath = SONGS_DIR / filename
        if not filepath.exists():
            return jsonify({"error": "File not found"}), 404
        n = int(request.args.get("n", 1000))
        try:
            buf = active_container.decoder.decode_file(filepath)
            mono_i16 = active_container.decoder.to_int16_mono(
                buf.mono_f32(), buf.sample_rate, buf.sample_rate
            )
            peaks = compute_waveform_peaks(mono_i16, n_peaks=n)
        except Exception:
            peaks = [0.0] * n
        return jsonify({"peaks": peaks, "length": len(peaks)})

    @app.route("/analyze/<filename>")
    def analyze_start(filename: str):
        filepath = SONGS_DIR / filename
        if not filepath.exists():
            return jsonify({"error": "File not found"}), 404

        use_demucs = request.args.get("demucs", "true").lower() in ("true", "1", "yes")
        demucs_model = request.args.get("demucs_model", DEMUCS_MODEL).strip() or DEMUCS_MODEL
        if demucs_model not in VALID_WEB_STEM_CHOICES:
            return jsonify({"error": f"Unsupported demucs_model: {demucs_model}"}), 400

        demucs_model_b = request.args.get("demucs_model_b", "").strip()
        if demucs_model_b and demucs_model_b not in VALID_WEB_STEM_CHOICES:
            return jsonify({"error": f"Unsupported demucs_model_b: {demucs_model_b}"}), 400
        raw_use_b = request.args.get("demucs_b", "").strip()
        use_demucs_b = use_demucs if not raw_use_b else raw_use_b.lower() in ("true", "1", "yes")

        compare_model = request.args.get("compare_model", "").strip()
        compare_model_path: Path | None = None
        if compare_model:
            target_b, err = _resolve_valid_model_path(compare_model)
            if err is not None:
                return jsonify(err[0]), err[1]
            compare_model_path = target_b

        job = create_job(filename)
        t = threading.Thread(
            target=run_inference_job,
            args=(
                job,
                filepath,
                use_demucs,
                active_container,
                gpu_lock,
                demucs_model,
                compare_model_path,
                demucs_model_b or None,
                use_demucs_b,
            ),
            daemon=True,
        )
        t.start()
        job.thread = t
        return jsonify({"job_id": job.id})

    @app.route("/analyze/stream/<job_id>")
    def analyze_stream(job_id: str):
        job = get_job(job_id)
        if job is None:
            return jsonify({"error": "Job not found"}), 404

        def generate():
            while True:
                try:
                    msg = job.q.get(timeout=15)
                except Exception:
                    yield ": heartbeat\n\n"
                    if job.thread and not job.thread.is_alive():
                        yield f"event: error\ndata: {json.dumps({'error': 'Worker exited unexpectedly'})}\n\n"
                        return
                    continue

                if "error" in msg:
                    yield f"event: error\ndata: {json.dumps(msg)}\n\n"
                    return
                if msg.get("done"):
                    yield f"event: done\ndata: {json.dumps(msg['result'])}\n\n"
                    return
                yield f"event: progress\ndata: {json.dumps(msg)}\n\n"

        return Response(
            generate(),
            content_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_web_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="ChordSensePro — Interactive Test UI")
    parser.add_argument("--model", default=None, help="Path to .onnx model (default: latest in results/)")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--classes-json", default=CLASSES_JSON)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    model_path = args.model or resolve_latest_model()
    container = get_container()
    container.configure_model(model_path, args.classes_json)

    print("🎵 ChordSensePro Test UI")
    print(f"   Model : {model_path}")
    print(f"   Songs : {SONGS_DIR}")
    print(f"   Classes: {args.classes_json}")
    print(f"   Server : http://{args.host}:{args.port}")
    print()

    print("Loading ONNX model...")
    predictor = container.preload_predictor()
    if predictor.is_v6:
        print("   ✓ Model v6 (Boundary-Aware Full-Song Context)")
    elif predictor.is_v5:
        print("   ✓ Model v5 (2-stage Full-Song Context)")
    elif predictor.is_frame_level:
        print("   ✓ Model v4 (frame-level)")
    else:
        print("   ✓ Model (clip-level)")

    songs = list_songs()
    print(f"\nSongs available: {len(songs)}")
    for s in songs:
        print(f"   • {s['name']}")

    print(f"\n🚀 Starting server on http://{args.host}:{args.port}")
    print("   Shortcuts: Space=Play/Pause, ←→=Seek, C=Correct, X=Incorrect\n")

    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
