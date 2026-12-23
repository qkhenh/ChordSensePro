from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

from ai.bootstrap import ApplicationContainer, get_container
from ai.config import DEMUCS_SEGMENT, SONGS_DIR
from ai.domain.postprocess import compute_waveform_peaks
from ai.infrastructure.storage.model_registry import list_songs
from ai.interfaces.web.stem_job_runner import (
    STEM_UPLOADS_DIR,
    SUPPORTED_STEM_MODELS,
    SUPPORTED_STEM_MODEL_IDS,
    create_stem_job,
    download_all_stem_models,
    get_stem_job,
    list_models_with_status,
    run_stem_job,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

WEB_DIR = Path(__file__).resolve().parent
ALLOWED_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}


def _safe_filename(name: str) -> str | None:
    cleaned = name.strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        return None
    return cleaned


def _resolve_song_filepath(filename: str) -> Path | None:
    cleaned = _safe_filename(filename)
    if cleaned is None:
        return None
    songs_candidate = (SONGS_DIR / cleaned).resolve()
    if songs_candidate.parent == SONGS_DIR.resolve() and songs_candidate.exists():
        return songs_candidate
    if STEM_UPLOADS_DIR.exists():
        up_candidate = (STEM_UPLOADS_DIR / cleaned).resolve()
        if up_candidate.parent == STEM_UPLOADS_DIR.resolve() and up_candidate.exists():
            return up_candidate
    return None


def _list_all_songs() -> list[dict[str, str]]:
    items = [dict(s, source="songs") for s in list_songs()]
    seen = {s["filename"] for s in items}
    if STEM_UPLOADS_DIR.exists():
        for p in sorted(STEM_UPLOADS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if p.is_file() and p.suffix.lower() in ALLOWED_AUDIO_EXTS and p.name not in seen:
                items.append({
                    "name": f"[Upload] {p.stem}",
                    "filename": p.name,
                    "path": str(p),
                    "source": "upload",
                })
                seen.add(p.name)
    return items


def create_stem_web_app(container: ApplicationContainer | None = None) -> Flask:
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
        return render_template(
            "stem_ui.html",
            songs=_list_all_songs(),
            models=list_models_with_status(),
        )

    @app.route("/models")
    def get_models():
        return jsonify({"models": list_models_with_status()})

    @app.route("/songs")
    def get_songs():
        return jsonify({"songs": _list_all_songs()})

    @app.route("/upload", methods=["POST"])
    def upload_song():
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400
        uploaded = request.files["file"]
        raw_name = uploaded.filename or ""
        safe_name = secure_filename(Path(raw_name).name)
        if not safe_name:
            return jsonify({"error": "Invalid filename"}), 400
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_AUDIO_EXTS:
            return jsonify({"error": f"Unsupported extension: {ext}"}), 400

        STEM_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        dest = STEM_UPLOADS_DIR / safe_name
        uploaded.save(str(dest))
        return jsonify({
            "filename": safe_name,
            "name": f"[Upload] {dest.stem}",
            "songs": _list_all_songs(),
        })

    @app.route("/audio/<filename>")
    def serve_audio(filename: str):
        filepath = _resolve_song_filepath(filename)
        if filepath is None:
            return "File not found", 404
        ext = filepath.suffix.lower()
        mimes = {
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".flac": "audio/flac",
            ".ogg": "audio/ogg",
            ".m4a": "audio/mp4",
            ".aac": "audio/aac",
        }
        return send_file(str(filepath), mimetype=mimes.get(ext, "application/octet-stream"), conditional=True)

    @app.route("/peaks/<filename>")
    def get_peaks(filename: str):
        filepath = _resolve_song_filepath(filename)
        if filepath is None:
            return jsonify({"error": "File not found"}), 404
        n = int(request.args.get("n", 900))
        try:
            buf = active_container.decoder.decode_file(filepath)
            mono_i16 = active_container.decoder.to_int16_mono(
                buf.mono_f32(), buf.sample_rate, buf.sample_rate
            )
            peaks = compute_waveform_peaks(mono_i16, n_peaks=n)
        except Exception:
            peaks = [0.0] * n
        return jsonify({"peaks": peaks, "length": len(peaks)})

    @app.route("/stem_audio/<job_id>/<slot>/<stem>")
    def serve_stem_audio(job_id: str, slot: str, stem: str):
        job = get_stem_job(job_id)
        if job is None:
            return "Job not found", 404

        if slot == "raw":
            target = job.raw_file
        elif slot in job.stem_files:
            target = job.stem_files[slot].get(stem)
        else:
            return "Invalid slot", 400

        if target is None or not target.exists():
            return "Stem file not found", 404

        download = request.args.get("download", "0").lower() in ("1", "true", "yes")
        dl_name = f"{Path(job.filename).stem}_{slot}_{stem}.wav"
        return send_file(
            str(target),
            mimetype="audio/wav",
            as_attachment=download,
            download_name=dl_name,
            conditional=True,
        )

    @app.route("/analyze/<filename>")
    def analyze_start(filename: str):
        filepath = _resolve_song_filepath(filename)
        if filepath is None:
            return jsonify({"error": "File not found"}), 404

        raw_models = request.args.get("models", "").strip()
        if not raw_models or raw_models.lower() == "all":
            models = [m["id"] for m in SUPPORTED_STEM_MODELS]
        else:
            models = []
            for item in raw_models.split(","):
                m_id = item.strip()
                if not m_id:
                    continue
                if m_id not in SUPPORTED_STEM_MODEL_IDS:
                    return jsonify({"error": f"Unsupported model: {m_id}"}), 400
                if m_id not in models:
                    models.append(m_id)
            if not models:
                return jsonify({"error": "No valid models selected"}), 400

        try:
            clip_seconds = float(request.args.get("clip_seconds", 35.0))
        except ValueError:
            clip_seconds = 35.0
        clip_seconds = max(0.0, min(600.0, clip_seconds))

        raw_start = request.args.get("start_seconds", "").strip()
        start_seconds: float | None = None
        if raw_start:
            try:
                start_seconds = max(0.0, float(raw_start))
            except ValueError:
                start_seconds = None

        try:
            segment = float(request.args.get("segment", DEMUCS_SEGMENT))
        except ValueError:
            segment = float(DEMUCS_SEGMENT)
        segment = max(2.0, min(7.8, segment))

        job = create_stem_job(filename)
        t = threading.Thread(
            target=run_stem_job,
            args=(
                job,
                filepath,
                models,
                clip_seconds,
                start_seconds,
                segment,
                active_container,
                gpu_lock,
            ),
            daemon=True,
        )
        t.start()
        job.thread = t
        return jsonify({"job_id": job.id})

    @app.route("/analyze/stream/<job_id>")
    def analyze_stream(job_id: str):
        job = get_stem_job(job_id)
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


app = create_stem_web_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="ChordSensePro — All-Models Stem Separation Test UI")
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Pre-download all Demucs stem separation model weights and exit",
    )
    args = parser.parse_args()

    if args.download_models:
        download_all_stem_models()
        return

    print("🎛️ ChordSensePro — All-Models Stem Comparison UI")
    print(f"   Songs  : {SONGS_DIR}")
    print(f"   Models : {', '.join(m['id'] for m in SUPPORTED_STEM_MODELS)}")
    print(f"   Server : http://{args.host}:{args.port}")
    print("   Tip    : Download all weights upfront via: python stem_ui.py --download-models")
    print("   Keys   : Space=Play/Pause, 0=Raw, 1..8=Switch Model, ←/→=Seek 5s\n")

    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
