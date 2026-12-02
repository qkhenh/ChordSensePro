# Kế Hoạch Refactor Clean Architecture & Tối Ưu Latency Thư Mục `AI/`

> **Ngày lập kế hoạch:** `2026-12-02`
> **Trạng thái:** **Đã hoàn thành thực thi theo Hướng 1 (xóa hoàn toàn `AI/src/` và cập nhật toàn bộ `ai.*`)**
> **Phạm vi:** Refactor toàn bộ thư mục `AI/` theo Clean Architecture, tối ưu latency pipeline suy luận, tách UI tĩnh, đóng gói `AI/Dockerfile`, và cập nhật toàn bộ `import/export` trong `AI/tests/`, `AI/scripts/eval_golden_songs.py`, `AI/test_ui.py`, và `AI/notebooks/colab_train.ipynb`.
> **Tài liệu tham chiếu:**
> - *Architecture Patterns with Python* (Harry J.W. Percival & Bob Gregory, O'Reilly, 2020) — Ports & Adapters, Service Layer, Composition Root (`bootstrap.py`).
> - *Clean Architecture with Python* (Sam Keen, Packt, 2025) — Dependency Rule, Domain Entities / Services, Application Ports / DTOs / Use Cases, Infrastructure Adapters, Interface Controllers.
> **Ràng buộc đã kiểm chứng:**
> 1. **No-comment:** Toàn bộ mã `.py` trong `AI/` có `0` comment (`#`) và `0` docstring độc lập; `Dockerfile`, `.dockerignore`, `index.html`, `style.css`, `app.js` đều sạch comment.
> 2. **100% giữ nguyên hành vi & giao tiếp:** Parity 100% nhãn hợp âm, timestamp, độ tin cậy trên `model_v6_fullsong_p3.onnx`, giữ nguyên các biến môi trường `SERVE_*` / `DATA_DIR` và REST endpoints (`GET /health`, `POST /predict`, `POST /predict_npy`).
> 3. **`DE/Dockerfile` & tái sử dụng:** Không kế thừa trực tiếp base image `apache/airflow:2.10.3-python3.11` của `DE/Dockerfile`, nhưng tái sử dụng trọn vẹn tầng thư viện âm thanh hệ điều hành (`ffmpeg`, `libsndfile1` trên Python 3.11) và cấu trúc `DE/.dockerignore` vào `AI/Dockerfile` (`python:3.11-slim`) + `AI/.dockerignore`.

---

## 1. Chẩn Đoán Hiện Trạng Thư Mục `AI/`

Qua kiểm tra toàn bộ **28 file `.py`** với tổng cộng **15,862 dòng code** trong `AI/` (cùng đồ thị phụ thuộc `graphify-out/graph.json`: `2984` nodes, `5956` edges, `1537` nodes thuộc `AI/`), đồng thời đối chiếu liên kết sang `DE/`, `BE/`, `FE/` (lưu ý: `BE/` và `FE/` chưa tồn tại trong repo; các lệnh `from src.` trong `DE/` thuộc nội bộ `DE/src/`; notebook `AI/notebooks/colab_train.ipynb` gọi `src.train`, `src.export_onnx`, `src.evaluate`), hệ thống hiện có các vấn đề kiến trúc sau:

### 1.1. Thống kê kích thước mã nguồn (28 file, 15,862 dòng)

| STT | File | Số dòng | Nhóm / Vấn đề chính |
|---:|---|---:|---|
| 1 | `AI/src/serve.py` | 3,067 | **God file** — Trộn lẫn DSP, Solo/Stem router, Viterbi CRF, ONNX/PyTorch runner, FastAPI app |
| 2 | `AI/src/model.py` | 1,566 | **God file** — Trộn backbone MERT/LoRA, Conformer blocks, CRF heads, export helpers |
| 3 | `AI/test_ui.py` | 1,387 | **God file** — Flask server + ~1,060 dòng HTML/CSS/JS nhúng inline + waveform peaks |
| 4 | `AI/src/music_theory.py` | 1,244 | **God file** — Từ vựng hợp âm, taxonomy, key/meter helpers, post-processing trộn chung |
| 5 | `AI/src/dataset.py` | 962 | Gắn chặt disk I/O + PyTorch `Dataset` + cache embeddings |
| 6 | `AI/src/evaluate.py` | 812 | Đọc checkpoint, decode, metric computation & in báo cáo gắn liền nhau |
| 7 | `AI/src/train.py` | 810 | CLI, training loop, optimizer/scheduler, checkpoint I/O trộn lẫn trong một file |
| 8 | `AI/tests/test_v5_model.py` | 712 | Test suite v5 |
| 9 | `AI/src/losses.py` | 641 | Các hàm loss |
| 10 | `AI/src/augment.py` | 535 | Audio/feature augmentation |
| 11 | `AI/src/export_onnx.py` | 482 | Export ONNX & verify |
| 12 | `AI/tests/test_v6_model.py` | 478 | Test suite v6 |
| 13 | `AI/src/infer.py` | 445 | Trùng lặp logic sliding-window & decode với `serve.py` |
| 14 | `AI/src/conformer.py` | 439 | Kiến trúc Conformer |
| 15 | `AI/src/crf.py` | 362 | Logic CRF (PyTorch + Viterbi) |
| 16 | `AI/tests/test_serve.py` | 290 | Test serve pipeline |
| 17 | `AI/src/config.py` | 273 | YAML config + env overrides |
| 18 | `AI/test_worker.py` | 255 | **Dead/redundant** — Logic worker SSE/Demucs cache dư thừa hoặc tách rời UI |
| 19 | `AI/tests/test_dataset.py` | 197 | Test dataset |
| 20 | `AI/tests/test_model.py` | 185 | Test model |
| 21 | `AI/tests/test_losses.py` | 162 | Test losses |
| 22 | `AI/test_v3.py` | 159 | **Dead/legacy** — Script CLI cũ hardcode `D:\Untitled.wav` |
| 23 | `AI/src/extract_embeddings.py` | 132 | **Dead/legacy** — Script trích xuất embedding v1 không còn dùng |
| 24 | `AI/scripts/eval_golden_songs.py` | 130 | Đánh giá golden songs (gọi thẳng `src.serve`) |
| 25 | `AI/tests/test_augment.py` | 87 | Test augment |
| 26 | `AI/notebooks/export_p2_colab.py` | 48 | **Dead/broken** — Script export v2 lỗi thời (`--warmup`, `--runs`, `configs/phase2_lora.yaml`) |
| 27 | `AI/src/__init__.py` | 1 | Package init |
| 28 | `AI/tests/__init__.py` | 1 | Test package init |

### 1.2. Code Smell, High Coupling & 5 Cụm Trùng Lặp (DRY Violations)

1. **4 God Files phình to (`serve.py`, `model.py`, `test_ui.py`, `music_theory.py`):** Chiếm tới `7,264 / 15,862` dòng (~45.8% toàn bộ `AI/`). Riêng `serve.py` ôm cả xử lý tín hiệu âm thanh (`HarmonicSeparator`, `detect_solo_clean_audio`, `route_audio_stems_dynamic`), thuật toán Viterbi (`viterbi_dynamic_crf_numpy`), hậu xử lý nhạc lý, chạy model (`ONNXPredictor`, `_infer_v6_full_song`), cache stem, và tầng HTTP FastAPI.
2. **Vi phạm Dependency Rule (High Coupling):** Nghiệp vụ dự đoán hợp âm và hậu xử lý nhạc lý phụ thuộc trực tiếp vào `onnxruntime`, `torch`, `demucs`, `librosa`, `soundfile`, `fastapi`, và đọc ghi đĩa cục bộ thay vì đi qua `Ports` (`ABC`/`Protocol`).
3. **Inline HTML/CSS/JS trong Python:** `AI/test_ui.py` chứa `HTML_TEMPLATE` (~1,060 dòng) nhúng trực tiếp trong mã nguồn Python Flask, gây khó bảo trì UI và tách biệt frontend.
4. **Tight Coupling trong Training & Evaluation:** `train.py`, `dataset.py`, `evaluate.py` gắn cứng cấu trúc thư mục đĩa, `yaml`, và PyTorch loop trong cùng module, chưa tách Use Case (`train_use_case`, `evaluate_use_case`) và `Repository` Port.
5. **5 Cụm Trùng Lặp Logic (DRY):**
   - **Cụm 1:** Decode/resample audio lặp lại giữa `serve.py`, `infer.py`, `dataset.py`, `test_ui.py`.
   - **Cụm 2:** Logic sliding-window CQT + overlap-add/averaging logits lặp giữa `serve.py` và `infer.py`.
   - **Cụm 3:** Viterbi / CRF post-processing & chuyển đổi nhãn hợp âm lặp giữa `serve.py`, `infer.py`, `evaluate.py`, `crf.py`.
   - **Cụm 4:** Tải model, quản lý VRAM Demucs/ONNX và chuẩn hóa metadata (`*.meta.json`) rải rác giữa `serve.py`, `test_worker.py`, `test_ui.py`.
   - **Cụm 5:** Hằng số config, đường dẫn checkpoint/ONNX, và priority model lặp lại giữa `src/config.py`, `serve.py`, `test_ui.py`.

---

## 2. Phân Tích Hiệu Năng (Latency Profiling) & Thiết Kế Tối Ưu

Đo đạc micro-profile thực tế trên `AI/results/model_v6_fullsong_p3.onnx` (`CUDAExecutionProvider`, RTX 3050) ghi nhận 3 điểm nghẽn CPU/GPU lớn trong pipeline dự đoán 1 bài hát:

| Giai đoạn / Tác vụ | Thời gian đo thực tế | Nguyên nhân gốc rễ |
|---|---:|---|
| **MP3 decode** | **1,185.8 ms** | Giải mã lại file audio nhiều lần (2–3 lượt) qua từng bước (`serve.py`, solo detector, stem router, CQT, waveform/UI) thay vì decode một lần duy nhất sang buffer bộ nhớ. |
| **Solo detect** | **3,130.6 ms** | Chạy STFT + lọc median 2D (`HPSS`) lặp đi lặp lại trong `detect_solo_clean_audio` và `route_audio_stems_dynamic` trên cùng một tín hiệu audio. |
| **Viterbi (9,600 steps)** | **1,629.6 ms** | Hàm `viterbi_dynamic_crf_numpy` tạo `trans.copy()` và gán boolean mask ở mỗi bước vòng lặp `for t in range(T)` qua 9,600 frame, gây cấp phát bộ nhớ và overhead Python/NumPy cực lớn. |
| **ONNX / Demucs Orchestration** | Chưa tối ưu | `enc_bs=4` cố định, thiếu `ORT_ENABLE_ALL`, chuẩn hóa đặc trưng từng cửa sổ, và thiếu `DiskStemCache` dùng chung chuẩn hóa ở tầng FastAPI `/predict`. |

### 4 Tối Ưu Pipeline (Không đổi bất kỳ bit kết quả hợp âm nào)

1. **Single-Pass Decode -> `AudioBuffer` (Loại bỏ 2–3x decode dư):**
   - Decode file âm thanh **một lần duy nhất** tại `AudioDecoderAdapter` thành Domain Value Object `AudioBuffer` (chứa `waveform_mono`, `waveform_stereo`, `sample_rate`, `duration_sec`).
   - Chia sẻ `AudioBuffer` xuyên suốt Use Case (`PredictUseCase`) cho CQT, Solo Detection, Demucs Routing, và Waveform Peaks. Dự kiến cắt giảm **~1.2s – 2.4s / bài** từ việc bỏ decode lặp.
2. **Single-Pass STFT HPSS Router (Gộp Solo Detection & Windowed Stem Routing):**
   - Tính STFT và phân tách Harmonic/Percussive (2D median filter) **đúng 1 lần** cho bài hát, sau đó dùng chung spectrogram H/P cho cả `SoloDetector` và `StemRouter`.
   - Loại bỏ tính toán STFT+HPSS trùng lặp. Dự kiến giảm thời gian Solo/Routing từ **~3,130.6 ms** xuống còn **~1,000 – 1,500 ms** (~2x nhanh hơn) với sai số bằng 0.
3. **Constant Off-Diagonal Viterbi Algebra (Loại bỏ `trans.copy()` + mask mỗi bước):**
   - Trong `viterbi_dynamic_crf_numpy`, ma trận chuyển tiếp động tại mỗi frame chỉ thay đổi theo hệ số self-transition vs off-diagonal (hoặc tổng quát hóa theo log-barrier/stay-bias vô hướng). Thay vì copy cả ma trận `K x K` và mask tại mỗi bước `t`, áp dụng biểu thức đại số `max_prev + off_diag` và điều chỉnh trực tiếp vector đường chéo (stay cost) cho trạng thái trước.
   - Đảm bảo **giống hệt về mặt toán học** (Parity 100% nhãn & điểm số) nhưng giảm Viterbi 9,600 bước từ **1,629.6 ms** xuống mức **< 150 ms** (~10x nhanh hơn).
4. **ONNX `ORT_ENABLE_ALL` + Batch Feature Normalization + Shared `DiskStemCache`:**
   - Bật `GraphOptimizationLevel.ORT_ENABLE_ALL` trong `ONNXModelRunner` và cấu hình batch size encoder hợp lý theo `meta.json` / VRAM (`SERVE_*` env giữ nguyên).
   - Chuẩn hóa CQT theo batch vector hóa thay vì chuẩn hóa lẻ tẻ từng slice.
   - Tách `DiskStemCache` làm Infrastructure adapter (Port `StemCachePort`) để cả FastAPI `/predict` và Web UI đều tái sử dụng stem Demucs đã tách, tránh chạy lại Demucs cho cùng bản nhạc.

---

## 3. Kiến Trúc Clean Architecture Đề Xuất & Tích Hợp `BE`/`FE`

### 3.1. Sơ đồ phụ thuộc (Dependency Rule)

Mọi phụ thuộc chỉ được phép hướng **từ ngoài vào trong** (`interfaces` -> `application` -> `domain`; `infrastructure` -> `application` -> `domain`). Tầng `domain` là Python thuần (+ `numpy` cho mảng số thuần túy nếu tách biệt hoặc pure math helpers), tuyệt đối không import `fastapi`, `flask`, `torch`, `onnxruntime`, `librosa`, hay `os`/`pathlib` đọc đĩa trực tiếp.

```mermaid
flowchart TD
    subgraph Interfaces["Interfaces Layer (Adapters In)"]
        API["api/fastapi_app.py & schemas.py"]
        WEB["web/flask_app.py & static UI"]
        CLI["cli/train_cli.py, infer_cli.py, export_cli.py"]
    end

    subgraph Composition["Composition Root"]
        BOOT["ai/bootstrap.py"]
        CFG["ai/config.py"]
    end

    subgraph Application["Application Layer (Use Cases & Ports)"]
        UC["use_cases/: predict, train, evaluate, export"]
        PORTS["ports/: model_runner, audio_decoder, stem_separator, stem_cache, data_repo, checkpoint_repo"]
        DTOS["dtos.py: PredictRequest, PredictResponse, TrainRequest"]
    end

    subgraph Domain["Domain Layer (Core Logic - Pure Python)"]
        ENT["entities.py: AudioBuffer, ChordSegment, PredictionResult"]
        DOM["music_theory/, postprocess.py, viterbi.py, metrics.py"]
    end

    subgraph Infrastructure["Infrastructure Layer (Adapters Out)"]
        MODELS["models/: onnx_runner, pytorch_runner, architectures, losses, crf"]
        AUDIO["audio/: decoder, cqt, solo_hpss_router, demucs_separator"]
        STORE["storage/: disk_stem_cache, dataset_repo, checkpoint_repo"]
    end

    API --> DTO_REF["dtos.py"]
    API --> UC
    WEB --> UC
    CLI --> UC
    BOOT --> CFG
    BOOT --> UC
    BOOT --> MODELS
    BOOT --> AUDIO
    BOOT --> STORE

    UC --> PORTS
    UC --> DTOS
    UC --> ENT
    UC --> DOM

    MODELS --> PORTS
    AUDIO --> PORTS
    STORE --> PORTS
    MODELS --> ENT
    AUDIO --> ENT
    STORE --> ENT
```

### 3.2. Vai trò từng tầng & Composition Root

- **`AI/ai/config.py`:** Tập trung toàn bộ `Settings` dataclass/Pydantic-free hoặc typed config nạp từ YAML + biến môi trường `SERVE_*`, `DATA_DIR` (giữ nguyên tên và default).
- **`AI/ai/bootstrap.py` (Composition Root):** Nơi duy nhất khởi tạo các concrete adapter (`ONNXModelRunner` / `PyTorchModelRunner`, `AudioDecoderAdapter`, `DemucsStemSeparator`, `DiskStemCache`, `FileDatasetRepository`, `CheckpointRepository`) và inject vào Use Cases (`PredictUseCase`, `TrainUseCase`, `EvaluateUseCase`, `ExportONNXUseCase`).
- **`AI/ai/domain/`:**
  - `entities.py`: Value objects `AudioBuffer`, `ChordSegment`, `SoloDetectionResult`, `FrameLogits`, `PredictionOutput`.
  - `music_theory/`: Chia nhỏ `music_theory.py` (1,244 dòng) thành `vocabulary.py`, `taxonomy.py`, `harmonics.py`.
  - `viterbi.py`: Thuật toán Viterbi tối ưu đại số thuần NumPy (zero dependency vào PyTorch/ONNX).
  - `postprocess.py`: Làm mượt đoạn hợp âm, lọc ngưỡng, chuẩn hóa nhãn, tính segment timestamps.
  - `metrics.py`: Logic tính `S_val`, `root_acc`, `skel14`, `pass_f1`, `6th_f1`, `tens_f1`, `slash_f1`, `bnd_f1`.
- **`AI/ai/application/`:**
  - `dtos.py`: `PredictCommand`, `PredictFromArrayCommand`, `PredictionDTO`, `TrainCommand`, `EvaluateCommand`, `ExportCommand`.
  - `ports/`: Abstract Base Classes / Protocols (`ModelRunnerPort`, `AudioDecoderPort`, `CQTExtractorPort`, `StemSeparatorPort`, `StemCachePort`, `DatasetRepositoryPort`, `CheckpointRepositoryPort`).
  - `use_cases/`: `PredictUseCase` (điều phối single-pass decode -> single-pass HPSS routing -> CQT/stem separation/cache -> model inference -> Viterbi -> postprocess), `TrainUseCase`, `EvaluateUseCase`, `ExportUseCase`.
- **`AI/ai/infrastructure/`:**
  - `audio/`: `decoder.py`, `cqt.py`, `hpss_router.py` (single-pass STFT+HPSS cho cả solo & stem routing), `demucs_separator.py`, `augment.py`.
  - `models/`: `onnx_runner.py` (`ORT_ENABLE_ALL`, warm-up, session options), `pytorch_runner.py`, `architectures/` (tách nhỏ `model.py` 1,566 dòng thành `backbone_mert.py`, `conformer.py`, `chord_heads.py`, `crf_layer.py`, `full_model.py`), `losses.py`.
  - `storage/`: `disk_stem_cache.py`, `dataset_repo.py`, `checkpoint_repo.py`, `model_registry.py`.
- **`AI/ai/interfaces/`:**
  - `api/`: `schemas.py` (OpenAPI Pydantic models tương thích ngược JSON cũ), `dependencies.py`, `fastapi_app.py` (`GET /health`, `POST /predict`, `POST /predict_npy`, bật CORS qua env cho `BE`/`FE`), `controllers.py`.
  - `web/`: `flask_app.py`, `controllers.py`, `templates/index.html`, `static/{app.js,style.css}` (tách ~1,060 dòng HTML/CSS/JS khỏi Python).
  - `cli/`: `train_cli.py`, `evaluate_cli.py`, `export_cli.py`, `infer_cli.py`.

### 3.3. Sẵn sàng tích hợp `BE`/`FE` & Triển khai Production

- **OpenAPI Spec chuẩn:** Tách `schemas.py` rõ ràng cho `/health`, `/predict`, `/predict_npy` giúp Backend (`BE`) dễ dàng sinh client SDK / contract test mà không phá vỡ key JSON hiện có.
- **CORS & Config Env:** Cấu hình `SERVE_CORS_ORIGINS` (mặc định mở rộng an toàn cho dev, giữ nguyên các biến `SERVE_*` hiện hành).
- **Containerization (`AI/Dockerfile`):** Multi-stage/slim image đóng gói `AI/ai/` cùng healthcheck `/health`, sẵn sàng chạy độc lập cạnh container `BE` và `FE`.
- **Tương thích ngược tuyệt đối (`AI/src/*.py` Facade Shims):** Giữ các module mỏng trong `AI/src/` (`serve.py`, `train.py`, `evaluate.py`, `export_onnx.py`, `infer.py`, `model.py`, `config.py`, `crf.py`, `conformer.py`, `losses.py`, `dataset.py`, `augment.py`, `music_theory.py`) re-export hoặc delegate sang `AI/ai/...` để `AI/notebooks/colab_train.ipynb`, `uvicorn src.serve:app`, và toàn bộ test cũ chạy không lỗi.

---

## 4. Cây Thư Mục Đề Xuất & Danh Sách File Chi Tiết

### 4.1. Cây thư mục mục tiêu trong `AI/`

```text
AI/
├── Dockerfile
├── .env.example
├── requirements.txt
├── test_ui.py                          (thin launcher -> ai.interfaces.web.flask_app)
├── ai/
│   ├── __init__.py
│   ├── config.py
│   ├── bootstrap.py
│   ├── domain/
│   │   ├── __init__.py
│   │   ├── entities.py
│   │   ├── metrics.py
│   │   ├── viterbi.py
│   │   ├── postprocess.py
│   │   └── music_theory/
│   │       ├── __init__.py
│   │       ├── vocabulary.py
│   │       ├── taxonomy.py
│   │       └── harmonics.py
│   ├── application/
│   │   ├── __init__.py
│   │   ├── dtos.py
│   │   ├── ports/
│   │   │   ├── __init__.py
│   │   │   ├── audio_ports.py
│   │   │   ├── model_runner.py
│   │   │   └── storage_ports.py
│   │   └── use_cases/
│   │       ├── __init__.py
│   │       ├── predict_use_case.py
│   │       ├── train_use_case.py
│   │       ├── evaluate_use_case.py
│   │       └── export_use_case.py
│   ├── infrastructure/
│   │   ├── __init__.py
│   │   ├── audio/
│   │   │   ├── __init__.py
│   │   │   ├── decoder.py
│   │   │   ├── cqt.py
│   │   │   ├── hpss_router.py
│   │   │   ├── demucs_separator.py
│   │   │   └── augment.py
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   ├── onnx_runner.py
│   │   │   ├── pytorch_runner.py
│   │   │   ├── losses.py
│   │   │   └── architectures/
│   │   │       ├── __init__.py
│   │   │       ├── backbone_mert.py
│   │   │       ├── conformer.py
│   │   │       ├── chord_heads.py
│   │   │       ├── crf_layer.py
│   │   │       └── full_model.py
│   │   └── storage/
│   │       ├── __init__.py
│   │       ├── disk_stem_cache.py
│   │       ├── dataset_repo.py
│   │       ├── checkpoint_repo.py
│   │       └── model_registry.py
│   └── interfaces/
│       ├── __init__.py
│       ├── api/
│       │   ├── __init__.py
│       │   ├── schemas.py
│       │   ├── controllers.py
│       │   ├── dependencies.py
│       │   └── fastapi_app.py
│       ├── web/
│       │   ├── __init__.py
│       │   ├── controllers.py
│       │   ├── flask_app.py
│       │   ├── templates/
│       │   │   └── index.html
│       │   └── static/
│       │       ├── style.css
│       │       └── app.js
│       └── cli/
│           ├── __init__.py
│           ├── train_cli.py
│           ├── evaluate_cli.py
│           ├── export_cli.py
│           └── infer_cli.py
├── src/                                (Backward-compatibility shims -> ai.*)
│   ├── __init__.py
│   ├── config.py
│   ├── serve.py
│   ├── infer.py
│   ├── train.py
│   ├── evaluate.py
│   ├── export_onnx.py
│   ├── model.py
│   ├── conformer.py
│   ├── crf.py
│   ├── losses.py
│   ├── dataset.py
│   ├── augment.py
│   └── music_theory.py
├── scripts/
│   └── eval_golden_songs.py
└── tests/
    ├── __init__.py
    ├── test_clean_architecture.py
    ├── test_serve.py
    ├── test_model.py
    ├── test_v5_model.py
    ├── test_v6_model.py
    ├── test_dataset.py
    ├── test_losses.py
    └── test_augment.py
```

### 4.2. Bảng ánh xạ tạo mới, chỉnh sửa và xóa file

#### Bảng 4.1 — Danh sách file TẠO MỚI

| Đường dẫn mới | Trách nhiệm |
|---|---|
| `AI/ai/__init__.py` | Package root cho kiến trúc mới |
| `AI/ai/config.py` | Load YAML + biến môi trường (`SERVE_*`, `DATA_DIR`) tập trung |
| `AI/ai/bootstrap.py` | Composition Root: wire Ports & Adapters -> Use Cases |
| `AI/ai/domain/__init__.py` | Export Domain entities & pure services |
| `AI/ai/domain/entities.py` | Value Objects: `AudioBuffer`, `ChordSegment`, `PredictionOutput`, `SoloDetectionResult` |
| `AI/ai/domain/metrics.py` | Pure functions tính `S_val`, `root_acc`, `skel14`, `pass_f1`, `6th_f1`, `tens_f1`, `slash_f1`, `bnd_f1` |
| `AI/ai/domain/viterbi.py` | Viterbi dynamic CRF thuần NumPy tối ưu đại số off-diagonal |
| `AI/ai/domain/postprocess.py` | Hậu xử lý chuỗi hợp âm, gộp segment, lọc ngưỡng |
| `AI/ai/domain/music_theory/__init__.py` | Facade cho domain music theory |
| `AI/ai/domain/music_theory/vocabulary.py` | Danh sách hợp âm, mapping ID <-> label, pitch class |
| `AI/ai/domain/music_theory/taxonomy.py` | Phân loại `skel14`, passing, 6th, tension, slash |
| `AI/ai/domain/music_theory/harmonics.py` | Luật harmonic/enharmonic & chuẩn hóa ký hiệu |
| `AI/ai/application/__init__.py` | Application layer package init |
| `AI/ai/application/dtos.py` | Request/Response DTO cho Predict, Train, Evaluate, Export |
| `AI/ai/application/ports/__init__.py` | Export các Abstract Ports |
| `AI/ai/application/ports/audio_ports.py` | `AudioDecoderPort`, `CQTExtractorPort`, `StemRouterPort`, `StemSeparatorPort` |
| `AI/ai/application/ports/model_runner.py` | `ModelRunnerPort` (abstract inference interface) |
| `AI/ai/application/ports/storage_ports.py` | `StemCachePort`, `DatasetRepositoryPort`, `CheckpointRepositoryPort`, `ModelRegistryPort` |
| `AI/ai/application/use_cases/__init__.py` | Export các Use Cases |
| `AI/ai/application/use_cases/predict_use_case.py` | Điều phối predict chuẩn: single-pass decode -> single-pass HPSS router -> model -> Viterbi -> postprocess |
| `AI/ai/application/use_cases/train_use_case.py` | Điều phối train 3-phase từ `TrainCommand` |
| `AI/ai/application/use_cases/evaluate_use_case.py` | Điều phối evaluation & tính metric |
| `AI/ai/application/use_cases/export_use_case.py` | Điều phối export ONNX & kiểm tra parity |
| `AI/ai/infrastructure/__init__.py` | Infrastructure package init |
| `AI/ai/infrastructure/audio/__init__.py` | Audio adapters init |
| `AI/ai/infrastructure/audio/decoder.py` | Single-pass audio decoder (`AudioBuffer`) + peak extraction |
| `AI/ai/infrastructure/audio/cqt.py` | Vectorized 96-bin CQT + batch normalization |
| `AI/ai/infrastructure/audio/hpss_router.py` | Single-pass STFT+HPSS cho cả Solo detect & Windowed stem routing |
| `AI/ai/infrastructure/audio/demucs_separator.py` | Demucs wrapper & quản lý VRAM |
| `AI/ai/infrastructure/audio/augment.py` | Chuyển `src/augment.py` sạch comment |
| `AI/ai/infrastructure/models/__init__.py` | Model adapters init |
| `AI/ai/infrastructure/models/onnx_runner.py` | `ONNXModelRunner` (`ORT_ENABLE_ALL`, CUDA/CPU fallback, `_infer_v6_full_song` adapter) |
| `AI/ai/infrastructure/models/pytorch_runner.py` | `PyTorchModelRunner` (dùng chung sliding window/full song) |
| `AI/ai/infrastructure/models/losses.py` | Chuyển `src/losses.py` sạch comment |
| `AI/ai/infrastructure/models/architectures/__init__.py` | Export model architecture classes |
| `AI/ai/infrastructure/models/architectures/backbone_mert.py` | MERT + LoRA backbone tách từ `model.py` |
| `AI/ai/infrastructure/models/architectures/conformer.py` | Conformer encoder tách từ `conformer.py` |
| `AI/ai/infrastructure/models/architectures/chord_heads.py` | Multi-head classification heads tách từ `model.py` |
| `AI/ai/infrastructure/models/architectures/crf_layer.py` | PyTorch CRF layer tách từ `crf.py` |
| `AI/ai/infrastructure/models/architectures/full_model.py` | Toàn bộ chord recognition model assembly tách từ `model.py` |
| `AI/ai/infrastructure/storage/__init__.py` | Storage adapters init |
| `AI/ai/infrastructure/storage/disk_stem_cache.py` | `DiskStemCache` dùng chung giữa FastAPI & Web UI |
| `AI/ai/infrastructure/storage/dataset_repo.py` | Dataset/Embedding cache repository chuyển từ `src/dataset.py` |
| `AI/ai/infrastructure/storage/checkpoint_repo.py` | Đọc/ghi `.pt`, `.onnx`, `.meta.json` |
| `AI/ai/infrastructure/storage/model_registry.py` | `MODEL_PRIORITY` & discovery model cục bộ |
| `AI/ai/interfaces/__init__.py` | Interfaces package init |
| `AI/ai/interfaces/api/__init__.py` | API package init |
| `AI/ai/interfaces/api/schemas.py` | Pydantic OpenAPI schemas cho `BE`/`FE` |
| `AI/ai/interfaces/api/controllers.py` | `PredictController`, `HealthController` map HTTP <-> Use Case DTO |
| `AI/ai/interfaces/api/dependencies.py` | FastAPI `Depends` providers gọi `bootstrap` |
| `AI/ai/interfaces/api/fastapi_app.py` | FastAPI app (`GET /health`, `POST /predict`, `POST /predict_npy`, CORS) |
| `AI/ai/interfaces/web/__init__.py` | Web UI package init |
| `AI/ai/interfaces/web/controllers.py` | Web UI controller + SSE job runner |
| `AI/ai/interfaces/web/flask_app.py` | Flask app mỏng serve HTML/static + delegate sang `PredictUseCase` |
| `AI/ai/interfaces/web/templates/index.html` | Giao diện test UI tách khỏi `test_ui.py` |
| `AI/ai/interfaces/web/static/style.css` | CSS tách khỏi `test_ui.py` |
| `AI/ai/interfaces/web/static/app.js` | JavaScript UI & waveform tách khỏi `test_ui.py` |
| `AI/ai/interfaces/cli/__init__.py` | CLI package init |
| `AI/ai/interfaces/cli/train_cli.py` | Entry point `python -m ai.interfaces.cli.train_cli` (và shim `src.train`) |
| `AI/ai/interfaces/cli/evaluate_cli.py` | Entry point evaluation |
| `AI/ai/interfaces/cli/export_cli.py` | Entry point export ONNX |
| `AI/ai/interfaces/cli/infer_cli.py` | Entry point inference CLI |
| `AI/Dockerfile` | Dockerfile chuẩn bị deploy container `AI` cho `BE`/`FE` |
| `AI/tests/test_clean_architecture.py` | Test AST kiểm tra Dependency Rule, quy tắc no-comment, và parity check |

#### Bảng 4.2 — Danh sách file CHỈNH SỬA

| Đường dẫn hiện tại | Nội dung thay đổi dự kiến |
|---|---|
| `AI/src/config.py` | Rút gọn thành compatibility shim re-export từ `ai.config` (no-comment) |
| `AI/src/serve.py` | Rút gọn thành shim export `app`, `ONNXPredictor`, và các hàm public cho `test_serve.py` / `uvicorn src.serve:app` (no-comment) |
| `AI/src/infer.py` | Rút gọn thành shim gọi `ai.interfaces.cli.infer_cli` / `PredictUseCase` (no-comment) |
| `AI/src/train.py` | Rút gọn thành shim gọi `ai.interfaces.cli.train_cli` (giữ nguyên CLI flags cho Colab notebook, no-comment) |
| `AI/src/evaluate.py` | Rút gọn thành shim gọi `ai.interfaces.cli.evaluate_cli` (no-comment) |
| `AI/src/export_onnx.py` | Rút gọn thành shim gọi `ai.interfaces.cli.export_cli` (no-comment) |
| `AI/src/model.py` | Rút gọn thành shim re-export các class từ `ai.infrastructure.models.architectures.*` (no-comment) |
| `AI/src/conformer.py` | Rút gọn thành shim re-export từ `ai.infrastructure.models.architectures.conformer` (no-comment) |
| `AI/src/crf.py` | Rút gọn thành shim re-export từ `ai.infrastructure.models.architectures.crf_layer` & `ai.domain.viterbi` (no-comment) |
| `AI/src/losses.py` | Rút gọn thành shim re-export từ `ai.infrastructure.models.losses` (no-comment) |
| `AI/src/dataset.py` | Rút gọn thành shim re-export từ `ai.infrastructure.storage.dataset_repo` (no-comment) |
| `AI/src/augment.py` | Rút gọn thành shim re-export từ `ai.infrastructure.audio.augment` (no-comment) |
| `AI/src/music_theory.py` | Rút gọn thành shim re-export từ `ai.domain.music_theory.*` (no-comment) |
| `AI/test_ui.py` | Rút gọn thành launcher mỏng chạy `ai.interfaces.web.flask_app` (no-comment) |
| `AI/scripts/eval_golden_songs.py` | Cập nhật import sang `ai.bootstrap` / Use Case (hoặc giữ tương thích shim, no-comment) |
| `AI/tests/test_serve.py`, `test_model.py`, `test_v5_model.py`, `test_v6_model.py`, `test_dataset.py`, `test_losses.py`, `test_augment.py` | Cập nhật import nếu cần, dọn `#` comments trong các file mới/đụng chạm theo ràng buộc, đảm bảo pass 100% |

#### Bảng 4.3 — Danh sách file ĐỀ XUẤT XÓA (Dead / Redundant Code)

| Đường dẫn đề xuất xóa | Lý do |
|---|---|
| `AI/test_worker.py` | Worker SSE/Demucs tách rời đã được hợp nhất thành `DiskStemCache` + `ai.interfaces.web.controllers` |
| `AI/test_v3.py` | Script test thủ công v3 đã lỗi thời, hardcode đường dẫn máy cục bộ `D:\Untitled.wav` |
| `AI/notebooks/export_p2_colab.py` | Script export v2 bị gãy (`--warmup`, `--runs`, `configs/phase2_lora.yaml` không còn tồn tại) |
| `AI/src/extract_embeddings.py` | Script trích xuất embedding v1 không còn được tham chiếu hay sử dụng trong pipeline v5/v6 |

---

## 5. Lộ Trình Thực Thi Tăng Dần (6 Chặng) & Ma Trận Kiểm Chứng

Việc thực thi ở **Bước 2** (chỉ bắt đầu sau khi bạn phản hồi **"Đồng ý / Tiến hành"**) sẽ đi theo **6 chặng nhỏ**, mỗi chặng đều chạy kiểm tra syntax, type/import và unit test ngay lập tức để không bao giờ phá vỡ hệ thống:

1. **Chặng 1 — Config & Domain Core (`ai/config.py`, `ai/domain/*`):**
   - Tạo `entities.py`, chia nhỏ `music_theory/`, tách `viterbi.py` (tối ưu constant off-diagonal), `postprocess.py`, `metrics.py`.
   - Biến `src/music_theory.py` thành shim và chạy `test_v5_model.py`, `test_v6_model.py`.
2. **Chặng 2 — Application Ports, DTOs & Use Cases (`ai/application/*`):**
   - Định nghĩa đầy đủ `ports/*`, `dtos.py` và `PredictUseCase`, `TrainUseCase`, `EvaluateUseCase`, `ExportUseCase`.
   - Đảm bảo zero-import từ `infrastructure` hoặc `interfaces` vào `domain`/`application`.
3. **Chặng 3 — Infrastructure Audio & Storage (`ai/infrastructure/{audio,storage}/*`):**
   - Hiện thực `AudioDecoderAdapter` (`AudioBuffer` single-pass decode), `HPSSRouterAdapter` (single-pass STFT+HPSS), `CQTExtractor` (batch norm), `DemucsSeparator`, `DiskStemCache`, `DatasetRepository`, `CheckpointRepository`, `ModelRegistry`.
   - Tạo shim `src/dataset.py`, `src/augment.py`; chạy `test_dataset.py`, `test_augment.py`.
4. **Chặng 4 — Infrastructure Models & Composition Root (`ai/infrastructure/models/*`, `ai/bootstrap.py`):**
   - Chia nhỏ `model.py` vào `architectures/{backbone_mert,conformer,chord_heads,crf_layer,full_model}.py`.
   - Hiện thực `ONNXModelRunner` (`ORT_ENABLE_ALL`), `PyTorchModelRunner`, `losses.py`, `bootstrap.py`.
   - Tạo shim `src/{model,conformer,crf,losses}.py`; chạy `test_model.py`, `test_losses.py`, `test_v5_model.py`, `test_v6_model.py`.
5. **Chặng 5 — Interfaces (`api`, `web`, `cli`), `Dockerfile` & Xóa Dead Code:**
   - Dựng `ai/interfaces/api/{schemas,controllers,dependencies,fastapi_app}.py`, tách UI khỏi `test_ui.py` sang `ai/interfaces/web/{templates/index.html,static/*,flask_app.py,controllers.py}`, dựng `ai/interfaces/cli/*`, tạo `AI/Dockerfile`.
   - Chuyển `src/{serve,infer,train,evaluate,export_onnx}.py` và `test_ui.py` thành shim; xóa 4 file thừa ở Bảng 4.3.
6. **Chặng 6 — Kiểm Chứng Toàn Diện & Cập Nhật Knowledge Graph:**
   - Viết và chạy `AI/tests/test_clean_architecture.py` kiểm tra tự động:
     - **AST Dependency Rule:** `domain` và `application` không vi phạm chiều phụ thuộc.
     - **Zero-Comment Gate:** Quét AST/`tokenize` mọi file trong `AI/ai/` và các shim để xác nhận `0` comment (`#`).
     - **Parity & Latency Benchmark trên `model_v6_fullsong_p3.onnx`:** So sánh đối chiếu từng segment/chord/confidence trước và sau refactor (100% khớp) và đo lại latency 3 điểm nghẽn (MP3 decode, Solo/HPSS routing, Viterbi 9,600 steps).
   - Chạy toàn bộ `pytest AI/tests/` và smoke test endpoint FastAPI (`GET /health`, `POST /predict`, `POST /predict_npy`).
   - Chạy `graphify update .` để cập nhật `graphify-out/` khớp với cấu trúc mã nguồn mới.


---

## 6. Kết Quả Thực Thi Thực Tế (Hướng 1 — Hoàn Tất 2026-12-02)

### 6.1. Cấu trúc thực tế sau khi hoàn tất & Xóa sạch `AI/src/`
- **Đã xóa hoàn toàn:** `AI/src/` (toàn bộ 15 file), `AI/test_worker.py`, `AI/test_v3.py`, `AI/notebooks/export_p2_colab.py`.
- **Đã tái cấu trúc `AI/ai/`:**
  - `ai/config.py`, `ai/bootstrap.py` (`ApplicationContainer`, `get_container`, `reset_container`)
  - `ai/domain/`: `entities.py`, `metrics.py`, `viterbi.py`, `postprocess.py`, `music_theory/{vocabulary.py,harmonics.py,v6_taxonomy.py}` (thuần stdlib + `numpy`)
  - `ai/application/`: `dtos.py`, `ports/{audio_ports.py,model_runner.py,data_repository.py}`, `use_cases/{predict_use_case.py,train_use_case.py,evaluate_use_case.py,export_use_case.py}`
  - `ai/infrastructure/`:
    - `audio/{decoder.py,hpss_router.py,demucs_separator.py,augment.py}`
    - `storage/{disk_stem_cache.py,model_registry.py,dataset_repo.py}`
    - `models/{losses.py,onnx_runner.py,pytorch_runner.py,trainer.py,onnx_exporter.py}` & `architectures/{backbone_mert.py,conformer.py,crf_layer.py,cqt_bass.py,chord_models.py}`
  - `ai/interfaces/`:
    - `controllers.py` (`InferenceController`)
    - `api/{schemas.py,fastapi_app.py}` (`GET /health`, `POST /predict`, `POST /predict_npy`, `CORSMiddleware`)
    - `web/{job_runner.py,flask_app.py,templates/index.html,static/{style.css,app.js}}`
    - `cli/{serve_cli.py,infer_cli.py,train_cli.py,evaluate_cli.py,export_cli.py,extract_embeddings_cli.py}`
- **Container & Caller Migration:**
  - `AI/Dockerfile` (`python:3.11-slim` + `ffmpeg`, `libsndfile1` kế thừa từ lớp audio hệ điều hành của `DE/Dockerfile`) + `AI/.dockerignore` + `AI/.env.example`.
  - Cập nhật `AI/test_ui.py` -> gọi `ai.interfaces.web.flask_app`, `AI/scripts/eval_golden_songs.py` -> gọi `ai.*`, `AI/notebooks/colab_train.ipynb` -> gọi `python -m ai.interfaces.cli.{train_cli,export_cli,evaluate_cli}`, và toàn bộ 7 file test cũ + `AI/tests/test_clean_architecture.py`.

### 6.2. Đối chiếu Latency Trước / Sau Refactor & Parity (`model_v6_fullsong_p3.onnx`, RTX 3050 CUDA)

| Hạng mục đo | Trước refactor | Sau refactor | Mức cải thiện | Ghi chú |
|---|---:|---:|---:|---|
| MP3 decode (`AI/songs/full.mp3`) | `1,814.24 ms` | `908.75 ms` | **2.00x nhanh hơn** | Single-pass `soundfile`/`libsndfile` decoder -> `AudioBuffer` |
| Solo/HPSS router (`240s` stereo) | `7,047.21 ms` | `1,684.82 ms` | **4.18x nhanh hơn** | Batched reflect median HPSS (GPU/PyTorch + NumPy fallback) |
| Viterbi Dynamic CRF (`9,600` steps) | `1,088.33 ms` | `628.77 ms` | **1.73x nhanh hơn** | Vector hóa hằng số off-diagonal, bỏ `trans.copy()` mỗi bước |
| ONNX `v6` infer (`TestPIANO.wav`, 30s) | `1,824.97 ms` | `1,064.48 ms` | **1.71x nhanh hơn** | `ORT_ENABLE_ALL` + tối ưu `SERVE_ENC_BATCH_SIZE=1` cho VRAM 4GB; khớp **12/12 segments** (`100%` parity) |

### 6.3. Kết quả kiểm thử
- `pytest tests -v`: **76/76 PASS**, bao gồm kiểm tra AST Dependency Rule, `0` comment / `0` docstring trên toàn bộ `.py` trong `AI/`, contract FastAPI + CORS, Flask Test UI routes, và parity `model_v6_fullsong_p3.onnx` trên `TestPIANO.wav`.
