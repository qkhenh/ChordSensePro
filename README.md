<div align="center">

# ChordSense Pro

### Boundary-Aware Automatic Chord Recognition, Harmonic Analysis & Interactive Practice Platform

<p align="center">
  <a href="#ai-model-architecture"><img src="https://img.shields.io/badge/Model-ChordModel%20v6%20(MERT--330M%20%2B%20LoRA)-6366F1?style=flat-square" alt="Model v6"></a>
  <a href="#benchmarks--evaluation"><img src="https://img.shields.io/badge/Inference-2--Stage%20ONNX%20Runtime-005CED?style=flat-square&logo=onnx&logoColor=white" alt="ONNX Runtime"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Backend-FastAPI%20%C2%B7%20PostgreSQL%20%C2%B7%20Airflow-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Frontend-React%2019%20%C2%B7%20TypeScript%20%C2%B7%20Vite%208-3178C6?style=flat-square&logo=typescript&logoColor=white" alt="React 19 + TypeScript"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#system-architecture">Architecture</a> •
  <a href="#ai-model-architecture">Model Family</a> •
  <a href="#benchmarks--evaluation">Benchmarks</a> •
  <a href="#dataset-v4">Dataset</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#testing--verification">Testing</a> •
  <a href="#roadmap">Roadmap</a> •
  <a href="#citation">Citation</a>
</p>

</div>

---

## News & Releases

- **`2026-12` — Unified Full-Stack Release (`main`):** Merged Clean Architecture AI serving (`AI/ai/`), FastAPI Backend Gateway & Rhythm Analysis (`DE/src/{api,ingestion,identity,rhythm,persistence}`), OpenAPI contracts (`contracts/`), and the interactive React 19 Practice Studio (`web/`).
- **`2026-12` — Clean Architecture Refactor & `1.71×–4.18×` Serving Speedup:** Refactored `AI/` into strict `domain / application / infrastructure / interfaces` layers with single-pass decoding, single-pass HPSS stem routing, vectorized Viterbi decoding, shared disk stem caching, and a dedicated 8-model Stem Comparison UI (`AI/stem_ui.py`).
- **`2026-11` — `ChordModel v6` & `Dataset v4`:** Introduced 96-bin bass-enhanced Harmonic CQT, 4.0s Onset-Reset Bass Pedal Hold, Dual-Timescale Passing-Chord Gating (`120ms` / `520ms`), 6-D Tonnetz features, `BiConformerV6` + Full-Song Cross-Section Attention, 14 Guide-Tone Skeletons (`169-state DynamicBoundaryCRF`), and 7-D Multi-Label Jazz Tensions over `DE/data/export/v4` (`6,222` song-split tracks).
- **`2026-11` — `ChordModel v5.1` (Bass-First Jazz):** First full-song 75 Hz Bass-First architecture reaching **48.07%** exact 4-part frame accuracy (**51.49%** 3-part, **77.38%** root) on validation and **81.1%** (`150/185`) manual song-level harmonic accuracy, with low-VRAM windowed `htdemucs_ft` CUDA streaming (~`1.04 GB` peak VRAM).

---

## Overview

**ChordSense Pro** is an end-to-end AI harmonic analysis and interactive music practice platform built to bridge the gap between raw Automatic Chord Recognition (ACR) and musician-grade harmonic comprehension.

Unlike conventional triad-only chord detectors that collapse extended voicings and slash inversions into noisy frame predictions, ChordSense Pro combines a **MERT-v1-330M + Controlled LoRA** acoustic foundation model with music-theory-grounded inductive biases and a synchronized interactive studio:

- **Musician-Grade Jazz & Pop Vocabulary (`AI/`):** Recognizes roots, 14 guide-tone harmonic skeletons (including `6`, `m6`, `6/9`, `maj7`, `m7`, `m(maj7)`, `m7b5`, `dim7`, `aug`, `sus2`, `sus4`, natural & altered dominants), 7 independent jazz tensions (`b9`, `9`, `#9`, `4/11`, `#11`, `b13/#5`, `6/13`), and 5-class slash-bass inversions at **75 Hz (`13.3ms`)** resolution.
- **Full-Song & Solo-Piano Robustness:** Handles slow ballads, solo piano intros, arpeggiated voicings, passing chords (`250–800ms`), and stepwise slash-bass progressions (`G → D/F# → Em7`) via 4.0s onset-reset bass memory, full-song cross-section attention, and windowed solo-piano / Demucs stem routing.
- **Low-VRAM Production Serving:** Deploys via **2-Stage ONNX Runtime** (Chunk Encoder + Full-Song Context Decoder) with streaming Demucs stem separation, designed to run locally on consumer GPUs (e.g. NVIDIA RTX 3050 4 GB VRAM) or CPU.
- **Beat, Downbeat & Structure Pipeline (`DE/`):** Integrates **Beat This!** for beat/downbeat tracking, **All-In-One** for musical section segmentation, and a modular **FastAPI** gateway backed by PostgreSQL (Alembic migrations), Redis, and Celery/WebSocket job progress.
- **Interactive Practice Studio (`web/`):** Provides a bar-by-bar smart chord grid, synchronized waveform and multi-source transport (local audio, YouTube, SoundCloud), real-time Roman Numeral Analysis & scale/voicing views, chord editing modal with enharmonic/slash equivalents, loop regions, metronome, and light/dark themes.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Client["Web Practice Studio (web/)"]
        UI["React 19 + TypeScript + Vite 8\nSmart Chord Grid · Waveform · Harmony Inspector"]
    end

    subgraph Gateway["Backend Gateway & Rhythm (DE/src/)"]
        API["FastAPI Gateway\nAuth · Upload · Charts · WebSocket Progress"]
        ING["Ingestion & Rhythm\nyt-dlp · Beat This! · All-In-One · Demucs"]
        DB[("PostgreSQL 16\nAlembic Migrations")]
        MQ[("Redis 7\nJobs & Cache")]
    end

    subgraph AIService["AI Inference Engine (AI/ai/)"]
        FAPI["AI FastAPI Service\n/health · /predict · /predict_npy"]
        ROUTER["Single-Pass AudioDecoder +\nWindowed HPSS / Demucs Stem Router"]
        ONNX["2-Stage ONNX Runtime\nEncoder (MERT+CQT96) -> Full-Song Decoder"]
        CRF["169-State DynamicBoundaryCRF\n+ Key-Aware Enharmonic Spelling"]
    end

    subgraph ETL["Training Data Pipeline (DE/dags/)"]
        AF["Apache Airflow ETL\nChoCo · Hooktheory · JAAH · McGill · POP909"]
        MONGO[("MongoDB 7\nRaw Audio Staging")]
    end

    UI <-->|"REST + WebSocket\n(contracts/openapi.json)"| API
    API --> DB
    API --> MQ
    API --> ING
    ING <-->|"POST /predict"| FAPI
    FAPI --> ROUTER --> ONNX --> CRF
    AF --> MONGO
    AF --> DB
```

### Repository Structure

```text
ChordSensePro/
├── AI/                             # Clean Architecture AI Training, Export & Serving Engine
│   ├── ai/
│   │   ├── domain/                 # Pure music theory, 14-skeleton taxonomy, Viterbi CRF, post-processing
│   │   ├── application/            # DTOs, Ports (ABC), Use Cases (predict / train / evaluate / export)
│   │   ├── infrastructure/         # MERT+LoRA, BiConformerV6, CQT96, ONNX/PyTorch runners, Demucs, DiskStemCache
│   │   └── interfaces/             # FastAPI service, Flask Test/Stem UIs, CLI entrypoints
│   ├── configs/                    # YAML configs for Model v3 → v6 (3-phase training recipes)
│   ├── notebooks/                  # Google Colab training & export notebook (colab_train.ipynb)
│   ├── scripts/                    # Golden-song regression evaluator (eval_golden_songs.py)
│   ├── tests/                      # Unit & Clean Architecture parity tests (pytest)
│   ├── test_ui.py                  # Interactive A/B Model & Stem Comparison Web UI (port 5000)
│   ├── stem_ui.py                  # 8-Model Stem Separation Listening & Benchmark UI (port 5050)
│   └── Dockerfile                  # Lightweight python:3.11-slim FastAPI serving image
├── DE/                             # Backend Gateway, Rhythm Engine & Training Data ETL
│   ├── src/
│   │   ├── api/                    # FastAPI gateway, routers (auth, analyze, charts, jobs_ws, demo)
│   │   ├── ingestion/              # Audio upload/link ingestion, Demucs & AI service client
│   │   ├── rhythm/                 # Beat This! beat grid & All-In-One section segmentation
│   │   ├── identity/               # Authentication, JWT, user entitlements & quotas
│   │   ├── persistence/            # Async SQLAlchemy + asyncpg repositories
│   │   ├── analysis_contract/      # Shared Pydantic analysis schema & serialization
│   │   └── data_{ingest,loader,processing}/  # Modular ETL pipelines & Harte chord mappers
│   ├── migrations/                 # Alembic database migrations (0001–0006+)
│   ├── dags/                       # Apache Airflow DAGs (raw ingest, audio processing, analytics)
│   ├── scripts/                    # Dataset v4 exporter, POP909/rare-chord pack builder, alignment tools
│   ├── tests/                      # Unit, contract, and integration tests
│   └── docker-compose.yml          # PostgreSQL, Airflow, MongoDB, and Redis stack
├── web/                            # React 19 + TypeScript + Tailwind CSS v4 Practice Studio
│   └── src/                        # SmartGrid, WaveStrip, Harmony engine, Transport, Auth, i18n, Theme
├── contracts/                      # Shared OpenAPI specification (openapi.json) & golden fixtures
├── diagrams/ & build_diagram/      # UML, ERD, DDD/Onion, sequence, and pipeline diagrams
└── markdown/ & docs/               # Music theory specs (Jazz Harmony), architectural docs, ADRs
```

---

## AI Model Architecture

**`ChordModel v6`** (`arch_version: 6`) integrates self-supervised acoustic music representations (**MERT-v1-330M**) with domain-specific harmonic front-ends, boundary-aware sequence modeling (inspired by *Harmony Transformer* and *BTC*), and structured jazz chord decoding:

```mermaid
flowchart TD
    A["Audio 24 kHz Mono\n(Windowed Solo-Piano / Demucs Stem Router)"] --> B["MERT-v1-330M + Controlled LoRA\n(r=16, alpha=32, layers 8..21)\n25-Layer Weighted Sum -> 256-D"]
    A --> C["HarmonicCQTFilterbankV6 (96 bins)\nC1..B3 @ 24 bins/oct + C4..B5 @ 12 bins/oct"]
    C --> D["Onset-Reset BassPedalHoldLayerV6\n4.0s Horizon · 13.3ms Onset Reset · E_below"]
    B --> E["DualScalePassingSustainLayer\n520ms Sustain Env + 120ms Polyphonic/Bass Gated Passing Env"]
    C --> E
    E --> F["6-D Parameter-Free Tonnetz Projection"]
    B --> G["4-Layer BiConformerEncoderV6 (d=256, RoPE, DropPath=0.15)\nParallel Depthwise Conv (k=3 sharp edges || k=15 rhythmic context)"]
    D --> G
    E --> G
    F --> G
    G --> H["Full-Song Cross-Section Attention (stride=15)"]
    H --> I["BoundaryHead (p_chord_chg, p_bass_chg) & LocalKeyHead (24 Keys)"]
    H --> J["Bass-First Cascaded Heads\nTrueBass -> Root (13) + Skel14 (14) + Inversion (5) + Tension7D (BCE) + SlashBass"]
    I --> K["169-State DynamicBoundaryCRF (stride=2, 26.7ms)\nFunctional Harmony Priors (ii-V-I, Tritone Sub, ivm6-I) + Key-Aware Spelling"]
    J --> K
```

### Model Family Evolution

| Version | Backbone & Adaptation | Acoustic Front-End | Sequence Context | Output & Decoding | Training Configs |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **v2** | MERT-v1-330M + LoRA | Waveform (5s crop) | 5s clip-level | 3-Head Cascaded (Root / Quality / Ext) | `default.yaml`, `phase2_lora.yaml` |
| **v3** | MERT-v1-330M + LoRA | Waveform (3s/5s crop) | 3s–5s clip-level | 4-Head Cascaded (+ Slash Bass) | `v3_3s_p1/p2.yaml`, `v3_5s_p1/p2.yaml` |
| **v4** | MERT-v1-330M + LoRA | Waveform (5s, 75 Hz) | 5s frame-level | 75 Hz Frame-Level 4-Head + Sticky Viterbi | `v4_5s_p1/p2.yaml` |
| **v5.1** | MERT-v1-330M + LoRA (`r=32, α=64`, 24L) | 60-bin 5-Octave CQT + `BassPedalHold (1.7s)` | 20s → 60s Full-Song BiConformer | Bass-First 145-State CRF (12 Skeletons, stride 4) + Local Key | `v5_20s_p1/p2.yaml`, `v5_fullsong_p3.yaml` |
| **v6** | MERT-v1-330M + Controlled LoRA (`r=16, α=32`, L8..21) | **96-bin CQT** (24 bins/oct bass) + **4.0s Onset-Reset Bass Hold** + **6-D Tonnetz** | **20s → Full-Song** BiConformerV6 (`k=3 \|\| k=15`) + Cross-Section Attn | **169-State DynamicBoundaryCRF** (14 Skeletons, stride 2) + **7-D Multi-Label Tension** + **5-Class Inversion** | `v6_20s_p1/p2.yaml`, `v6_fullsong_p3.yaml` |

### 3-Phase Training Protocol (`v6`)

1. **Phase 1 — Head & Context Warmup (`v6_20s_p1.yaml`):** Freeze MERT-v1-330M; train CQT/Bass front-end, BiConformerV6, Boundary/Key heads, Multi-Label Tension head, and DynamicBoundaryCRF on 20s sequences with `ModelEMA`, `DropPath=0.15`, `CQT SpecAugment`, and `HighRegisterPianoAugment`.
2. **Phase 2 — Controlled LoRA Fine-Tuning (`v6_20s_p2.yaml`):** Unfreeze LoRA adapters (`r=16, alpha=32`) strictly on MERT layers `8..21` with `0%` synthetic data to preserve acoustic generalization while sharpening upper harmonic perception.
3. **Phase 3 — Full-Song Context Alignment (`v6_fullsong_p3.yaml`):** Train full-song cross-section attention and DynamicBoundaryCRF on complete songs (up to full duration via gradient accumulation), selecting checkpoints by a composite validation score across skeleton accuracy, short passing-chord F1, slash-bass F1, tension macro-F1, and sixth-chord F1.

---

## Benchmarks & Evaluation

### 1. Recognition Accuracy Progression (Single-Checkpoint Validation Split)

All metrics below are measured on the strict **song-level validation split** (no song overlap between train/val/test) from a single best checkpoint per version (`v3` E10, `v4` E23, `v5.1` E2):

| Validation Metric | Model v2 | Model v3 | Model v4 | Model v5.1 |
| :--- | :---: | :---: | :---: | :---: |
| **Temporal Resolution** | 1 label / 5s | 1 label / 5s | 13.3 ms (75 Hz) | **13.3 ms (75 Hz)** |
| **Context Window** | 5s | 5s | 5s | **20s–60s (Full Song)** |
| **Validation Loss (`val_loss`)** | 1.0266 | 0.9233 | 0.6707 | **0.6568** |
| **Root Accuracy (`root_acc`)** | 62.80% | 61.55% | 76.79% | **77.38%** |
| **Root Macro-F1 (`root_f1_macro`)** | — | 61.21% | 76.62% | **78.51%** |
| **Quality Accuracy (`quality_acc`)** | 61.80% | 53.46% | 68.90% | **71.49%** |
| **Quality Macro-F1 (`quality_f1_macro`)** | — | 16.83% | 45.15% | **51.19%** |
| **Extension Accuracy (`ext_acc`)** | 60.00% | 60.42% | **64.30%** | 63.57% |
| **Extension Macro-F1 (`ext_f1_macro`)** | — | 6.21% | 18.91% | **20.86%** |
| **Bass Accuracy (`bass_acc`)** | — | 97.11%\* | 81.92% | **86.77%** |
| **Bass Macro-F1 (`bass_f1_macro`)** | — | 7.58%\* | 39.72% | **39.93%** |
| **Slash-Bass F1 (`bass_slash_f1`)** | — | 0.00%\* | **50.38%** | 41.71% |
| **3-Part Chord Accuracy (`chord_no_bass_acc`)** | — | — | 44.58% | **51.49% (+6.91%)** |
| **Full 4-Part Chord Accuracy (`chord_acc`)** | — | 27.45% | 39.78% | **48.07% (+8.29%)** |

> **Evaluation Notes:**
> - \*In `Model v3`, the unweighted bass head predicted `none` for nearly all samples, yielding high raw accuracy but `0.00%` slash-chord F1.
> - **Held-Out Test Split (`647` songs):** `Model v4` achieved **45.80%** exact 4-part / **50.09%** 3-part accuracy on the held-out test set. Formal single-checkpoint held-out test evaluation for `v6/v7` is scheduled for the upcoming `Model v7` training run (see [Roadmap](#roadmap)).
> - **Manual Musician Listening Review (`v5.1` ONNX on real-world Vietnamese pop/ballad tracks):** **81.1%** (`150/185` segments) on *Rồi Em Sẽ Gặp Một Chàng Trai Khác* and **78.7%** (`74/94` segments) on *Một Ngàn Nỗi Đau*.

### 2. Serving Latency Optimization (`AI/ai/` Clean Architecture)

Measured with `model_v6_fullsong_p3.onnx` on `CUDAExecutionProvider` (NVIDIA RTX 3050 4 GB VRAM) comparing legacy `AI/src/` vs. refactored Clean Architecture `AI/ai/`:

| Pipeline Stage | Legacy `AI/src/` | Refactored `AI/ai/` | Speedup | Key Optimization |
| :--- | :---: | :---: | :---: | :--- |
| **Full MP3 Decode** | `1,814.24 ms` | **`908.75 ms`** | **2.00×** | Single-pass decode into shared `AudioBuffer` |
| **Solo-Piano / Stem Routing (240s)** | `7,047.21 ms` | **`1,684.82 ms`** | **4.18×** | Single-pass STFT HPSS shared across detector & router |
| **Dynamic CRF Viterbi (9,600 steps)** | `1,088.33 ms` | **`628.77 ms`** | **1.73×** | Constant off-diagonal algebra (zero per-step matrix copies) |
| **End-to-End 30s Piano Inference** | `1,824.97 ms` | **`1,064.48 ms`** | **1.71×** | `ORT_ENABLE_ALL` + batch CQT norm (**100% parity**, 12/12 segments) |
| **Streaming `htdemucs_ft` VRAM** | OOM / >4 GB | **~1.04 GB peak** | — | 6s windowed CUDA streaming + `DiskStemCache` |

---

## Dataset v4

The training corpus (`DE/data/export/v4`) is built via `DE/scripts/export_dataset_v4.py` using deterministic **song-level splits** (zero song leakage across splits, 0 GB hardlinked audio from `v3`):

| Split | Songs | Share | Total Chord Events |
| :--- | :---: | :---: | :---: |
| **Train** | `4,324` | `69.5%` | — |
| **Validation** | `1,251` | `20.1%` | — |
| **Held-Out Test** | `647` | `10.4%` | — |
| **Total (`export/v4`)** | **`6,222`** | **`100%`** | **`216,216` chord rows** |

- **Primary Corpus Sources:** **ChoCo** (Chord Corpus), **McGill Billboard**, **JAAH** (Jazz Audio-Aligned Harmony), **Hooktheory** (with slash-chord bass inversion backfill), **GuitarSet**, and **Schubert Winterreise (SWD)**, augmented with song-split **POP909** solo-piano & rare jazz chord bridge packs (`DE/scripts/build_v4_piano_and_rare_pack.py`).
- **v4 Taxonomy Upgrades (`parse_v6_chord_targets`):**
  - **14 Guide-Tone Skeleton Families** (recovering **2,298** real sixth chords previously masked as partial: `1,842` `MAJ6_SHELL` + `456` `MIN6_SHELL`).
  - **7-Bit Multi-Label Tension Vector** (`b9, 9, #9, 4/11, #11, b13/#5, 6/13`) eliminating single-label data sparsity for compound jazz voicings (`13b9`, `9#11`, `13b9sus4`).
  - **5-Class Relative Inversion Label** (`root`, `/3`, `/5`, `/7`, `other slash`) and **4,311** power-chord `missing_third` flags for diatonic key disambiguation.

---

## Quick Start

### Prerequisites

- **Python** `3.11+` and [`uv`](https://docs.astral.sh/uv/) (recommended for `DE/`)
- **Node.js** `20+` and `npm` (for `web/`)
- **FFmpeg** (`ffmpeg`, `libsndfile1`) available on `PATH`
- **Docker & Docker Compose** (optional, for containerized AI serving and PostgreSQL / MongoDB / Redis / Airflow)
- **ONNX Model Weights:** Place exported `.onnx` + companion `.meta.json` & `.decoder.onnx` files in `AI/results/` (model binaries are excluded from git via `.gitignore`).

### 1. AI Inference Service & Developer UIs (`AI/`)

```bash
cd AI
pip install -r requirements.txt
# Or lightweight serving-only dependencies:
# pip install -r requirements-serve.txt
```

**Start the FastAPI Inference Server (default port `8000`):**
```bash
python -m ai.interfaces.cli.serve_cli --model results/model_v6_fullsong_p3.onnx --port 8000
# Or run via Docker:
docker build -t chordsense-ai .
docker run -p 8000:8000 -v ./results:/app/results chordsense-ai
```

**Run Offline CLI Inference on an Audio File:**
```bash
python -m ai.interfaces.cli.infer_cli \
  --audio path/to/song.mp3 \
  --onnx results/model_v6_fullsong_p3.onnx \
  --output_json output_chords.json
```

**Launch Local Evaluation & Stem Comparison Web UIs:**
```bash
# Side-by-side Model A/B + Stem Separator comparison & verdict export (http://localhost:5000)
python test_ui.py

# 8-Model Demucs / MDX / HPSS stem separation listening comparator (http://localhost:5050)
python stem_ui.py --download-models
python stem_ui.py
```

**Training & ONNX Export CLIs:**
```bash
python -m ai.interfaces.cli.train_cli --config configs/v6_20s_p1.yaml
python -m ai.interfaces.cli.export_cli --config configs/v6_fullsong_p3.yaml --checkpoint results/best.pt
```

### 2. Backend Gateway & Data Stack (`DE/`)

```bash
cd DE
# Start PostgreSQL, MongoDB, Redis (and optional Airflow ETL stack)
docker compose up -d postgres redis

# Install API, database, media, and rhythm dependencies with uv
uv sync --extra api --extra db --extra media --extra rhythm --extra jobs

# Apply Alembic database migrations
uv run alembic upgrade head

# Start the FastAPI Backend Gateway
uv run uvicorn src.api.app:create_app --factory --host 0.0.0.0 --port 8080 --reload
```

### 3. Interactive Practice Studio (`web/`)

```bash
cd web
npm install

# Run with live backend API
npm run dev

# Or run standalone against built-in MSW mock fixtures (no backend required)
npm run dev:mock

# Regenerate TypeScript API types from contracts/openapi.json
npm run gen:api
```

---

## Testing & Verification

```bash
# AI Clean Architecture & Model v5/v6 Unit Tests
cd AI && pytest tests -v

# Backend Unit Tests & Strict Ruff Linting
cd DE && uv run pytest && uv run ruff check .

# Frontend Unit Tests, Typechecking, Linting & E2E
cd web && npm test && npm run typecheck && npm run lint
```

---

## Roadmap

- [ ] **`Model v7` Full Retrain & Formal Held-Out Test Evaluation:** Expand Vietnamese piano and rare altered-jazz chord coverage (`b13`, `#11`, `alt`), retain full `best.pt` + `results_v7_p1/p2/p3.csv` artifacts, and publish complete single-checkpoint metrics on the `647`-song held-out test set.
- [ ] **RTX 3050 End-to-End VRAM Profiling & Golden-Song Regression:** Verify full pipeline peak VRAM (`≤ 2.2 GB`) under concurrent streaming Demucs + ONNX CUDA and run automated regression via `AI/scripts/eval_golden_songs.py`.
- [ ] **Stem Separation Listening Sweep & Error Breakdown:** Benchmark all 8 separators in `AI/stem_ui.py` on acoustic ballad/piano tracks and produce per-source (`JAAH` vs. `Hooktheory`) error analysis.
- [ ] **Softmax Temperature Calibration & Top-k Beam Search:** Calibrate chord confidence scores on the validation split and expose top-2/3 alternative chord candidates (`∑p ≥ 0.90`).

---

## Citation

If you use **ChordSense Pro** or build upon its architecture and dataset pipeline, please cite:

```bibtex
@software{chordsensepro2026,
  title   = {ChordSense Pro: Boundary-Aware Automatic Chord Recognition, Harmonic Analysis, and Interactive Practice Platform},
  author  = {ChordSense Pro Team},
  year    = {2026},
  url     = {https://github.com/qkhenh/ChordSensePro}
}
```

## Acknowledgements

ChordSense Pro builds upon foundational open-source research and datasets in Music Information Retrieval (MIR):

- **Foundation & Sequence Models:** [MERT](https://arxiv.org/abs/2306.00107) (Li et al., ICLR 2024), *Harmony Transformer* (Chen & Su, ISMIR 2019), and *Bi-Directional Transformer for Musical Chord Recognition (BTC)* (Park et al., ISMIR 2019).
- **Audio & Rhythm Processing:** [Demucs](https://github.com/facebookresearch/demucs) (`htdemucs_ft`), [Beat This!](https://github.com/CPJKU/beat_this), and [All-In-One](https://github.com/mir-aidj/all-in-one).
- **Chord & Music Corpora:** ChoCo, McGill Billboard, JAAH, Hooktheory (Sheet Sage), GuitarSet, Schubert Winterreise (SWD), and POP909.
