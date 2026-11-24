# Ghép model AI thật + tải audio thật từ link — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Merge nhánh `qkhenh` (model v5.1 + pipeline dữ liệu huấn luyện) vào `tienkee`, để web nhận diện hợp âm bằng model thật qua service riêng và tải audio thật từ link, không còn fixture trong ứng dụng.

**Architecture:** `AI/src/serve.py` chạy nguyên trạng thành service ở cổng 8001 (venv riêng). Backend `DE` có adapter `HttpAnalysisEngine` (port `AnalysisEngine`): Beat This! cho nhịp, `POST /predict` cho hợp âm, giọng tính từ hợp âm. Contract lên 1.2 theo taxonomy 6 quality của `qkhenh`, có lớp nâng cấp dữ liệu cũ. `RealMediaResolver` dùng yt-dlp (YouTube/SoundCloud) và `SafeFetcher` (link trực tiếp).

**Tech Stack:** Python 3.11, FastAPI, Pydantic 2, httpx, yt-dlp, Alembic/PostgreSQL; onnxruntime (service); React 19 + TypeScript, Vitest, Playwright.

**Spec:** `docs/superpowers/specs/2026-11-24-merge-real-ai-and-media-design.md`

## Global Constraints

- Mọi lệnh có tiền tố `rtk` (CLAUDE.md). Lint + test trước khi commit; commit nhỏ, theo Conventional Commits; cuối message có `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Không sửa file nào trong `AI/src/`.** Chỉ thêm file mới trong `AI/`.
- **Không commit** `model/`, `AI/.venv/`, file audio.
- Merge: ngoài `DE/` và `AI/` giữ nguyên bản `tienkee` (kể cả `latex_last_project/`, `diagrams/`, `build_diagram/`, `markdown/learn/`, `markdown/images/`); trong `DE/` + `AI/` nhận `qkhenh`, trừ `DE/pyproject.toml`, `DE/uv.lock`.
- Contract `schema_version` = `"1.2"`; vẫn đọc được `"1.0"`, `"1.1"`.
- Thứ tự id của model = thứ tự khai báo enum: `quality_id` 0–5 = `major, minor, dominant, diminished, sus2, sus4`; `ext_id` 0–14 = `ChordExtension` theo thứ tự khai báo; `bass_id == 12` = không có bass; `root_id < 0` = không có hợp âm.
- Service model: cổng **8001**, CPU, `SERVE_USE_DEMUCS=0`, model `model/model_v5_1_fullsong_p3.onnx`.
- Cài đặt (tiền tố `INGEST_`, file `DE/src/ingestion/settings.py`). Spec viết `AI_SERVICE_URL`, `INGEST_MEDIA`; plan dùng tiền tố chung và trường `media_resolver` đã có:

  | Biến môi trường | Mặc định |
  | :-- | :-- |
  | `INGEST_ENGINE` | `ai`, hoặc `mock` |
  | `INGEST_MEDIA_RESOLVER` | `real`, hoặc `fake` |
  | `INGEST_AI_SERVICE_URL` | `http://127.0.0.1:8001` |
  | `INGEST_AI_TIMEOUT_S` | `480` |
  | `INGEST_AI_MODEL_NAME` | `v5.1-fullsong-p3` |
  | `INGEST_JOB_TIMEOUT_S` | `90` ⇒ `540` (lệch khỏi UC1 EF1 "phân tích ≤ 90 s": model thật trên CPU không đạt, ghi vào `memory.md`) |
  | `INGEST_JOB_DEADLINE_S` | `300` ⇒ `600` |
- `model_version` dựng từ `INGEST_AI_MODEL_NAME` (spec nói lấy từ `/health`): khoá cache phải biết được lúc khởi động mà không cần service đang chạy. `/health` chỉ dùng để log cảnh báo.
- Chuẩn hoá cặp hợp âm (một luật cho mọi nơi: dữ liệu cũ, model, Py, TS):
  1. `"suspended"` ⇒ `sus4`.
  2. Nếu (quality, extension) không thuộc `VALID_COMBOS`:
     - dominant + bất kỳ ⇒ `dom7`
     - major + `min7` ⇒ dominant + `dom7`
     - minor + `dom7` ⇒ minor + `min7`
     - còn lại ⇒ cùng quality, extension `none`
  3. Tính lại `symbol`.
- Ghi mới (model, `PATCH /events`, bảng chọn): chỉ chấp nhận cặp trong `VALID_COMBOS`.

## Review Focus

1. Service model tắt/treo lúc đang có job ⇒ job `failed` với `ai_failure`, hoàn lượt, **không** ra chart fixture. (Task 7: `test_connect_error_is_retryable_ai_failure`, `test_timeout_is_retryable_ai_failure`.)
2. Bài im lặng hoặc model không ra hợp âm nào ⇒ chart 0 hợp âm, giọng C major độ tin 0, không lỗi validate. (Task 7: `test_no_chords_gives_an_empty_chart_with_neutral_key`.)
3. Model trả cặp không hợp lệ, `bass == root`, đoạn `root_id = -1`, hai ranh giới bám vào cùng một phách ⇒ không có sự kiện độ dài 0, không có ký hiệu `C[major+min7]`. (Task 6.)
4. Chart cũ trong DB/IndexedDB có `suspended`, `Csus7`, major+`min7` ⇒ mở được, ký hiệu mới. (Task 3: `test_legacy_chart_row_loads`; Task 4: `local edits with legacy chords load`.)
5. Link YouTube là playlist, livestream, dài quá 10 phút, hoặc bị chặn ⇒ lỗi rõ trước khi tải, job `failed` và hoàn lượt. Host lạ không bao giờ đi qua yt-dlp. (Task 9.)

---

### Task 1: Chốt 3 slice nhịp/metronome đang dở

**Files:**
- Modify: `DE/src/api/wiring.py:34`, `DE/src/ingestion/infrastructure/mock_engine.py:105,139`, `DE/src/rhythm/meter.py:98` (ruff E501/RUF046), 4 file ruff format báo
- Modify: `web/src/practice/useMetronome.ts:116,175` (2 cảnh báo oxlint)

- [ ] **Step 1:** `cd DE && rtk uv run ruff format . && rtk uv run ruff check .` ⇒ sửa tay 4 lỗi còn lại. Expected: `All checks passed!`, `0 files would be reformatted`.
- [ ] **Step 2:** Sửa `useMetronome.ts`: dòng 116 tính giá trị khi render thay vì `setState` trong effect; dòng 175 thêm `manualOrigin` vào dependency (hoặc đọc qua ref). `cd web && rtk npm run lint` ⇒ 0 cảnh báo.
- [ ] **Step 3:** `cd DE && rtk uv run pytest -q` ⇒ `2587 passed, 1 skipped` (hoặc nhiều hơn). `cd web && rtk npx vitest run` ⇒ 1754 pass; `rtk npm run build` xanh.
- [ ] **Step 4:** Commit 3 lần (stage theo touch-map trong `Reports/architect-rhythm-bpm-metronome-touchmap.md` §3):
  - `fix(rhythm): dedup double beats, fold double tempo, keep pickups, stop swing reading as x/8` (Slice 1 files)
  - `feat(rhythm): rhythm analyzer in the engine and POST /charts/{id}/rhythm/redetect` (Slice 2 files + `errors.py`, `schemas.py`, `charts.py`, `postgres.py`, `memory.py`, `ports.py`, xoá `beat_tracker.py` + test, `contracts/openapi.json`, `schema.d.ts`, `.gitignore`)
  - `fix(web): metronome clicks pickups, follows the audio clock, anchors manual mode to bar 1` (Slice 3 files + `grid.*`, `i18n/messages.ts`, `LibraryPage.*`, `ControlBar.*`)
  Expected: `git status` chỉ còn `Screenshot 2026-11-11 151612.png` và `model/` chưa track.

### Task 2: Merge `origin/qkhenh`

**Files:**
- Modify: `.gitignore`, `DE/.gitignore`, `DE/pyproject.toml` (chỉ `extend-exclude` / extra nếu cần)
- Không đổi: `latex_last_project/**`, `diagrams/**`, `build_diagram/**`, `markdown/learn/**`, `markdown/images/**`

- [ ] **Step 1:** `rtk git tag tienkee-pre-merge` rồi `rtk git merge --no-commit --no-ff origin/qkhenh`.
- [ ] **Step 2:** Khôi phục các đường dẫn ngoài `DE/`, `AI/`: với mỗi đường dẫn trong `git diff --name-only --diff-filter=D tienkee-pre-merge` và mỗi file đang conflict nằm ngoài `DE/`, `AI/`: `rtk git checkout tienkee-pre-merge -- <path>`. Giữ `DE/pyproject.toml`, `DE/uv.lock` bản `tienkee-pre-merge`.
- [ ] **Step 3:** `.gitignore` gốc: hợp của hai bản, **bỏ** các dòng `latex_last_project/`, `markdown/learn/`, `*.pdf`, `*.zip` của `qkhenh`; thêm `/model/` và `AI/.venv/`. `DE/.gitignore`: hợp của hai bản.
- [ ] **Step 4:** Kiểm tra: `rtk git diff --name-status --diff-filter=D tienkee-pre-merge -- . ':!DE' ':!AI'` ⇒ rỗng. `ls latex_last_project/main.tex diagrams build_diagram markdown/learn` ⇒ tồn tại. `rtk git diff tienkee-pre-merge -- latex_last_project` ⇒ rỗng.
- [ ] **Step 5:** `DE/pytest.ini` của `qkhenh`: nếu tồn tại sau merge, gộp `markers`/`testpaths` của nó vào `[tool.pytest.ini_options]` trong `DE/pyproject.toml` rồi xoá `DE/pytest.ini` (pytest ưu tiên `pytest.ini` và sẽ bỏ qua cấu hình của web). Mã pipeline mới của `qkhenh` (`src/data_loader`, `src/data_processing`, `src/data_ingest`, `src/shared`, `scripts`, `dags` đã có trong `extend-exclude`) ⇒ `rtk uv run ruff check .` sạch; nếu file mới ngoài các thư mục đó lỗi, thêm vào `extend-exclude`.
- [ ] **Step 6:** `rtk uv run pytest -q`. Test của `qkhenh` lỗi vì thiếu thư viện riêng (pymongo, airflow…) ⇒ thêm `pytest.importorskip("<module>")` ở đầu file test đó (không xoá test). Lỗi do bộ từ vựng hợp âm (`ChordQuality.sus`, `"suspended"`, ký hiệu cũ) là **dự kiến** và Task 3 sửa: liệt kê các test đó trong báo cáo task.
- [ ] **Step 7:** Commit merge: `merge: bring in qkhenh (model v5.1, training-data pipeline); keep the report, diagrams and notes tracked`.

### Task 3: Contract 1.2 phía Python (6 quality, dữ liệu cũ, migration)

**Files:**
- Modify: `DE/src/analysis_contract/models.py` (bỏ `_MAJOR_NATURAL_EXTENSIONS`, `SchemaVersion`, `chord_symbol`, `ChordLabelDTO`)
- Create: `DE/src/analysis_contract/legacy.py`
- Modify: `DE/src/analysis_contract/symbols.py`, `DE/src/ingestion/application/demo_audio.py:17-22`, `DE/src/ingestion/infrastructure/postgres.py` (`PgChartRepository.get`, `PgAnalysisCache.get`)
- Create: `DE/scripts/gen_symbols_golden.py`, `DE/migrations/versions/0004_six_chord_qualities.py`
- Regenerate: `contracts/fixtures/harmony/symbols_golden.json`, `contracts/openapi.json`, fixture có `"suspended"`
- Test: `DE/tests/unit/analysis_contract/test_legacy.py`, `test_symbols.py`, `test_models.py`, `DE/tests/unit/ingestion/test_demo.py:80`, `DE/tests/integration/test_migration_0004.py`

**Interfaces:**
- Consumes: `CHORD_SUFFIX`, `VALID_COMBOS`, `ChordQuality` (6), `RootNote.from_semitone` từ `src/shared/domain/value_objects.py` (bản `qkhenh`).
- Produces:
  - `chord_symbol(chord: ChordLabelDTO) -> str` = `root + CHORD_SUFFIX[(q, e)] + ("/" + bass)`
  - `ChordLabelDTO` ném `ValueError("not a real chord: …")` khi cặp ∉ `VALID_COMBOS`
  - `legacy.nearest_valid(quality: ChordQuality, extension: ChordExtension) -> tuple[ChordQuality, ChordExtension]`
  - `legacy.upgrade_event(raw: dict) -> dict` (một `ChordEvent` dạng JSON)
  - `legacy.upgrade_chart_row(raw: dict) -> dict` (`ai_events`, `overrides[].event`)
  - `legacy.upgrade_result(raw: dict) -> dict` (`chord_events`)

- [ ] **Step 1: Test hỏng trước** (`test_legacy.py`):
  ```python
  @pytest.mark.parametrize(("q", "e", "want"), [
      ("dominant", "none", ("dominant", "dom7")),
      ("dominant", "maj7", ("dominant", "dom7")),
      ("major", "min7", ("dominant", "dom7")),
      ("minor", "dom7", ("minor", "min7")),
      ("sus4", "add9", ("sus4", "none")),
      ("diminished", "nat9", ("diminished", "none")),
      ("major", "nat9", ("major", "nat9")),
  ])
  def test_nearest_valid(q, e, want): ...
  def test_upgrade_event_maps_suspended_and_recomputes_symbol():
      raw = {"event_id": "e0001", "start_ms": 0, "end_ms": 1000, "symbol": "Csus7",
             "chord": {"root": "C", "quality": "suspended", "extension": "dom7", "bass": None}}
      up = upgrade_event(raw)
      assert up["chord"]["quality"] == "sus4" and up["symbol"] == "C7sus4"
      ChordEvent.model_validate(up)
  def test_legacy_chart_row_loads():  # một chart có ai_events + overrides cũ ⇒ Chart.model_validate(upgrade_chart_row(row)) không lỗi
  ```
  `test_models.py`: `ChordLabelDTO(root=C, quality=major, extension=min7)` ⇒ `ValidationError`; `chord_symbol` của `(C, major, nat9)` = `"Cmaj9"`, `(C, dominant, nat9)` = `"C9"`, `(C, minor, maj7)` = `"Cm(maj7)"`, `(G, sus4, nat9)` = `"G9sus4"`, `(D, sus2, none)` = `"Dsus2"`.
- [ ] **Step 2:** `rtk uv run pytest tests/unit/analysis_contract -q` ⇒ FAIL (thiếu `legacy`, ký hiệu cũ).
- [ ] **Step 3:** Hiện thực `models.py` + `legacy.py` theo Interfaces và luật chuẩn hoá ở Global Constraints. `SchemaVersion = Literal["1.0", "1.1", "1.2"]`, `SCHEMA_VERSION = "1.2"`.
- [ ] **Step 4:** `symbols.py`: bảng hậu tố = `{CHORD_SUFFIX[k]: k for k in VALID_COMBOS}` cộng alias `"sus"` ⇒ `(sus4, none)` và `"sus7"` ⇒ `(sus4, dom7)` (parse ra ký hiệu chuẩn `Csus4`, `C7sus4`). Bỏ luật chọn "dominant cho `7…`" (bảng mới không trùng hậu tố).
- [ ] **Step 5:** `DE/scripts/gen_symbols_golden.py` ghi `symbols_golden.json` (cùng cấu trúc `{valid: [{text, chord, symbol}], invalid: [...]}`):
  - `valid`:
    - 12 gốc × 41 cặp (`text == symbol`)
    - 5 gốc giáng (`Db Eb Gb Ab Bb`) × 41 cặp (`text` viết giáng, `symbol` viết thăng)
    - alias `Csus`, `Csus7`, `Dbsus`
    - với mỗi gốc: 4 hợp âm đảo (`""`, `maj7`, `m7`, `7`, bass = gốc+4 và gốc+7)
  - `invalid`: giữ 26 mục cũ + `"Cmmaj7"`, `"C[major+min7]"`, `"Csus2add9"`, `"Cmaj7sus"`.

  Chạy `rtk uv run python scripts/gen_symbols_golden.py`.
- [ ] **Step 6:** `demo_audio.py`: `sus2: (0, 2, 7)`, `sus4: (0, 5, 7)`; sửa `test_demo.py:80` (`sus4` ⇒ `{0, 5, 7}`, thêm `sus2` ⇒ `{0, 2, 7}`).
- [ ] **Step 7:** `postgres.py`: `PgChartRepository.get` gọi `upgrade_chart_row` trên dict trước `Chart.model_validate`; `PgAnalysisCache.get` gọi `upgrade_result`.
- [ ] **Step 8:** Migration `0004` (revision `"0004"`, down `"0003"`, viết tay và đóng băng như `0003`): **chép cứng** `CHORD_SUFFIX` và luật chuẩn hoá vào file (không import `src`). Duyệt `app.charts` (`ai_events`, `overrides`) và `app.analyses` (`result`) bằng `sa.text`, chỉ `UPDATE` dòng có thay đổi. `downgrade()` không làm gì (docstring giải thích). Test integration `test_migration_0004.py` trên `chordsense_test`: chèn một chart có `"suspended"` + `"Csus7"`, chạy upgrade, đọc lại ⇒ `"sus4"`, `"C7sus4"`; chạy lần hai không đổi gì.
- [ ] **Step 9:** Sinh lại `contracts/openapi.json`: `rtk uv run python -m src.analysis_contract.export`. Fixture trong `contracts/fixtures/**` có `"suspended"` hoặc ký hiệu cũ ⇒ chạy chúng qua `upgrade_result`/`upgrade_event` và ghi lại.
- [ ] **Step 10:** `rtk uv run pytest -q` ⇒ xanh toàn bộ (gồm các test đã liệt kê ở Task 2 Step 6). `rtk uv run ruff check . && rtk uv run ruff format --check .` sạch. Áp migration lên DB dev: `rtk uv run alembic upgrade head`.
- [ ] **Step 11:** Commit `feat(contract)!: schema 1.2 with sus2/sus4 and real-chord-only labels; upgrade stored charts`.

### Task 4: Từ vựng hợp âm 1.2 phía web

**Files:**
- Create: `web/src/harmony/vocabulary.ts`, `web/src/harmony/vocabulary.test.ts`
- Modify: `web/src/harmony/symbol.ts`, `equivalents.ts`, `scales.ts`, `web/src/format/chord.ts`, `web/src/practice/EditChordModal.tsx`, `web/src/edit/localEdits.ts`
- Modify tests: `format/chord.test.ts`, `harmony/{roman,scales,symbol}.test.ts`, `practice/SmartGrid.test.tsx`, `practice/EditChordModal.test.tsx`, `edit/localEdits.test.ts` (tạo nếu chưa có)
- Regenerate: `web/src/api/generated/schema.d.ts` (`rtk npm run gen:api`)

**Interfaces:**
- Consumes: golden `contracts/fixtures/harmony/symbols_golden.json` (Task 3).
- Produces (`vocabulary.ts`):
  - `QUALITIES: readonly Quality[]` (6)
  - `EXTENSIONS: readonly Extension[]` (15)
  - `CHORD_SUFFIX: ReadonlyMap<string, string>` khoá `` `${quality}|${extension}` ``
  - `isValidCombo(q, e): boolean`
  - `validCombos(): [Quality, Extension][]`
  - `nearestValid(q: string, e: Extension): [Quality, Extension]`
  - `upgradeStoredEvent(raw: unknown): ChordEvent`

- [ ] **Step 1: Test hỏng trước** (`vocabulary.test.ts`):
  - `CHORD_SUFFIX` khớp mọi mục `valid` gốc `C` không bass của golden (`symbol.slice(1)`)
  - `validCombos().length === 41`
  - `nearestValid` cùng bảng tham số như `test_legacy.py`
  - `upgradeStoredEvent({…quality: 'suspended', extension: 'dom7', symbol: 'Csus7'})` ⇒ `quality 'sus4'`, `symbol 'C7sus4'`

  `localEdits.test.ts`: `local edits with legacy chords load`, bản lưu có `suspended` đọc ra `sus4`.
- [ ] **Step 2:** `cd web && rtk npm run gen:api && rtk npx vitest run src/harmony src/edit` ⇒ FAIL.
- [ ] **Step 3:** Hiện thực `vocabulary.ts`. `symbol.ts` lấy bảng hậu tố từ `CHORD_SUFFIX` + alias `sus`, `sus7` như Python. `equivalents.ts` và `EditChordModal.tsx` chỉ duyệt `validCombos()`; bảng chọn extension lọc theo quality đang chọn. `scales.ts`: `sus2` (`[0, 2, 7]`) và `sus4` (thay `suspended`). `format/chord.ts`: hiển thị theo `symbol`. `localEdits.ts`: mỗi event đọc từ store đi qua `upgradeStoredEvent`.
- [ ] **Step 4:** Sửa test cũ dùng `'suspended'` (`G9sus4` ⇒ `sus4`+`nat9`, `Dsus2` ⇒ `sus2`+`none`). `rtk npx vitest run` ⇒ xanh toàn bộ; `rtk npm run lint` 0 cảnh báo; `rtk npm run build` xanh.
- [ ] **Step 5:** Commit `feat(web)!: chord vocabulary 1.2 (sus2/sus4, real chords only) and upgrade local edits`.

### Task 5: Chạy service model

**Files:**
- Create: `AI/requirements-serve.txt`, `scripts/run-ai-service.ps1`, `contracts/fixtures/ai/predict_ii_v_i_c.json`, `contracts/fixtures/ai/README.md`

**Interfaces:**
- Produces: service `http://127.0.0.1:8001` với `GET /health`, `POST /predict` (multipart `file`; query `separate=false`, `include_silence=false`); fixture JSON đúng hình dạng trả về của `/predict` cho Task 7.

- [ ] **Step 1:** `AI/requirements-serve.txt`: `numpy`, `scipy`, `librosa`, `soundfile`, `onnxruntime`, `torch`, `torchaudio`, `fastapi`, `uvicorn[standard]`, `python-multipart`. Dòng đầu có comment cách cài torch CPU (`--index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match`).
- [ ] **Step 2:** `scripts/run-ai-service.ps1`:
  1. Tạo `AI/.venv` nếu chưa có (`uv venv --python 3.11`) và cài `requirements-serve.txt`.
  2. Đặt `SERVE_PORT=8001`, `SERVE_USE_DEMUCS=0`, `SERVE_MODEL_PATH=<repo>/model/model_v5_1_fullsong_p3.onnx`.
  3. Chạy `python -m src.serve --no-demucs-preload` từ `AI/`.
  4. Báo lỗi rõ nếu thiếu file model.
- [ ] **Step 3:** Chạy script (nền). Kiểm tra `curl http://127.0.0.1:8001/health` ⇒ `"arch_version": 5`.
- [ ] **Step 4:** Ghi fixture: `curl -F file=@DE/data/demo/demo-ii_v_i_c.wav "http://127.0.0.1:8001/predict?separate=false" > contracts/fixtures/ai/predict_ii_v_i_c.json`. Kỳ vọng `chords` ra `Dm7`, `G7`, `Cmaj7`. README ghi lệnh sinh, ngày, model.
- [ ] **Step 5:** Commit `chore(ai): serve the v5.1 model on port 8001 (CPU, no Demucs) and record a /predict sample`.

### Task 6: Chuyển đầu ra model thành sự kiện hợp âm và giọng

**Files:**
- Create: `DE/src/ingestion/infrastructure/ai_chords.py`, `DE/src/ingestion/infrastructure/key_estimate.py`
- Test: `DE/tests/unit/ingestion/test_ai_chords.py`, `DE/tests/unit/ingestion/test_key_estimate.py`

**Interfaces:**
- Consumes: `legacy.nearest_valid` (Task 3); `chord_pitch_classes(label) -> set[int]` trong `DE/src/ingestion/application/demo_audio.py`; fixture `contracts/fixtures/ai/predict_ii_v_i_c.json` (Task 5).
- Produces:
  ```python
  @dataclass(frozen=True)
  class AiSegment:
      start_ms: int; end_ms: int; root_id: int; quality_id: int; ext_id: int; bass_id: int; confidence: float
  def parse_predict(payload: dict) -> list[AiSegment]           # bỏ đoạn silent / root_id < 0
  def to_label(seg: AiSegment) -> ChordLabelDTO                  # nearest_valid; bass 12 hoặc == root ⇒ None
  def snap_to_beats(segs: list[AiSegment], beats_ms: Sequence[int]) -> list[AiSegment]
  def to_events(segs: list[AiSegment], duration_ms: int) -> tuple[ChordEvent, ...]
  def estimate_key(events: Sequence[ChordEvent]) -> KeyEstimate  # key_estimate.py
  ```

- [ ] **Step 1: Test hỏng trước:**
  - `parse_predict(fixture)` ⇒ 3 đoạn.
  - `[e.symbol for e in to_events(...)] == ["Dm7", "G7", "Cmaj7"]`; `event_id` = `e0001…`; `confidence.root == confidence.quality == confidence.extension`.
  - `to_label` với `(0, 0, 4, 12)` (major+min7) ⇒ `C7`; với `bass_id == root_id` ⇒ `bass is None`; với `quality_id = 2, ext_id = 0` ⇒ `dom7`.
  - `snap_to_beats` với beats `[0, 500, 1000, 1500]`:
    - ranh giới 1110 ⇒ 1000 (lệch 110 ≤ 125 = ¼ phách)
    - ranh giới 1300 ⇒ giữ nguyên
    - đoạn 980–1020 ⇒ bị gộp vào bên cạnh có độ tin cao hơn
    - beats rỗng ⇒ không đổi
  - `to_events` không bao giờ có `end_ms <= start_ms`, cắt `end_ms` về `duration_ms`, gộp hai đoạn liền nhau cùng nhãn.
  - `estimate_key`:
    - `Dm7 G7 Cmaj7` (mỗi cái 2 s) ⇒ C major
    - `Am Dm E7 Am` ⇒ A minor
    - rỗng ⇒ C major, `confidence == 0`
- [ ] **Step 2:** `rtk uv run pytest tests/unit/ingestion/test_ai_chords.py tests/unit/ingestion/test_key_estimate.py -q` ⇒ FAIL.
- [ ] **Step 3:** Hiện thực.
  - Ngưỡng bám = ¼ khoảng phách cục bộ, gộp đoạn < ½ phách.
  - `estimate_key`: chroma = tổng pitch class của từng hợp âm × thời lượng × độ tin (độ tin `None` ⇒ 1); tương quan Pearson với 24 profile Krumhansl–Kessler (giá trị như `_KK_MAJOR`/`_KK_MINOR` trong `AI/src/serve.py`); `confidence = clip((r1 − r2) / max(r1, 1e-9), 0, 1)`.
- [ ] **Step 4:** Chạy lại ⇒ PASS; ruff sạch.
- [ ] **Step 5:** Commit `feat(ingestion): turn model segments into beat-snapped chord events and a key estimate`.

### Task 7: `HttpAnalysisEngine`, chọn engine, hạn job

**Files:**
- Create: `DE/src/ingestion/infrastructure/ai_engine.py`, `DE/tests/unit/ingestion/test_ai_engine.py`
- Modify: `DE/src/ingestion/settings.py`, `DE/src/api/wiring.py` (`build_ingestion`), `DE/src/api/app.py` (log kiểm tra `/health` lúc khởi động), `DE/tests/contract/test_analysis_engine_contract.py` (`ENGINES`), `DE/tests/support/ingestion.py:134` (nếu test cần), `web/playwright.config.ts` (`env` cho webServer API)

**Interfaces:**
- Consumes: Task 6 functions; `RhythmAnalyzer` (`.analyze(path) -> RhythmAnalysis`, `.version`) và `legacy_beat_grid`, `read_duration_ms`, `build_analyzers` từ `src/rhythm/analyzer.py`.
- Produces:
  ```python
  class HttpAnalysisEngine:  # hiện thực AnalysisEngine
      model_version: str  # f"chordsense-{model_name}+{rhythm.version}" hoặc "+no-rhythm"
      def __init__(self, client: httpx.AsyncClient, *, model_name: str, timeout_s: float,
                   rhythm_analyzer: RhythmAnalyzer | None,
                   duration_reader: Callable[[str], int],
                   audio_reader: Callable[[str], bytes] = lambda p: Path(p).read_bytes()) -> None
      async def analyze(self, request: AnalysisRequest, on_progress: ProgressCallback) -> AnalysisResult
  ```
  `IngestSettings`: thêm `engine: Literal["ai", "mock"] = "ai"`, `media_resolver: Literal["real", "fake"] = "real"`, `ai_service_url`, `ai_timeout_s`, `ai_model_name`; đổi `job_timeout_s` = 540, `job_deadline_s` = 600 (Global Constraints).

- [ ] **Step 1: Test hỏng trước** (`test_ai_engine.py`, dùng `httpx.MockTransport` trả fixture Task 5, rhythm giả trả một `RhythmAnalysis` từ `contracts/fixtures/rhythm/`):
  - `test_result_has_model_chords_rhythm_and_key`: ký hiệu `["Dm7", "G7", "Cmaj7"]`, `metadata.key` C major, `metadata.rhythm` là của rhythm giả, `metadata.model_version.startswith("chordsense-v5.1-fullsong-p3+")`, `metadata.sections == ()`.
  - `test_progress_goes_beat_tracking_then_recognizing`.
  - `test_request_sends_separate_false_and_include_silence_false`.
  - `test_connect_error_is_retryable_ai_failure`, `test_timeout_is_retryable_ai_failure`, `test_http_500_is_retryable_ai_failure`, `test_http_422_is_not_retryable`.
  - `test_no_chords_gives_an_empty_chart_with_neutral_key`.
  - `test_two_analyses_never_overlap_at_the_service`: transport ghi số request đang mở, đỉnh = 1.
  - `test_without_rhythm_uses_default_grid_and_no_snapping`.

  Contract test: thêm `"http": lambda: HttpAnalysisEngine(...)` với transport trả 500 khi tên file upload chứa `fail-ai`, `audio_reader` trả bytes giả, `duration_reader` trả 9000.
- [ ] **Step 2:** `rtk uv run pytest tests/unit/ingestion/test_ai_engine.py tests/contract -q` ⇒ FAIL.
- [ ] **Step 3:** Hiện thực.
  - Rhythm chạy bằng `asyncio.to_thread`; báo tiến độ `BEAT_TRACKING` 0.35 rồi `RECOGNIZING` 0.6.
  - `asyncio.Semaphore(1)` trên instance; `asyncio.timeout(timeout_s)` bắt đầu **sau** khi lấy được semaphore.
  - `POST {base}/predict?separate=false&include_silence=false`, multipart `file=(Path(audio_path).name, bytes, "audio/wav")`.
  - Lỗi ⇒ `AnalysisError(ErrorCode.AI_FAILURE, …, retryable=…)` theo spec §5.3.
  - Nhịp `unknown` hoặc không có analyzer ⇒ `BeatGrid(tempo_bpm=120, tempo_confidence=0, 4/4, beats_per_bar=4, first_beat_offset_ms=0)`, không bám phách.
  - `pipeline_version = "ai-http-1"`.
- [ ] **Step 4:** `wiring.build_ingestion`:
  - `engine == "ai"` ⇒ `httpx.AsyncClient(base_url=settings.ai_service_url)` + `HttpAnalysisEngine` (rhythm từ `build_analyzers()`, `warm_up` thread như cũ).
  - `"mock"` ⇒ `_mock_engine` như cũ.
  - `PgAnalysisCache(model_version=engine.model_version)`.

  `app.py` lifespan: khi `engine == "ai"`, `GET /health` (timeout 2 s); lỗi chỉ `log.warning("ai_service_unreachable", url=…)`.
- [ ] **Step 5:** `web/playwright.config.ts`: webServer của API thêm `env: { INGEST_ENGINE: process.env.E2E_REAL_AI ? 'ai' : 'mock', INGEST_MEDIA_RESOLVER: process.env.E2E_REAL_AI ? 'real' : 'fake' }` (giữ biến môi trường hiện có của process).
- [ ] **Step 6:** Web: thông điệp khi job lỗi `ai_failure` là chuỗi i18n `vi`: "Bộ nhận diện hợp âm chưa sẵn sàng, thử lại sau." / `en`: "The chord recognizer is not ready, try again later." (thêm vào `web/src/i18n/messages.ts` nếu chưa có chuỗi tương đương; test trong `web/src/analyze/JobTracker.test.tsx`).
- [ ] **Step 7:** `rtk uv run pytest -q` xanh; ruff sạch. `cd web && E2E_BACKEND=1 rtk npx playwright test --project=chromium` xanh như trước (mock).
- [ ] **Step 8:** Commit `feat(ingestion): analyse with the real model service (HttpAnalysisEngine); job limits 540/600 s`.

### Task 8: Danh sách demo không còn fixture

**Files:**
- Modify: `DE/src/ingestion/application/demo.py`, `DE/src/ingestion/application/submission.py` (`submit_demo`), `DE/src/api/routers/demo.py`, `DE/src/api/schemas.py:95-101`, `DE/src/api/wiring.py` (khởi tạo `DemoCatalog`)
- Modify: `web/src/analyze/DemoTracks.tsx:54`, `DemoTracks.test.tsx`, `flow.test.tsx`
- Regenerate: `contracts/openapi.json`, `web/src/api/generated/schema.d.ts`
- Test: `DE/tests/unit/ingestion/test_demo.py`, `DE/tests/unit/api/test_demo_tracks.py` (tạo nếu chưa có)

**Interfaces:**
- Produces:
  - `DemoCatalog(audio_dir: Path, duration_reader: Callable[[str], int])`
  - `DemoCatalog.fingerprint(demo_id) -> str`: cùng hàm fingerprint mà `submit_file` dùng cho byte upload.
  - `DemoTrack.tempo_bpm: float | None`, `DemoTrack.key: str | None`
  - `DemoTrackOut` cũng có `tempo_bpm: float | None`, `key: str | None`
  - Bỏ `DemoCatalog.result()`.

- [ ] **Step 1: Test hỏng trước:**
  - `GET /demo-tracks` khi cache rỗng ⇒ `tempo_bpm is None and key is None`, `duration_ms` đọc từ WAV (demo `ii_v_i_c` ⇒ 9000 ± 50).
  - Sau khi cache có kết quả cho fingerprint của demo ⇒ trả tempo/giọng từ kết quả đó.
  - `submit_demo` đặt `job.fingerprint = catalog.fingerprint(id)`.

  Web: `DemoTracks` ẩn dòng `key · BPM` khi một trong hai là `null`.
- [ ] **Step 2:** Chạy ⇒ FAIL.
- [ ] **Step 3:** Hiện thực.
  - Route `demo_tracks` tra `cache.fingerprint_to_hash(catalog.fingerprint(id))` ⇒ `cache.get(hash)` ⇒ `beat_grid.tempo_bpm`, `f"{tonic} {mode}"`.
  - `DemoCatalog` tính fingerprint một lần lúc khởi tạo.
- [ ] **Step 4:** Sinh lại openapi + `gen:api`. `rtk uv run pytest -q`, `rtk npx vitest run`, lint, build ⇒ xanh.
- [ ] **Step 5:** Commit `feat(demo): demo list reads duration from audio and tempo/key from the real analysis`.

### Task 9: Tải audio thật từ link

**Files:**
- Modify: `DE/src/ingestion/infrastructure/media.py` (thêm `YtDlpPort`, `YtDlpClient`, `RealMediaResolver`; giữ `FakeMediaResolver`), `DE/src/api/wiring.py`, `DE/pyproject.toml` (thêm `yt-dlp-ejs` vào extra đang chứa `yt-dlp`; marker `network`), `DE/uv.lock`
- Test: `DE/tests/unit/ingestion/test_media_real.py`, `DE/tests/integration/test_media_network.py`

**Interfaces:**
- Consumes: `SafeFetcher.fetch(url, dest) -> Path`; `playback_for_url`; `safe_title`, `safe_stem`; `IngestionError(ErrorCode.X, msg)`.
- Produces:
  ```python
  class YtDlpPort(Protocol):
      def probe(self, url: str) -> dict: ...                         # extract_info(download=False)
      def download(self, url: str, dest_dir: Path) -> Path: ...      # trả file audio đã tải
  class YtDlpClient:  # YtDlpPort thật
      def __init__(self, *, max_bytes: int) -> None
  class RealMediaResolver:  # MediaResolverPort
      def __init__(self, fetcher: SafeFetcher, *, max_duration_ms: int, ytdlp: YtDlpPort) -> None
      async def resolve(self, url: str, dest_dir: Path) -> ResolvedMedia
  ```

- [ ] **Step 1: Test hỏng trước** (yt-dlp giả, fetcher giả):
  - YouTube link ⇒ gọi `probe` rồi `download`; `ResolvedMedia.title == info["title"]`, `artist == info["uploader"]`, `playback.kind == "youtube"`.
  - `duration` 601 s ⇒ `DURATION_TOO_LONG`, **không** gọi `download`.
  - playlist (`"entries"` hoặc `_type == "playlist"`), `is_live`, thiếu `duration` ⇒ `URL_UNRESOLVABLE`.
  - `download` ném `yt_dlp.utils.DownloadError("Sign in to confirm you're not a bot")` ⇒ `URL_UNRESOLVABLE`, message chứa `"verification"`.
  - Host `example.com/song.mp3` ⇒ gọi `fetcher.fetch`, **không** gọi `probe`; `playback.kind == "direct"`.
  - SoundCloud link ⇒ đi yt-dlp, `playback.kind == "soundcloud"`.
- [ ] **Step 2:** Chạy ⇒ FAIL.
- [ ] **Step 3:** Hiện thực.
  - Mọi lệnh yt-dlp chạy bằng `asyncio.to_thread`.
  - Tuỳ chọn `YoutubeDL`: `format="bestaudio/best"`, `noplaylist=True`, `quiet=True`, `no_warnings=True`, `retries=5`, `fragment_retries=5`, `extractor_retries=3`, `socket_timeout=30`, `max_filesize=max_bytes`, `outtmpl=str(dest_dir / "%(id)s.%(ext)s")`, `cookiefile` từ env `YTDLP_COOKIES` nếu file tồn tại.
  - Không postprocess: `Normalizer` (ffmpeg) đã chuyển sang WAV.
  - Message lỗi tiếng Anh ngắn: `"YouTube asked for verification; try again later or upload the file"`, `"the video is too long"`, `"playlists and live streams are not supported"`.
  - Trích phần lấy tiêu đề từ URL của `FakeMediaResolver` thành `_title_from_url(url)` dùng chung.
- [ ] **Step 4:** `wiring`:
  - `media_resolver == "real"` ⇒ `RealMediaResolver(SafeFetcher(max_bytes=settings.max_upload_bytes), max_duration_ms=settings.max_duration_ms, ytdlp=YtDlpClient(max_bytes=settings.max_upload_bytes))`.
  - `"fake"` ⇒ `FakeMediaResolver(None)`.
- [ ] **Step 5:** `test_media_network.py` (marker `network`, skip trừ khi `RUN_NETWORK_TESTS=1`): tải một video YouTube công khai ngắn (< 60 s) và một track SoundCloud công khai, kiểm tra file > 0 byte. **Hỏi owner cài deno** (`winget install DenoLand.Deno`) trước khi chạy; ghi kết quả (đạt/không) vào báo cáo task.
- [ ] **Step 6:** `rtk uv sync --extra <extra có yt-dlp> …` (giữ các extra đang dùng); `rtk uv run pytest -q`, ruff sạch.
- [ ] **Step 7:** Commit `feat(ingestion): download link audio for real (yt-dlp for YouTube/SoundCloud, SafeFetcher for direct links)`.

### Task 10: Chạy thật đầu-cuối, đo, cập nhật tài liệu

**Files:**
- Create: `DE/tests/integration/test_ai_live.py`, `web/e2e/real-ai.spec.ts`
- Modify: `.agents/context/context.md`, `.agents/memory/memory.md`

- [ ] **Step 1:** `test_ai_live.py` (marker `ai_live`, skip khi `GET {INGEST_AI_SERVICE_URL}/health` lỗi): `HttpAnalysisEngine` thật + `RhythmAnalyzer` thật trên `DE/data/demo/demo-ii_v_i_c.wav` ⇒ ký hiệu `["Dm7", "G7", "Cmaj7"]`.
- [ ] **Step 2:** `real-ai.spec.ts` (`test.skip(!process.env.E2E_REAL_AI)`): đăng ký ⇒ upload `demo-ii_v_i_c.wav` ⇒ chờ job xong (timeout 180 s) ⇒ lưới hiện `Dm7`, `G7`, `Cmaj7`.
- [ ] **Step 3:** Chạy service (Task 5), rồi `E2E_BACKEND=1 E2E_REAL_AI=1 rtk npx playwright test e2e/real-ai.spec.ts --project=chromium` ⇒ PASS. Chạy tay qua UI:
  - upload "Phép Màu" (`DE/data/audio/94d6a2b7…wav`) ⇒ ghi thời gian job, số hợp âm, BPM, giọng
  - một link YouTube công khai ⇒ ghi thời gian tải + phân tích
- [ ] **Step 4:** Bộ e2e cũ (mock): `E2E_BACKEND=1 rtk npx playwright test` ⇒ xanh.
- [ ] **Step 5:** Cập nhật `context.md`:
  - giai đoạn, bảng milestone (M5 5.1–5.3 xong), endpoint
  - "Chạy thử tay" có `scripts/run-ai-service.ps1`, deno, biến `INGEST_*`
  - rủi ro: hai người cùng lúc, YouTube chặn, UC1 EF1 90 s không đạt

  Thêm `memory.md` các mục `DECISION` (merge, contract 1.2, cách A, hạn job) và `NFR` (số đo Task 10 Step 3).
- [ ] **Step 6:** Commit `docs: status after wiring the real model and link downloads`.
