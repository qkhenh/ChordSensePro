# Ghép model AI thật + tải audio thật từ link — Thiết kế

> Ngày: 2026-11-24 · Branch: `tienkee` (nhận merge từ `origin/qkhenh` @ `d59ad3c`) · Trạng thái: chờ owner duyệt
> Thay cho M5 trong `.agents/context/implementation-plan.md` §3 ở các phần 5.1 (contract với AI), 5.2 (adapter engine), 5.3 (yt-dlp thật). Các phần khác của M5 giữ nguyên.

## 1. Ý định và lý do

Dự án có hai thành viên. Owner (nhánh `tienkee`) làm web và backend (API, job, nhịp). Bạn của owner (nhánh `qkhenh`) làm model nhận diện hợp âm (`AI/`) và pipeline tạo dữ liệu huấn luyện (`DE/` phần crawl/label/export). Tới giờ web vẫn lấy hợp âm từ **fixture**: `MockAnalysisEngine` chọn 1 trong 7 bản kết quả mẫu theo `hash % 7`. Link YouTube/SoundCloud cũng là giả: `FakeMediaResolver` không tải gì, chỉ tạo một âm thử.

Owner muốn **gộp phần việc của hai người**: web chạy bằng model thật và audio thật, **không còn mock data hay mock API trong ứng dụng**.

Thành công nghĩa là:
- Upload một bài thật ⇒ chart có hợp âm **do model v5.1 nhận diện** và nhịp/ô do Beat This! đo, xong trong hạn job.
- Dán link YouTube/SoundCloud ⇒ server **tải audio thật**, phân tích như trên, phát bằng trình phát nhúng, hợp âm chạy khớp.
- Bài demo cũng được phân tích bằng model thật.
- Mã của cả hai người nằm chung một nhánh, test của cả hai vẫn chạy.

## 2. Mục tiêu / Không làm / Tuyệt đối tránh

**Mục tiêu**
- G1. Merge `origin/qkhenh` vào `tienkee`; giữ được cả hai phần việc.
- G2. Hợp âm trong ứng dụng đến từ model v5.1 qua service riêng (`AI/src/serve.py`).
- G3. Link YouTube/SoundCloud/link trực tiếp được tải audio thật để phân tích.
- G4. Contract hợp âm theo taxonomy 6 quality của bạn owner (`sus2`, `sus4` thay cho `suspended`), chart cũ vẫn mở được.

**Không làm**
- Không huấn luyện lại hay chỉnh model; không tinh chỉnh tham số trong `serve.py`.
- Không tối ưu GPU/Demucs (chỉ để ngỏ bằng biến môi trường, xem §5.2).
- Không làm Task 21 (phần bài chạy nền), không virtualize lưới, không giải quyết licence (đã hoãn).
- Không đóng gói Docker/triển khai; chạy trên máy dev Windows.
- Không phát audio YouTube/SoundCloud từ server (vẫn dùng trình phát nhúng; dải sóng âm vẫn 404 cho các bài này).

**Tuyệt đối tránh**
- **Lặng lẽ quay về fixture** khi model lỗi. Lỗi thì job báo `ai_failure` và hoàn lượt.
- **Sửa code của bạn owner trong `AI/src/`.** Chỉ được thêm file mới cạnh nó (ví dụ `AI/requirements-serve.txt`). Lỗi trong code model thì ghi lại để báo, không vá.
- **Commit file model** (`model/*.onnx`, 1.2 GB) hay audio.
- Làm hỏng chart đã lưu của người dùng (đặc biệt chart có hợp âm `suspended` và chỉnh sửa Free trong IndexedDB).

## 3. Hiện trạng (đã đo 2026-11-24)

- `origin/qkhenh` đi trước điểm chung 38 commit, `tienkee` đi trước 125 commit (cộng thêm 3 slice nhịp/metronome **chưa commit** trong working tree, xem `.agents/context/context.md`).
- File cả hai nhánh cùng sửa: `.gitignore`, `DE/.gitignore`, `DE/pyproject.toml` (qkhenh **xoá**), `DE/uv.lock` (qkhenh **xoá**), `latex_last_project/{citations.bib,main.bcf,main.tex,use_case_specifications.md}`.
- File qkhenh sửa mà contract của web import: **`DE/src/shared/domain/value_objects.py`**. Thay `ChordQuality.sus = "suspended"` bằng `sus2`, `sus4`; thêm `CHORD_SUFFIX`, `VALID_COMBOS`, `valid_combo_mask()`; `ChordLabel.display_name` theo `CHORD_SUFFIX` (sửa luôn lỗi `Cmaj9` hiện giống `C9`). Git sẽ tự nhận bản của qkhenh vì `tienkee` không sửa file này ⇒ **merge xong là contract đổi ngay**.
- Model owner tải về: `model/model_v5_1_fullsong_p3.onnx` (1.2 GB), `model_v5_1_fullsong_p3_decoder.onnx` (17 MB), `.meta.json` (`arch_version 5`, `bass_first`, `sample_rate 24000`). Thư mục `model/` chưa được gitignore.
- Chạy thử (CPU, onnxruntime 1.32, **không Demucs**, `infer_audio` của `serve.py`): nạp 2.5 s; demo ii–V–I 9 s ⇒ 3.6 s, ra `Dm7 G7 Cmaj7` đúng; demo Autumn Leaves 19 s ⇒ 5.7 s, đúng vòng (sót `maj7` ở Bb, `Adim7` thay `Am7b5`); "Phép Màu" 267 s ⇒ **111 s**, 130 đoạn.
- Đầu ra `POST /predict`: `{duration_ms, segments, elapsed_ms, chords: [{start_ms, end_ms, root_id, quality_id, ext_id, bass_id, chord, confidence, silent}]}`. Thứ tự id trùng thứ tự enum: `quality_id` 0–5 = major, minor, dominant, dim, sus2, sus4; `ext_id` 0–14 = `ChordExtension` theo thứ tự khai báo; `bass_id` 12 = không có bass. Mặc định bỏ đoạn `N` (im lặng/độ tin < 0.30) ⇒ có khoảng trống giữa các đoạn (contract cho phép).
- `serve.py` mặc định cổng 8000 (trùng API), mặc định bật Demucs `htdemucs_ft`, `crf.py` import `torch`.
- Máy dev: GTX 1650 Ti 4 GB; `DE/.venv` có torch 2.15 **CPU**; có ffmpeg 8.0.1; **không có deno** (yt-dlp mới cần deno + `yt-dlp-ejs` để lấy định dạng YouTube, theo ghi chú trong `_ytdlp.py` của qkhenh).
- `DE/pyproject.toml` đã có `yt-dlp` và `httpx`. Có sẵn `SafeFetcher` (chặn SSRF) nhưng `wiring.py` chưa dùng; mọi link đi qua `FakeMediaResolver`.
- Hạn job hiện tại `job_deadline_s = 300`, thời lượng tối đa `max_duration_ms = 600_000`.

## 4. Các cách đã cân nhắc

| Cách | Mô tả | Được | Mất |
| :-- | :-- | :-- | :-- |
| **A. Service riêng (đã chọn)** | Chạy nguyên `AI/src/serve.py` thành tiến trình riêng (cổng 8001, venv riêng); backend gọi `POST /predict` qua adapter `HttpAnalysisEngine` | Không sửa code bạn owner, họ thay model/serve độc lập; không vướng xung đột torch giữa các extra; GPU/Demucs bật bằng biến môi trường | Thêm một tiến trình phải chạy; gửi WAV qua HTTP nội bộ |
| B. Chạy trong backend | Thêm extra onnxruntime vào `DE`, import/chép `ONNXPredictor` + `infer_audio` | Một tiến trình | Phải đồng bộ mỗi lần `serve.py` đổi; dùng chung torch CPU với Beat This!, khó bật GPU |

Owner chọn **A** (2026-11-24). Trước đó owner cũng chốt: **làm luôn phần tải audio thật từ link** trong đợt này.

## 5. Thiết kế

### 5.1 Merge hai nhánh

1. Trên `tienkee`: dọn 4 lỗi ruff, 4 file format, 2 cảnh báo lint web của 3 slice nhịp/metronome, chạy lại test, **commit tách theo slice** (bộ giải mã / Task 7-8-10 / metronome).
2. `git merge origin/qkhenh` (merge commit, không rebase: giữ lịch sử của cả hai người).
3. Giải xung đột:
   - `.gitignore`, `DE/.gitignore`: lấy hợp của cả hai, **trừ** các dòng nêu ở mục kế tiếp. Thêm `/model/` và `AI/.venv/` vào `.gitignore` gốc.
   - `DE/pyproject.toml`, `DE/uv.lock`: **giữ bản của `tienkee`** (web chạy bằng `uv`). Các file `DE/requirements*.txt`, `DE/pytest.ini` của qkhenh giữ nguyên cho pipeline huấn luyện.
   - **Ngoài `DE/` và `AI/` giữ nguyên bản của `tienkee`** (owner chốt 2026-11-24). `qkhenh` đã xoá khỏi git và thêm vào `.gitignore`: `latex_last_project/` (báo cáo), `markdown/learn/`, `*.pdf`, `*.zip`. Họ cũng xoá `diagrams/`, `build_diagram/diagrams/`, `markdown/images/`. Merge phải **giữ các file này được track và giữ nguyên trên ổ đĩa**, kể cả các chỉnh sửa của owner trong `main.tex`, `citations.bib`, `use_case_specifications.md`. **Không nhận** các dòng `.gitignore` bỏ qua `latex_last_project/`, `markdown/learn/`, `*.pdf`, `*.zip`. Cách làm: `git merge --no-commit`, rồi `git checkout tienkee-pre-merge -- <các đường dẫn đó>` (hoặc `git restore --source=HEAD --staged --worktree`), rồi kiểm tra `git status` không còn file nào ngoài `DE/`, `AI/` bị xoá.
   - **Trong `DE/` và `AI/` nhận thay đổi của `qkhenh`**, kể cả các file họ xoá ở `DE/scripts/` và `DE/markdown/`, `DE/main.py`, `DE/test_api.py` (phần pipeline huấn luyện của họ), trừ `DE/pyproject.toml` và `DE/uv.lock` (giữ bản `tienkee`).
4. Sau merge, `DE` pytest phải xanh. Test mới của qkhenh (`DE/tests/unit/data_processing/...`) chạy được trong venv `uv` thì giữ chạy. Nếu thiếu thư viện riêng của pipeline (mongo, airflow…), thêm extra `pipeline` vào `pyproject.toml` hoặc để pytest bỏ qua khi thiếu thư viện (`importorskip`). **Không xoá test của họ.** Mã pipeline của qkhenh không theo ruff của web thì thêm vào `extend-exclude` như mã cũ.
5. `DE/pytest.ini` của qkhenh không được đè cấu hình pytest trong `pyproject.toml` (pytest ưu tiên `pytest.ini` nếu có). Nếu có xung đột thì gộp các mục của họ vào `pyproject.toml` và để lại lý do trong commit.

### 5.2 Service model (`AI/`)

- Môi trường: `AI/` không có `pyproject`, nên dùng venv riêng `AI/.venv` (gitignore) cài từ file mới **`AI/requirements-serve.txt`**: `numpy scipy librosa soundfile onnxruntime torch torchaudio fastapi uvicorn python-multipart`. torch lấy từ index CPU. Phần huấn luyện (`transformers`, `peft`, `demucs`…) không cần cho serve.
- Lệnh chạy (ghi vào tài liệu chạy thử ở `context.md`), từ `AI/`:
  `SERVE_PORT=8001 SERVE_USE_DEMUCS=0 SERVE_MODEL_PATH=../model/model_v5_1_fullsong_p3.onnx .venv/Scripts/python -m src.serve --no-demucs-preload`
  Thêm script `scripts/run-ai-service.ps1` ở gốc repo để owner chạy một lệnh.
- Mặc định **CPU, tắt Demucs** (đo: 111 s cho bài 4.5 phút). GPU (`onnxruntime-gpu` + torch CUDA) và Demucs là tuỳ chọn qua biến môi trường của `serve.py`. Lần này không đo, không bắt buộc.
- `GET /health` trả `model`, `arch_version`. Backend dùng nó để kiểm tra lúc khởi động (chỉ log cảnh báo nếu chưa lên, không chặn API khởi động).

### 5.3 Adapter `HttpAnalysisEngine` (`DE/src/ingestion/infrastructure/ai_engine.py`)

Hiện thực port `AnalysisEngine`. Với mỗi `AnalysisRequest` (WAV 44.1 kHz mono đã chuẩn hoá):

1. Báo tiến độ `beat_tracking`, chạy `RhythmAnalyzer.analyze` (Beat This! + `decode_rhythm`, có sẵn từ Task 7) trong thread. Lấy `rhythm` và `beat_grid = legacy_beat_grid(rhythm)`. Nếu nhịp `unknown`, dùng lưới mặc định 4/4 120 BPM độ tin 0 (cách `legacy_beat_grid` đang làm).
2. Báo `recognizing`, gửi WAV tới `POST {AI_SERVICE_URL}/predict?separate=false&include_silence=false` bằng `httpx.AsyncClient`, timeout `ai_timeout_s`.
3. Chuyển từng đoạn thành `ChordEvent`:
   - `root = RootNote.from_semitone(root_id)`, `quality = list(ChordQuality)[quality_id]`, `extension = list(ChordExtension)[ext_id]`, `bass = None` nếu `bass_id == 12`, ngược lại `RootNote.from_semitone(bass_id)` (bỏ bass nếu trùng root).
   - Cặp (quality, extension) **không nằm trong `VALID_COMBOS`** ⇒ đưa về cặp hợp lệ gần nhất bằng **cùng một hàm chuẩn hoá** dùng cho dữ liệu cũ (§5.4): dominant ⇒ `dom7`; major+min7 ⇒ dominant+dom7; minor+dom7 ⇒ minor+min7; các cặp khác ⇒ extension `none` (dim ⇒ `none`). Có log. Không để ký hiệu kiểu `C[major+min7]` lọt ra giao diện. (Máy dev không có `classes.json` nên `serve.py` chạy không có mặt nạ cặp hợp lệ ⇒ cặp sai sẽ gặp thường xuyên.)
   - **Một request tới model mỗi lúc:** `serve.py` chạy suy luận ngay trong handler async với 1 worker, nên xử lý tuần tự. Adapter giữ một `asyncio.Semaphore(1)`; `ai_timeout_s` chỉ tính từ khi request thực sự được gửi. Job đứng chờ vẫn bị hạn job 600 s giới hạn (chấp nhận cho môi trường dev, ghi vào rủi ro).
   - `confidence = {root: c, quality: c, extension: c}` với `c` là độ tin chung của model (model chưa trả độ tin từng phần).
   - `symbol` dựng bằng hàm ký hiệu của contract (không lấy chữ `chord` của model, để cách viết thăng/giáng do speller của web quyết như hiện nay).
   - **Bám phách**: đầu/cuối đoạn cách phách gần nhất trong `rhythm.beats_ms` không quá 1/4 khoảng phách thì kéo về phách đó. Đoạn còn ngắn hơn nửa phách sau khi bám thì gộp vào đoạn bên cạnh có độ tin cao hơn. Nếu nhịp `unknown` thì không bám. Ngưỡng là quyết định của builder, miễn có test.
   - `event_id` đánh `e0001…` theo thứ tự; cắt `end_ms` về `duration_ms`.
4. **Giọng** (`KeyEstimate`): tính trong `DE` từ hợp âm theo thời lượng. Tổng chroma của các nốt trong hợp âm, có trọng số thời lượng × độ tin, so với profile Krumhansl–Kessler 24 giọng. `confidence` = độ chênh chuẩn hoá giữa giọng tốt nhất và giọng thứ hai. Không có hợp âm nào ⇒ C major, độ tin 0.
5. `metadata`: `duration_ms` đọc từ WAV; `model_version = "chordsense-v5.1+<rhythm.version>"` (lấy tên model từ `/health`); `pipeline_version` tăng; `rhythm`; `sections = ()` (Task 21 chưa làm).
6. Lỗi:
   - Không kết nối được, timeout, HTTP 5xx ⇒ `AnalysisError(AI_FAILURE, retryable=True)`.
   - HTTP 4xx (audio hỏng) ⇒ `AnalysisError(AI_FAILURE, retryable=False)`.
   - Job thất bại thì hoàn lượt như luật hiện có.
- Cache phân tích đã gắn theo `model_version` ⇒ kết quả fixture cũ trong cache tự bị thay.

**Chọn engine** (`wiring.py`): biến `INGEST_ENGINE` = `ai` (mặc định) | `mock`. `mock` chỉ dùng cho unit test và bộ e2e hiện có (vẫn cần các ca `fail-ai`, `slow`… có kết quả cố định). Ứng dụng chạy thật dùng `ai`. Thêm `AI_SERVICE_URL` (mặc định `http://127.0.0.1:8001`) và `AI_TIMEOUT_S` (mặc định 480).

**Hạn job:** `job_deadline_s` mặc định 300 ⇒ **600**, vì bài 10 phút (giới hạn hiện tại) cần khoảng 250 s model + 60 s Beat This! trên CPU. `recover_orphans` dùng cùng giá trị.

**Bài demo:** đi qua engine thật như mọi bài (cache theo content hash nên chỉ chạy lần đầu). Fixture `contracts/fixtures/results/*` giữ lại làm dữ liệu test, không còn đi vào ứng dụng. `DemoCatalog` hiện lấy tempo/giọng/thời lượng từ fixture ⇒ đổi: thời lượng đọc từ WAV demo; tempo và giọng lấy từ cache phân tích nếu bài đã được phân tích, chưa có thì để trống. `DemoTrackOut` cho `tempo_bpm`, `key` thành tuỳ chọn (contract API đổi, sinh lại `openapi.json`/`schema.d.ts`; web ẩn hai trường này khi trống).

**Chọn nguồn link:** biến riêng `INGEST_MEDIA` = `real` (mặc định) | `fake`, tách khỏi `INGEST_ENGINE`. Bộ e2e hiện có đặt `INGEST_ENGINE=mock` và `INGEST_MEDIA=fake` (vẫn cần `fail-unresolvable` và không dùng mạng).

**Contract test:** thêm `HttpAnalysisEngine` vào `ENGINES` của `DE/tests/contract/test_analysis_engine_contract.py`, chạy với service giả (`httpx.MockTransport` trả JSON mẫu ghi lại từ `/predict` thật). Thêm một test tích hợp đánh dấu `ai_live`: chỉ chạy khi service sống, gửi `demo-ii_v_i_c.wav`, kỳ vọng `Dm7 → G7 → Cmaj7`.

### 5.4 Contract 1.2: 6 quality

- Contract theo `value_objects.py` của qkhenh: `ChordQuality` = `major, minor, dominant, diminished, sus2, sus4`. Ký hiệu theo `CHORD_SUFFIX` (nguồn duy nhất). Thay đoạn vá `_MAJOR_NATURAL_EXTENSIONS` trong `analysis_contract/models.py`.
- `schema_version` lên **1.2**. Sinh lại `contracts/openapi.json`, `web/src/api/generated/schema.d.ts`, `contracts/fixtures/harmony/symbols_golden.json` (golden chung Py/TS) và các fixture có `suspended`.
- **Dữ liệu cũ** (bộ từ vựng cũ cho phép mọi cặp 5 × 15 và tên khác: `Csus`, `Csus7`, `Cmmaj7`, major+min7 hiện `C7`; `ChordEvent` kiểm `symbol` khớp `chord_symbol` nên chart cũ sẽ lỗi nếu không xử lý):
  - Một hàm chuẩn hoá duy nhất (Py, có bản TS cùng golden): `suspended` ⇒ `sus4`; rồi cặp không hợp lệ ⇒ cặp gần nhất theo quy tắc ở §5.3; rồi **tính lại `symbol`** từ hợp âm.
  - Đọc kết quả phân tích, overrides, rhythm edits đã lưu ⇒ qua hàm chuẩn hoá trước khi validate (validator `mode="before"` ở tầng đọc dữ liệu lưu, không ở API nhận request).
  - Migration Alembic `0004` chạy cùng hàm đó trên JSON đã lưu (kết quả phân tích trong cache, chart, overrides); có `downgrade` không đổi dữ liệu (chỉ ghi chú).
  - Web: chỉnh sửa Free trong IndexedDB qua bản TS của hàm chuẩn hoá lúc đọc.
  - **Ghi mới** (model ra, người dùng gõ, `PATCH /events`): `ChordLabelDTO` chỉ nhận cặp trong `VALID_COMBOS` (422 nếu sai).
- Web: parser/speller ký hiệu (`web/src/harmony/symbol.ts`, `format/chord.ts`, `scales.ts`, `equivalents.ts`), bảng chọn hợp âm (`EditChordModal.tsx`) có `sus2` và `sus4` riêng, cùng các tên mới (`m(maj7)`, `madd9`, `m7b9`, `m7b13`, `maj7sus2`, `7sus2`, `maj7sus4`, `9sus4`, `13sus4`). Chord-scale và Roman numeral cho `sus2` theo cách đang làm cho `sus`.
- Bảng chọn hợp âm chỉ đưa ra các cặp trong `VALID_COMBOS` (trước đây đưa cả 75 cặp).

### 5.5 Tải audio thật từ link (`DE/src/ingestion/infrastructure/media.py`)

Thay `FakeMediaResolver` bằng `RealMediaResolver` (giữ `FakeMediaResolver` cho test):

- **YouTube/SoundCloud** (đúng danh sách host đang có trong `media.py`): dùng thư viện `yt_dlp` trong thread.
  1. `extract_info(url, download=False)`, `noplaylist`. Là playlist/live/không có `duration` ⇒ `URL_UNRESOLVABLE`. `duration` > `max_duration_ms` ⇒ `DURATION_TOO_LONG` **trước khi tải**.
  2. Tải `bestaudio` vào thư mục tạm của job (đã có cơ chế dọn), giới hạn dung lượng như upload (`file_too_large`). Chuyển sang WAV để `Normalizer` hiện có xử lý tiếp.
  3. Tiêu đề/nghệ sĩ lấy từ `info.title`, `info.uploader` (qua `safe_title`).
  4. `playback` vẫn là trình phát nhúng (`playback_for_url`), server không phát audio này.
  5. Tuỳ chọn mạng lấy từ `_ytdlp.base_opts` của qkhenh làm mẫu (retries, socket timeout, `YTDLP_COOKIES`). Chép phần cần dùng vào `media.py`; **không import chéo** sang `data_loader` (pipeline huấn luyện).
  6. Mọi lỗi của yt-dlp (bị chặn, cần đăng nhập, video riêng tư, 403) ⇒ `URL_UNRESOLVABLE`, kèm thông điệp ngắn đủ để người dùng hiểu (ví dụ "YouTube yêu cầu xác minh, thử lại sau hoặc tải file lên").
- **Link trực tiếp** (host khác): tải bằng `SafeFetcher` đã có (chặn SSRF, giới hạn kích thước), `playback` kiểu `direct` như hiện tại.
- Host lạ không bao giờ đi qua yt-dlp (tránh yt-dlp thành đường vòng SSRF).
- **Môi trường:** cần `deno` trên PATH và gói `yt-dlp-ejs` (thêm vào extra chứa `yt-dlp`). Thêm bước cài vào hướng dẫn chạy thử. Thiếu deno thì YouTube báo `URL_UNRESOLVABLE` với lời nhắc rõ ràng trong log; SoundCloud vẫn chạy.
- **Test:** unit test với yt-dlp giả (thời lượng quá dài, playlist, lỗi tải, host lạ không gọi yt-dlp). Một test `network` tuỳ chọn tải một video ngắn công khai, mặc định bỏ qua.

### 5.6 Web

- Không đổi luồng giao diện ngoài: bảng chọn hợp âm có `sus2`/`sus4`; nhãn tiến độ `beat_tracking`/`recognizing` đã có. Thông điệp lỗi `ai_failure` khi service model chưa chạy dùng chuỗi i18n có sẵn hoặc thêm chuỗi "Bộ nhận diện hợp âm chưa sẵn sàng, thử lại sau".
- E2E hiện có chạy với `INGEST_ENGINE=mock`. Thêm một e2e "thật" (đánh dấu, chỉ chạy khi service model sống): upload `demo-ii_v_i_c.wav` ⇒ lưới hiện `Dm7 G7 Cmaj7`.

## 6. Thứ tự làm

1. Chốt 3 slice nhịp/metronome (commit).
2. Merge `origin/qkhenh` (§5.1). Test vẫn xanh (khi đó contract đã đổi, nên §5.4 phải làm ngay trong bước này hoặc liền sau, trước khi chạy test toàn bộ).
3. Contract 1.2 + migration + web (§5.4).
4. Service model + `HttpAnalysisEngine` + chọn engine + hạn job (§5.2–5.3).
5. `RealMediaResolver` (§5.5).
6. E2E thật, đo thời gian trên "Phép Màu" và một link YouTube, cập nhật `context.md`/`memory.md`.

## 7. Phần để builder tự quyết

- Ngưỡng bám phách và gộp đoạn ngắn (§5.3), miễn có test.
- Cách tổ chức module/test, tên hàm, cách log.
- Cách sinh lại golden/openapi (dùng script đã có).
- Chi tiết thông điệp lỗi, miễn đúng mã lỗi trong contract.

## 8. Rủi ro

- YouTube đổi cơ chế chống bot thường xuyên ⇒ yt-dlp có thể hỏng bất cứ lúc nào. Đường dự phòng là upload file.
- Model đo trên ít bài, chưa có đáp án cho bài thật; độ đúng cả hợp âm trên tập test của v4 là 45.8 %, v5.1 chưa có số đo công bố. Người dùng vẫn sửa tay được.
- CPU: bài 10 phút có thể sát hạn 600 s nếu máy bận. Theo dõi `elapsed_ms` của `/predict`.
- Hai người phân tích cùng lúc: bài thứ hai xếp hàng sau bài đầu (model xử lý tuần tự) và có thể chạm hạn job 600 s.

## 9. Quyết định của Claude (owner kiểm khi đọc)

- Chuẩn hoá cặp hợp âm sai/cũ: dominant ⇒ `7`, major+min7 ⇒ `7`, minor+dom7 ⇒ `m7`, `suspended` ⇒ `sus4`, còn lại bỏ extension; tính lại ký hiệu.
- Danh sách demo: tempo/giọng chỉ hiện sau lần phân tích đầu.
- `INGEST_MEDIA` tách khỏi `INGEST_ENGINE`.
- Một request model mỗi lúc; hạn job 600 s; timeout model 480 s.
- Mặc định CPU, tắt Demucs.
- Giọng tính trong `DE` từ hợp âm (Krumhansl–Kessler).
- Bám ranh giới hợp âm vào phách của Beat This!.
- Licence trọng số (MERT, dữ liệu huấn luyện) vẫn chặn bán thương mại (đã ghi trong `context.md`).
