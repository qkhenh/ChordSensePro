# context.md — Trạng thái hiện tại của dự án

> Cập nhật cuối mỗi task. Cập nhật lần cuối: **2026-11-11**. Branch: `tienkee`.
> Kế hoạch đầy đủ: [implementation-plan.md](implementation-plan.md). Quyết định/quy tắc: [../memory/memory.md](../memory/memory.md).

## Giai đoạn
**M1–M4 hoàn tất; đang làm "Rhythm & Structure + DAW Practice Layout": phần giao diện (Task 11–19) và header kiểu Guitar Pro + vòng lặp A–B đã xong, đang chờ owner góp ý; phía DE còn sửa lỗi swing → Task 7, 8, 21, 10; M5 (AI thật) chưa bắt đầu.** Kiểm chứng lại 2026-11-11 (không có thay đổi mã từ `fb14db1`): `DE` pytest 2568 passed / 1 skipped, ruff check + format sạch (162 file); `web` vitest 1741 test / 69 file, lint sạch. E2E không chạy lại lần này. Branch `tienkee` đi trước `origin/tienkee` 64 commit (chưa push).

**Rhythm & Structure (từ 2026-10-28)** — spec [docs/superpowers/specs/2026-10-28-rhythm-structure-and-practice-layout-design.md](../../docs/superpowers/specs/2026-10-28-rhythm-structure-and-practice-layout-design.md), kế hoạch [docs/superpowers/plans/2026-10-28-rhythm-structure-and-practice-layout.md](../../docs/superpowers/plans/2026-10-28-rhythm-structure-and-practice-layout.md) (có Amendment A sau spike; thứ tự chạy 6 → 20 → 7 → 8 → 21 → 9 → 10 → 11…).
- ✅ Task 1 — contract schema **1.1**: `RhythmAnalysis`, `MeterSegment`, `SongSection`, `RhythmEdits`; fixture + `openapi.json` + `schema.d.ts` sinh lại (`1fe2736`).
- ✅ Task 2 — migration `0003_rhythm_edits`, repository, `PATCH /charts/{id}/rhythm` (Pro, khoá `version`, replay ⇒ 200) (`fe6febb`).
- ✅ Task 3 — bài tổng hợp có đáp án (`DE/tests/support/rhythm_audio.py`, `scripts/gen_rhythm_audio.py`); pad đổi hợp âm ở mỗi phách mạnh (`58b6093`, `261fa7c`, `9479ef8`).
- ✅ Task 4–5 — `DE/src/rhythm/meter.py` (meter, trọng âm, đoạn tempo, không bao giờ ném lỗi trên đầu ra mô hình) và `sections.py` (phần bài bám ô nhịp, từ vựng cố định) (`b5bc5c3`, `d1c4f90`, `f307408`).
- ✅ Task 6 — spike: chọn **Beat This!** cho beat/downbeat, **All-In-One** chỉ để gán phần bài chạy nền; extra `rhythm` (torch CPU, xung đột với extra `ai`) (`4ab2288`, `6571446`). Số đo + licence: memory.md (ADR 2026-10-28).
- ✅ Task 20 — bộ giải mã Viterbi `DE/src/rhythm/decoder.py` (`decode_rhythm` là cổng duy nhất từ đầu ra mô hình → `RhythmAnalysis`); giới hạn độ tin khi đổi nhịp không rõ vạch ô (`ff18d76`, `81b77a8`). **7/9 cổng tổng hợp đạt + bài mẫu đạt** (4/4, 114.50 BPM, downbeat 16.843 s); **trượt `3_4` và `meter_change`** do activation của mô hình (chi tiết memory.md ADR 2026-10-29). Owner chốt 2026-11-06 (2A): chấp nhận là giới hạn đã biết; thêm luật một độ dài ô nằm giữa hai độ dài khác kéo dài < 4 ô ⇒ độ tin ≤ 0.5 (`has_short_interior_meter`), nên `meter_change` giờ báo độ tin 0.50 thay vì 1.00. Đo trên nhạc thật (2026-11-06): tempo/phách ổn ở jazz có trống, vạch ô hay nhảy pha, swing bị gán nhịp ghép, độ tin mọi bài 0.12–0.32.
- ✅ Task 9 — `GET /charts/{id}/peaks` (đỉnh sóng, cache theo content hash) (`2110120`).
- ✅ Task 11–19 (web, Amendment B, xong 2026-11-08) — một rhythm engine cho ô/phách/trọng âm/phần bài (`cc02277`), control bar kiểu DAW (`09d5b4d`), dải waveform (`eecd1d8`), lưới + metronome theo nhịp nhận diện (`d3b7654`), lưới lead sheet có phần bài và đổi nhịp (`59a7bc3`), lưu sửa nhịp Free/Pro (`604bfff`), menu ô nhịp (`95e2def`), chip loại nhịp + nhận diện lại (`98869a4`), trang luyện tập kiểu DAW + e2e (`6e230bc`).
- ✅ Header kiểu Guitar Pro + vòng lặp A–B kiểu Ableton (2026-11-09, `5cd059f`…`2996f93`) — chi tiết ở "Đang làm dở".
- ⏳ Kế tiếp (DE): sửa lỗi swing → nhịp ghép, rồi Task 7 (adapter mô hình + analyzer), 8 (dùng trong engine), 21 (phần bài chạy nền), 10 (nhận diện lại nhịp).

**Sau M4 (2026-10-27)** — sửa và bổ sung: đo tempo ngoài event loop, giữ lưới fixture khi không đọc được audio (`619eab9`); hợp âm chromatic viết theo bậc (`Bb7` ở C, không `A#7`) (`8611b3d`); chỉnh sửa trên máy gắn với version chart, lưu từng lần một, nhãn chuẩn (`931d005`); chỉ vẽ lại ô bị sửa, đo 400 ô trên Chromium 16–25 ms (`e16dce0`); cache phân tích gắn với model version của engine, kết quả cũ bị thay (`ebcb627`); metronome chỉ kêu khi bài phát và đếm phách 1 theo vị trí bài, Song Sync mặc định cho Pro, thanh âm lượng bài (`020304d`); chỉnh lệch metronome bằng tai −250..+250 ms (`fb8c670`).

**M4 hoàn tất (2026-10-27)** — 4.1–4.4: parser ký hiệu hợp âm Py/TS chung golden, speller theo khoá, Roman numeral, chord-scale, hợp âm tương đương Exact/Partial, hiển thị pop/jazz, sửa hợp âm (picker/gõ tay/Reset to AI), `PATCH /charts/{id}/events` cho Pro, IndexedDB cho Free. 4.5–4.7 (P2) và `fork` hoãn. Kế hoạch: [docs/superpowers/plans/2026-10-27-m4-harmony-and-chord-editing.md](../../docs/superpowers/plans/2026-10-27-m4-harmony-and-chord-editing.md).

**M3 hoàn tất (2026-10-27)** — Practice Workspace: thư viện, lưới nhịp đồng bộ, loop A/B, tốc độ 0.5/0.75/1, metronome + count-in, Basic/Precise, gate Free/Pro. Số đo và giới hạn: memory.md (mục "Số đo M3"). Chưa kiểm tay: YouTube/SoundCloud thật, nghe 0.75×. Tiếp theo: **M4**.

(M2) **M2 hoàn tất (2026-10-26)** — upload / link / bài demo → stepper realtime → chart mock lưu vào thư viện. Tiếp theo: **M3** (Chord Viewer & Audio Sync). Kế hoạch chi tiết đã chạy: [docs/superpowers/plans/2026-10-26-m2-ingestion-mock-pipeline.md](../../docs/superpowers/plans/2026-10-26-m2-ingestion-mock-pipeline.md).

M2 gồm: `DE/src/ingestion/` (state machine job, SSRF guard, SafeFetcher, Normalizer ffmpeg, MockAnalysisEngine, JobExecutor, Submission, demo catalog, dọn file tạm, Celery+Redis), `DE/src/api/routers/{analyze,charts,demo,jobs_ws}.py`, migration `0002`; FE `web/src/analyze/` (Source Selector, useJob WS→polling, JobTracker, QuotaBanner, DemoTracks), `web/src/pages/{WorkspacePage,ChartPage}.tsx`. Kiểm chứng: `DE` pytest xanh (680+), `web` vitest 220 + lint + build, Playwright 9 e2e với backend thật (`E2E_BACKEND=1`).

**Chạy thử tay:** `rtk uv run python scripts/gen_demo_audio.py` (một lần, từ `DE/`) → `rtk uv run uvicorn src.api.app:create_app --factory --host 127.0.0.1 --port 8000` + `rtk npm run dev` (từ `web/`). Chế độ Celery: đặt `INGEST_JOB_RUNNER=celery`, chạy thêm `rtk uv run celery -A src.ingestion.worker worker --pool=solo` (cần `uv sync --extra jobs` và Redis; bản Redis 5.0 trên máy này → redis-py ghim `<8`).

(M1 — lịch sử) Task 1.0 ✅, 1.1 ✅, 1.2 ✅, 1.3 ✅ (2026-10-22), 1.4 ✅, 1.5 ✅ (2026-10-26) ⇒ **M1 hoàn tất**. Tiếp theo: M2 (Ingestion + Mock Pipeline).

Task 1.5: Workspace Shell — layout sidebar/header, `QuotaBadge` (tier + còn x/y, skeleton, trạng thái hết lượt/không giới hạn/lỗi), toast, i18n vi/en (lưu localStorage), 3 trang trống có skeleton. `web` 69 test, lint (0 cảnh báo), build xanh; e2e thật (đăng ký → Shell → badge `Free · còn 5/5` → đổi English → reload → đăng xuất) xanh với `E2E_BACKEND=1`.

Task 1.4: `create_app()` (`DE/src/api/app.py`) gắn auth/users thật lên PG, `/healthz`, lỗi chuẩn hoá (422 có `detail`, 404/405/500), `X-Request-ID` + log structlog, CORS cấu hình. `DE` 306 pytest xanh (19 mới, gồm 2 integration trên `chordsense_test`), ruff sạch; smoke bằng uvicorn trên `chordsense_app` ok. FE: `ApiError.fieldErrors/requestId` + `toastFor`; `web` 51 test, lint, build, e2e xanh. Chạy backend: `rtk uv run uvicorn src.api.app:create_app --factory --port 8000` (từ `DE/`).

Task 1.3: BE `identity` + `api` (register/login/refresh/logout, `GET /users/me`, `GET /users/me/quota`, `require_roles`, `PolicyProvider`), `DE` 287 pytest xanh (không đổi DB mới), ruff sạch. FE: client HTTP có interceptor refresh, `AuthProvider`, route guard, trang Login/Register, `web` 43 test + lint + build + e2e smoke xanh. `openapi.json` giờ gồm cả schema auth.

Task 1.2: Alembic `0001` đã áp lên DB dev `chordsense_app` (8 bảng trong schema `app`; `chordsense_ro` chỉ đọc được, ghi bị từ chối) và chạy lên/xuống/lên sạch trên `chordsense_test`. `DE`: 147 pytest xanh (31 mới (23 integration cần PG, 8 unit)), ruff sạch.

Task 1.1: `analysis_contract` (models, `apply_overrides`, port `AnalysisEngine`), 7 fixture kết quả + 3 chart + jobs/errors/requests trong `contracts/fixtures/`, `contracts/openapi.json`, `web/src/api/{generated,types}`. `DE`: 116 pytest xanh (76 mới), ruff sạch; `web`: 13 test, lint, build xanh.

Baseline 1.0:
- `DE/`: `uv sync --extra api --extra db`; `pytest` 40 passed; ruff **khoanh vào mã mới** (mã cũ có 190 lỗi lint / 71 file chưa format, đã `extend-exclude` trong `pyproject.toml`; bỏ dần khi dọn).
- `web/` (Vite 8 + React 19 + TS 6 + Tailwind v4 + Router/TanStack Query/Zustand; Vitest + Testing Library + MSW + Playwright/Chromium): `npm test`, `lint`, `build`, `test:e2e` đều xanh.
- DB PG18: `chordsense_app`, `chordsense_test` (schema `app`), role `chordsense_app` + `chordsense_ro`; MCP `playwright`/`context7`/`postgres(dbhub)` đã connected.

## Milestone
| # | Tên | Pri | Trạng thái |
| :-- | :-- | :-- | :-- |
| M1 | Foundation, DB, Auth, Workspace Shell | P0 | ✅ 1.0 ✅ · 1.1 ✅ · 1.2 ✅ · 1.3 ✅ · 1.4 ✅ · 1.5 ✅ |
| M2 | Ingestion + Mock Pipeline | P0 | ✅ 2.1–2.8 |
| M3 | Chord Viewer & Audio Sync | P1 | ✅ Task 1–15 |
| M4 | Harmony / Jazz Theory | P1 | ✅ 4.1–4.4 (fork, 4.5–4.7 hoãn) |
| R | Rhythm & Structure + DAW Practice Layout | P1 | 🔄 1–6, 9, 20 ✅ · 11–19 (web) ✅ · header Guitar Pro + loop A–B ✅ (chờ owner góp ý) · sửa swing, 7, 8, 21, 10 (DE) ⏳ |
| M5 | Tích hợp AI thật | P2 | ⏳ |

## Endpoint đã xong
`GET /healthz` · `POST /api/v1/auth/{register,login,refresh,logout}` · `GET /api/v1/users/me`, `/users/me/quota` · `POST /api/v1/analyze/file` (multipart `file`, 202 `{job_id}`), `/analyze/url` (`{url}`), `/analyze/demo/{id}` (không trừ quota) · `GET /api/v1/analyze/status/{id}` · `WS /api/v1/ws/jobs/{id}` (subprotocol `bearer`, token) · `GET /api/v1/charts/{id}` (chỉ chủ sở hữu) · `GET /api/v1/charts` (keyset, ETag) · `GET /api/v1/charts/{id}/audio` (Range, ticket ngắn hạn) · `GET /api/v1/demo-tracks` · `PATCH /api/v1/charts/{id}/events` (body `{base_version, overrides}`; Pro; 409 `version_conflict`, 403 Free, 422 hợp âm/chồng lấn sai; gửi lại cùng nội dung ⇒ 200 không đổi) · `PATCH /api/v1/charts/{id}/rhythm` (body `{base_version, edits}`; Pro; cùng luật 403/409/422/replay như `/events`). Mã lỗi: 413 `file_too_large`/`duration_too_long`, 415 `unsupported_format`, 422 `ssrf_blocked`/`url_unresolvable`, 429 `quota_exceeded`, 502 `ai_failure`, 503 `demo_unavailable`. · `PATCH /api/v1/charts/{id}/rhythm` (sửa nhịp, Pro, khoá `version`) · `GET /api/v1/charts/{id}/peaks` (đỉnh sóng 100 Hz, cache theo content hash; 404 với YouTube/SoundCloud) · *(chưa có: `POST /charts/{id}/rhythm/redetect`, Task 10)*

## Đang làm dở
- **2026-11-11:** chỉ kiểm chứng lại và cập nhật file này, không đổi mã. Ở gốc repo có ảnh chưa track `a332b9c8-9c59-43e2-905f-34555e68b1fe.jpg` (ảnh chụp một app hợp âm trên điện thoại: dải waveform có nhãn hợp âm, Basic/Precise, Voicings, Grid view, phím piano tô nốt của hợp âm đang phát, Pitch/Speed/Loop) — owner để vào, **chưa nói dùng làm gì**; hỏi owner (có thể là mẫu tham khảo cho piano dock / voicing) trước khi commit hay xoá.
- **Phiên 2026-11-09 dừng ở đây — đang chờ owner kiểm tra giao diện mới.** Đã xong và commit (`5cd059f`…`2996f93`): **header kiểu Guitar Pro** (một hàng biểu tượng Lucide, "màn hình" giữa gồm tên bài/giọng/ô n trên tổng/loại nhịp/thời gian/đèn phách, cài đặt metronome và hiển thị hợp âm trong popover, "IV" = Hòa âm, nút Piano) và **vòng lặp A–B kiểu Ableton** (thanh cả bài dưới header: kéo tạo ngoặc bám vạch ô, kéo hai đầu/thân để sửa, bấm để tua; nút Vòng lặp chỉ bật/tắt, tắt vẫn giữ khoảng; kéo trên lưới vẫn là lối tắt). Màu toàn trang luyện tập theo hệ thống (tím = đang bật, cyan = đang phát). Thiết kế: [docs/superpowers/specs/2026-11-08-practice-header-guitar-pro-design.md](../../docs/superpowers/specs/2026-11-08-practice-header-guitar-pro-design.md); kế hoạch: [docs/superpowers/plans/2026-11-08-practice-header-guitar-pro.md](../../docs/superpowers/plans/2026-11-08-practice-header-guitar-pro.md) (5/5 task xong). Quyết định + số đo: memory.md "2026-11-09".
- **Bước đầu tiên của phiên sau:** hỏi owner nhận xét về header/vòng lặp (owner đang thử trên `http://localhost:5173`). Sửa theo góp ý trước khi làm việc khác.
- **Để chạy lại cho owner xem:** từ `DE/`: `rtk uv run python scripts/gen_demo_audio.py && rtk uv run uvicorn src.api.app:create_app --factory --host 127.0.0.1 --port 8000`; từ `web/`: `rtk npm run dev -- --port 5173 --strictPort`. Đăng ký tài khoản bất kỳ (Free); bài demo có nhịp đã nhận diện (Waltz 3/4, Compound 6/8, 12-bar blues, Autumn Leaves). Bài tự upload vẫn đi qua `beat_tracker.py` (4/4) cho tới Task 7–8.
- **Ba điểm nhỏ để lại (owner đã được báo):** chữ "Count-in" trên nút chưa đưa vào từ điển i18n; bấm (không kéo) lên thân ngoặc lặp không tua; mở popover thì focus chưa nhảy vào trong khung (Tab/Esc vẫn dùng được).
- **Còn của kế hoạch Rhythm** (Amendment B, phần giao diện 11–19 đã xong 2026-11-08): sửa lỗi swing → nhịp ghép (All Blues ra 9/8) → Task 7 → 8 → 21 → 10. Mã `DE/src/rhythm/` vẫn chưa được engine/API gọi tới. Ledger: `.superpowers/sdd/2026-10-28-rhythm-structure-and-practice-layout/progress.md`.
- **Chưa đạt NFR-03 cho sửa nhịp** trên chart 400 ô (61–566 ms, cần ≤ 50 ms) ⇒ việc riêng: chỉ render các hàng đang hiện (virtualize lưới). Sửa hợp âm 400 ô đạt (24–42 ms).
- Owner đã trả lời câu hỏi 2026-11-06: (a) "Một Ngàn Nỗi Đau" là bài chuẩn thứ hai (`MOT_NGAN_NOI_DAU`, `--meter-change-reference`; đáp án, cách hiểu "6/8 tempo 63" và mốc 68 %/0 %/42 % ở memory.md "2026-11-08 · NFR"); (b) 9/8 gần như chắc chắn sai ⇒ sửa lỗi swing. Nhạc của owner: `G:\My Drive\Desktop\Music\Spotiflac`; chuyển FLAC → WAV 44.1 kHz mono **ra ngoài repo**.
- Lỗi vạch ô nhảy pha (ô lẻ 5/4, 2/4 giữa 4/4) và bắt nửa tempo (intro + 3:31–4:28 của Một Ngàn Nỗi Đau) để người dùng sửa tay (menu ô nhịp, chip loại nhịp) cho tới khi bộ giải mã tốt hơn.

## Blockers
1. Docker Desktop đã cài nhưng `docker` chưa trên PATH của session Claude; không cần Docker cho M2 vì Redis native chạy ở `127.0.0.1:6379` (5.0.14). Cổng 5432: không bật compose `postgres:16` của DE cùng lúc với PG18 native.
2. `openapi-typescript@7` yêu cầu TypeScript 5 (web dùng TS 6) ⇒ chạy qua `npx` trong script `gen:api`, không cài vào devDependencies.

## Rủi ro đang mở
- **Licence trọng số mô hình chưa rõ** (htdemucs không ghi licence; dữ liệu train Harmonix/MusDB/Beat This! có phần có bản quyền) ⇒ **chặn triển khai thương mại**. Owner chốt 2026-11-06 (1a): hoãn, **phải giải quyết trước khi ra mắt có thu tiền** (hỏi tác giả / tư vấn pháp lý / thay mô hình). Dùng nội bộ/nghiên cứu không bị chặn.
- **2 cổng giải mã nhịp trượt** (`3_4`, `meter_change`), owner chấp nhận là giới hạn đã biết (2A). Cả hai giờ đều ra với độ tin ≤ 0.5 (giao diện hiện "?"), không còn sai một cách tự tin. Cần đo lại trên nhạc thật (valse jazz, bài đổi nhịp); sửa tận gốc cần bằng chứng ngoài downbeat của Beat This!. Không nới cổng.
- All-In-One cần ~322 s CPU cho bài 4.5 phút (vượt hạn job 300 s) ⇒ chỉ chạy nền sau khi chart mở (Task 21). Trọng số Beat This! phải tải tay trên máy này (URL trong package trả 500, lệnh ở memory.md).
- Extra `ai` và `rhythm` không cài cùng lúc được (torch từ hai index).
- **Engine là mock, nhưng tempo/ô nhịp/độ dài đo từ audio thật** (librosa, nhóm phụ thuộc `beats`; giả định 4/4, tempo gập vào 70–180 BPM, hợp âm vẫn là của fixture, đặt lại theo ô nhịp đo được; bài `demo-*` giữ nguyên fixture). Hợp âm lấy từ 7 fixture theo `hash % 7` (hoặc theo tên file `demo-*`/`fail-ai`/`fail-timeout`/`slow`). Toàn bộ 'phân tích' ở M2 là giả cho tới M5; `FakeMediaResolver` cũng chưa tải gì từ URL (yt-dlp thật hoãn đến 5.3).
- Job treo: `recover_orphans` chạy lúc khởi động (in-process: fail mọi job chưa xong; Celery: chỉ job quá `INGEST_JOB_DEADLINE_S` = 300 s) và định kỳ mỗi deadline/4; `JobExecutor.run` có deadline toàn job và không bao giờ ném lỗi; hoàn quota diễn ra **trước** khi công bố `done|failed`.
- Celery trên Windows chỉ chạy `--pool=solo`; giới hạn thời gian cứng của Celery không có tác dụng ở đó, chỉ `asyncio.timeout` của executor bảo vệ.
- Cache theo byte upload chỉ đúng khi WAV chuẩn hoá còn trong `DATA_DIR/audio/` (xoá thư mục này ⇒ lần upload lại đi qua hàng đợi, trừ rồi hoàn quota).
- `InMemoryRevocationStore`: refresh token đã thu hồi **hợp lệ trở lại sau khi server khởi động lại**, và không chia sẻ giữa nhiều worker. Phải thay bằng Redis (M2.6) hoặc bảng PG trước khi chạy thật; `build_container` hiện vẫn dùng nó (chỉ dev).
- Refresh token nằm trong `localStorage` ⇒ lộ nếu có XSS. Chấp nhận cho MVP (access token ở bộ nhớ, rotate mỗi lần dùng); cân nhắc cookie `httpOnly` khi triển khai thật.
- `AUTH_JWT_SECRET` dev nằm trong `DE/.env` (gitignored). Môi trường thật phải đặt biến riêng ≥ 32 ký tự.

## Việc cần báo team DE/AI
- `ChordLabel.display_name` hiển thị `Cmaj9` và `C9` giống nhau ("C9"); từ vựng chưa có `sus4` + extension kiểu `G9sus4`; chưa có `bass` (slash chord). Xem memory.md.

## Việc kế tiếp
0. **Nhận góp ý của owner về header kiểu Guitar Pro + vòng lặp A–B** (xem "Đang làm dở") và sửa theo. Sau đó **kế hoạch Rhythm**: sửa lỗi swing → nhịp ghép (All Blues ra 9/8; TDD bằng bài tổng hợp có swing, kiểm lại All Blues + So What) → Task 7 → 8 (engine dùng bộ nhận nhịp; kèm e2e upload bài im lặng) → 21 (phần bài chạy nền; kèm ghi chú 'Đang nhận diện phần bài…') → 10 (nhận diện lại nhịp). Đo lại bộ giải mã bằng cả hai bài chuẩn của owner. Việc hiệu năng: **virtualize lưới lead sheet** để sửa nhịp trên chart 400 ô ≤ 50 ms (NFR-03).
1. **M5** (Tích hợp AI thật, implementation-plan.md §3) — cần team DE/AI chốt contract (5.1) trước khi viết adapter; 5.3 (yt-dlp thật) làm độc lập được. Hoặc làm các task P2 của M4 (4.5 hoà âm nâng cao, 4.6 dictionary, 4.7 export). Còn nợ M3: chạy tay YouTube/SoundCloud thật, nghe thử 0.75×, loop chọn được trên cảm ứng (không có Shift), lưu loop lên cloud. Còn nợ tempo: chưa thử beat tracker trên nhạc thật; chưa có nút chỉnh tay BPM/beat đầu.
2. Thay `InMemoryRevocationStore` (Redis hoặc bảng PG) trước khi chạy thật; dịch nốt Login/Register và `toastFor` sang từ điển i18n chung.
3. Khi có team AI: thêm adapter thật vào `ENGINES` của `DE/tests/contract/test_analysis_engine_contract.py` (tiêu chí nghiệm thu).
