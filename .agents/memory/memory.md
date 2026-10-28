# memory.md — Quyết định kiến trúc, lỗi đã fix, quy tắc dự án

> Chỉ ghi những gì **không suy ra được từ code/git log**. Append-only, mới nhất ở cuối.
> Mẫu: `YYYY-MM-DD · [ADR|FIX|RULE] · Tiêu đề` → **Why** / **How to apply**.
> Đọc `../context/context.md` trước để biết trạng thái hiện tại.

## RULE — Bất biến của dự án

- **RULE · RTK**: mọi lệnh shell có tiền tố `rtk` (`rtk uv run pytest -v`, `rtk npm run build`, `rtk git …`).
- **RULE · Phân vai** (`AGENTS.md`): Claude Code = TDD + thuật toán + commit nguyên tử; Antigravity = kiến trúc, review diff, cập nhật tài liệu/LaTeX/diagram. Claude Code không sửa LaTeX/diagram.
- **RULE · Git**: `<type>(<scope>): <desc>`; không commit `.env`, khoá, `.wav/.mp3`.
- **RULE · Event-based timeline**: chord lưu theo mili-giây tuyệt đối, không lưu Grid/Bar (đổi tempo sẽ vỡ).
- **RULE · AI baseline bất biến**: chỉnh sửa người dùng đi vào lớp `overrides`; luôn có "Reset to AI".
- **RULE · Real-time ở client**: Basic/Precise, A/B loop, metronome, Harmonic Engine, chỉnh sửa hợp âm không gọi mạng.
- **RULE · Policy ngoài code**: quota/giá đọc từ `PolicyProvider`, không hard-code (FR-18/28).

## ADR

- **2026-10-22 · ADR · Pydantic là nguồn sự thật của contract**
  Why: một nơi định nghĩa, sinh OpenAPI → TS types, fixtures dùng chung, tránh lệch FE/BE/AI.
  How: sửa model trong `DE/src/analysis_contract/`, chạy lại script sinh `contracts/openapi.json`; drift check trong test sẽ báo nếu quên.
- **2026-10-22 · ADR · AI contract không chứa Roman numeral**
  Why: FR-04 quy định Harmonic Engine chạy ở client; tránh hai bản cài đặt lệch nhau.
  How: AI trả key + chord events; FE tính Roman/Scale; `harmony_golden.json` là bộ test chung.
- **2026-10-22 · ADR · ORM = SQLAlchemy 2 async + Alembic** (không Prisma như `ChordSense.MD`) — theo `CLAUDE.md`.
- **2026-10-22 · ADR · Job runner sau port** (`JobRunnerPort`): `InProcess` cho dev/test, Celery+Redis cho môi trường thật.
- **2026-10-22 · ADR · Pitch-preserving speed dùng `<audio>.preservesPitch`**, không dùng `AudioBufferSource.playbackRate` (đổi cao độ).

- **2026-10-22 · ADR · Phát lại audio theo nguồn (`PlaybackSource`)**
  Why: giống Chordify — link YouTube/SoundCloud phát bằng player nhúng chính thức; tránh lưu/redistribute audio có bản quyền. Upload/demo dùng `<audio>`.
  How: `Transport` interface + 3 adapter (HtmlAudio / YouTube IFrame / SoundCloud Widget). Server xoá audio tạm của URL sau phân tích. Đo NFR-01 riêng từng nguồn.
- **2026-10-22 · ADR · `bass` trong ChordLabelDTO là optional**: AI (DE) chưa nhận diện slash chord ⇒ `null`; chỉ có giá trị khi user sửa. Chưa chốt với team AI.
- **2026-10-22 · ADR · Dev DB = PostgreSQL 18 native (DB `chordsense_app`)**, prod/compose = 16 ⇒ SQL phải tương thích cả hai. Compose DE map 5432 → trùng cổng với PG18.

- **2026-10-22 · ADR · Contract v1.0 (task 1.1)**: `DE/src/analysis_contract/` → `contracts/openapi.json` → `web/src/api/generated/schema.d.ts`. Thêm so với bản phác thảo: `BeatGrid.beats_per_bar` (6/8 theo dõi bằng nốt chấm = 2 beat/ô; `tempo_bpm` đếm theo beat của tracker), `ChordEvent.symbol` bị validator ép khớp `chord` có cấu trúc, `Chart.ai_events` bất biến + `overrides` (set/delete/insert, tối đa 1 override/event), `apply_overrides()` là ngữ nghĩa chuẩn của "effective timeline" (bản TS ở M4 phải qua cùng fixtures).
  How: sửa model → `rtk uv run python -m src.analysis_contract.export` → `npm run gen:api` (test drift sẽ đỏ nếu quên bước 1). Fixtures sinh bằng `rtk uv run python ../contracts/gen_fixtures.py` (chạy từ `DE/`).

- **2026-10-22 · ADR · Persistence (task 1.2)**: SQLAlchemy **Core** tables ở `DE/src/persistence/tables.py` (schema `app`), migration Alembic **viết tay** ở `DE/migrations/versions/` (thư mục tên `migrations`, không phải `alembic/` để khỏi che package `alembic`). Test integration so `compare_metadata` giữa DB đã migrate và `tables.py` ⇒ hai bên không lệch. Revision đã merge/áp dụng thì **đóng băng**, thay đổi mới = revision mới.
  Điểm đáng nhớ: `analyses` (key = content_hash) là kho kết quả AI dùng chung để cache không tốn quota; `jobs` có CHECK `(state='failed') = (error IS NOT NULL)`; `playlist_items` unique `(playlist_id, order_index)` **DEFERRABLE INITIALLY DEFERRED** để đổi chỗ trong 1 transaction; `usage_counters` PK `(user_id, period_date)` cho upsert nguyên tử; email unique theo `lower(email)`; role lưu 7 giá trị (Guest không lưu).
  How: `rtk uv run alembic upgrade head` (từ `DE/`, đọc `DE/.env`); integration test dùng `TEST_DATABASE_URL` (tên DB phải kết thúc `_test`, fixture từ chối DB khác).

- **2026-10-22 · ADR · Identity & auth (task 1.3)**: bounded context `DE/src/identity/{domain,application,infrastructure}` + lớp HTTP `DE/src/api/`. JWT HS256 (chỉ `sub/type/jti/iat/exp`; **role và is_active luôn đọc từ DB mỗi request** ⇒ đổi role/khoá tài khoản có hiệu lực ngay). Thuật toán bị ghim (`alg:none`, HS384/512 bị từ chối); hết hạn so với `clock` được tiêm (test xác định). Refresh **rotate + revoke**, tái dùng token cũ ⇒ `token_revoked`. Mật khẩu bcrypt cost ≥ 12 (settings ép; test dùng 4), > 72 byte bị từ chối thay vì cắt ngầm; login email lạ vẫn tốn 1 lần verify (chống dò email). Quota: `QuotaService` đọc `PolicyProvider`, reset 00:00 UTC, `try_consume` là **một câu lệnh SQL nguyên tử** (đã test 20 request đồng thời, hạn mức 5 ⇒ đúng 5). `refund()` không idempotent theo receipt — M2 phải chặn bằng cờ `jobs.quota_charged`.
  FE: access token chỉ ở **bộ nhớ**, refresh token ở `localStorage` (`createApiClient`); 401 `token_expired|invalid_token|not_authenticated` ⇒ **một** lần refresh dùng chung giữa các request đồng thời rồi retry đúng 1 lần; mất mạng KHÔNG đăng xuất, bị server từ chối (4xx) thì có. Thêm `POST /auth/logout` (204, im lặng với token xấu) để thu hồi refresh token.
  Chưa làm (cố ý): khoá tài khoản sau 5 lần sai (FR-32, thuộc gateway protection), tier Education pooled quota.
- **2026-10-22 · RULE · Test auth dùng `tests/support/{identity,api}.py`** (container in-memory + app FastAPI nhỏ có route thăm dò cho ma trận role×endpoint, NFR-10). Role quyết định ở `Role`/`PRO_ROLES` (`models.py`); `Guest` không lưu DB.

- **2026-10-26 · ADR · App factory (task 1.4)**: `DE/src/api/app.py::create_app(container=None, settings=None)`; không truyền container ⇒ lifespan tạo engine từ `database_url()` + `build_container` (`src/api/wiring.py`, PG repos; `InMemoryRevocationStore` chỉ cho dev). Chạy: `rtk uv run uvicorn src.api.app:create_app --factory --port 8000` (Vite proxy `/api` → 8000).
  Lỗi luôn dạng `{code,message}`; 422 thêm `detail:[{field,message}]`; 404/405 → `not_found`/`method_not_allowed`; exception lạ → 500 `internal_error` (không lộ chi tiết, traceback chỉ vào log). Middleware: `X-Request-ID` (chỉ chấp nhận `[A-Za-z0-9._-]{1,64}`, ngược lại sinh mới) + 1 dòng log structlog `request` mỗi request. CORS: `API_CORS_ORIGINS` (JSON list, mặc định 5173/4173), cấm `*`. `/healthz` chỉ báo process sống, chưa ping DB.
  FE: `ApiError.fieldErrors/requestId`; `toastFor(error)` (`web/src/api/errors.ts`) là nguồn duy nhất map mã lỗi → `{kind,message}`; `auth/messages.errorMessage` dùng lại. Component toast thật làm ở 1.5.

- **2026-10-26 · ADR · Workspace Shell (task 1.5)**: `web/src/shell/ShellLayout` (sidebar Thư viện/Workspace/Từ điển → `/library` `/workspace` `/dictionary`, `/` → `/workspace`) + header (`QuotaBadge`, nút ngôn ngữ, email, đăng xuất). Providers gom ở `web/src/Providers.tsx`: I18n → Toast → ApiClientContext → QueryClient (`retry:false`) → Auth. Quota = TanStack Query key `['quota', userId]`, `staleTime` 30s; M2 phải `invalidateQueries` khoá này sau mỗi lần phân tích (hiện `quotaKey` chưa export).
  i18n tự viết nhẹ (không thêm thư viện): `web/src/i18n/messages.ts` là từ điển `vi`/`en` có kiểu (`en: Messages` ép đủ khoá), lưu `localStorage['chordsense.lang']`, đặt `<html lang>`. **Chưa dịch**: trang Login/Register (`auth/messages.ts`) và `toastFor` (api/errors.ts) vẫn chỉ tiếng Việt ⇒ khi làm tiếp phải chuyển sang từ điển chung.
  Test: `server.ts` có handler quota mặc định (mọi màn hình sau đăng nhập đều gọi nó); `setup.ts` xoá `localStorage` mỗi test. E2E thật: `E2E_BACKEND=1 npm run test:e2e` (PowerShell: `$env:E2E_BACKEND=1`) tự bật uvicorn ở `../DE`, cần PG như `DE/.env`; không đặt biến ⇒ spec `shell.spec.ts` bị skip.

- **2026-10-26 · ADR · Ingestion M2 (D1–D7 của kế hoạch M2)**: context `DE/src/ingestion/{domain,application,infrastructure}` + `DE/src/api/routers/{analyze,charts,demo,jobs_ws}.py`; dịch vụ ingestion nằm ở `app.state.ingestion` (`IngestionContainer`) cạnh `app.state.container` của identity.
  **D1** `content_hash` = sha256 WAV chuẩn hoá (chỉ biết sau decode) nên POST không đợi nó: `source_fingerprints` (sha256 byte upload → content_hash, migration `0002`) cho cache-hit tức thì lúc POST (chỉ khi `DATA_DIR/audio/<hash>.wav` còn); cùng nhạc khác encoding thì trừ lúc POST rồi **hoàn** trong job. **D2** chưa có huỷ job (contract không có `cancelled`): FE có "Dừng theo dõi"/"Thử lại". **D3** `GET /charts/{id}` kéo sớm từ 3.1. **D4** timeout 90 s nằm trong `JobExecutor`. **D5** giữ WAV chuẩn hoá của chart file/demo ở `DATA_DIR/audio/<hash>.wav`; audio upload gốc và audio URL xoá ngay; URL YouTube/SoundCloud chỉ lưu embed id. **D6** 100 MB = 100 MiB, 10 phút = 600 000 ms. **D7** WS xác thực bằng subprotocol `['bearer', token]`; từ chối bằng close code 4401/4404 (handshake luôn được chấp nhận để trình duyệt đọc được mã).
  Job: `queued → processing → done|failed` (+ `queued → done` cho cache-hit); quota trừ lúc nhận, hoàn đúng một lần qua `jobs.quota_charged` (`try_mark_refunded`) về đúng **ngày đã trừ** (`jobs.charged_on`). Kịch bản mock theo stem tên file: `demo-<id>`, `fail-ai`, `fail-timeout`, `slow` (chỉ để dev/test).
  SSRF: `ingestion/application/ssrf.py::check_url` (chỉ http/https cổng 80/443, không credentials, chặn IP literal mọi dạng + DNS trả về private, ghim IP đầu) + `fetcher.py::SafeFetcher` (kết nối tới IP đã ghim, `Host`+SNI giữ tên, kiểm lại **mỗi** redirect, tối đa 3). Phần TLS thật chưa chạy được khi offline (kiểm bằng `MockTransport`).
  Hạ tầng: Celery+Redis là tuỳ chọn (`INGEST_JOB_RUNNER=celery`, extra `jobs`); `redis` ghim `<8` vì kombu không có tuỳ chọn protocol và Redis 5.0 không nói RESP3; mỗi task Celery tự dựng executor mới (NullPool) vì mỗi task có event loop riêng. Windows: gọi `localhost` chậm ~2,1 s khi uvicorn chỉ nghe IPv4 ⇒ dùng `127.0.0.1` (Vite proxy, Playwright, README).
  FE: `web/src/analyze/` — `useJob` (WS → polling 2 s; bỏ socket không mở trong 5 s; bỏ qua cập nhật cũ), job đang theo dõi lưu ở `sessionStorage['chordsense.activeJob']` để F5 không mất; tất cả chuỗi mới nằm trong từ điển i18n (`analyze.*`, `demo`, `chart`).

- **2026-10-26 · RULE · Job không bao giờ kẹt (review M2)**: `IngestSettings.job_deadline_s` (300 s) bọc toàn bộ `JobExecutor._execute` (job_timeout_s 90 s chỉ bọc phần phân tích); giới hạn Celery = deadline + 5/+15; `SoftTimeLimitExceeded` do tín hiệu Celery ném từ *ngoài* event loop nên `run_job` bắt nó và chạy `executor.fail_job` trong loop mới; `_fail_safely` không ném (DB sập ⇒ job còn dở, vòng `run_recovery_forever` xử lý sau). Hoàn quota luôn xảy ra **trước** khi publish trạng thái cuối (FE đọc lại quota ngay khi nhận sự kiện). `@app.task(shared=False)` để mỗi Celery app giữ giới hạn riêng.
- **2026-10-26 · RULE · e2e không hermetic nếu âm thanh lặp**: cache nội dung dùng chung mọi user/mọi lần chạy ⇒ audio trùng được phục vụ miễn phí và làm lệch số quota; WAV trong e2e phải ngẫu nhiên.

## FIX — Lỗi đã gặp & cách xử lý

- **2026-10-22 · FIX · msw 3 đổi tên `onUnhandledRequest` → `onUnhandledFrame`**
  Why: tên cũ bị bỏ qua âm thầm (mặc định chỉ cảnh báo) ⇒ request chưa mock không làm test đỏ. TypeScript báo lỗi nên mới phát hiện.
  How: `server.listen({ onUnhandledFrame: 'error' })` trong `web/src/test/setup.ts`; mọi test phải khai báo handler cho request nó phát ra.
- **2026-10-22 · FIX · Đăng nhập xong bị đưa về `/` thay vì trang đang định vào**
  Why: `GuestOnly` render lại ngay khi trạng thái thành `authenticated` và `Navigate to="/"` thắng `navigate(destination)` của form.
  How: `GuestOnly` tự đọc `location.state.from` qua `destinationFrom()` (`auth/destination.ts`). Mọi guard "chuyển hướng khi đã đăng nhập" phải làm vậy.

- **2026-10-22 · FIX · `PostgresSettings` (DE) không đọc `DE/.env`**
  Why: chỉ `Settings` cha có `env_file`; lớp con tạo bằng `default_factory` chỉ đọc biến môi trường thật ⇒ chạy ngoài Docker rơi về mặc định `group26`/`group26`.
  How: `src.persistence.database_url()` tự `load_dotenv(DE/.env)` (không ghi đè env thật). Chưa sửa `config.py` của DE (thuộc team DE); nếu code khác cần đọc `.env` ngoài Docker sẽ gặp lại.

- **2026-10-22 · FIX · `ChordLabel.display_name` (DE) gộp `Cmaj9` và `C9` thành "C9"**
  Why: `major+nat9` và `dominant+nat9` cùng ra "C9" (tương tự nat11/nat13) — sai nhạc lý, ảnh hưởng chế độ Precise.
  How: contract dùng `chord_symbol()` riêng (major + 9/11/13 ⇒ `maj9/11/13`); **chưa sửa `display_name` của DE** vì thuộc team DE/AI — cần báo họ. Ngoài ra từ vựng DE chưa biểu diễn được `G9sus4` (ví dụ của FR-14): `sus` chỉ có "Csus"/"Gsus9"; Basic/Precise ở FE phải làm trên trường có cấu trúc.

- **2026-10-22 · FIX · `crystaldba/postgres-mcp` không chạy được trên Windows máy này**
  Why: bản mới (0.3.0) phụ thuộc `pglast==7.2.0` không có wheel Windows ⇒ `uvx` lùi về bản 0.1.0 là một package khác (nhận DSN qua `argv[1]`); khi thả `mcp` mới nhất thì lỗi `Server has no attribute 'list_resources'`.
  How: dùng `@bytebase/dbhub` (npx, DSN qua env `DSN`). Chỉ-đọc được đảm bảo bằng quyền DB của role `chordsense_ro` (chỉ `SELECT`), không dựa vào cờ của MCP.

## Môi trường (ghi nhận 2026-10-22)

- Máy dev Windows: Node 22, npm 12, Python 3.13.5, ffprobe 8.0, git, `uv` 0.13.5 (cài bằng `pip install uv` ngày 2026-10-22), PostgreSQL 18 (service `postgresql-x64-18`, `psql` chưa trên PATH). **Chưa có**: Docker (user sẽ cài), redis-server.
- `landing_page/` là JSX đơn khối không có test; FE mới đặt ở `web/` (Q1 đã chốt).
- Plugin `superpowers@claude-plugins-official` bật ở project scope (`.claude/settings.json`); MCP khai báo trong `.mcp.json` (cần user duyệt lần đầu). Trên Windows MCP chạy bằng `npx` phải bọc `cmd /c`.

- **2026-10-27 · ADR · M3 Practice Workspace (D1–D8 của kế hoạch M3)**: audio qua *ticket* ký ngắn hạn (`POST /charts/{id}/audio-ticket`, `GET …/audio` hỗ trợ Range); `<audio>` phát trực tiếp (`preservesPitch`), `AudioContext` chỉ cho metronome/count-in và dùng chung một instance (`practice/audio.ts`). `PracticeController` (`practice/controller.ts`) là cổng duy nhất cho seek/step/skip/loop; `onJump` là tín hiệu reset của metronome. Gate Free/Pro chỉ ở FE (`entitlements.ts`, Pro = paid|teacher|student); loop chưa lưu cloud (hoãn M4).
  Why: ghi lại để M4 không phải suy lại. How: đổi quyền ⇒ sửa `entitlements.ts` + thêm kiểm 403 phía BE khi có endpoint cần chặn.
- **2026-10-27 · NFR · Số đo M3** (máy dev Windows 11, headless, 3 lượt × 20 s + 405 ô; ngày 2026-10-27): NFR-01 độ lệch ô sáng so với đồng hồ audio p95 = 0 ms (cùng đồng hồ); độ trễ lật ô (flip lag) p95 Chromium 15–17 ms @60 fps, Firefox 34–38 ms (currentTime của Firefox nhích ~40 ms/bước) — đều ≤ 100 ms. NFR-04: click metronome lệch lưới tối đa 0.14 ms (Chromium và Firefox, OfflineAudioContext, 32 beat); loop wrap: playhead không bị thấy quá B (0 ms ≤ 100). **Chưa đo/chưa làm:** YouTube/SoundCloud thật (D6), nghe thử 0.75× bằng tai, React Profiler/trace. Cần người chạy tay.
- **2026-10-27 · RULE · e2e M3**: demo `blues_f` chỉ có 12 ô nên loop e2e là ô 9–12 (plan ghi 9–16). Pro trong e2e được giả bằng cách vá `role` của phản hồi `/auth/register` (gate nằm ở FE). Mất vị trí khi ticket hết hạn không tái tạo được trong trình duyệt thật ⇒ chỉ kiểm bằng unit test của `HtmlAudioTransport`; e2e kiểm xin ticket mới và phát lại được. Phát lại/tạm dừng bằng phím: chờ nút đổi nhãn trước khi bấm lần hai (state React trễ hơn player).
- **2026-10-27 · ADR · M4 Harmony & chỉnh hợp âm**: một engine hoà âm duy nhất ở TS (`web/src/harmony/`: `symbol`, `spell`, `roman`, `scales`, `equivalents`, `describe`), Python chỉ parse/validate (`DE/src/analysis_contract/symbols.py`); cả hai khoá bằng `contracts/fixtures/harmony/{symbols,harmony}_golden.json`. Chỉnh sửa = `EventOverride` `set` trên chart phân lớp; `PATCH /charts/{id}/events` thay cả lớp override, khoá `version`, idempotent. Pro lưu tài khoản; Free (và Pro bị 403/409/mất mạng) giữ ở IndexedDB (`web/src/edit/`). Quy ước: La Mã đếm theo thang trưởng song song kể cả khoá thứ (`Cmaj7` ở La thứ = `♭IIImaj7`); một ký hiệu nhiều nhãn ⇒ nhãn chuẩn (dominant cho `7…`, minor cho `m7`); tên nốt viết theo khoá (`Bb`, không `A#`); F♯/D♯m viết bằng dấu thăng.
  Why: DE chỉ lưu sharp-canonical và không phân biệt `G7` major/dominant. How: đổi quy ước ⇒ sửa golden trước, rồi cả hai engine.
- **2026-10-27 · NFR · Số đo M4**: sửa một hợp âm trên chart 36 ô, Chromium, CPU throttle 4×, từ lúc bấm Áp dụng đến khi tên mới hiện: **bản production 10.6–15.4 ms** (NFR-03 ≤ 50 ms đạt); bản dev của Vite/React 70–145 ms vì React dev chậm hơn nhiều ⇒ ngưỡng chỉ được kiểm khi chạy `E2E_PREVIEW=1` với `npm run build && npx vite preview --port 5173 --strictPort`. Chart 400 ô nhịp (route giả lập), cùng điều kiện: **16–25 ms** (sau khi `buildGrid` dựng lại lưới, chỉ ô bị sửa được vẽ lại: `sameBar` trong `SmartGrid`). Phần tính thuần (400 event) ở vitest ≈ 1 ms.
- **2026-10-27 · ADR · Tempo đo từ audio**: engine mock dùng `beat_tracker.py` (librosa) cho `beat_grid` + `duration_ms` của file tải lên; `warm_up()` chạy nền khi server khởi động vì lần gọi đầu tốn vài giây (numba). Giới hạn: luôn 4/4; tempo gập vào 70–180 BPM; pha ô nhịp chọn theo beat mạnh nhất trong 4; chưa thử trên nhạc thật 114 BPM (bài \"Đại lộ mặt trời\"). Cần nút chỉnh tay BPM/dịch beat đầu nếu dò sai.
- **2026-10-28 · ADR · Mô hình nhịp & cấu trúc bài (spike Task 6)**: chọn **Beat This!** (`beat-this` 1.1.0, checkpoint `final0`, CPJKU) cho beat + downbeat; **All-In-One** (`all-in-one-infer` 3.1.0, `harmonix-all`) chỉ để gán **phần bài**, chạy **nền sau khi chart đã mở** (Task 21), không dùng cho beat. Extra `rhythm` trong `DE/pyproject.toml` (torch/torchaudio CPU lấy từ index `pytorch-cpu`, `explicit = true`); dev env sync bằng `uv sync --extra rhythm --extra beats --extra api --extra db --extra jobs`. Script đo: `DE/scripts/eval_rhythm.py --model {beat_this,allin1} --audio-dir <dir> [--reference <wav>]` (không được import từ code sản phẩm).
  Số đo (máy dev Windows 11, CPU 12 luồng, 2026-10-28; 9 bài tổng hợp của `gen_rhythm_audio.py`, qua `build_rhythm`; downF = F-measure downbeat 70 ms; giây = wall/bài):

  | bài | Beat This! meter · downF · s | All-In-One meter · downF · s |
  | :-- | :-- | :-- |
  | 4_4 | đúng · 0.970 · 2.8 | sai (12/8) · 0.968 · 35.7 |
  | 3_4 | sai (ô 1–2 phách) · 0.516 · 2.8 | sai (9/8) · 1.000 · 34.9 |
  | 6_8 | sai (18/8, bắt móc đơn) · 0.844 · 2.9 | sai (12/8) · 0.621 · 35.3 |
  | 12_8 | sai (2/4, hemiola) · 0.526 · 7.1 | sai (3/4) · 0.667 · 106.6 |
  | 7_8 | sai (vụn) · 0.410 · 2.8 | sai (12/8) · 0.552 · 34.3 |
  | meter_change | sai (trễ 4 ô sau ô 3/4) · 0.842 · 2.6 | sai · 0.600 · 32.4 |
  | tempo_change | sai (thêm 1 phách → ô 5/4) · 0.944 · 2.7 | sai (12/8) · 0.971 · 33.9 |
  | drumless_intro_4_4 | sai (bắt phách trong pad) · 0.857 · 2.7 | sai (12/8) · 1.000 · 31.9 |
  | silence | unknown (đúng) · 2.6 | unknown (đúng) · 20.7 |
  | **Bài mẫu "Đại lộ mặt trời"** (271.6 s) | 4/4, **114.50 BPM**, downbeat **16.843 s** (cổng 16.840 ± 0.070 đạt), 13–17 s wall / 75–84 s CPU | 4/4, 113.21 BPM, downbeat 16.840 s, **322 s wall / 1413 s CPU** (Demucs) |

  Bài mẫu: cả hai mô hình và tiếng snare (17.381/18.435/19.489 s) đặt phách 1 ở 16.84 s ⇒ owner chốt mốc **16.840 s** (thay 17.000). Trước 16.84 s Beat This! có 11 phách từ 10.50 s và `build_rhythm` dựng 3 ô (10.50/12.61/14.73, đúng lưới 114 BPM); All-In-One có ô từ 8.38 s (DBN giải mã liên tục qua intro). All-In-One trên bài mẫu cho intro@8.4, verse@33.7, chorus@77.9, solo@113.7, verse@130.5, chorus@157.9, solo@193.7, chorus@210.5 (hợp lý, chưa đối chiếu owner); trên bài tổng hợp chỉ ra một `intro` cả bài.
  Why: Beat This! nhanh (≈ 13 s cho bài 4.5 phút, hạn job 300 s), phách chính xác trên nhạc thật, không có prior về số phách/ô. All-In-One vượt hạn job và DBN của nó cố định `beats_per_bar=[3, 4]` (không thể ra 6/8 hai phách hay 7/8) nên chỉ hợp làm nhãn phần bài chạy nền.
  How: **Cài trên Windows** — `uv` lấy torch `2.15.0+cpu`/torchaudio `2.11.1+cpu` từ `https://download.pytorch.org/whl/cpu`; madmom-infer/demucs-infer có wheel thuần, không cần NATTEN hay compiler. **Trọng số Beat This!**: URL trong package (`https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt`) trả HTTP 500 (`Bruteforce MaxDelayReached`) trên máy này ⇒ tải tay: `curl -L -u 7ik4RrBKTS273gp: -o "%USERPROFILE%\.cache\torch\hub\checkpoints\beat_this-final0.ckpt" https://cloud.cp.jku.at/public.php/webdav/final0.ckpt` (77.3 MB, sha256 `8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331`); `load_checkpoint("final0")` tự tìm trong cache torch hub. **Trọng số All-In-One**: HF `taejunkim/allinone` (8 fold, ~11 MB, `~/.cache/huggingface/hub`, Windows cảnh báo không có symlink — vô hại) + htdemucs `955717e8-8726e21a.th` (~80 MB, `~/.cache/demucs-infer`). **Licence**: code của cả hai đều MIT (demucs-infer, madmom-infer theo package); licence riêng của trọng số **chưa kiểm** (All-In-One train trên Harmonix Set). **Adapter (Task 7)**: đọc audio bằng `soundfile` (tránh `torchaudio.load`), `Audio2Frames(...)(signal, sr)` → logits 50 fps, `Postprocessor("minimal")` → giây; activation downbeat/beat = sigmoid logits, max ±2 frame quanh phách; **tinh chỉnh dưới frame** (parabol qua logit i−1, i, i+1), nếu không median khoảng phách lượng tử 20 ms ⇒ bài mẫu ra 115.38 BPM (trượt ±1). **Giới hạn**: downbeat thô sai ở nhịp ghép/lẻ, đổi nhịp, đổi tempo (đo trên) ⇒ Task 20 viết bộ giải mã Viterbi trên activation; cả hai mô hình bắt phách cả trong intro không trống ⇒ chỉ dựng ô từ đoạn đủ tin cậy (Task 20); `beat_division` của `build_rhythm` quyết x/4 hay x/8 trên bằng chứng rất yếu (độ tin 0.06 với phách rung ±20–30 ms của All-In-One trên click 4/4; ±20 ms làm `drumless_intro` lật 3/4 ↔ 9/8) ⇒ cần ngưỡng tin cậy (Task 20). Bộ dữ liệu công khai (GTZAN-rhythm, Ballroom, Harmonix, SALAMI) chưa đo.
