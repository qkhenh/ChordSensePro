# Master Plan & Danh Sách Đầu Việc Còn Tồn Đọng (AI + Báo Cáo)

> **Cập nhật lần cuối:** `2026-12-17`  
> **Mục tiêu:** Gom toàn bộ các việc đã làm & còn dở từ các plan/checklist cũ (`20_DE_training_plan.md`, `80_plan_v6_full_retrain.md`, `ai_checklist.md`, `todo_update_report.md`, `change_log.md`) và đợt sửa báo cáo LaTeX vào **1 file quản lý duy nhất** theo thứ tự ưu tiên `P0 → P3`.  
> **Lưu ý quan trọng (`2026-12-17`):** User đã **xóa các file checkpoint PyTorch `best.pt` cũ** do dự định **train lại bản `Model v7` mới** (làm từ từ sau khi xong giai đoạn bận hiện tại). Hiện trên máy giữ lại các file `.onnx` đã export (`model_v5_1_fullsong_p3.onnx`, `model_v6_fullsong_p3.onnx`, ...) và bộ dataset `DE/data/export/{v2,v3,v4}`.

---

## P0 — Sửa Báo Cáo LaTeX ([`latex_last_project/main.tex`](file:///d:/qkhenh/Project/ChordSensePro/latex_last_project/main.tex) → [`main.pdf`](file:///d:/qkhenh/Project/ChordSensePro/latex_last_project/main.pdf)) ✅ ĐÃ XONG

- [x] **P0.1 — Chốt mốc phiên bản cho báo cáo:** Đã chốt nâng toàn bộ báo cáo lên bản mới nhất (`Model v6` / `Dataset v4` / Clean Architecture `AI/ai/`).
- [x] **P0.2 — Đồng bộ thông số LoRA:** Đã sửa nhất quán `Table 7`, `§3.1`, `§7.2`, `Table 48` (`v6`: Controlled LoRA `r=16, alpha=32` tầng `8..21`; `v5.1`: `r=32, alpha=64` 24 tầng).
- [x] **P0.3 — Xóa nội dung cũ sót từ v2/v4:** Đã đổi sạch toàn bộ `madmom` → `Beat This!` và gỡ bỏ `"Cascaded 3-Head LoRA"`.
- [x] **P0.4 — Sửa bảng Training Configuration:** Đã cập nhật đúng 3 pha của `Model v6` (`v6_20s_p1/p2.yaml`, `v6_fullsong_p3.yaml`) và ghi chú chính xác `v5.1` (Phase 3 chạy 5 epochs ~22.6 phút/epoch = ~113 phút).
- [x] **P0.5 — Sửa bảng Evaluation & `NFR-11`:** Tách rõ `Val` vs `Test`, lấy số từ **1 checkpoint duy nhất** (`v3` E10, `v4` E23, `v5.1` E2), bổ sung benchmark tối ưu `AI/ai/` trên `model_v6_fullsong_p3.onnx`, sửa lại `NFR-11` (`48.07%` 4-part / `51.49%` 3-part trên val vs `81.1%` manual song-level review).
- [x] **P0.6 — Cập nhật Serving `AI/ai/`, TikZ & Compile `lualatex`:** Đã biên dịch sạch bằng `lualatex` + `biber` (`105` trang, 0 lỗi, kiểm tra trực quan không tràn viền / không đè chữ).

---

## P1 — Kế Hoạch Train `Model v7`, Evaluate Tập Test & Nghiệm Thu Model (Làm Từ Từ Sau)

> Vì checkpoint PyTorch `best.pt` của `v5.1`/`v6` đã bị xóa để chuẩn bị train **`Model v7`**, phần evaluate tập `test` 647 bài và log CSV đầy đủ sẽ gắn trực tiếp vào đợt `Model v7` (hoặc viết script đánh giá bằng `.onnx` trên `DE/data/export/v4/test` nếu muốn chấm nhanh trước).

- [ ] **P1.1 — Lập plan & train lại `Model v7` (lưu giữ đầy đủ `best.pt` + `results_v7.csv`):**
  - Mở rộng thêm dữ liệu piano Việt Nam & hợp âm jazz/altered hiếm (`b13`, `#11`, `alt`).
  - Lưu lại trọn vẹn `results_v7_p1/p2/p3.csv` và giữ `best.pt` để chạy evaluate chính thức trên tập `test` 647 bài (`DE/data/export/v4/test`).
  - Báo cáo đầy đủ từ **1 checkpoint `best.pt` duy nhất** (`root_acc`, `skel14_acc`, `quality_f1_macro`, `ext_f1_macro`, `bass_slash_f1`, `chord_acc`, `chord_no_bass_acc`, `sixth_chord_f1`, `short_passing_chord_f1`) để cập nhật vào báo cáo cuối cùng.
- [ ] **P1.2 — Benchmark ONNX v6/v7 trên RTX 3050 & chạy Golden Songs:**
  - Đo peak VRAM RTX 3050 (`<= 2.2 GB`) khi chạy full pipeline (Demucs streaming + ONNX CUDA) và hoàn thành `"Thêm ONNX Phase 2 benchmark"` ([`todo_update_report.md`](file:///d:/qkhenh/Project/ChordSensePro/AI/markdown/todo_update_report.md#L65)).
  - Chạy [`AI/scripts/eval_golden_songs.py`](file:///d:/qkhenh/Project/ChordSensePro/AI/scripts/eval_golden_songs.py) kiểm chứng hồi quy trên *Rồi Em Sẽ Gặp Một Chàng Trai Khác*, *Một Ngàn Nỗi Đau*, *Phép Màu*.
- [ ] **P1.3 — Dọn trạng thái checkbox cũ đã làm xong trong repo:**
  - Đánh dấu `[x]` cho Chặng 1 & Chặng 2 trong [`80_plan_v6_full_retrain.md`](file:///d:/qkhenh/Project/ChordSensePro/AI/markdown/80_plan_v6_full_retrain.md#L297-L300) và các mục kỹ thuật đã xong ở [`ai_checklist.md`](file:///d:/qkhenh/Project/ChordSensePro/AI/markdown/ai_checklist.md#L22-L75).

---

## P2 — Nghe Kiểm Định Stem Separation, Tập Test Kiểm Tay & Calibration

- [ ] **P2.1 — Nghe so sánh các model tách tiếng qua Web UI mới:**
  - Tải trước weights (`cd AI ; python stem_ui.py --download-models`), chạy `python stem_ui.py` (cổng `5050`) và `python test_ui.py` (cổng `5000`, chọn riêng bộ cắt tiếng cho Model A & B) để chốt model tách âm mặc định tốt nhất trên nhạc Ballad/Piano.
- [ ] **P2.2 — Đánh giá theo nguồn (`JAAH` vs `Hooktheory`) & tập hợp âm màu kiểm tay:**
  - Nghe kiểm tra timeline từng nguồn bằng `DE/scripts/listen_samples.py` ([`20_DE_training_plan.md`](file:///d:/qkhenh/Project/ChordSensePro/AI/markdown/20_DE_training_plan.md#L588), [`ai_checklist.md`](file:///d:/qkhenh/Project/ChordSensePro/AI/markdown/ai_checklist.md#L38-L61)).
  - Xuất báo cáo phân tích lỗi theo nguồn và theo lớp hiếm / hợp âm `6` / altered (có thể viết script chạy bằng `.onnx` hoặc `v7 best.pt`).
- [ ] **P2.3 — Temperature Calibration & Top-2/3 Beam Search:**
  - Hiệu chỉnh nhiệt độ softmax trên tập `val` và thêm tùy chọn trả top-2/3 phương án hợp âm có tổng xác suất `>= 0.9` ([`ai_checklist.md`](file:///d:/qkhenh/Project/ChordSensePro/AI/markdown/ai_checklist.md#L105)).

---

## P3 — Tích Hợp BE/FE & Đồng Bộ Tài Liệu Dự Án

- [ ] **P3.1 — Chốt hợp đồng API với BE/FE (khi tạo thư mục `BE/` và `FE/`):**
  - Thống nhất cờ `reliable`, `silent`, bảng `CHORD_SUFFIX` (6 lớp quality có `sus2`, `sus4` và xử lý `dim7`), và dọn `song_analysis` / `user_analytics` / `ingest_service` cũ ([`ai_checklist.md`](file:///d:/qkhenh/Project/ChordSensePro/AI/markdown/ai_checklist.md#L81-L84)).
- [ ] **P3.2 — Cập nhật các tài liệu báo cáo/hệ thống khác:**
  - Cập nhật [`DE/markdown/18_DE_AI_chordsense.md`](file:///d:/qkhenh/Project/ChordSensePro/DE/markdown/18_DE_AI_chordsense.md) và các tài liệu dự án cũ còn nhắc bản v2/v4 ([`todo_update_report.md`](file:///d:/qkhenh/Project/ChordSensePro/AI/markdown/todo_update_report.md#L55-L63)).
  - Bổ sung 8 citation web blog còn thiếu trong `latex_last_project/citations.bib` (`nextjs_layouts`, `asyncpg_readme`, `asyncpg_psycopg_blog`, `fiber_benchmarks`, `fastapi_benchmarks`, `modular_monolith_blog`, `chrome_webmidi`, `webkit_mediarecorder`) để hết cảnh báo undefined citation ở Chương 2/4.
