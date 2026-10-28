# Nhận diện nhịp & cấu trúc bài + bố cục luyện tập mới — Thiết kế

> Ngày: 2026-10-28 · Branch: `tienkee` · Trạng thái: chờ duyệt
> Phần của đợt "M4 P2 + làm lại giao diện luyện tập". Thứ tự cả đợt: **(0) nhịp & cấu trúc → (1) bố cục mới** (tài liệu này) → (2) piano voicing + nghe hợp âm → (3) thư viện hợp âm (4.6) → (4) hoà âm nâng cao (4.5) → (5) export (4.7). Mỗi phần sau có thiết kế riêng.
> Mockup đã chọn: `.superpowers/brainstorm/134-1793173349/content/` (`layout.html` → A, `waveform.html` → 1, `controlbar-v2.html`, `grid.html` → 3).

## 1. Ý định và lý do

So với các app cùng loại (ChordAI, Chordify, Capo), trang luyện tập hiện tại thiếu ba thứ người dùng cần khi đàn theo bài:

1. **Một dải tua theo hợp âm.** Người dùng tìm lại một đoạn **bằng cách nhìn hợp âm**, không phải bằng thời gian hay bằng tên phần của bài.
2. **Metronome dễ với tới.** Hiện nó là một khung nằm dưới đáy trang. Khi tập, người dùng **thường xuyên chỉnh tempo và loại nhịp** (4/4, 6/8...).
3. **Lưới ô nhịp đúng.** Hiện `beat_tracker.py` chỉ đo tempo rồi **gán cứng 4/4**. Chủ dự án nói rõ: *"Hệ thống cần phải nhận diện được BPM, loại nhịp của bài, từ đó mới có thể chia grid đúng. Không thể mặc định nhịp là 4/4 hoặc đoán mò được."*

Thành công nghĩa là: mở một bài 3/4 hoặc 6/8 thì lưới ra đúng số phách mỗi ô, metronome nhấn đúng phách, nhãn phần bài (intro/verse/chorus...) hiện ở đầu đoạn. Khi máy sai, người dùng sửa được trong vài thao tác và lần sau mở lại vẫn giữ.

## 2. Mục tiêu / Không làm / Tuyệt đối tránh

**Mục tiêu**
- G1. Nhận diện từ audio: beat, phách 1 (downbeat), BPM, loại nhịp. Hỗ trợ bài **đổi nhịp hoặc đổi tempo giữa chừng**.
- G2. Nhận diện cấu trúc bài: ranh giới và nhãn từng phần (intro, verse, chorus, bridge, solo/inst, outro).
- G3. Người dùng sửa được nhịp và cấu trúc bằng **cả hai cách** (chủ dự án chọn "cả hai"):
  - *Kiểu Chord ai:* chọn loại nhịp đúng hoặc gấp đôi/giảm nửa BPM, máy dò lại lưới theo lựa chọn đó.
  - *Kiểu Capo:* sửa tay. Dời phách 1 trái/phải, đặt số phách cho một ô, chèn chỗ đổi nhịp, sửa ranh giới và nhãn phần bài. Có "Về bản của AI" để xoá hết.
- G4. **Ai cũng sửa được** (chủ dự án xác nhận: "Free được sửa nhịp"). Free lưu trên máy (IndexedDB), Pro lưu vào tài khoản, giống sửa hợp âm ở M4.
- G5. Bố cục trang luyện tập kiểu DAW (mockup A), mục 4.

**Không làm trong tài liệu này**
- Piano voicing, nghe hợp âm, thư viện hợp âm, hoà âm nâng cao, export (các phần 2–5).
- Nhận diện hợp âm thật (M5). Hợp âm vẫn lấy từ fixture của engine mock, chỉ được đặt lại theo lưới mới.
- Bố cục riêng cho điện thoại. Màn hình hẹp chỉ cần xếp dọc và không vỡ (quyết định của tôi).
- Sóng âm cho nguồn YouTube/SoundCloud: không có audio nên không vẽ sóng.

**Tuyệt đối tránh**
- **Âm thầm giả định 4/4** (hay bất kỳ giá trị mặc định nào) khi máy không nhận diện được. `_fallback()` trả 120 BPM 4/4 như hiện nay là đúng loại lỗi chủ dự án không chấp nhận.
- Giấu sự không chắc chắn. Khi máy phân vân thì phải nói ra.
- Sửa nhịp làm mất hoặc xê dịch hợp âm. Hợp âm gắn theo **thời gian**, lưới chỉ là cách chia.

## 3. Phần 0 — Nhận diện nhịp & cấu trúc (backend `DE/`)

### 3.1 Đã chốt
- **Dựng ô nhịp từ các phách 1 thật**, không nội suy từ một con số tempo. Contract đã có `BeatGrid.downbeats_ms`, `web/src/grid/grid.ts` đã dựng ô từ đó.
- **Loại nhịp** suy ra từ số beat giữa hai phách 1, cộng một bước xét mỗi beat chia 2 hay chia 3 để tách nhịp đơn khỏi nhịp ghép (6/8 với 3/4 hay 2/4; 12/8 với 4/4).
- **Đổi nhịp/tempo giữa bài:** chia bài thành đoạn. Mỗi đoạn có loại nhịp và BPM riêng.
- **Độ chắc chắn đi kèm kết quả.** Khi không chắc thì có thêm lựa chọn thứ hai (ví dụ `3/4` kèm `6/8`). UI hiện "3/4 · hoặc 6/8?" để bấm đổi nhanh.
- **Không nhận diện được** (im lặng, quá ngắn, không có nhịp rõ): ghi kết quả là "chưa biết nhịp", **không** điền mặc định. UI hiện hợp âm theo thời gian, không có vạch nhịp, kèm lời mời chọn loại nhịp hoặc Tap tempo.
- **Contract mở rộng:** cần chỗ cho loại nhịp từng đoạn/từng ô, độ chắc chắn và lựa chọn thứ hai, danh sách phần bài (ranh giới + nhãn + độ chắc chắn), và trạng thái "chưa biết". Đây là thay đổi contract nên tăng `schema_version` và cập nhật golden/fixtures, `openapi.json`, `web/src/api/generated`. Chart cũ vẫn đọc được.
- **Lớp sửa của người dùng tách khỏi bản AI**, giống `ai_events` + `overrides`. Bản AI không bao giờ bị ghi đè, nên "Về bản của AI" chỉ là xoá lớp sửa. Pro ghi qua API có khoá `version` và gửi lại cùng nội dung không đổi gì. Free không gửi request ghi nào (kiểm bằng MSW như M4).

### 3.2 Để người làm quyết định
- **Chọn mô hình.** Ứng viên đã tìm được:
  - **Beat This!** (CPJKU, ISMIR 2024, MIT, gói `beat-this`): beat + downbeat, chạy bằng PyTorch (dự án đã có).
  - **All-In-One** (`allin1`, hoặc bản fork `all-in-one-infer` không cần build NATTEN trên Windows): beat + downbeat + tempo + **phần bài có nhãn**, một lần chạy.
  - Có thể kết hợp: Beat This! cho nhịp, All-In-One hoặc phương pháp khác cho cấu trúc.

  Làm một spike so sánh trên bộ bài thử (mục 6) rồi chọn. Kiểm tra giấy phép và cách cài trên Windows + Python 3.11 trước khi đưa vào phụ thuộc. Đặt vào nhóm phụ thuộc tuỳ chọn như nhóm `beats` hiện có.
- Cách "dò lại theo loại nhịp người dùng chọn": tính lại từ beat và độ mạnh phách 1 đã lưu, hay chạy lại mô hình. Yêu cầu duy nhất: Free không lưu gì lên server.
- Hình dạng chính xác của phần mở rộng contract và của lớp sửa.
- Chạy ở đâu: trong `MockAnalysisEngine` thay `beat_tracker.py`, hay thành một bước riêng mà engine thật ở M5 dùng lại. Tôi nghiêng về bước riêng.
- Thời gian chạy phải nằm trong ngân sách job hiện có (`INGEST_JOB_DEADLINE_S` = 300 s) và chạy ngoài event loop như `619eab9`.

### 3.3 Chart cũ
Chart phân tích trước khi có phần này mang lưới 4/4 gán cứng. Quyết định của tôi: chart nào còn audio trong `DATA_DIR` thì có nút "Nhận diện lại nhịp"; chart không còn audio thì giữ lưới cũ, kèm ghi chú "nhịp chưa được nhận diện".

## 4. Phần 1 — Bố cục luyện tập mới (frontend `web/`)

Từ trên xuống, theo mockup A:

### 4.1 Thanh điều khiển (gọn kiểu Ableton)
- **Hàng chính:**
  - ⏮ / ▶ / thời gian hiện tại / tổng.
  - **Click** bật/tắt kèm **đèn phách**: số đèn bằng số phách của ô đang phát, phách nhấn màu khác.
  - **BPM**: −/+, cuộn chuột, kéo dọc, gõ số, **Tap**.
  - **Loại nhịp ▾**: 2/4, 3/4, 4/4, 5/4, 6/8, 7/8, 12/8.
  - Count-in, tốc độ, Loop, giọng, Basic/Precise, pop/jazz, ▾ mở rộng.
- **Hàng mở rộng ▾:** một **hàng ngang ngay dưới thanh**, không phải hộp nổi (chủ dự án yêu cầu). Chứa: Theo bài / Tự đặt, tiếng click, âm lượng, chỉnh lệch ±250 ms.
- **Ý nghĩa BPM và loại nhịp theo chế độ** (quyết định của tôi):
  - *Theo bài*: hai ô này hiển thị và **sửa nhịp của bài** (cách sửa kiểu Chord ai ở G3), nên lưới đổi theo.
  - *Tự đặt*: hai ô này chỉ đổi tiếng click để tập, bài và lưới giữ nguyên.
- Bài nhiều đoạn: thanh hiện BPM và loại nhịp **của đoạn đang phát**.
- Metronome *Theo bài* hiện là tính năng Pro (`songSyncMetronome`). Vì vậy nhịp của bài còn hiện ở một **chip riêng cạnh "Giọng"** (ví dụ `3/4 · hoặc 6/8?`), luôn là nhịp của bài, ai cũng bấm để sửa được. Đây là quyết định của tôi để Free sửa được nhịp mà không đụng gate metronome.
- Metronome nhấn theo nhịp: 6/8 nhấn phách 1 và 4, 12/8 nhấn 1-4-7-10. Nhịp lẻ như 7/8 nhấn theo nhóm do mô hình đưa ra; nếu không có thì nhấn phách 1. Count-in dùng nhịp của ô đầu tiên được phát.
- Giữ nguyên mọi hành vi metronome đã có (`020304d`, `fb8c670`): chỉ kêu khi bài phát, đếm theo vị trí bài, gate Free/Pro hiện có.

### 4.2 Dải sóng âm cận cảnh (kiểu ChordAI)
- Thấy khoảng 4–8 giây. **Playhead đứng giữa**, sóng và hợp âm trôi qua.
- Thước thời gian ở trên. **Nhãn hợp âm to**, đặt đúng chỗ hợp âm bắt đầu, dễ đọc khi đang chơi. Có vạch nhịp/phách mờ.
- **Kéo ngang để tua.** Khi đang phát, kéo xong thì phát tiếp từ chỗ thả.
- Dữ liệu sóng: server tính sẵn đỉnh sóng (peaks) từ audio đã chuẩn hoá, cho file tải lên và bài demo. YouTube/SoundCloud: dải vẫn có thước và nhãn hợp âm, không có sóng.
- Không vẽ lại cả React mỗi khung hình: giữ quy tắc rAF + DOM như `usePlayhead`/`SmartGrid` (NFR-01).

### 4.3 Lưới lead sheet lai (mockup `grid.html`, cách 3)
- **4 ô mỗi dòng**, có số ô, vạch nhịp, **vạch phách mờ** theo số phách của từng ô.
- **Hợp âm đặt đúng phách nó bắt đầu**, Roman numeral bên dưới (giữ kiểu hiển thị pop/jazz của M4). Ô lặp lại y hệt ô trước thì ghi **"%"**.
- **Đổi nhịp:** ghi số nhịp mới ở đầu ô đổi, như bản nhạc.
- **Nhãn phần bài** (ví dụ `[A] Verse`) ở đầu đoạn. Một phần mới luôn bắt đầu ở dòng mới. Nhãn lấy từ một bộ từ cố định (intro, verse, pre-chorus, chorus, bridge, solo, instrumental, outro), có thể kèm số thứ tự ("Verse 2"), dịch theo i18n. Chữ cái `[A]/[B]` gán theo phần có cùng nhãn. Đây là quyết định của tôi.
- Playhead chạy ngang trong ô đang phát. Lưới tự cuộn để dòng đang phát luôn trong màn hình.
- Giữ mọi tương tác hiện có: bấm để tua, kéo để chọn loop, sửa hợp âm. Nút "Sửa hợp âm" riêng bỏ đi, thay bằng bấm đúp hoặc menu chuột phải trên ô; menu này cũng chứa các thao tác sửa nhịp/phần bài kiểu Capo. Điều khiển bằng bàn phím phải làm được mọi việc chuột làm được.
- NFR-03 vẫn áp dụng: sửa một hợp âm trên chart 400 ô ≤ 50 ms (đo 4× CPU throttle, bản production). Thêm: sửa nhịp một ô cũng ≤ 50 ms.

### 4.4 Khung piano
Chừa chỗ ở đáy, thu gọn được. Nội dung thuộc phần 2.

## 5. Ràng buộc
- Quy tắc dự án (`CLAUDE.md`, `AGENTS.md`): TDD trước, mọi lệnh qua `rtk`, commit nhỏ, không đẩy lên remote.
- Không thêm phụ thuộc runtime cho `web/`. Phụ thuộc Python mới chỉ nằm trong nhóm tuỳ chọn.
- Hiển thị tên nốt/hợp âm theo khoá như M4 (`Bb`, không `A#`).
- i18n vi/en cho mọi chuỗi mới.

## 6. Kiểm chứng
- **Bộ bài thử có đáp án**, gồm ba nguồn:
  1. **"Đại lộ mặt trời"** (đáp án do chủ dự án cung cấp): **4/4, 114 BPM, phách 1 đầu tiên ở giây 17**. Trước đó là đoạn intro chưa có trống và nhịp lấy đà, không tính. Kiểm: loại nhịp = 4/4; BPM trong 114 ± 1 (không chấp nhận 57 hay 228); có một downbeat cách 17,0 s không quá 70 ms. Phần trước giây 17 không được dựng thành ô nhịp đoán mò: hoặc máy dò được phách thật, hoặc để trống (không vạch nhịp). File audio không có trong repo, chủ dự án đưa khi chạy kiểm; không commit file này.
  2. **Audio tổng hợp có đáp án sẵn** (tạo bằng script, nằm trong repo): 4/4, 3/4, 6/8, 12/8, 7/8, một bài đổi nhịp, một bài đổi tempo, một bài im lặng (phải ra "chưa biết nhịp").
  3. **Bộ dữ liệu công khai có ghi chú** (ví dụ GTZAN, Ballroom; cấu trúc bài: Harmonix hoặc SALAMI): chỉ tải về máy để đo, **không** đưa vào repo.
  
  Đáp án gồm loại nhịp, vị trí phách 1 và các phần bài.
- **Đo và ghi vào `memory.md`:** tỉ lệ đúng loại nhịp, sai số phách 1, độ khớp ranh giới phần bài. Tiêu chí đạt chọn sau spike, trước khi tích hợp.
- Contract test cho kết quả mới, golden cho nhịp ghép/nhịp lẻ, test "không bao giờ có mặc định 4/4".
- E2E Playwright: mở bài 3/4 và 6/8, lưới và đèn phách đúng; sửa loại nhịp rồi reload thì vẫn giữ (Free: IndexedDB; Pro: tài khoản); kéo dải sóng để tua.

## 7. Các quyết định tôi tự đưa ra (chủ dự án kiểm tra khi đọc)
1. Bộ thử ngoài "Đại lộ mặt trời": audio tổng hợp trong repo + bộ dữ liệu công khai chỉ dùng trên máy.
2. BPM/loại nhịp trên thanh sửa nhịp của bài ở chế độ *Theo bài*, chỉ đổi click ở *Tự đặt*.
3. Không nhận diện được ⇒ hiện hợp âm theo thời gian, không có vạch nhịp, mời người dùng chọn.
4. Chart cũ: còn audio thì có nút nhận diện lại, không còn thì giữ lưới cũ kèm ghi chú.
5. Bỏ nút "Sửa hợp âm" riêng, chuyển vào thao tác trên ô.
6. Không làm bố cục riêng cho điện thoại.
7. Phần mới luôn bắt đầu ở dòng mới trong lưới.
8. Chip "nhịp của bài" cạnh Giọng để Free sửa nhịp không cần metronome *Theo bài*.
9. Nhãn phần bài dùng bộ từ cố định + số thứ tự.
10. Lớp sửa nhịp/phần bài dùng chung `version` với lớp sửa hợp âm của chart hay khoá riêng: người làm quyết, miễn hai thiết bị sửa cùng lúc vẫn ra 409 thay vì ghi đè.
