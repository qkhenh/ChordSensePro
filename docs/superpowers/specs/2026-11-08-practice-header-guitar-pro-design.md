# Thanh điều khiển kiểu Guitar Pro + vòng lặp A–B kiểu Ableton — Thiết kế

> Ngày: 2026-11-08 · Branch: `tienkee` · Trạng thái: chờ owner duyệt
> Mockup đã chốt: `.superpowers/brainstorm/1724-1794153924/content/header-gp-v2.html` (thanh chính, biểu tượng Lucide) và `loop-placement.html` → **A** (thanh cả bài có ngoặc lặp).
> Thay cho phần "Thanh điều khiển" (§4.1) của `2026-10-28-rhythm-structure-and-practice-layout-design.md`; các phần khác của tài liệu đó giữ nguyên.

## 1. Ý định và lý do

Owner thử trang luyện tập mới (2026-11-08) và thấy control bar **rối mắt**: hai hàng nút chữ, mọi thứ dồn chung (tốc độ, loop, Cơ bản/Chi tiết, Pop/Jazz, Hòa âm, giọng, loại nhịp…), và **màu xanh ngọc/xám không ăn với hệ thống** (tím thương hiệu).

Trong lúc đàn, owner chỉ bấm liên tục: **Phát/Dừng, bật metronome, đặt tempo, âm lượng bài, Loop**. Phần còn lại chỉnh một lần lúc đầu. Mẫu owner muốn theo là **header của Guitar Pro 8**: một hàng mảnh, nút là biểu tượng, ở giữa có một "màn hình" gom thông tin bài; cài đặt ít dùng nằm sau biểu tượng nhỏ. Vòng lặp làm **như Ableton**: đặt điểm đầu/điểm cuối trên một thước, nút Loop chỉ bật/tắt.

Thành công nghĩa là: nhìn thanh thấy ngay 5 việc hay làm, không phải đọc chữ; cả trang cùng một bộ màu và một bộ biểu tượng với phần còn lại của ứng dụng; đặt một vòng lặp từ ô 9 đến ô 17 bằng một lần kéo.

## 2. Mục tiêu / Không làm / Tuyệt đối tránh

**Mục tiêu**
- G1. Thanh chính một hàng (màn hình rộng), biểu tượng Lucide, màu của hệ thống.
- G2. "Màn hình" giữa kiểu Guitar Pro gom thông tin bài.
- G3. Cài đặt ít dùng chuyển vào khung nhỏ mở từ biểu tượng ở góc phải.
- G4. Vòng lặp A–B kiểu Ableton trên một thanh cả bài; nút Loop chỉ bật/tắt.

**Không làm**
- Không đổi lưới lead sheet, dải sóng âm, menu ô nhịp, cách lưu chỉnh sửa (đã xong ở Task 11–19), trừ chỗ nối với vòng lặp mới.
- Không đổi quyền Free/Pro (tốc độ, Theo bài, count-in vẫn là Pro).
- Không làm khung piano (phần 2); biểu tượng piano chỉ mở/đóng chỗ trống đã có.
- Không virtualize lưới (việc hiệu năng riêng).

**Tuyệt đối tránh**
- Biểu tượng nói sai nghĩa (owner đã bác bàn tay cho Tap, đồng hồ cát cho count-in). Chỗ nào không có hình rõ nghĩa thì dùng **chữ ngắn**.
- Trộn bộ biểu tượng hay màu ngoài hệ thống (teal/slate tự chế như bản hiện tại).
- React render lại mỗi khung hình (NFR-01): thời gian, số ô, đèn phách, vạch phát trên thanh cả bài đều ghi thẳng vào DOM.

## 3. Hệ thống hình ảnh

- **Màu** (token có sẵn trong `web/src/index.css`): nền `surface #04040f`; khung kiểu kính mờ (nền trắng 5%, viền trắng 10%); **nút đang bật / được chọn: tím** (`brand-purple` nền 25%, viền `brand-purple-light`); nút Phát tròn nền `brand-purple`; **cái gì "đang phát" (vạch, đèn phách hiện tại): `brand-cyan-light`**; phách nhấn: `brand-purple-light`; chữ phụ `slate-400`. Bỏ teal/slate-800 của bản hiện tại ở control bar, đèn phách, chip, menu ô nhịp và ô đang phát của lưới/dải sóng.
- **Biểu tượng**: `lucide-react` (cùng bộ với `landing_page/`), cỡ 18 px, nét 2, bo tròn. Thêm `lucide-react` vào `web/` (quyết định của Claude: là phụ thuộc mới duy nhất, cùng phiên bản với landing page).
- Mọi nút biểu tượng có `aria-label` và tooltip tiếng Việt/Anh (i18n).

## 4. Thanh chính (trái → phải)

| Nhóm | Thành phần | Biểu tượng / chữ |
| :-- | :-- | :-- |
| Di chuyển | Về đầu bài · Lùi một ô · **Phát/Dừng** · Tới một ô | `SkipBack`, `StepBack`, `Play`/`Pause` (nút tròn tím), `StepForward` |
| Màn hình | xem §5 | — |
| Nhịp | Bật/tắt metronome · ô **BPM** · **Tap** | `Metronome`; ô số có nhãn "BPM"; chữ "Tap" |
| Phát lại | **Vòng lặp** · Tốc độ · Count-in | `Repeat`; `Gauge` + "1×" (bấm mở chọn 0.5×/0.75×/1×, Pro); chữ "Count-in" (sáng tím khi bật, Pro) |
| Âm lượng | âm lượng bài | `Volume2` + thanh trượt |
| Góc phải | Cài đặt metronome · Hiển thị hợp âm · Hòa âm · Piano | `SlidersHorizontal`; `CaseSensitive` ("Aa"); chữ "IV"; `Piano` |

- Lùi/Tới một ô làm đúng như phím ←/→ hiện có (`controller.stepBars`).
- Ô BPM như mockup: không còn nút −/+ trên thanh; chỉnh bằng gõ số, cuộn chuột (Shift: bước 0,1), kéo dọc (1 BPM / 4 px), phím ↑/↓ khi ô được chọn (Shift: 0,1), hoặc Tap. Ở chế độ Theo bài ô số chỉ đọc như hiện nay; ×2/÷2 nằm trong menu loại nhịp (§5).
- **Khung "Cài đặt metronome"**: Theo bài / Tự đặt (Theo bài là Pro; tắt khi chưa biết nhịp), loại nhịp cho chế độ Tự đặt, tiếng Gỗ/Beep/Hi-hat, âm lượng click, căn lệch −/+/↺.
- **Khung "Hiển thị hợp âm"**: Cơ bản/Chi tiết, Pop/Jazz.
- Khung nhỏ là popover neo dưới biểu tượng, đóng khi bấm ra ngoài hoặc Esc, mở/đóng bằng bàn phím; mỗi lúc chỉ mở một khung.
- Màn hình hẹp: cụm "Góc phải" xuống hàng thứ hai; không cuộn ngang ở 360 px. Khung video YouTube/SoundCloud vẫn ở bên phải thanh trên màn hình rộng, phía trên thanh cả bài trên màn hình hẹp.

## 5. "Màn hình" giữa (kiểu Guitar Pro)

Khung tối viền tím nhạt, hai dòng:
- Dòng 1: **tên bài** · **giọng** (ví dụ "C major").
- Dòng 2: **ô đang phát / tổng số ô** ("ô 9/87") · **loại nhịp của ô đó** · **thời gian / độ dài** · **đèn phách** (phách nhấn tím nhạt, phách hiện tại cyan).
- Thời gian, số ô, loại nhịp ghi thẳng vào DOM 4 lần/giây (như đồng hồ hiện nay); đèn phách do scheduler thắp (như hiện nay).
- **Loại nhịp là nút**: bấm mở menu chọn nhịp của bài (lưu như chỉnh sửa nhịp), ×2/÷2, "Về bản của AI (nhịp)" — thay `MeterChip`. Khi bộ nhận nhịp phân vân và người dùng chưa chọn, cạnh loại nhịp có "hoặc 6/8?" (một lần bấm để đổi).
- Dòng "Nhịp độ: … BPM" dưới tên bài và lời nhắc nhịp cũ/chưa biết nhịp (`RhythmNotice`) giữ nguyên chỗ dưới thanh.

## 6. Vòng lặp A–B kiểu Ableton

- **Thanh cả bài** ngay dưới thanh chính: cao ~26 px, cả bài từ đầu tới cuối, đánh số ô (thưa dần theo độ dài bài), vạch **cyan** cho vị trí đang phát (rAF, ghi DOM).
- **Tạo vòng**: kéo trên thanh cả bài → ngoặc tím từ A đến B; **luôn bám vạch ô** (A là đầu ô, B là cuối ô). **Chỉnh**: kéo tay nắm ở hai đầu ngoặc; kéo thân ngoặc để dời cả khoảng. **Bấm** (không kéo) trên thanh = tua tới đó.
- **Nút Loop** (`Repeat`) chỉ bật/tắt. Tắt thì khoảng A–B vẫn còn (ngoặc mờ đi), bật lại lặp đúng khoảng đó. Bấm Loop khi chưa có khoảng nào: lặp ô đang phát.
- Bên cạnh nút Loop hiện khoảng ("ô 9–17") khi có vòng lặp.
- **Lối tắt giữ nguyên**: kéo qua các ô trên lưới hợp âm (hoặc Shift+bấm hai ô) đặt cùng một vòng lặp đó và bật Loop; ngoặc trên thanh cả bài đổi theo, và ngược lại.
- Vòng lặp dùng `controller.loop` hiện có (quay lại A ≤ 100 ms sau B, NFR-04 giữ nguyên); tốc độ khi lặp vẫn theo quyền hiện tại.

## 7. Ràng buộc

- NFR-01: không React render mỗi khung hình (màn hình giữa, đèn phách, vạch phát thanh cả bài, dải sóng).
- NFR-03/NFR-04 như cũ (không làm chậm thêm việc sửa hợp âm; loop wrap ≤ 100 ms).
- Mọi chữ mới có trong cả `vi` và `en` của `web/src/i18n/messages.ts`.
- Bàn phím làm được mọi việc chuột làm (popover, ngoặc lặp: ←/→ dời đầu đang chọn một ô).
- Các test hiện có của ControlBar/PracticePage/e2e được chuyển theo nút mới (tên nút đổi chỗ vào popover), không xoá hành vi nào đang được test.

## 8. Các quyết định Claude tự đưa ra (owner kiểm khi đọc)

1. Thêm `lucide-react` vào `web/` (phụ thuộc mới duy nhất).
2. Thêm hai nút Lùi/Tới một ô (theo mẫu Guitar Pro), cùng hành vi phím ←/→.
3. Loại nhịp trên màn hình giữa thay cho chip loại nhịp; "hoặc 6/8?" hiện cạnh đó.
4. Ngoặc lặp luôn bám vạch ô; bấm Loop khi chưa có khoảng thì lặp ô đang phát; tắt Loop giữ khoảng.
5. Bấm (không kéo) trên thanh cả bài = tua.
6. Màu "đang phát" đổi từ teal sang cyan thương hiệu trên lưới và dải sóng cho đồng bộ.
7. Mỗi lúc chỉ mở một popover.

## 9. Để người làm quyết định

- Cách đánh số ô trên thanh cả bài theo độ dài bài (mỗi 4, 8, 16 ô…).
- Popover tự viết hay dùng phần tử sẵn có của trình duyệt (`popover` API) — miễn đáp ứng bàn phím và Esc.
- Chia component (ví dụ `TransportDisplay`, `LoopOverview`, `SettingsPopover`) và thứ tự task.
