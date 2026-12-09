---
name: dich-long-tieng-video-trung
description: Biến video tiếng Trung (link Douyin hoặc file mp4 của bạn) thành video có phụ đề tiếng Việt, Việt hóa cả các nhãn/chú thích tiếng Trung cố định trên khung hình (bỏ qua chữ chạy danmaku) và giọng đọc tiếng Việt. Chạy 7 bước tải video, che sub Trung, nghe tiếng Trung, dịch, gắn sub Việt + nhãn Việt, đọc giọng Việt, ghép tiếng; có chế độ duyệt sub trước khi lồng tiếng. Dùng khi người dùng gửi link Douyin hoặc video tiếng Trung và muốn dịch sub, lồng tiếng Việt, sửa sub, sửa giọng, chỉnh lệch timing.
license: MIT
metadata:
  author: Duy AI Lab (duyailab.com)
  version: "1.2"
  tested: "01/12/2026, Windows 11, i5 gen 10, 8 GB RAM, không GPU; bổ sung tự nhận GPU (NVENC/QSV/AMF + CUDA)"
---

# Dịch và lồng tiếng Việt cho video tiếng Trung

Chỉ làm với video người dùng sở hữu hoặc được phép dùng lại. Nếu người dùng nói rõ là lấy video của người khác để đăng lại mà chưa xin phép, nhắc một câu: đăng lại khi chưa được phép là vi phạm bản quyền và quy định của nền tảng, rồi hỏi họ đã có quyền chưa.

## Chuẩn bị (làm một lần)

1. Kiểm tra: `python --version` (cần 3.10 trở lên), `ffmpeg -version`.
2. Cài thư viện: `pip install yt-dlp faster-whisper vieneu opencv-python numpy soundfile`
   - **Nếu máy có GPU NVIDIA (muốn tăng tốc Whisper + VieNeu TTS trên CUDA):** cài thêm (Windows):
     ```bash
     pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
     pip install "transformers==4.57.6"
     ```
     *(Nếu `faster-whisper` báo thiếu `cudnn_ops64_9.dll` hoặc `cublas64_12.dll` thì cài thêm `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12`. Riêng FFmpeg encode GPU NVENC/QSV/AMF chạy tự động không cần cài thêm Python.)*
   - Kiểm tra nhanh GPU đã nhận chưa: `python pipeline.py kiem-gpu`
3. Tạo thư mục dự án (ví dụ `douyin-vi-editor`), chép `scripts/pipeline.py` của skill này vào đó. Mọi lệnh chạy **trong thư mục dự án**; nếu có môi trường ảo `.venv` (`.venv\Scripts\python.exe` trên Windows hoặc `.venv/bin/python` trên macOS/Linux), **luôn ưu tiên dùng Python trong `.venv` thay vì `python` hệ thống**.
4. Lần đầu chạy, faster-whisper tải model `small` (khoảng 460 MB) và VieNeu tải model giọng; cần mạng.

Cấu trúc tự tạo ra:

```
input/video_01.mp4            video gốc
output/video_01/
  video_clean.mp4             đã che sub Trung (hoặc bản chép nếu không có sub)
  srt/transcript_zh.srt       lời tiếng Trung
  srt/sub_viet.srt            sub Việt (agent viết ở bước 4)
  video_sub.mp4               đã gắn sub Việt
  voice_viet.wav              giọng Việt khớp timing
  final/video_final.mp4       bản cuối, tắt tiếng gốc
  log.txt                     nhật ký từng bước
```

Bước nào đã có file kết quả thì bỏ qua. Không tự xóa file trung gian.

## Chọn chế độ theo câu người dùng

| Người dùng nói | Lệnh |
|---|---|
| Gửi 1 link, không nói chế độ | Hỏi: "Chạy duyệt (dừng sau bước 5 để xem sub) hay full?" |
| "duyệt" + link | `python pipeline.py run <link> --mode duyet` |
| "full" + link | `python pipeline.py run <link> --mode full` |
| Nhiều link | Ghi vào `links.txt` mỗi dòng 1 link, `python pipeline.py batch links.txt` (mặc định dừng sau bước 5) |
| "ok", "duyệt xong", "làm tiếp video_01" | `python pipeline.py tiep video_01` |
| "sửa sub" + file srt mới | `python pipeline.py sua-sub video_01 <file.srt>` (chạy lại 5, 6, 7) |
| "sửa voice", "đọc nhanh hơn" + tốc độ | `python pipeline.py sua-voice video_01 --toc-do 1.1` (chạy lại 6, 7) |
| "sub lệch timing X giây" | `python pipeline.py lech video_01 X` (sub hiện muộn thì X âm, sớm thì X dương; chạy lại 5, 6, 7) |

Link có thể là file mp4 trên máy: `python pipeline.py run "D:\video\clip.mp4" --mode duyet`.

## 7 bước

1. **download**: yt-dlp tải bản chất lượng cao nhất (`-f bv*+ba/b`). Douyin bắt đăng nhập thì ghi `"cookies_trinh_duyet": "edge"` (hoặc chrome) vào `cau_hinh.json`.
2. **clean**: dò sub cứng ở 1/3 dưới khung hình. Có thì làm mờ dải đó (tự dùng encoder GPU `h264_nvenc` / `h264_qsv` / `h264_amf` nếu có, không thì `libx264`), ghi `vung_sub.json` để bước 5 đặt sub Việt đè lên. Không có thì chép nguyên. Log báo "khong thay sub cung" mà video có sub Trung (người đứng che phần dưới hay làm hàm dò trượt): agent xuất 1 khung hình, xem sub nằm ở bao nhiêu % chiều cao, ghi `"vung_sub": [tu, den]` vào `cau_hinh.json` rồi chạy lại với `--lam-lai`.
3. **transcribe**: faster-whisper `small`, tự dùng CUDA (`float16` / `int8_float16`) nếu có GPU NVIDIA, tự lùi về CPU `int8` nếu không có GPU hoặc thiếu DLL CUDA; tiếng Trung, lọc khoảng lặng.
4. **translate**: **agent tự dịch** (xem mục dưới) gồm lời thoại (`sub_viet.srt`) và nhãn/chú thích tĩnh trên khung hình (`_nhan/nhan_tinh.json` nội bộ, nếu bật `dich_nhan_tinh`). Trước khi kiểm, script tự quét video bằng lọc ổn định thời gian (temporal median) để tạo `_nhan/khung_mau.jpg` (loại chữ chạy danmaku). Chưa đạt thì dừng với mã thoát 3 và in lỗi.
5. **burn**: chữ trắng, viền đen, đậm, dưới giữa, 1 đến 2 dòng cho phụ đề lời thoại (video dọc cỡ 11, ngang cỡ 16), tự dùng encoder GPU (`h264_nvenc` / `h264_qsv` / `h264_amf`) nếu có và tự lùi về `libx264` nếu lỗi. Nếu có nhãn tĩnh trong `_nhan/nhan_tinh.json`, OpenCV tự ôm sát ô chữ và bám chính xác khoảng thời gian hiện/ẩn của từng nhãn trên toàn video, rồi gộp trong cùng 1 lần render FFmpeg: làm mờ cục bộ ô chữ Trung và đè chữ Việt cùng phong cách sub lời thoại chính (tự tắt đúng khung hình khi nhãn biến mất).
6. **tts**: VieNeu v3 Turbo, giọng nữ Bắc "Ngọc Huyền", tốc độ 1.0. Tự dùng PyTorch CUDA + đọc theo lô (`infer_batch`) tự cân chỉnh theo VRAM (≤ 4.5 GB: lô 4 câu; ≤ 8.5 GB: lô 8 câu; > 8.5 GB: lô 16 câu) khi có GPU NVIDIA + PyTorch CUDA, tự lùi về ONNX CPU nếu không có. Mỗi câu đặt đúng mốc bắt đầu của sub. Câu đọc dài hơn khoảng trống tới câu sau thì tăng tốc riêng câu đó (tối đa 1,5 lần) và ghi CANH BAO vào log. Chỉ đọc lại câu nào đổi chữ (nếu mọi câu đã có cache thì bỏ qua bước tải model).
7. **mux**: ghép giọng Việt vào video có sub, tắt tiếng gốc, AAC 192k.

## Bước 4: quy tắc dịch (agent làm)

Khi `run` dừng ở bước 4 với dòng `>> Agent: dich ...`:

1. Đọc `output/video_NN/srt/transcript_zh.srt`.
2. Viết `output/video_NN/srt/sub_viet.srt` theo quy tắc:
   - Dịch theo nghĩa, tiếng Việt nói tự nhiên như người Việt nói, không dịch từng chữ.
   - Mỗi câu sub tối đa 15 từ. Câu dài thì tách 2 câu, chia thời gian theo tỷ lệ độ dài, câu sau bắt đầu ngay khi câu trước kết thúc.
   - Giữ nguyên số, tên người, tên thương hiệu, đơn vị tiền (元 dịch là "tệ").
   - Không thêm ý không có trong bản gốc. Không bỏ trống câu nào.
   - Dịch theo ngữ cảnh cả video: đọc hết transcript trước khi dịch câu đầu.
   - Whisper có thể nghe nhầm chữ đồng âm; câu nào vô nghĩa thì chọn nghĩa hợp ngữ cảnh nhất và báo người dùng câu đó.
   - Giữ timing của transcript, chỉ đổi khi tách câu.
3. **Xử lý nhãn/chú thích tiếng Trung tĩnh trên khung hình** (khi `dich_nhan_tinh` bật và có `output/video_NN/_nhan/khung_mau.jpg`):
   - Mở `output/video_NN/_nhan/khung_mau.jpg` (ảnh nội bộ gồm các khung hình đại diện có đánh số ô ứng viên `#1`, `#2`... và lưới tọa độ `%`).
   - **Chỉ lấy** các chữ/nhãn overlay **đứng yên cố định** suốt video hoặc suốt một cảnh, bao gồm cả nhãn giới thiệu nhân vật mới xuất hiện giữa video (ví dụ `儿媳妇` → `Con dâu`, `婆婆` → `Mẹ chồng`, tiêu đề cố định).
   - **Bỏ qua**:
     - Chữ chạy/lướt nhanh qua màn hình (danmaku như `哈哈哈哈`, `23333333`, `HHHHHHHXSWL`...).
     - Chữ thuộc đồ vật thật trong bối cảnh (như chữ `囍` dán cửa, chữ in trên chai nước, biển hiệu hậu cảnh).
     - Phụ đề lời thoại ở đáy khung hình (đã xử lý bằng `sub_viet.srt`).
   - Ghi kết quả nội bộ vào `output/video_NN/_nhan/nhan_tinh.json` (không cần xuất file danh sách riêng cho người dùng duyệt; không đưa vào `sub_viet.srt` để tránh đọc TTS):
     - Không có nhãn tĩnh nào: ghi `[]`.
     - Có nhãn tĩnh và ô ứng viên đã khớp gọn: ghi `[{"ung_vien": 1, "vi": "Con dâu"}, {"ung_vien": 2, "vi": "Mẹ chồng"}]`.
     - Nếu ô ứng viên bị thiếu hoặc gộp chung 2 nhãn: đọc lưới tọa độ `[x1, y1, x2, y2]` (tỷ lệ `0..1`) và mốc `t` trên tiêu đề khung, ghi `[{"t": 4.5, "box": [0.28, 0.15, 0.52, 0.22], "vi": "Con dâu"}]`.
   - Không cần điền tay thời gian bắt đầu/kết thúc (bước `burn` tự bám sát khung hình để tắt mờ và chữ Việt đúng lúc nhãn biến mất).
4. Chạy `python pipeline.py kiem-dich video_NN`. In `DAT` thì chạy lại lệnh `run` cũ (bước 1 đến 3 tự bỏ qua). In `CHUA DAT` thì sửa đúng các lỗi được liệt kê rồi kiểm lại.

## Sau khi chạy xong

- Chế độ duyệt: báo người dùng mở `output/video_NN/video_sub.mp4` và `srt/sub_viet.srt`, chờ họ nói ok hoặc sửa.
- Đọc `log.txt`, báo các dòng CANH BAO (câu bị tăng tốc). Tăng tốc trên 1,3 lần nghe đã gấp: đề xuất rút gọn câu sub đó rồi `sua-sub`.
- Báo đường dẫn `final/video_final.mp4`, thời lượng, và câu nào whisper nghe không chắc.

## Cấu hình (`cau_hinh.json` trong thư mục dự án, không bắt buộc)

```json
{"whisper_model": "small", "giong": "Ngọc Huyền", "toc_do": 1.0, "max_tu": 15, "cookies_trinh_duyet": "", "vung_sub": null, "dich_nhan_tinh": true, "thiet_bi": "auto"}
```

- `whisper_model`: `base` nhanh hơn nhưng sai nhiều hơn; `medium` chính xác hơn, cần nhiều RAM hơn. Máy 8 GB đang mở nhiều ứng dụng (còn dưới khoảng 1,5 GB RAM trống) thì `small` có thể báo `mkl_malloc: failed to allocate memory`: đóng bớt ứng dụng hoặc dùng `base`. Video có sub Trung cứng thì agent đối chiếu transcript với chữ trên khung hình để sửa chỗ whisper nghe nhầm.
- `vung_sub`: `[tu, den]` theo tỷ lệ chiều cao, ví dụ `[0.755, 0.81]`. Khai tay khi hàm tự dò không thấy sub cứng.
- `dich_nhan_tinh`: mặc định `true` — tự quét và Việt hóa các chữ/nhãn tiếng Trung đứng yên ở vị trí khác ngoài vùng sub lời thoại (bỏ qua chữ chạy danmaku). Đặt `false` nếu chỉ muốn dịch phụ đề thoại ở dưới đáy.
- `thiet_bi`: mặc định `"auto"` — tự phát hiện và dùng GPU cho 3 khâu (FFmpeg `h264_nvenc`/`h264_qsv`/`h264_amf`, faster-whisper CUDA, VieNeu PyTorch CUDA + batch), tự lùi về CPU nếu thiếu; đặt `"cpu"` (hoặc truyền `--thiet-bi cpu`) để ép chạy hoàn toàn bằng CPU.
- `giong`: để trống thì tự chọn giọng nữ Bắc đầu tiên. Giọng nữ Bắc khác có trong VieNeu 3.8.6: Trúc Ly, Mai Anh, Ngọc Linh, Đoan Trang, Quỳnh Anh.

## Lỗi hay gặp

Xem `references/loi-thuong-gap.md`.

## Giới hạn

- Bước 2 và bước 5 làm mờ vùng sub/nhãn chữ gốc, không xóa sạch chữ như video-subtitle-remover (VSR). VSR cần máy mạnh, chưa thử trên máy 8 GB không GPU. Chữ Việt được đặt đè lên vùng mờ nên vẫn xem ổn.
- Các chữ chạy nhanh qua màn hình (danmaku như `哈哈哈哈`, `23333333`) cố ý được bỏ qua; chỉ Việt hóa phụ đề thoại và các nhãn/chú thích tĩnh đứng yên.
- Giọng đọc là TTS, không phải người lồng tiếng; không giữ cảm xúc của giọng gốc.
- Nhạc nền gốc bị tắt cùng giọng gốc.
