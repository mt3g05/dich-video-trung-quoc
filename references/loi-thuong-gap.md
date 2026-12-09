# Lỗi hay gặp (đã gặp khi thử thật 01/12/2026)

| Báo lỗi | Nguyên nhân | Cách xử lý |
|---|---|---|
| `open() got an unexpected keyword argument 'metadata_errors'` | faster-whisper 1.2.1 đọc file qua thư viện `av`, bản `av` cài kèm vieneu không khớp | pipeline.py đã tách âm thanh bằng ffmpeg rồi đưa mảng số vào whisper. Nếu tự viết code khác, làm giống vậy |
| `UnicodeEncodeError: 'charmap' codec` | Windows ghi ra file/ống dẫn bằng bảng mã cp1252, không có chữ Việt | pipeline.py đã đặt stdout UTF-8. Với script khác: `set PYTHONIOENCODING=utf-8` |
| Sub Việt 3 dòng, che mặt | Cỡ chữ libass tính theo khung 288 dòng, cỡ 16 trên video dọc là quá to | Đã đặt cỡ 11 cho video dọc. Muốn nhỏ hơn: sửa `co = 11` trong hàm `burn` |
| Lỗi bộ lọc subtitles với đường dẫn `D:\...` | Dấu `:` của ổ đĩa phá cú pháp bộ lọc ffmpeg | Đã chạy ffmpeg trong thư mục video với đường dẫn tương đối `srt/sub_viet.srt` |
| `yt-dlp chay xong nhung khong thay file mp4` | Douyin bắt đăng nhập hoặc chặn | Đăng nhập Douyin trên Edge/Chrome, ghi `"cookies_trinh_duyet": "edge"` vào `cau_hinh.json`. Vẫn lỗi: `pip install -U yt-dlp` |
| Dừng ở bước 4, mã thoát 3 | Chưa có `sub_viet.srt` hoặc sub chưa đạt quy tắc | Bình thường. Agent dịch theo SKILL.md rồi chạy lại |
| `so 120 o doan 2 khong thay trong sub Viet` | Bản dịch đổi hoặc bỏ số | Giữ nguyên số như bản gốc |
| `CANH BAO cau 3 ... tang toc 1.40` | Câu tiếng Việt đọc dài hơn khoảng thời gian có | Rút gọn câu sub đó, chạy `sua-sub` |
| Whisper nghe sai vài chữ | Model `small`, tiếng ồn, nhạc nền to | Đổi `"whisper_model": "medium"` (chậm hơn, cần RAM hơn) hoặc agent sửa theo ngữ cảnh khi dịch |
| Giọng Việt đọc sai từ (vd "chợ" thành "chậu") khi nghe lại bằng whisper | Có thể whisper nghe nhầm giọng TTS chứ TTS không đọc sai | Nghe bằng tai trước khi kết luận và sửa |
| `CANH BAO transcribe GPU loi (... cublas64_12.dll / cudnn ...)` | Máy có GPU NVIDIA nhưng thiếu DLL CUDA 12/cuDNN cho `faster-whisper` (pipeline đã tự lùi về CPU) | Cài `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` (hoặc cài PyTorch CUDA 12) rồi kiểm lại bằng `python pipeline.py kiem-gpu` |
| `CANH BAO tts GPU loi (... No module named 'transformers' ...)` hoặc hết VRAM | Chế độ PyTorch CUDA của VieNeu v3 Turbo cần `transformers==4.57.6` và khoảng 3–4 GB VRAM trống (pipeline đã tự lùi về CPU ONNX) | Cài `pip install "transformers==4.57.6"`; nếu GPU ít VRAM thì đặt `"thiet_bi": "cpu"` trong `cau_hinh.json` |

## Số đo thật (video thử 17 giây, 720x1280, 4 câu)

- Bước 6 + 7: 22,9 giây, RAM đỉnh 1.226 MB (gồm tải model VieNeu).
- `lech` (5, 6, 7): 20,2 giây. `sua-voice` (6, 7): 13,7 giây (chỉ đổi tốc độ, không đọc lại câu nào).
- Bước 1 đến 3 (chép file, che sub, whisper small): whisper 7,2 giây cho 17 giây video.
- Máy: i5 gen 10, 8 GB RAM, không GPU, Windows 11.

## Video có sub tiếng Trung nhưng không bị làm mờ

Thử thật 02/12/2026 với 1 video Douyin thật: sub chữ nhỏ ở khoảng 76–81% chiều cao, người đứng che nửa dưới khung hình, hàm tự dò báo "khong thay sub cung" và chép nguyên video. Cách xử lý:

1. Xuất 1 khung hình: `ffmpeg -ss 3 -i input/video_01.mp4 -frames:v 1 khung.jpg`, xem sub nằm từ đâu đến đâu theo chiều cao.
2. Ghi vào `cau_hinh.json`: `"vung_sub": [0.755, 0.81]` (tỷ lệ chiều cao, nới rộng mỗi phía khoảng 1%).
3. Chạy lại: `python scripts/pipeline.py run input/video_01.mp4 --ten video_01 --lam-lai`.

