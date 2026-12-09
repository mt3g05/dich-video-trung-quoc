# Quy tắc cho agent (Antigravity, Cursor, Codex...)

Chép file này vào thư mục dự án thành `.agents/rules.md` (Antigravity) hoặc `AGENTS.md` (Codex, Cursor) nếu agent của bạn không đọc được thư mục skill.

## Việc của dự án

Dự án dịch và lồng tiếng Việt cho video tiếng Trung bằng `pipeline.py`. Hướng dẫn đầy đủ nằm trong `SKILL.md` của skill `dich-long-tieng-video-trung`.

## Luôn làm

- Chạy mọi lệnh trong thư mục dự án; nếu có môi trường ảo `.venv` (`.venv\Scripts\python.exe` trên Windows hoặc `.venv/bin/python` trên macOS/Linux) thì ưu tiên dùng Python trong `.venv`, nếu không thì dùng `python pipeline.py ...`.
- Người dùng gửi 1 link mà không nói chế độ: hỏi "duyệt hay full".
- Dừng ở bước 4 (mã thoát 3): tự dịch `transcript_zh.srt` thành `sub_viet.srt` theo quy tắc dịch trong SKILL.md; đồng thời (nếu có `_nhan/khung_mau.jpg`) mở ảnh để dịch các nhãn/chú thích tiếng Trung tĩnh (bỏ qua chữ chạy danmaku và chữ trên đồ vật nền) ghi vào `_nhan/nhan_tinh.json` (hoặc `[]` nếu không có). Chạy `python pipeline.py kiem-dich video_NN` tới khi in `DAT`, rồi chạy lại lệnh cũ.
- Sau mỗi lần chạy: đọc `output/video_NN/log.txt`, báo các dòng CANH BAO.
- Báo đường dẫn file kết quả.

## Không bao giờ

- Không xóa file trong `input/` và `output/`.
- Không sửa `pipeline.py` khi người dùng chưa yêu cầu.
- Không đổi timing sub bằng tay khi người dùng nói "lệch X giây": dùng `python pipeline.py lech video_NN X`.
- Không thêm ý vào bản dịch, không bỏ trống câu.

## Câu lệnh mẫu của người dùng

- "Chạy mode duyệt cho link này: [link]"
- "Chạy full 3 link này: ..."
- "video_01 ok, làm tiếp"
- "Sửa sub video_01, file mới ở D:\sub_moi.srt"
- "Voice video_02 đọc nhanh lên 1.1"
- "Sub video_01 lệch muộn 0.5 giây"
