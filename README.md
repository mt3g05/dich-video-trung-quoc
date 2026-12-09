# Dịch và lồng tiếng Việt cho video tiếng Trung (`dich-long-tieng-video-trung`)

Agent Skill giúp biến video tiếng Trung (link Douyin hoặc file `.mp4` cục bộ) thành video có phụ đề tiếng Việt, Việt hóa cả các nhãn/chú thích tiếng Trung tĩnh trên khung hình (bỏ qua chữ chạy danmaku) và lồng tiếng Việt tự nhiên bằng **VieNeu v3 Turbo** — hỗ trợ tự động tăng tốc GPU (FFmpeg NVENC/QSV/AMF, Whisper CUDA, VieNeu PyTorch CUDA) và tự động lùi về CPU nếu máy không có GPU.

## Cài đặt cho AI Agent (Claude Code, Codex, Antigravity...)

### Cách 1: Cài nhanh bằng `skills` CLI (khuyên dùng)

```bash
npx skills add https://github.com/mt3g05/dich-video-trung-quoc.git -g
```

*(Có thể cài cho Claude Code, Codex, Antigravity, Cursor và các agent hỗ trợ chuẩn Agent Skills.)*

### Cách 2: Clone thủ công vào thư mục skill của agent

- **Claude Code:**
  ```bash
  git clone https://github.com/mt3g05/dich-video-trung-quoc.git ~/.claude/skills/dich-long-tieng-video-trung
  ```
- **Codex:**
  ```bash
  git clone https://github.com/mt3g05/dich-video-trung-quoc.git ~/.codex/skills/dich-long-tieng-video-trung
  ```
- **Antigravity (AGY):**
  ```bash
  git clone https://github.com/mt3g05/dich-video-trung-quoc.git ~/.gemini/antigravity/skills/dich-long-tieng-video-trung
  ```

## Yêu cầu môi trường

1. Python 3.10+ và `ffmpeg` trong `PATH`.
2. Cài các thư viện cơ bản:
   ```bash
   pip install yt-dlp faster-whisper vieneu opencv-python numpy soundfile
   ```
3. *(Tùy chọn)* Tăng tốc GPU NVIDIA (Windows):
   ```bash
   pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
   pip install "transformers==4.57.6"
   ```
   Kiểm tra GPU đã nhận chưa:
   ```bash
   python scripts/pipeline.py kiem-gpu
   ```

Chi tiết quy trình 7 bước, cấu hình `cau_hinh.json` và cách xử lý lỗi xem trong [SKILL.md](SKILL.md).
