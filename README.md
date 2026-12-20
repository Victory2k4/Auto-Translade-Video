# 🎬 Auto-Translate-Video v2

Công cụ AI tự động tải video (YouTube, TikTok, Douyin...) hoặc upload video từ máy, nhận diện giọng nói (Groq Whisper), dịch sang tiếng Việt (Gemini / Groq / Google Translate) và xuất video Vietsub hoặc Lồng tiếng Việt qua giao diện Web với hàng đợi tuần tự.

## ✨ Tính năng chính
- **2 chế độ**: **Vietsub** (giữ giọng gốc, nhanh) & **Lồng Tiếng** (Vbee / Edge-TTS / gTTS + xử lý nhạc nền).
- **Hàng đợi tuần tự (Queue)**: Đẩy nhiều video liên tiếp (trên 1 tab hoặc nhiều tab), hệ thống tự xử lý lần lượt từng video.
- **Tự động lưu checkpoint**: Video dài gián đoạn có thể chạy tiếp.

---

## 🚀 Cài đặt & Chạy sau khi clone

### Yêu cầu hệ thống
1. **Python 3.10+**
2. **FFmpeg** (bắt buộc có trong PATH):
   - Windows: `winget install Gyan.FFmpeg` (sau đó mở terminal mới)
   - macOS: `brew install ffmpeg`
   - Ubuntu/Debian: `sudo apt install ffmpeg`

### Cách chạy nhanh trên Windows
1. Clone dự án về máy:
   ```bash
   git clone <URL_REPO_CUA_BAN>
   cd Auto-Translade-Video
   ```
2. Tạo file cấu hình `.env`:
   ```bash
   copy .env.example .env
   ```
   Mở `.env` và điền ít nhất `GROQ_API_KEY` và `GEMINI_API_KEY`.
3. Double-click **`start.bat`** (tự tạo `.venv`, cài `requirements.txt` và chạy server), hoặc chạy thủ công:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   python web_server.py
   ```
4. Mở trình duyệt truy cập: **http://localhost:8000**
