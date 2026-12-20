@echo off
chcp 65001 >nul
echo ============================================
echo   Auto-Translate-Video v2 - Quick Start
echo ============================================

where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo [CANH BAO] Chua tim thay FFmpeg trong PATH!
    echo Hay cai FFmpeg (winget install Gyan.FFmpeg) roi chay lai.
    pause
    exit /b 1
)

if not exist ".env" (
    echo [INFO] Chua co file .env -> dang tao tu .env.example...
    copy ".env.example" ".env" >nul
    echo [LUU Y] Hay mo file .env va dien GROQ_API_KEY + GEMINI_API_KEY truoc khi dung!
    pause
)

if not exist ".venv" (
    echo [INFO] Dang tao moi truong ao .venv...
    python -m venv .venv
    call .venv\Scripts\activate.bat
    echo [INFO] Dang cai dat thu vien tu requirements.txt...
    pip install --upgrade pip
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate.bat
)

echo [INFO] Dang khoi dong Web Server tai http://localhost:8000 ...
python web_server.py
pause
