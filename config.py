"""
config.py - Centralized configuration loader
Loads settings from .env file and environment variables.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from the project root
load_dotenv(Path(__file__).parent / ".env")

# --- Directories ---
BASE_DIR = Path(__file__).parent
OUTPUT_BASE_DIR = Path(os.getenv("OUTPUT_DIR", "./output/VN")).resolve()
DOWNLOAD_DIR = Path(os.getenv("DOWNLOAD_DIR", "./downloads")).resolve()
SCRATCH_DIR = BASE_DIR / "scratch"

# Ensure base directories exist
for d in [OUTPUT_BASE_DIR, DOWNLOAD_DIR, SCRATCH_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Legacy alias (for compatibility)
OUTPUT_DIR = OUTPUT_BASE_DIR


# --- AI Model Settings ---
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")   # fallback faster-whisper model

# --- API Keys ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# --- Vbee / LuvLab TTS ---
VBEE_APP_ID = os.getenv("VBEE_APP_ID", "")
VBEE_API_KEY = os.getenv("VBEE_API_KEY", "")
VBEE_VOICE_CODE = os.getenv("VBEE_VOICE_CODE", "hn_female_ngochuyen_vdts_40k")

# --- TTS Settings ---
TTS_VOICE = os.getenv("TTS_VOICE", "vi-VN-NamMinhNeural")   # edge-tts fallback
TTS_MAX_SPEED = float(os.getenv("TTS_MAX_SPEED", "1.3"))     # max speedup factor

# --- BGM Processing ---
# Options: "duck" | "demucs" | "none"
BGM_MODE = os.getenv("BGM_MODE", "duck")
BGM_DUCK_DB = float(os.getenv("BGM_DUCK_DB", "-12"))         # dB reduction for duck mode

# --- Translation Settings ---
SOURCE_LANG = os.getenv("SOURCE_LANG", "auto")
TARGET_LANG = os.getenv("TARGET_LANG", "vi")

# --- Server Settings ---
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 8000))

# --- Pipeline Settings ---
MAX_CONCURRENT_JOBS = int(os.getenv("MAX_CONCURRENT_JOBS", 2))

# --- FFmpeg ---
FFMPEG_PATH = os.getenv("FFMPEG_PATH", "ffmpeg")
FFPROBE_PATH = os.getenv("FFPROBE_PATH", "ffprobe")

# --- YouTube Upload ---
YOUTUBE_CLIENT_SECRETS = os.getenv("YOUTUBE_CLIENT_SECRETS", "client_secrets.json")
YOUTUBE_CREDENTIALS_FILE = os.getenv("YOUTUBE_CREDENTIALS_FILE", "youtube_credentials.json")

# --- Facebook Upload ---
FACEBOOK_PAGE_TOKEN = os.getenv("FACEBOOK_PAGE_TOKEN", "")
FACEBOOK_PAGE_ID = os.getenv("FACEBOOK_PAGE_ID", "")
