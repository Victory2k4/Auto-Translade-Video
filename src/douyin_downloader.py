"""
src/douyin_downloader.py
Specialized downloader for Douyin (TikTok China) videos.

Strategy (in order of priority):
  1. yt-dlp with browser impersonation + cookies bypass
  2. Douyin web API (watermark-free direct URL)
  3. yt-dlp standard fallback

Handles:
  - Short share URLs (v.douyin.com/xxxx/)
  - Full URLs (www.douyin.com/video/xxxxxx)
  - Share text containing embedded URL (e.g. pasted from app)
"""

import re
import time
import random
import subprocess
from pathlib import Path
from typing import Optional, Callable

import requests
import yt_dlp


# ─── User-Agent pool (simulates real browsers to bypass bot detection) ─────────

_UA_POOL = [
    # Chrome on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    # Chrome on Mac
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    # Edge on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36 Edg/125.0.0.0",
]

_DOUYIN_HEADERS = {
    "User-Agent": random.choice(_UA_POOL),
    "Referer": "https://www.douyin.com/",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "sec-ch-ua": '"Google Chrome";v="125", "Chromium";v="125", "Not.A/Brand";v="24"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"Windows"',
    "sec-fetch-dest": "document",
    "sec-fetch-mode": "navigate",
    "sec-fetch-site": "none",
}


# ─── URL handling ──────────────────────────────────────────────────────────────

def is_douyin_url(url: str) -> bool:
    """Return True if the URL belongs to Douyin."""
    patterns = [
        r"douyin\.com",
        r"v\.douyin\.com",
        r"iesdouyin\.com",
    ]
    return any(re.search(p, url) for p in patterns)


def extract_douyin_url(text: str) -> Optional[str]:
    """
    Extract the first Douyin URL from a block of text.
    Handles share text like: '7/1 复制打开抖音，看看【xxx的作品】https://v.douyin.com/AbCdEf/'
    """
    url_pattern = r"https?://(?:v\.douyin\.com|www\.douyin\.com|iesdouyin\.com)/[\w\-/?=&#%]+"
    matches = re.findall(url_pattern, text)
    return matches[0] if matches else None


def resolve_short_url(short_url: str, log: Callable = print) -> str:
    """
    Follow redirects on short Douyin URLs (v.douyin.com/xxx) to get the full URL.
    """
    try:
        resp = requests.head(
            short_url,
            headers=_DOUYIN_HEADERS,
            allow_redirects=True,
            timeout=10,
        )
        resolved = resp.url
        log(f"   ↪ Resolved: {resolved}")
        return resolved
    except Exception as e:
        log(f"   ⚠️  URL resolution failed: {e}, using original")
        return short_url


def extract_video_id(url: str) -> Optional[str]:
    """Extract the numeric video ID from a Douyin URL."""
    patterns = [
        r"/video/(\d+)",
        r"aweme_id=(\d+)",
        r"modal_id=(\d+)",      # jingxuan/discovery pages
        r"/(\d{15,20})",
    ]
    for pattern in patterns:
        m = re.search(pattern, url)
        if m:
            return m.group(1)
    return None


def normalize_douyin_url(url: str, log: Callable = print) -> str:
    """
    Convert non-standard Douyin URLs to the canonical video URL format.
    e.g. /jingxuan?modal_id=12345 → /video/12345
    """
    # Handle discovery/jingxuan pages with modal_id
    m = re.search(r"modal_id=(\d+)", url)
    if m:
        video_id = m.group(1)
        canonical = f"https://www.douyin.com/video/{video_id}"
        log(f"   🔄 Normalized URL: {canonical}")
        return canonical
    return url


# ─── Download via Douyin Web API (watermark-free) ─────────────────────────────

def _download_via_api(
    video_id: str,
    output_path: Path,
    log: Callable = print,
    progress_callback: Optional[Callable] = None,
) -> bool:
    """
    Try to download via the unofficial Douyin web API.
    Returns True on success, False on failure.
    """
    # Unofficial Douyin API endpoint
    api_url = f"https://www.iesdouyin.com/web/api/v2/aweme/iteminfo/?item_ids={video_id}&dytk="

    try:
        resp = requests.get(api_url, headers=_DOUYIN_HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        item_list = data.get("item_list", [])
        if not item_list:
            log("   ⚠️  API returned empty item list")
            return False

        item = item_list[0]
        video_info = item.get("video", {})

        # Try watermark-free URL first, then normal URL
        play_addr = (
            video_info.get("play_addr_lowbr", {}).get("url_list", [])
            or video_info.get("play_addr", {}).get("url_list", [])
        )

        if not play_addr:
            log("   ⚠️  No playback URLs found in API response")
            return False

        # Use the first available URL; replace 'playwm' (watermark) with 'play' (clean)
        video_url = play_addr[0].replace("playwm", "play")
        log(f"   📡 Downloading via API (watermark-free)...")

        video_resp = requests.get(
            video_url,
            headers={**_DOUYIN_HEADERS, "Referer": "https://www.douyin.com/"},
            stream=True,
            timeout=60,
        )
        video_resp.raise_for_status()

        total_size = int(video_resp.headers.get("content-length", 0))
        downloaded = 0

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as f:
            for chunk in video_resp.iter_content(chunk_size=1024 * 256):
                f.write(chunk)
                downloaded += len(chunk)
                if progress_callback and total_size > 0:
                    pct = downloaded / total_size * 100
                    speed_mb = len(chunk) / 1024 / 1024
                    progress_callback(pct, f"{speed_mb:.1f} MB/s", "N/A")

        log(f"   ✓ Downloaded via API: {output_path.name}")
        return True

    except Exception as e:
        log(f"   ⚠️  API download failed: {e}")
        return False


# ─── Download via yt-dlp with browser impersonation ───────────────────────────

def _download_via_ytdlp(
    url: str,
    output_template: str,
    log: Callable = print,
    progress_callback: Optional[Callable] = None,
) -> bool:
    """
    Download using yt-dlp with Douyin-specific bypass options.
    Returns True on success.
    """
    def ydl_hook(d):
        if d["status"] == "downloading" and progress_callback:
            downloaded = d.get("downloaded_bytes", 0)
            total = d.get("total_bytes") or d.get("total_bytes_estimate", 1)
            percent = (downloaded / total * 100) if total else 0
            speed = d.get("speed", 0) or 0
            eta = d.get("eta", 0) or 0
            speed_str = f"{speed / 1024 / 1024:.1f} MB/s" if speed else "N/A"
            eta_str = f"{int(eta)}s" if eta else "N/A"
            progress_callback(percent, speed_str, eta_str)

    ydl_opts = {
        # Best quality with H.264 preference
        "format": "bestvideo[vcodec^=avc][ext=mp4]+bestaudio[ext=m4a]/bestvideo[ext=mp4]+bestaudio/best[ext=mp4]/best",
        "outtmpl": output_template,
        "merge_output_format": "mp4",
        "progress_hooks": [ydl_hook],
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        # Browser impersonation to bypass bot detection
        "http_headers": _DOUYIN_HEADERS,
        "sleep_interval": 1,
        "max_sleep_interval": 3,
        # Follow redirects for short URLs
        "extractor_args": {
            "douyin": {"webpage_url": [url]},
        },
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        return True
    except Exception as e:
        log(f"   ⚠️  yt-dlp Douyin error: {e}")
        return False


# ─── Main public interface ─────────────────────────────────────────────────────

def download_douyin_video(
    url: str,
    job_id: str,
    progress_callback: Optional[Callable] = None,
    output_dir: Path = None,
    log: Callable = print,
) -> Path:
    """
    Download a Douyin video, trying multiple strategies in order:
      1. Resolve short URL → extract video ID → API download (watermark-free)
      2. yt-dlp with browser impersonation
      3. yt-dlp standard fallback

    Args:
        url:               Douyin URL or share text containing a URL
        job_id:            Unique job identifier (used to name output file)
        progress_callback: Optional callable(percent, speed_str, eta_str)
        output_dir:        Directory to save the downloaded video
        log:               Logging callback

    Returns:
        Path to the downloaded MP4 file.

    Raises:
        RuntimeError: If all strategies fail.
    """
    from config import DOWNLOAD_DIR
    output_dir = Path(output_dir or DOWNLOAD_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Clean up any leftover files from previous runs
    for f in output_dir.glob(f"{job_id}.*"):
        try:
            f.unlink()
        except OSError:
            pass

    # ── Step 1: Extract clean URL from share text ──────────────────────────────
    clean_url = extract_douyin_url(url)
    if not clean_url:
        clean_url = url.strip().split()[0]
    log(f"   🐉 Douyin URL: {clean_url}")

    # ── Step 2: Normalize non-standard URLs (e.g. jingxuan?modal_id=xxx) ───────
    clean_url = normalize_douyin_url(clean_url, log)

    # ── Step 3: Resolve short URLs (v.douyin.com/xxx → full URL) ───────────────
    if "v.douyin.com" in clean_url:
        log("   🔗 Resolving short URL...")
        clean_url = resolve_short_url(clean_url, log)
        # Re-normalize in case the resolved URL is also non-standard
        clean_url = normalize_douyin_url(clean_url, log)
        time.sleep(0.5)

    log(f"   🎯 Final URL: {clean_url}")
    output_template = str(output_dir / f"{job_id}.%(ext)s")

    # ── Strategy A: Unofficial API (watermark-free) ───────────────────────────
    video_id = extract_video_id(clean_url)
    if video_id:
        log(f"   📋 Video ID: {video_id}")
        api_output_path = output_dir / f"{job_id}.mp4"
        success = _download_via_api(video_id, api_output_path, log, progress_callback)
        if success and api_output_path.exists() and api_output_path.stat().st_size > 10_000:
            log(f"   ✅ Strategy A (API) succeeded!")
            return api_output_path
        log("   ↩ Strategy A (API) failed, trying yt-dlp...")

    # ── Strategy B: yt-dlp with browser impersonation on canonical URL ─────────
    log("   🌐 Strategy B: yt-dlp browser impersonation...")
    _download_via_ytdlp(clean_url, output_template, log, progress_callback)

    matches = [
        m for m in output_dir.glob(f"{job_id}.*")
        if not (".temp." in m.name or ".f" in "".join(m.suffixes))
        and m.suffix in (".mp4", ".mkv", ".webm", ".mov")
        and m.stat().st_size > 10_000
    ]
    if matches:
        log(f"   ✅ Strategy B (yt-dlp canonical) succeeded!")
        return matches[0]
    log("   ↩ Strategy B failed, trying mobile URL format...")

    # ── Strategy C: yt-dlp on mobile URL (sometimes unlocks more content) ──────
    if video_id:
        mobile_url = f"https://m.douyin.com/video/{video_id}"
        log(f"   📱 Strategy C: mobile URL ({mobile_url})...")
        _download_via_ytdlp(mobile_url, output_template, log, progress_callback)

        matches = [
            m for m in output_dir.glob(f"{job_id}.*")
            if not (".temp." in m.name or ".f" in "".join(m.suffixes))
            and m.suffix in (".mp4", ".mkv", ".webm", ".mov")
            and m.stat().st_size > 10_000
        ]
        if matches:
            log(f"   ✅ Strategy C (mobile URL) succeeded!")
            return matches[0]

    raise RuntimeError(
        "❌ Failed to download Douyin video after trying all strategies.\n"
        "   Please check the following:\n"
        "   • Is the video public (not private/followers-only)?\n"
        "   • Copy the link directly from the Douyin app (tap Share → Copy Link)\n"
        "     and paste only the URL without the surrounding Chinese text\n"
        "   • Example valid URLs:\n"
        "       https://www.douyin.com/video/7234567890123456789\n"
        "       https://v.douyin.com/AbCdEfGh/"
    )

