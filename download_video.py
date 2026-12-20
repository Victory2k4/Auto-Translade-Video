"""
download_video.py
Downloads a video from YouTube, TikTok, Douyin, and 1000+ other sites.
Douyin (TikTok China) URLs are automatically routed to a specialized downloader
that uses browser impersonation and watermark-free API extraction.
"""

import re
import yt_dlp
from pathlib import Path
from config import DOWNLOAD_DIR


def _is_douyin_url(url: str) -> bool:
    """Return True if the URL belongs to Douyin."""
    return bool(re.search(r"(?:v\.douyin\.com|www\.douyin\.com|iesdouyin\.com)", url))


def _extract_url_from_share_text(text: str) -> str:
    """
    Extract the first HTTP URL from a block of text.
    Handles Douyin share text like:
      '7/1 复制打开抖音，看【xxx】 https://v.douyin.com/AbCdEf/ 复制此链接'
    """
    m = re.search(r"https?://[^\s\u4e00-\u9fff]+", text.strip())
    return m.group(0).rstrip("/,，。.") if m else text.strip()


def get_video_info(url: str) -> dict:
    """Fetch video metadata without downloading."""
    clean_url = _extract_url_from_share_text(url)

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(clean_url, download=False)
        return {
            "title": info.get("title", "Unknown"),
            "duration": info.get("duration", 0),
            "thumbnail": info.get("thumbnail", ""),
            "uploader": info.get("uploader", ""),
            "view_count": info.get("view_count", 0),
            "webpage_url": info.get("webpage_url", clean_url),
        }


def download_video(
    url: str,
    job_id: str,
    progress_callback=None,
    output_dir: Path = DOWNLOAD_DIR,
) -> Path:
    """
    Download a video from a URL.
    Returns cached file if it already exists.

    Args:
        url:               Video URL (YouTube, etc.)
        job_id:            Unique job identifier (used for naming the output file)
        progress_callback: Optional callable(percent: float, speed: str, eta: str)
        output_dir:        Directory to save the downloaded video
    """
    job_dir = output_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if we already downloaded this video (Caching)
    for ext in [".mp4", ".mkv", ".webm"]:
        cached_file = job_dir / f"original_video{ext}"
        if cached_file.exists():
            return cached_file

    # Strip Chinese share text and extract clean URL
    url = _extract_url_from_share_text(url)

    # Route Douyin URLs to the specialized downloader
    if _is_douyin_url(url):
        from src.douyin_downloader import download_douyin_video
        return download_douyin_video(
            url=url,
            job_id=job_id,
            progress_callback=progress_callback,
            output_dir=output_dir,
        )

    output_template = str(output_dir / f"{job_id}.%(ext)s")

    def ydl_progress_hook(d):
        if d["status"] == "downloading" and progress_callback:
            downloaded = d.get("downloaded_bytes", 0)
            total = d.get("total_bytes") or d.get("total_bytes_estimate", 1)
            percent = (downloaded / total * 100) if total else 0
            speed = d.get("speed", 0) or 0
            eta = d.get("eta", 0) or 0
            speed_str = f"{speed / 1024 / 1024:.1f} MB/s" if speed else "N/A"
            eta_str = f"{int(eta)}s" if eta else "N/A"
            progress_callback(percent, speed_str, eta_str)

    # Clean up any existing files for this job_id from previous failed runs
    for existing_file in output_dir.glob(f"{job_id}.*"):
        try:
            existing_file.unlink()
        except OSError:
            pass

    ydl_opts = {
        # Force H.264 (avc) for universal playback compatibility (browsers, Windows default player)
        "format": "bestvideo[vcodec^=avc][ext=mp4]+bestaudio[ext=m4a]/bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "outtmpl": output_template,
        "merge_output_format": "mp4",
        "progress_hooks": [ydl_progress_hook],
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    # Find the downloaded file (extension may vary)
    matches = list(output_dir.glob(f"{job_id}.*"))
    # Filter out intermediate files (.temp.mp4, .f137.mp4, etc.)
    valid_matches = [m for m in matches if not (".temp." in m.name or ".f" in "".join(m.suffixes))]
    
    if not valid_matches:
        raise FileNotFoundError(f"Download completed but no valid file found for job '{job_id}'")

    return valid_matches[0]
