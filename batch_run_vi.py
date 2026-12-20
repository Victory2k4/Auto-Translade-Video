"""
batch_run_vi.py
CLI batch processor for translating multiple videos (pipeline v2).

Usage:
    python batch_run_vi.py --url "https://youtube.com/watch?v=..."
    python batch_run_vi.py --urls urls.txt --bgm duck --burn-subs
    python batch_run_vi.py --url "..." --upload-youtube --upload-facebook
"""

import argparse
import sys
import uuid
import time
from pathlib import Path

from download_video import download_video
from pipeline_vi import run_pipeline_vi, JOB_STORE
from config import OUTPUT_BASE_DIR


BANNER = """
╔══════════════════════════════════════════════════════╗
║  Auto-Translate-Video v2  Batch Processor            ║
║  Groq Whisper  +  Gemini 2.0 Flash  +  Vbee TTS    ║
╚══════════════════════════════════════════════════════╝
"""


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def process_url(
    url: str,
    tts_voice: str = None,
    bgm_mode: str = "duck",
    burn_subs: bool = False,
    upload_youtube: bool = False,
    upload_facebook: bool = False,
) -> dict:
    """Process a single video URL through the full pipeline."""
    job_id = str(uuid.uuid4())[:8]
    log(f"Starting job [{job_id}] for: {url}")

    # Initialize job in store
    JOB_STORE[job_id] = {
        "id": job_id,
        "url": url,
        "status": "downloading",
        "progress": 0,
        "step": "Downloading video",
        "logs": [],
    }

    # Download
    log("Downloading video...")
    video_path = download_video(url, job_id)
    log(f"  Downloaded: {video_path.name}")

    # Run pipeline
    result = run_pipeline_vi(
        job_id=job_id,
        video_path=video_path,
        tts_voice=tts_voice,
        bgm_mode=bgm_mode,
        burn_subtitles=burn_subs,
        upload_youtube=upload_youtube,
        upload_facebook=upload_facebook,
        log=log,
    )

    log(f"Job [{job_id}] complete!")
    log(f"  Output dir : {result.get('job_dir', '')}")
    log(f"  Video      : {result.get('video', '')}")
    log(f"  SRT (VI)   : {result.get('srt_vi', '')}")
    if result.get("youtube_url"):
        log(f"  YouTube    : {result['youtube_url']}")
    if result.get("facebook_url"):
        log(f"  Facebook   : {result['facebook_url']}")

    return result


def main():
    print(BANNER)

    parser = argparse.ArgumentParser(
        description="Batch translate videos to Vietnamese (v2)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--url",  type=str, help="Single video URL")
    group.add_argument("--urls", type=str, help="Text file with one URL per line")

    parser.add_argument(
        "--bgm", type=str, default="duck", choices=["duck", "demucs", "none"],
        help="BGM processing mode (default: duck)"
    )
    parser.add_argument(
        "--voice", type=str, default=None,
        help="TTS voice override (e.g. vi-VN-HoaiMyNeural)"
    )
    parser.add_argument(
        "--burn-subs", action="store_true",
        help="Burn Vietnamese subtitles into video"
    )
    parser.add_argument(
        "--upload-youtube", action="store_true",
        help="Upload to YouTube after processing"
    )
    parser.add_argument(
        "--upload-facebook", action="store_true",
        help="Upload to Facebook after processing"
    )

    args = parser.parse_args()

    # Collect URLs
    urls = []
    if args.url:
        urls = [args.url.strip()]
    elif args.urls:
        url_file = Path(args.urls)
        if not url_file.exists():
            print(f"URL file not found: {url_file}", file=sys.stderr)
            sys.exit(1)
        urls = [l.strip() for l in url_file.read_text(encoding="utf-8").splitlines() if l.strip()]

    if not urls:
        print("No URLs provided.", file=sys.stderr)
        sys.exit(1)

    log(f"Processing {len(urls)} video(s)...")
    log(f"BGM mode  : {args.bgm}")
    log(f"Output dir: {OUTPUT_BASE_DIR}")

    results, errors = [], []

    for i, url in enumerate(urls, 1):
        log(f"\n{'='*55}")
        log(f"[{i}/{len(urls)}] {url}")
        log("=" * 55)
        try:
            result = process_url(
                url,
                tts_voice=args.voice,
                bgm_mode=args.bgm,
                burn_subs=args.burn_subs,
                upload_youtube=args.upload_youtube,
                upload_facebook=args.upload_facebook,
            )
            results.append(result)
        except Exception as e:
            log(f"FAILED: {e}")
            errors.append({"url": url, "error": str(e)})

    log(f"\n{'='*55}")
    log(f"Batch complete: {len(results)} succeeded, {len(errors)} failed")
    if errors:
        log("Failed URLs:")
        for err in errors:
            log(f"  - {err['url']}: {err['error']}")


if __name__ == "__main__":
    main()
