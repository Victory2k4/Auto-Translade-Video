"""
batch_sub.py
CLI tool for the Sub-Only pipeline.

Usage:
    python batch_sub.py --url "https://youtube.com/watch?v=..."
    python batch_sub.py --urls urls.txt --style tiktok_yellow
    python batch_sub.py --url "..." --srt-only
    python batch_sub.py --url "..." --style bilingual --max-chars 38

Options:
    --url              Single video URL
    --urls             Text file with one URL per line
    --style            Subtitle style: clean_white | tiktok_yellow | bilingual (default: clean_white)
    --srt-only         Only generate SRT/ASS files, don't burn into video
    --max-chars        Maximum characters per subtitle line (default: 42)
"""

import argparse
import sys
import time
from pathlib import Path

from download_video import download_video
from pipeline_sub import run_pipeline_sub, SUB_JOB_STORE
from config import OUTPUT_BASE_DIR


BANNER = """
╔══════════════════════════════════════════════════════╗
║  Auto-Translate-Video v2 — Sub-Only Pipeline        ║
║  ⚡ Vietsub: Groq Whisper + Gemini 2.0 Flash        ║
║  Giữ 100% âm thanh gốc · Tối ưu cho video dài     ║
╚══════════════════════════════════════════════════════╝
"""


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def process_url(
    url: str,
    sub_style: str = "clean_white",
    burn_sub: bool = True,
    max_chars: int = 42,
) -> dict:
    """Process a single video URL through the Sub-Only pipeline."""
    import hashlib
    job_id = "sub_" + hashlib.md5(url.encode("utf-8")).hexdigest()[:8]
    log(f"Starting sub job [{job_id}] for: {url}")

    # Initialize job in store
    SUB_JOB_STORE[job_id] = {
        "id": job_id,
        "url": url,
        "status": "downloading",
        "progress": 0,
        "step": "Downloading video",
        "logs": [],
    }

    # Download
    log("⬇️  Downloading video...")
    video_path = download_video(url, job_id)
    log(f"   ✓ Downloaded: {video_path.name}")

    # Run Sub-Only pipeline
    result = run_pipeline_sub(
        job_id=job_id,
        video_path=video_path,
        sub_style=sub_style,
        burn_sub=burn_sub,
        max_chars_per_line=max_chars,
        log=log,
    )

    log(f"Job [{job_id}] complete!")
    log(f"  Output dir  : {result.get('job_dir', '')}")
    if result.get("video_subbed"):
        log(f"  Video (sub) : {result['video_subbed']}")
    log(f"  SRT (VI)    : {result.get('srt_vi', '')}")
    log(f"  ASS (VI)    : {result.get('ass_vi', '')}")
    if result.get("detected_language"):
        log(f"  Source lang : {result['detected_language']}")

    return result


def main():
    print(BANNER)

    parser = argparse.ArgumentParser(
        description="Sub-Only pipeline: Auto Vietsub for long videos",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--url", type=str, help="Single video URL")
    group.add_argument("--urls", type=str, help="Text file with one URL per line")

    parser.add_argument(
        "--style", type=str, default="clean_white",
        choices=["clean_white", "tiktok_yellow", "bilingual"],
        help="Subtitle style preset (default: clean_white)",
    )
    parser.add_argument(
        "--srt-only", action="store_true",
        help="Only generate SRT/ASS files, don't burn subtitles into video",
    )
    parser.add_argument(
        "--max-chars", type=int, default=42,
        help="Maximum characters per subtitle line (default: 42)",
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
        urls = [
            line.strip()
            for line in url_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    if not urls:
        print("No URLs provided.", file=sys.stderr)
        sys.exit(1)

    log(f"Processing {len(urls)} video(s) [Sub-Only mode]")
    log(f"Sub style  : {args.style}")
    log(f"Burn sub   : {'No (SRT/ASS only)' if args.srt_only else 'Yes'}")
    log(f"Max chars  : {args.max_chars}")
    log(f"Output dir : {OUTPUT_BASE_DIR}")

    results, errors = [], []

    for i, url in enumerate(urls, 1):
        log(f"\n{'=' * 55}")
        log(f"[{i}/{len(urls)}] {url}")
        log("=" * 55)
        try:
            result = process_url(
                url,
                sub_style=args.style,
                burn_sub=not args.srt_only,
                max_chars=args.max_chars,
            )
            results.append(result)
        except Exception as e:
            log(f"FAILED: {e}")
            errors.append({"url": url, "error": str(e)})

    log(f"\n{'=' * 55}")
    log(f"Batch complete: {len(results)} succeeded, {len(errors)} failed")
    if errors:
        log("Failed URLs:")
        for err in errors:
            log(f"  - {err['url']}: {err['error']}")


if __name__ == "__main__":
    main()
