"""
pipeline_vi.py
Main 9-step pipeline orchestrator for Auto-Translate-Video.

Pipeline steps:
  STEP 1  - Download video
  STEP 2  - Extract audio (original_audio.wav)
  STEP 2.5- BGM processing (duck / demucs / none)
  STEP 3  - ASR (Groq Whisper large-v3)
  STEP 4  - Translate to Vietnamese (Gemini 2.0 Flash)
  STEP 5  - TTS synthesis (Vbee / edge-tts)
  STEP 6  - Build merged audio (audio_vi_full.wav)
  STEP 7  - Dub video (dubbed_video.mp4)
  STEP 8  - Generate metadata (youtube_metadata.json)
  STEP 9  - Upload (YouTube + Facebook)

Output directory: output/VN/[timestamp]_v1/
"""

import subprocess
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from config import (
    FFMPEG_PATH, OUTPUT_BASE_DIR, BGM_MODE
)
from src.audio_extractor import extract_audio, process_bgm, get_video_duration
from src.asr_groq import run_asr
from src.translator import translate_segments
from src.synthesizer_vi import synthesize_all_segments
from src.audio_merger import build_audio_vi_full
from src.metadata_generator import generate_metadata
from src.uploader import upload_to_youtube, upload_to_facebook

# Shared job store
JOB_STORE: dict[str, dict] = {}


def get_job(job_id: str) -> Optional[dict]:
    return JOB_STORE.get(job_id)


def update_job(job_id: str, **kwargs):
    if job_id in JOB_STORE:
        JOB_STORE[job_id].update(kwargs)


def run_pipeline_vi(
    job_id: str,
    video_path: Path,
    tts_voice: Optional[str] = None,
    bgm_mode: Optional[str] = None,
    upload_youtube: bool = False,
    upload_facebook: bool = False,
    burn_subtitles: bool = False,
    video_title: Optional[str] = None,
    log: Callable[[str], None] = print,
) -> dict:
    """
    Run the full 9-step Vietnamese dubbing pipeline.

    Args:
        job_id:          Unique job identifier.
        video_path:      Path to the downloaded video file.
        tts_voice:       Override TTS voice name.
        bgm_mode:        BGM handling: 'duck' | 'demucs' | 'none' (default from config).
        upload_youtube:  If True, upload to YouTube after completion.
        upload_facebook: If True, upload to Facebook after completion.
        burn_subtitles:  If True, burn VI subtitles into final video.
        video_title:     Original video title (for metadata hint).
        log:             Logging callback.

    Returns:
        Dict with output paths and upload URLs.
    """
    # ─── Create job output directory ──────────────────────────────────────────
    job_dir = OUTPUT_BASE_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    log(f"📁 Job directory: {job_dir}")

    # ─── Smart Invalidation (Clear cache if params changed) ───────────────────
    params_path = job_dir / "job_params.json"
    current_params = {"tts_voice": tts_voice, "bgm_mode": bgm_mode}
    if params_path.exists():
        try:
            old_params = json.loads(params_path.read_text(encoding="utf-8"))
            if old_params.get("tts_voice") != tts_voice:
                log("   🔄 TTS Voice changed, invalidating TTS cache...")
                import shutil
                shutil.rmtree(job_dir / "segments", ignore_errors=True)
                (job_dir / "audio_vi_full.wav").unlink(missing_ok=True)
                (job_dir / "dubbed_video.mp4").unlink(missing_ok=True)
            if old_params.get("bgm_mode") != bgm_mode:
                log("   🔄 BGM Mode changed, invalidating BGM cache...")
                (job_dir / "audio_ducked.wav").unlink(missing_ok=True)
                (job_dir / "no_vocal.wav").unlink(missing_ok=True)
                (job_dir / "vocal.wav").unlink(missing_ok=True)
                (job_dir / "audio_vi_full.wav").unlink(missing_ok=True)
                (job_dir / "dubbed_video.mp4").unlink(missing_ok=True)
        except Exception as e:
            log(f"   ⚠️ Could not read old params: {e}")
    params_path.write_text(json.dumps(current_params), encoding="utf-8")

    result = {
        "job_dir": str(job_dir),
        "video": None,
        "video_with_subs": None,
        "srt_vi": None,
        "srt_original": None,
        "metadata": None,
        "youtube_url": None,
        "facebook_url": None,
    }

    # ─── STEP 2: Extract audio ────────────────────────────────────────────────
    _step(job_id, log, 10, "STEP 2: Extracting audio...", "extract_audio")
    audio_path = job_dir / "original_audio.wav"
    if audio_path.exists():
        log("   ⏭️ Audio already extracted, skipping...")
        video_duration = get_video_duration(video_path)
    else:
        audio_path = extract_audio(video_path, job_id, output_dir=job_dir, filename="original_audio.wav")
        video_duration = get_video_duration(video_path)
        log(f"   ✓ Audio extracted: {audio_path.name} ({video_duration:.1f}s)")

    # ─── STEP 2.5: BGM processing ─────────────────────────────────────────────
    _step(job_id, log, 16, "STEP 2.5: Processing background music...", "bgm")
    active_bgm_mode = bgm_mode or BGM_MODE
    if active_bgm_mode == "duck" and (job_dir / "audio_ducked.wav").exists():
        log("   ⏭️ BGM already processed, skipping...")
        bgm_track = job_dir / "audio_ducked.wav"
    elif active_bgm_mode == "demucs" and (job_dir / "no_vocal.wav").exists():
        log("   ⏭️ BGM already processed, skipping...")
        bgm_track = job_dir / "no_vocal.wav"
    else:
        bgm_track = process_bgm(audio_path, job_dir, mode=active_bgm_mode, log=log)

    # ─── STEP 3 & 4: ASR & Translate ──────────────────────────────────────────
    transcript_vi_path = job_dir / "transcript_vi.json"
    transcript_orig_path = job_dir / "transcript_original.json"

    if transcript_vi_path.exists():
        log("   ⏭️ Translated transcript found, skipping ASR & Translation...")
        segments = json.loads(transcript_vi_path.read_text(encoding="utf-8"))
        result["srt_original"] = str(job_dir / "transcript_original.srt")
        srt_vi_path = job_dir / "transcript_vi.srt"
        result["srt_vi"] = str(srt_vi_path)
    else:
        # STEP 3: ASR
        _step(job_id, log, 22, "STEP 3: Running ASR (Groq Whisper large-v3)...", "asr")
        if transcript_orig_path.exists():
            log("   ⏭️ Original transcript found, skipping ASR...")
            segments = json.loads(transcript_orig_path.read_text(encoding="utf-8"))
        else:
            def asr_progress(pct, msg):
                update_job(job_id, progress=22 + int(pct * 0.16), step=f"ASR: {msg}")
            segments = run_asr(audio_path, job_dir, job_id, log=log, progress_callback=asr_progress)

        update_job(job_id, transcript_count=len(segments))
        result["srt_original"] = str(job_dir / "transcript_original.srt")

        # STEP 4: Translate
        _step(job_id, log, 40, "STEP 4: Translating to Vietnamese...", "translate")
        def trans_progress(pct, msg):
            update_job(job_id, progress=40 + int(pct * 0.12), step=f"Translating: {msg}")
        segments = translate_segments(segments, job_dir, log=log, progress_callback=trans_progress)
        
        srt_vi_path = job_dir / "transcript_vi.srt"
        _write_srt(segments, srt_vi_path, text_key="text_vi")
        result["srt_vi"] = str(srt_vi_path)

    # ─── STEP 5: TTS synthesis ────────────────────────────────────────────────
    _step(job_id, log, 54, "STEP 5: Synthesizing Vietnamese TTS...", "tts")

    def tts_progress(pct, msg):
        update_job(job_id, progress=54 + int(pct * 0.14), step=f"TTS: {msg}")

    segments = synthesize_all_segments(
        segments, job_dir, job_id,
        voice=tts_voice, log=log, progress_callback=tts_progress,
    )

    # ─── STEP 6: Build merged audio ───────────────────────────────────────────
    _step(job_id, log, 70, "STEP 6: Building audio_vi_full.wav...", "audio_merge")
    audio_vi_full = job_dir / "audio_vi_full.wav"
    if audio_vi_full.exists():
        log("   ⏭️ Merged audio found, skipping merge...")
    else:
        audio_vi_full = build_audio_vi_full(
            segments, video_duration, job_dir,
            bgm_path=bgm_track, log=log,
        )
        log(f"   ✓ Merged audio: {audio_vi_full.name}")

    # ─── STEP 7: Dub video ────────────────────────────────────────────────────
    _step(job_id, log, 80, "STEP 7: Merging dubbed audio with video...", "video_merge")
    dubbed_video = job_dir / "dubbed_video.mp4"
    if dubbed_video.exists():
        log("   ⏭️ Dubbed video found, skipping dubbing...")
    else:
        dubbed_video = _merge_dubbed_video(video_path, audio_vi_full, job_dir, log)
        log(f"   ✓ Dubbed video: {dubbed_video.name}")
    result["video"] = str(dubbed_video)

    # Optional: burn subtitles
    if burn_subtitles and srt_vi_path.exists():
        _step(job_id, log, 84, "STEP 7b: Burning Vietnamese subtitles...", "burn_subs")
        burned = _burn_subtitles(dubbed_video, srt_vi_path, log)
        result["video_with_subs"] = str(burned)

    # ─── STEP 8: Generate metadata ────────────────────────────────────────────
    _step(job_id, log, 88, "STEP 8: Generating YouTube metadata...", "metadata")
    metadata = generate_metadata(segments, job_dir, video_title=video_title, log=log)
    result["metadata"] = str(job_dir / "youtube_metadata.json")

    # ─── STEP 9: Upload ───────────────────────────────────────────────────────
    if upload_youtube or upload_facebook:
        _step(job_id, log, 93, "STEP 9: Uploading...", "upload")

        if upload_youtube:
            yt_url = upload_to_youtube(dubbed_video, metadata, log=log)
            result["youtube_url"] = yt_url

        if upload_facebook:
            fb_url = upload_to_facebook(dubbed_video, metadata, log=log)
            result["facebook_url"] = fb_url
    else:
        log("📤 STEP 9: Upload skipped (not requested)")

    # ─── Done ─────────────────────────────────────────────────────────────────
    update_job(job_id, status="done", progress=100, step="Complete", result=result)

    log("=" * 60)
    log("✅ PIPELINE COMPLETE")
    log(f"   Output dir : {job_dir}")
    log(f"   Dubbed video: {dubbed_video}")
    if result.get("youtube_url"):
        log(f"   YouTube URL : {result['youtube_url']}")
    if result.get("facebook_url"):
        log(f"   Facebook URL: {result['facebook_url']}")
    log("=" * 60)

    return result


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _step(job_id: str, log: Callable, progress: int, message: str, step_key: str):
    """Log a pipeline step and update job progress."""
    log(f"\n{'─'*50}")
    log(f"  {message}")
    update_job(job_id, progress=progress, step=message, current_step=step_key)


def _merge_dubbed_video(
    video_path: Path,
    audio_path: Path,
    job_dir: Path,
    log: Callable,
) -> Path:
    """Merge original video stream with new dubbed audio track."""
    output_path = job_dir / "dubbed_video.mp4"

    cmd = [
        FFMPEG_PATH, "-y",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-map", "0:v:0",     # video stream from original
        "-map", "1:a:0",     # audio from TTS track
        "-c:v", "libx264",   # Re-encode to H.264 for web compatibility
        "-preset", "fast",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        str(output_path),
    ]

    result = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg merge failed:\n{result.stderr}")

    return output_path


def _burn_subtitles(video_path: Path, srt_path: Path, log: Callable) -> Path:
    """Burn SRT subtitles directly into the video."""
    output_path = video_path.parent / "dubbed_video_subbed.mp4"
    srt_escaped = str(srt_path).replace("\\", "/").replace(":", "\\:")

    cmd = [
        FFMPEG_PATH, "-y",
        "-i", str(video_path),
        "-vf", (
            f"subtitles='{srt_escaped}':"
            "force_style='FontName=Arial,FontSize=20,"
            "PrimaryColour=&HFFFFFF&,OutlineColour=&H000000&,Outline=2'"
        ),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "22",
        "-c:a", "copy",
        str(output_path),
    ]

    result = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if result.returncode != 0:
        log(f"   ⚠️  Subtitle burn failed: {result.stderr[:200]}")
        return video_path

    log(f"   ✓ Subtitled video: {output_path.name}")
    return output_path


def _write_srt(segments: list, path: Path, text_key: str = "text"):
    """Write segments to an SRT file."""
    def _fmt(seconds: float) -> str:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        ms = int((seconds % 1) * 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    with open(path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            text = seg.get(text_key, "")
            if text:
                f.write(f"{i}\n")
                f.write(f"{_fmt(seg['start'])} --> {_fmt(seg['end'])}\n")
                f.write(f"{text}\n\n")
