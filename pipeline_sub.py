"""
pipeline_sub.py
Sub-Only Pipeline — Dedicated flow for subtitling long videos (2–3+ hours).

Completely separate from pipeline_vi.py (dubbing pipeline).
No TTS, no BGM processing, no audio merging.
Keeps 100% original audio. Optimized for speed and reliability.

Pipeline steps:
  STEP 1 - Download video (handled externally by web_server / CLI)
  STEP 2 - Extract audio (16kHz mono WAV)
  STEP 3 - ASR with checkpoint resume (Groq Whisper large-v3)
  STEP 4 - Translate to Vietnamese (Gemini 2.0 Flash, batched)
  STEP 5 - Format subtitles (smart line breaking + SRT/ASS)
  STEP 6 - Burn subtitles into video (FFmpeg, audio stream-copy)

Performance (2-hour video):
  Full dubbing pipeline: 30–90 minutes
  This Sub-Only pipeline: ~5–10 minutes
"""

import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from config import (
    FFMPEG_PATH, OUTPUT_BASE_DIR,
    GROQ_API_KEY, SOURCE_LANG,
)
from src.audio_extractor import extract_audio, get_video_duration
from src.translator import translate_segments
from src.subtitle_formatter import (
    split_long_lines,
    merge_short_segments,
    build_bilingual_segments,
    generate_srt,
    generate_ass,
    burn_sub_to_video,
)

# ─── Job Store (separate from dubbing pipeline) ──────────────────────────────
SUB_JOB_STORE: dict[str, dict] = {}


def get_sub_job(job_id: str) -> Optional[dict]:
    return SUB_JOB_STORE.get(job_id)


def update_sub_job(job_id: str, **kwargs):
    if job_id in SUB_JOB_STORE:
        SUB_JOB_STORE[job_id].update(kwargs)


# ─── Main Pipeline ───────────────────────────────────────────────────────────

def run_pipeline_sub(
    job_id: str,
    video_path: Path,
    sub_style: str = "clean_white",
    burn_sub: bool = True,
    max_chars_per_line: int = 42,
    video_title: Optional[str] = None,
    log: Callable[[str], None] = print,
) -> dict:
    """
    Run the Sub-Only pipeline for long videos.

    This pipeline is optimized for videos 2–3+ hours long.
    It only does: Extract Audio → ASR → Translate → Format Sub → Burn Sub.
    No TTS, no BGM, no audio merging. Keeps 100% original audio.

    Args:
        job_id:              Unique job identifier.
        video_path:          Path to the video file.
        sub_style:           Subtitle style preset:
                             'tiktok_yellow' | 'clean_white' | 'bilingual'.
        burn_sub:            If True, burn subtitles into video.
                             If False, only generate SRT/ASS files.
        max_chars_per_line:  Maximum characters per subtitle line.
        video_title:         Original video title (for logging).
        log:                 Logging callback.

    Returns:
        Dict with output paths and detected language.
    """
    # ─── Create job output directory ──────────────────────────────────────────
    job_dir = OUTPUT_BASE_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    log(f"📁 Job directory: {job_dir}")

    result = {
        "job_dir": str(job_dir),
        "video_subbed": None,
        "srt_vi": None,
        "srt_original": None,
        "srt_bilingual": None,
        "ass_vi": None,
        "detected_language": None,
    }

    # ─── STEP 2: Extract audio ────────────────────────────────────────────────
    _step(job_id, log, 5, "STEP 2: Extracting audio...", "extract_audio")
    audio_path = job_dir / "original_audio.wav"
    if audio_path.exists():
        log("   ⏭️ Audio already extracted, skipping...")
    else:
        audio_path = extract_audio(
            video_path, job_id, output_dir=job_dir, filename="original_audio.wav"
        )

    video_duration = get_video_duration(video_path)
    dur_min = video_duration / 60
    dur_str = f"{int(dur_min)}m" if dur_min < 60 else f"{int(dur_min // 60)}h{int(dur_min % 60)}m"
    log(f"   ✓ Audio extracted ({dur_str}, {audio_path.stat().st_size / 1024 / 1024:.0f} MB)")

    # ─── STEP 3: ASR with checkpoint ─────────────────────────────────────────
    _step(job_id, log, 10, "STEP 3: Running ASR (Speech-to-Text)...", "asr")
    transcript_orig_path = job_dir / "transcript_original.json"
    checkpoint_asr_path = job_dir / "checkpoint_asr.json"

    is_asr_complete = False
    if transcript_orig_path.exists():
        try:
            segments = json.loads(transcript_orig_path.read_text(encoding="utf-8"))
            if segments:
                last_end = max(s.get("end", 0) for s in segments)
                # Video is considered fully transcribed if last segment covers >= 85% of video
                if last_end >= max(video_duration - 60, video_duration * 0.85):
                    is_asr_complete = True
                    log(f"   ⏭️ Full original transcript found ({len(segments)} segments up to {last_end:.1f}s), loading...")
                else:
                    log(f"   ⚠️ Existing transcript incomplete (covers only {last_end:.1f}s / {video_duration:.1f}s). Resuming ASR...")
        except Exception:
            is_asr_complete = False

    if not is_asr_complete:
        segments, detected_lang = _run_asr_with_checkpoint(
            audio_path, job_dir, job_id, log,
            progress_base=10, progress_range=40,
        )
        result["detected_language"] = detected_lang
        log(f"   🌐 Detected language: {detected_lang}")

        # Save transcript_original.json
        transcript_orig_path.write_text(
            json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # Save transcript_original.srt
        srt_orig = job_dir / "transcript_original.srt"
        generate_srt(segments, srt_orig, text_key="text")
        log(f"   ✓ Saved: {srt_orig.name} ({len(segments)} segments)")
    else:
        # Recover detected language from checkpoint
        if checkpoint_asr_path.exists():
            try:
                cp = json.loads(checkpoint_asr_path.read_text(encoding="utf-8"))
                result["detected_language"] = cp.get("detected_language", "unknown")
            except Exception:
                pass

    result["srt_original"] = str(job_dir / "transcript_original.srt")
    update_sub_job(job_id, transcript_count=len(segments))

    # ─── STEP 4: Translate ────────────────────────────────────────────────────
    _step(job_id, log, 52, "STEP 4: Translating to Vietnamese...", "translate")
    transcript_vi_path = job_dir / "transcript_vi.json"

    is_vi_complete = False
    if transcript_vi_path.exists():
        try:
            vi_segments = json.loads(transcript_vi_path.read_text(encoding="utf-8"))
            if vi_segments and len(vi_segments) == len(segments):
                last_end = max(s.get("end", 0) for s in vi_segments)
                if last_end >= max(video_duration - 60, video_duration * 0.85):
                    # Quality check: verify translation completeness
                    # Count segments where text_vi is still the same as text (untranslated)
                    import re as _re
                    _foreign_re = _re.compile(r'[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff\uac00-\ud7af]')
                    untranslated = sum(
                        1 for s in vi_segments
                        if (s.get("text_vi", "").strip() and _foreign_re.search(s.get("text_vi", "")))
                        or (s.get("text_vi", "").strip() == s.get("text", "").strip() and _foreign_re.search(s.get("text", "")))
                        or not s.get("text_vi", "").strip()
                    )
                    untranslated_pct = (untranslated / len(vi_segments) * 100) if vi_segments else 0

                    if untranslated_pct <= 2:
                        is_vi_complete = True
                        segments = vi_segments
                        log(f"   ⏭️ Full Vietnamese transcript found ({len(segments)} segments, {untranslated_pct:.1f}% untranslated), loading...")
                    else:
                        log(f"   ⚠️ Existing Vietnamese transcript has {untranslated_pct:.1f}% untranslated ({untranslated}/{len(vi_segments)}). Re-translating...")
                else:
                    log(f"   ⚠️ Existing Vietnamese transcript only covers {last_end:.1f}s. Re-translating...")
            else:
                log(f"   ⚠️ Vietnamese transcript count mismatch ({len(vi_segments)} vs {len(segments)}). Re-translating...")
        except Exception:
            is_vi_complete = False

    if not is_vi_complete:
        def trans_progress(pct, msg):
            update_sub_job(
                job_id,
                progress=52 + int(pct * 0.23),
                step=f"Translating: {msg}",
            )

        segments = translate_segments(
            segments, job_dir, log=log, progress_callback=trans_progress
        )

    # ─── STEP 5: Format subtitles ────────────────────────────────────────────
    _step(job_id, log, 78, "STEP 5: Formatting subtitles...", "format_sub")

    # Merge short fragmented segments
    original_count = len(segments)
    segments = merge_short_segments(segments, text_key="text_vi")
    if len(segments) < original_count:
        log(f"   Merged fragmented segments: {original_count} → {len(segments)}")

    # Smart line breaking
    segments = split_long_lines(
        segments, max_chars=max_chars_per_line, text_key="text_vi"
    )
    log(f"   ✓ Line breaking applied (max {max_chars_per_line} chars/line)")

    # Generate SRT (Vietnamese)
    srt_vi_path = job_dir / "transcript_vi.srt"
    generate_srt(segments, srt_vi_path, text_key="text_vi")
    result["srt_vi"] = str(srt_vi_path)
    log(f"   ✓ Saved: {srt_vi_path.name}")

    # Generate ASS (Vietnamese, with style)
    ass_vi_path = job_dir / "transcript_vi.ass"
    generate_ass(segments, ass_vi_path, style_preset=sub_style, text_key="text_vi")
    result["ass_vi"] = str(ass_vi_path)
    log(f"   ✓ Saved: {ass_vi_path.name} (style: {sub_style})")

    # Generate bilingual SRT if style is bilingual
    if sub_style == "bilingual":
        bilingual_segs = build_bilingual_segments(segments)
        srt_bi_path = job_dir / "transcript_bilingual.srt"
        generate_srt(bilingual_segs, srt_bi_path, text_key="text_bilingual")
        result["srt_bilingual"] = str(srt_bi_path)
        log(f"   ✓ Saved: {srt_bi_path.name}")

    # ─── STEP 6: Burn subtitles into video ────────────────────────────────────
    if burn_sub:
        from src.subtitle_formatter import validate_video
        _step(job_id, log, 85, "STEP 6: Burning subtitles into video...", "burn_sub")
        output_video = job_dir / "video_subbed.mp4"

        # Validate existing file — must be valid and must have used full translation
        re_encode_needed = True
        if output_video.exists():
            if validate_video(output_video) and is_asr_complete and is_vi_complete:
                log("   ⏭️ Subtitled video found and fully validated, skipping...")
                re_encode_needed = False
            else:
                log("   ⚠️ Existing video needs to be updated with full Vietsub, re-encoding...")
                output_video.unlink()

        if re_encode_needed:
            burn_sub_to_video(
                video_path=video_path,
                sub_path=ass_vi_path,
                output_path=output_video,
                log=log,
            )

        result["video_subbed"] = str(output_video)
    else:
        log("   📄 Burn sub disabled — SRT/ASS files generated only")

    # ─── Done ─────────────────────────────────────────────────────────────────
    update_sub_job(job_id, status="done", progress=100, step="Complete", result=result)

    log(f"\n{'=' * 60}")
    log("✅ SUB-ONLY PIPELINE COMPLETE")
    log(f"   Output dir   : {job_dir}")
    if result.get("video_subbed"):
        log(f"   Video (sub)  : {result['video_subbed']}")
    log(f"   SRT (VI)     : {result.get('srt_vi', '—')}")
    log(f"   ASS (VI)     : {result.get('ass_vi', '—')}")
    if result.get("detected_language"):
        log(f"   Source lang  : {result['detected_language']}")
    log(f"   Duration     : {dur_str}")
    log("=" * 60)

    return result


# ─── ASR with Checkpoint Resume ──────────────────────────────────────────────

# Mapping of common language names to ISO 639-1 two-letter codes supported by Whisper/Groq
_LANG_TO_ISO = {
    "english": "en", "vietnamese": "vi", "chinese": "zh", "japanese": "ja",
    "korean": "ko", "french": "fr", "german": "de", "spanish": "es",
    "russian": "ru", "italian": "it", "portuguese": "pt", "arabic": "ar",
    "hindi": "hi", "thai": "th", "indonesian": "id", "dutch": "nl",
    "polish": "pl", "turkish": "tr", "ukrainian": "uk", "swedish": "sv",
    "czech": "cs", "romanian": "ro", "hungarian": "hu", "greek": "el",
    "danish": "da", "finnish": "fi", "norwegian": "no", "hebrew": "he",
}


def _to_iso639_1(lang: Optional[str]) -> Optional[str]:
    if not lang:
        return None
    s = lang.strip().lower()
    if len(s) == 2:
        return s
    return _LANG_TO_ISO.get(s, None)


def _run_asr_with_checkpoint(
    audio_path: Path,
    job_dir: Path,
    job_id: str,
    log: Callable,
    chunk_duration_sec: int = 300,     # 5 minutes per chunk (stays under Groq 25MB)
    progress_base: int = 10,
    progress_range: int = 40,
) -> tuple[list, str]:
    """
    Run ASR on audio file with checkpoint resume support.

    Splits audio into 5-minute chunks, transcribes each with Groq Whisper,
    and saves a checkpoint after each chunk. If interrupted mid-way,
    re-running will resume from the last completed chunk.
    """
    checkpoint_path = job_dir / "checkpoint_asr.json"
    chunk_dir = job_dir / "chunks"
    chunk_dir.mkdir(exist_ok=True)

    file_size_mb = audio_path.stat().st_size / (1024 * 1024)
    log(f"   Audio size: {file_size_mb:.1f} MB")

    # ── Split audio into chunks (only if not already split) ──
    chunks = sorted(chunk_dir.glob("chunk_*.wav"))
    if not chunks:
        log(f"   Splitting audio into {chunk_duration_sec}s chunks...")
        chunk_pattern = str(chunk_dir / "chunk_%04d.wav")
        cmd = [
            FFMPEG_PATH, "-y",
            "-i", str(audio_path),
            "-f", "segment",
            "-segment_time", str(chunk_duration_sec),
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            chunk_pattern,
        ]
        subprocess.run(
            cmd, capture_output=True, check=True,
            encoding="utf-8", errors="replace",
        )
        chunks = sorted(chunk_dir.glob("chunk_*.wav"))

    total_chunks = len(chunks)
    log(f"   Total chunks: {total_chunks}")

    # ── Load checkpoint if exists ──
    completed_chunks: set = set()
    all_segments: list = []
    detected_language = "unknown"

    if checkpoint_path.exists():
        try:
            cp = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            completed_chunks = set(cp.get("completed_chunks", []))
            all_segments = cp.get("segments_so_far", [])
            detected_language = cp.get("detected_language", "unknown")
            remaining = total_chunks - len(completed_chunks)
            log(f"   📂 Resuming from checkpoint: "
                f"{len(completed_chunks)}/{total_chunks} chunks done, "
                f"{remaining} remaining")
        except Exception as e:
            log(f"   ⚠️ Could not read checkpoint: {e}")

    # ── Check if all chunks already done ──
    if len(completed_chunks) >= total_chunks:
        log("   ⏭️ All chunks already transcribed (from checkpoint)")
        segments = _normalize_segments(all_segments)
        return segments, detected_language

    # ── Transcribe remaining chunks ──
    if not GROQ_API_KEY:
        log("   ⚠️ GROQ_API_KEY not set, using local faster-whisper...")
        from src.asr_groq import _run_faster_whisper
        raw_segments = _run_faster_whisper(audio_path, log)
        segments = _normalize_segments(raw_segments)
        return segments, "auto"

    from groq import Groq
    client = Groq(api_key=GROQ_API_KEY)

    # Compute time offsets for each chunk
    time_offsets = _compute_chunk_offsets(chunks)

    for i, chunk in enumerate(chunks):
        if i in completed_chunks:
            continue

        remaining = total_chunks - i
        log(f"   🎙️ Transcribing chunk {i + 1}/{total_chunks} "
            f"({remaining} remaining)...")

        pct = progress_base + int(((i + 1) / total_chunks) * progress_range)
        update_sub_job(
            job_id, progress=pct,
            step=f"ASR: chunk {i + 1}/{total_chunks}",
        )

        # Auto-detect language from first chunk; use it for subsequent chunks
        lang = None
        if detected_language not in ("unknown", "auto"):
            lang = _to_iso639_1(detected_language)
        elif SOURCE_LANG != "auto":
            lang = _to_iso639_1(SOURCE_LANG)

        try:
            with open(chunk, "rb") as f:
                response = client.audio.transcriptions.create(
                    model="whisper-large-v3",
                    file=(chunk.name, f, "audio/wav"),
                    response_format="verbose_json",
                    language=lang,
                    timestamp_granularities=["segment"],
                )

            # Detect language from first successful chunk
            if detected_language == "unknown":
                raw_lang = getattr(response, "language", None) or "unknown"
                detected_language = _to_iso639_1(raw_lang) or raw_lang

            offset = time_offsets[i]
            for seg in (response.segments or []):
                if isinstance(seg, dict):
                    s_start = seg.get("start", 0.0)
                    s_end = seg.get("end", 0.0)
                    s_text = seg.get("text", "")
                    s_no_speech = float(seg.get("no_speech_prob", 0.0) or 0.0)
                else:
                    s_start = getattr(seg, "start", 0.0)
                    s_end = getattr(seg, "end", 0.0)
                    s_text = getattr(seg, "text", "")
                    s_no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)

                # Skip obvious non-speech segments (> 75% probability of background noise/silence)
                if s_no_speech >= 0.75:
                    continue

                if s_text.strip():
                    all_segments.append({
                        "start": float(s_start) + offset,
                        "end": float(s_end) + offset,
                        "text": s_text.strip(),
                        "no_speech_prob": s_no_speech,
                    })

            completed_chunks.add(i)

            # ★ Save checkpoint after each chunk
            _save_asr_checkpoint(
                checkpoint_path, total_chunks,
                completed_chunks, all_segments, detected_language,
            )

        except Exception as e:
            log(f"   ❌ Chunk {i + 1} failed: {e}")
            log(f"   💾 Checkpoint saved — {len(completed_chunks)}/{total_chunks} done")
            raise RuntimeError(f"ASR chunk {i + 1}/{total_chunks} failed: {e}")

    # Normalize and return
    segments = _normalize_segments(all_segments)
    return segments, detected_language


def _save_asr_checkpoint(
    path: Path,
    total_chunks: int,
    completed_chunks: set,
    segments: list,
    detected_language: str,
):
    """Save ASR progress checkpoint to disk."""
    data = {
        "total_chunks": total_chunks,
        "completed_chunks": sorted(completed_chunks),
        "segments_so_far": segments,
        "detected_language": detected_language,
        "last_updated": datetime.now().isoformat(),
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _normalize_segments(raw_segments: list) -> list:
    """Sort, de-duplicate, filter hallucinations, and add IDs to segment list."""
    from src.subtitle_formatter import filter_whisper_hallucinations
    raw_segments = filter_whisper_hallucinations(raw_segments)

    # Sort by start time
    raw_segments.sort(key=lambda s: s["start"])

    # De-duplicate near-overlapping segments (from chunk boundaries)
    deduped = []
    for seg in raw_segments:
        if deduped and abs(seg["start"] - deduped[-1]["start"]) < 0.5:
            # Keep the longer text version
            if len(seg.get("text", "")) > len(deduped[-1].get("text", "")):
                deduped[-1] = seg
            continue
        deduped.append(seg)

    # Add sequential IDs and text_vi placeholder
    for i, seg in enumerate(deduped):
        seg["id"] = i + 1
        seg.setdefault("text_vi", "")

    return deduped


def _compute_chunk_offsets(chunks: list) -> dict:
    """Compute the time offset for each chunk using ffprobe."""
    import shutil
    ffprobe = shutil.which("ffprobe") or "ffprobe"

    offsets = {}
    cumulative = 0.0

    for i, chunk in enumerate(chunks):
        offsets[i] = cumulative
        result = subprocess.run(
            [ffprobe, "-v", "error",
             "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1",
             str(chunk)],
            capture_output=True, text=True,
        )
        try:
            cumulative += float(result.stdout.strip())
        except ValueError:
            cumulative += 300  # fallback 5 min

    return offsets


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _step(job_id: str, log: Callable, progress: int, message: str, step_key: str):
    """Log a pipeline step and update job progress."""
    log(f"\n{'─' * 50}")
    log(f"  {message}")
    update_sub_job(job_id, progress=progress, step=message, current_step=step_key)
