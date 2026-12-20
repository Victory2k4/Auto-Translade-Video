"""
src/asr_groq.py
Speech recognition using Groq Whisper large-v3.
Falls back to local faster-whisper if GROQ_API_KEY is not set.

Outputs:
  - transcript_original.json  (list of segments with timestamps)
  - transcript_original.srt   (SRT subtitle file)
"""

import json
import subprocess
from pathlib import Path
from typing import Callable, Optional

from config import GROQ_API_KEY, WHISPER_MODEL, SOURCE_LANG, SCRATCH_DIR


def run_asr(
    audio_path: Path,
    job_dir: Path,
    job_id: str,
    log: Callable[[str], None] = print,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> list:
    """
    Run ASR on the given audio file.

    Tries Groq Whisper large-v3 first; falls back to local faster-whisper
    if GROQ_API_KEY is not configured.

    Args:
        audio_path: Path to the WAV audio file.
        job_dir:    Output directory for this job (transcript files saved here).
        job_id:     Unique job identifier.
        log:        Logging callback.
        progress_callback: Optional callback(percent, message).

    Returns:
        List of segment dicts with keys: start, end, text, text_vi.
    """
    if GROQ_API_KEY:
        log("🎙️ ASR: Using Groq Whisper large-v3...")
        segments = _run_groq_whisper(audio_path, log, progress_callback)
    else:
        log("🎙️ ASR: GROQ_API_KEY not set, falling back to local faster-whisper...")
        segments = _run_faster_whisper(audio_path, log, progress_callback)

    # Filter Whisper hallucinations (Oyasumi silence loops, YouTube outro spam)
    try:
        from src.subtitle_formatter import filter_whisper_hallucinations
        segments = filter_whisper_hallucinations(segments, log=log)
    except Exception as e:
        log(f"   ⚠️ Could not filter hallucinations: {e}")

    # Normalise segments
    segments = [
        {
            "id": i + 1,
            "start": seg["start"],
            "end": seg["end"],
            "text": seg["text"].strip(),
            "text_vi": "",
        }
        for i, seg in enumerate(segments)
        if seg.get("text", "").strip()
    ]

    # --- Save transcript_original.json ---
    json_path = job_dir / "transcript_original.json"
    json_path.write_text(json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"   ✓ Saved: {json_path.name}")

    # --- Save transcript_original.srt ---
    srt_path = job_dir / "transcript_original.srt"
    _write_srt(segments, srt_path, text_key="text")
    log(f"   ✓ Saved: {srt_path.name}")

    log(f"   Transcribed {len(segments)} segments")
    return segments


# ─── Groq Whisper ─────────────────────────────────────────────────────────────

def _run_groq_whisper(
    audio_path: Path,
    log: Callable,
    progress_callback: Optional[Callable] = None,
) -> list:
    """Transcribe audio using Groq Whisper large-v3 API."""
    try:
        from groq import Groq
    except ImportError:
        raise RuntimeError("groq package not installed. Run: pip install groq")

    client = Groq(api_key=GROQ_API_KEY)

    # Groq has a 25MB limit per request — split if needed
    file_size_mb = audio_path.stat().st_size / (1024 * 1024)
    log(f"   Audio size: {file_size_mb:.1f} MB")

    if file_size_mb > 24:
        log("   ⚠️  Audio > 24MB, splitting into chunks...")
        return _run_groq_chunked(client, audio_path, log, progress_callback)

    lang = SOURCE_LANG if SOURCE_LANG != "auto" else None

    with open(audio_path, "rb") as f:
        response = client.audio.transcriptions.create(
            model="whisper-large-v3",
            file=(audio_path.name, f, "audio/wav"),
            response_format="verbose_json",
            language=lang,
            timestamp_granularities=["segment"],
        )

    segments = []
    for seg in (response.segments or []):
        if isinstance(seg, dict):
            s_start, s_end, s_text = seg.get("start", 0.0), seg.get("end", 0.0), seg.get("text", "")
            s_no_speech = float(seg.get("no_speech_prob", 0.0) or 0.0)
        else:
            s_start, s_end, s_text = seg.start, seg.end, seg.text
            s_no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)

        if s_no_speech >= 0.75:
            continue

        if s_text.strip():
            segments.append({
                "start": float(s_start),
                "end": float(s_end),
                "text": s_text.strip(),
                "no_speech_prob": s_no_speech,
            })

    return segments


def _run_groq_chunked(
    client,
    audio_path: Path,
    log: Callable,
    progress_callback: Optional[Callable] = None,
    chunk_duration_sec: int = 600,
) -> list:
    """Split large audio into chunks and transcribe each with Groq."""
    import shutil
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"

    chunk_dir = audio_path.parent / "chunks"
    chunk_dir.mkdir(exist_ok=True)

    # Split with ffmpeg segment
    chunk_pattern = str(chunk_dir / "chunk_%04d.wav")
    cmd = [
        ffmpeg, "-y",
        "-i", str(audio_path),
        "-f", "segment",
        "-segment_time", str(chunk_duration_sec),
        "-c", "copy",
        chunk_pattern,
    ]
    subprocess.run(cmd, capture_output=True, check=True)

    chunks = sorted(chunk_dir.glob("chunk_*.wav"))
    all_segments = []
    time_offset = 0.0

    for i, chunk in enumerate(chunks):
        log(f"   Transcribing chunk {i+1}/{len(chunks)}...")
        lang = SOURCE_LANG if SOURCE_LANG != "auto" else None

        with open(chunk, "rb") as f:
            response = client.audio.transcriptions.create(
                model="whisper-large-v3",
                file=(chunk.name, f, "audio/wav"),
                response_format="verbose_json",
                language=lang,
                timestamp_granularities=["segment"],
            )

        for seg in (response.segments or []):
            if isinstance(seg, dict):
                s_start, s_end, s_text = seg.get("start", 0.0), seg.get("end", 0.0), seg.get("text", "")
                s_no_speech = float(seg.get("no_speech_prob", 0.0) or 0.0)
            else:
                s_start, s_end, s_text = seg.start, seg.end, seg.text
                s_no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)

            if s_no_speech >= 0.75:
                continue

            if s_text.strip():
                all_segments.append({
                    "start": float(s_start) + time_offset,
                    "end": float(s_end) + time_offset,
                    "text": s_text.strip(),
                    "no_speech_prob": s_no_speech,
                })

        # Calculate chunk duration for offset
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(chunk)],
            capture_output=True, text=True,
        )
        try:
            time_offset += float(probe.stdout.strip())
        except ValueError:
            time_offset += chunk_duration_sec

    return all_segments


# ─── Local faster-whisper fallback ────────────────────────────────────────────

def _run_faster_whisper(
    audio_path: Path,
    log: Callable,
    progress_callback: Optional[Callable] = None,
) -> list:
    """Transcribe audio using local faster-whisper model."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise RuntimeError(
            "Neither GROQ_API_KEY nor faster-whisper is available.\n"
            "Set GROQ_API_KEY in .env or run: pip install faster-whisper"
        )

    log(f"   Loading faster-whisper model '{WHISPER_MODEL}'...")
    model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")

    lang = SOURCE_LANG if SOURCE_LANG != "auto" else None
    raw_segments, info = model.transcribe(
        str(audio_path),
        language=lang,
        beam_size=5,
        vad_filter=True,
    )
    log(f"   Detected language: {info.language} ({info.language_probability:.2f})")

    segments = []
    for seg in raw_segments:
        segments.append({"start": seg.start, "end": seg.end, "text": seg.text})
        if info.duration > 0 and progress_callback:
            pct = int((seg.end / info.duration) * 100)
            progress_callback(min(pct, 99), f"Transcribing... {int(seg.end)}s / {int(info.duration)}s")

    return segments


# ─── SRT helper ───────────────────────────────────────────────────────────────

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
            f.write(f"{i}\n")
            f.write(f"{_fmt(seg['start'])} --> {_fmt(seg['end'])}\n")
            f.write(f"{seg.get(text_key, '')}\n\n")
