"""
src/synthesizer_vi.py
Vietnamese Text-to-Speech synthesizer.

Priority:
  1. Vbee API (VBEE_APP_ID + VBEE_API_KEY set)
  2. edge-tts (fallback, no API key needed)

Features:
  - Auto speed adjustment: if TTS is longer than original segment,
    speed up to TTS_MAX_SPEED (default 1.3x) using FFmpeg atempo.
  - Outputs segment WAV files to job_dir/segments/seg_NNN.wav
"""

import asyncio
import subprocess
from pathlib import Path
from typing import List, Optional, Callable

from config import (
    VBEE_APP_ID, VBEE_API_KEY, VBEE_VOICE_CODE,
    TTS_VOICE, TTS_MAX_SPEED, FFMPEG_PATH, SCRATCH_DIR,
)


def synthesize_all_segments(
    segments: List[dict],
    job_dir: Path,
    job_id: str,
    voice: Optional[str] = None,
    log: Callable[[str], None] = print,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> List[dict]:
    """
    Synthesize all transcript segments to audio files.

    Each segment gets a WAV file in job_dir/segments/.
    Speed is auto-adjusted to fit original segment duration.

    Args:
        segments:  List of segment dicts with 'text_vi', 'start', 'end'.
        job_dir:   Job output directory (segments/ subdir created here).
        job_id:    Unique job identifier.
        voice:     Override TTS voice name.
        log:       Logging callback.
        progress_callback: Optional callback(percent, message).

    Returns:
        Segments list with 'tts_path' and 'tts_duration' added.
    """
    seg_dir = job_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    use_vbee = bool(VBEE_APP_ID and VBEE_API_KEY)
    if use_vbee:
        log(f"   TTS: Using Vbee API (voice: {VBEE_VOICE_CODE})")
    else:
        tts_voice = voice or TTS_VOICE
        log(f"   TTS: Using edge-tts (voice: {tts_voice})")

    # Merge short segments to reduce API requests
    original_count = len(segments)
    segments = _merge_short_segments(segments)
    if len(segments) < original_count:
        log(f"   TTS: Merged segments {original_count} -> {len(segments)} to reduce API requests.")

    total = len(segments)
    for i, seg in enumerate(segments):
        text = seg.get("text_vi", "").strip()
        out_path = seg_dir / f"seg_{i+1:03d}.wav"

        # Avoid NoAudioReceived by skipping segments that only contain punctuation
        import re
        if not re.sub(r'[^\w\s]', '', text).strip():
            text = ""  # Force skip

        if not text:
            seg["tts_path"] = None
            seg["tts_duration"] = 0.0
        else:
            # Check cache
            if out_path.exists() and _get_audio_duration(out_path) > 0:
                seg["tts_path"] = str(out_path)
                seg["tts_duration"] = _get_audio_duration(out_path)
                continue

            try:
                if use_vbee:
                    _synthesize_vbee(text, out_path, log)
                else:
                    _synthesize_edge_tts(text, out_path, voice or TTS_VOICE)
            except Exception as e:
                log(f"   ⚠️  Warning: Failed to synthesize segment {i+1} (skipping): {e}")
                out_path.unlink(missing_ok=True)

            if out_path.exists():
                # Auto speed-adjust to fit within original segment duration
                orig_dur = seg["end"] - seg["start"]
                tts_dur = _get_audio_duration(out_path)

                if tts_dur > 0 and orig_dur > 0 and tts_dur > orig_dur:
                    speed = min(tts_dur / orig_dur, TTS_MAX_SPEED)
                    if speed > 1.01:
                        out_path = _speed_up_audio(out_path, speed)

                seg["tts_path"] = str(out_path)
                seg["tts_duration"] = _get_audio_duration(out_path)
            else:
                seg["tts_path"] = None
                seg["tts_duration"] = 0.0

            # Small delay to prevent rate limiting, increase slightly to help with 1-hour videos
            import time
            time.sleep(0.8)

        if progress_callback:
            pct = int((i + 1) / total * 100)
            progress_callback(pct, f"TTS synthesis... {i+1}/{total}")

    done = sum(1 for s in segments if s.get("tts_path"))
    log(f"   ✓ Synthesized {done}/{total} segments → {seg_dir}")
    return segments

def _merge_short_segments(segments: List[dict], max_gap: float = 0.5) -> List[dict]:
    """
    Merge adjacent segments if the gap between them is <= max_gap.
    Reduces the number of TTS API requests for heavily fragmented ASR outputs.
    """
    if not segments:
        return []
        
    merged = []
    current = segments[0].copy()
    
    for next_seg in segments[1:]:
        gap = next_seg["start"] - current["end"]
        # Also limit max duration of merged segment to ~15 seconds to avoid overly long TTS requests
        dur = next_seg["end"] - current["start"]
        
        if gap <= max_gap and dur <= 15.0:
            current["end"] = next_seg["end"]
            current["text_vi"] = current.get("text_vi", "").strip() + " " + next_seg.get("text_vi", "").strip()
        else:
            merged.append(current)
            current = next_seg.copy()
            
    merged.append(current)
    return merged

# ─── Vbee API ─────────────────────────────────────────────────────────────────

def _synthesize_vbee(text: str, output_path: Path, log=print) -> None:
    """
    Synthesize text using Vbee TTS API.
    Endpoint: https://api.vbee.vn/v1/tts
    Docs: https://vbee.vn/tts-api
    """
    try:
        import requests
    except ImportError:
        raise RuntimeError("requests not installed. Run: pip install requests")

    url = "https://api.vbee.vn/v1/tts"
    payload = {
        "app_id": VBEE_APP_ID,
        "input_text": text,
        "voice_code": VBEE_VOICE_CODE,
        "audio_type": "wav",
        "speed_rate": 1.0,
    }
    headers = {
        "Authorization": f"Bearer {VBEE_API_KEY}",
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=30)
        resp.raise_for_status()

        data = resp.json()
        audio_url = data.get("audio_url") or data.get("url") or data.get("data", {}).get("url")

        if audio_url:
            # Download audio file
            audio_resp = requests.get(audio_url, timeout=60)
            audio_resp.raise_for_status()
            output_path.write_bytes(audio_resp.content)
        elif data.get("audio_data"):
            # Base64 encoded audio
            import base64
            output_path.write_bytes(base64.b64decode(data["audio_data"]))
        else:
            raise ValueError(f"Unexpected Vbee response: {data}")

    except Exception as e:
        log(f"   ⚠️  Vbee TTS error: {e}, falling back to edge-tts")
        _synthesize_edge_tts(text, output_path, TTS_VOICE)


# Global flag to track if Edge TTS has blocked us due to rate limiting
EDGE_TTS_BLOCKED = False

def _synthesize_edge_tts(text: str, output_path: Path, voice: str) -> None:
    """Synthesize text using Microsoft edge-tts CLI. Outputs WAV.
    
    Uses subprocess to avoid asyncio.run() conflicts inside FastAPI's event loop.
    Falls back to Python API if CLI is unavailable.
    """
    global EDGE_TTS_BLOCKED
    
    import shutil
    import time

    if EDGE_TTS_BLOCKED:
        _synthesize_gtts(text, output_path, print)
        return

    mp3_path = output_path.with_suffix(".mp3")
    edge_tts_cli = shutil.which("edge-tts")

    max_retries = 3
    last_error_str = ""

    for attempt in range(max_retries):
        try:
            if edge_tts_cli:
                # ── Method 1: CLI subprocess (avoids asyncio conflicts) ─────────
                result = subprocess.run(
                    [
                        edge_tts_cli,
                        "--voice", voice,
                        "--text", text,
                        "--write-media", str(mp3_path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if result.returncode != 0 or not mp3_path.exists():
                    # Parse stderr carefully to avoid massive tracebacks in logs
                    stderr_lines = result.stderr.strip().split('\n')
                    short_err = stderr_lines[-1] if stderr_lines else "Unknown error"
                    raise RuntimeError(short_err)
            else:
                # ── Method 2: Python API via asyncio (run in new thread) ────────
                import asyncio
                import concurrent.futures
                import edge_tts

                async def _run():
                    communicate = edge_tts.Communicate(text, voice)
                    await communicate.save(str(mp3_path))

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(asyncio.run, _run())
                    future.result(timeout=30)

            break  # Success

        except Exception as e:
            last_error_str = str(e)
            if attempt < max_retries - 1:
                time.sleep(1) # Reduce wait time so it doesn't hang forever
            else:
                EDGE_TTS_BLOCKED = True
                print(f"   ⚠️  Edge TTS error: {last_error_str[:150]}")
                print("   🔄  Falling back to Google TTS (gTTS)...")
                _synthesize_gtts(text, output_path, print)
                return

    # Convert MP3 → WAV
    if mp3_path.exists():
        cmd = [
            FFMPEG_PATH, "-y",
            "-i", str(mp3_path),
            "-acodec", "pcm_s16le",
            "-ar", "44100",
            "-ac", "1",
            str(output_path),
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        mp3_path.unlink(missing_ok=True)


# ─── Google TTS (gTTS) Fallback ───────────────────────────────────────────────

def _synthesize_gtts(text: str, output_path: Path, log=print) -> None:
    """Synthesize text using Google Translate TTS (gTTS) as a fallback."""
    try:
        from gtts import gTTS
    except ImportError:
        log("   ❌  gTTS not installed. Run: pip install gTTS")
        raise RuntimeError("gTTS not installed")

    import subprocess
    mp3_path = output_path.with_suffix(".mp3")
    
    try:
        tts = gTTS(text=text, lang="vi", slow=False)
        tts.save(str(mp3_path))
        
        # Convert MP3 -> WAV
        if mp3_path.exists():
            cmd = [
                FFMPEG_PATH, "-y",
                "-i", str(mp3_path),
                "-acodec", "pcm_s16le",
                "-ar", "44100",
                "-ac", "1",
                str(output_path),
            ]
            subprocess.run(cmd, capture_output=True, check=True)
            mp3_path.unlink(missing_ok=True)
    except Exception as e:
        log(f"   ❌  gTTS Fallback also failed: {e}")
        raise RuntimeError(f"gTTS failed: {e}")

# ─── Speed adjustment ─────────────────────────────────────────────────────────

def _speed_up_audio(input_path: Path, speed: float) -> Path:
    """
    Speed up an audio file using FFmpeg atempo filter.
    atempo supports 0.5–2.0x; chain filters for > 2.0x.
    Returns path to the sped-up file (overwrites in place with _fast suffix).
    """
    output_path = input_path.with_stem(input_path.stem + "_fast")

    # Build atempo chain (each filter max 2.0x)
    tempo_filters = _build_atempo_chain(speed)
    af = ",".join(tempo_filters)

    cmd = [
        FFMPEG_PATH, "-y",
        "-i", str(input_path),
        "-af", af,
        "-acodec", "pcm_s16le",
        "-ar", "44100",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")

    if result.returncode != 0 or not output_path.exists():
        # Return original on failure
        return input_path

    return output_path


def _build_atempo_chain(speed: float) -> list:
    """Build a chain of atempo filters (each capped at 2.0x)."""
    filters = []
    while speed > 2.0:
        filters.append("atempo=2.0")
        speed /= 2.0
    if speed > 1.001:
        filters.append(f"atempo={speed:.4f}")
    return filters or ["atempo=1.0"]


# ─── Audio utilities ──────────────────────────────────────────────────────────

def _get_audio_duration(path: Path) -> float:
    """Get audio file duration in seconds using ffprobe."""
    import shutil
    ffprobe = shutil.which("ffprobe") or "ffprobe"
    cmd = [
        ffprobe, "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0


def list_available_voices() -> list:
    """Return a list of available edge-tts Vietnamese voices."""
    try:
        import edge_tts

        async def _get():
            return await edge_tts.list_voices()

        voices = asyncio.run(_get())
        return [v for v in voices if "vi" in v["Locale"].lower()]
    except Exception:
        return [
            {"ShortName": "vi-VN-NamMinhNeural", "Gender": "Male"},
            {"ShortName": "vi-VN-HoaiMyNeural", "Gender": "Female"},
        ]
