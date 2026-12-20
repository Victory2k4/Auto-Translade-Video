"""
src/audio_extractor.py
Extracts audio from video using FFmpeg and handles BGM processing.

BGM modes:
  duck   - reduce entire audio volume by BGM_DUCK_DB (fast, simple)
  demucs - AI vocal/BGM separation → keeps no_vocal.wav (requires demucs+torch)
  none   - skip BGM processing
"""

import subprocess
import shutil
import sys
from pathlib import Path
from typing import Optional
from config import FFMPEG_PATH, SCRATCH_DIR, BGM_MODE, BGM_DUCK_DB


def extract_audio(
    video_path: Path,
    job_id: str,
    output_dir: Optional[Path] = None,
    filename: str = "original_audio.wav",
) -> Path:
    """
    Extract the audio track from a video file as a 16kHz mono WAV.
    Optimal for Whisper ASR.

    Args:
        video_path:  Path to the source video file.
        job_id:      Unique job ID for naming outputs.
        output_dir:  Directory to save audio (defaults to SCRATCH_DIR).
        filename:    Output filename.

    Returns:
        Path to the extracted .wav audio file.
    """
    out_dir = Path(output_dir) if output_dir else SCRATCH_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_path = out_dir / filename

    cmd = [
        FFMPEG_PATH, "-y",
        "-i", str(video_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        str(audio_path),
    ]

    result = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )

    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed:\n{result.stderr}")

    if not audio_path.exists():
        raise FileNotFoundError(f"Extracted audio not found: {audio_path}")

    return audio_path


def process_bgm(
    audio_path: Path,
    job_dir: Path,
    mode: Optional[str] = None,
    log=print,
) -> Optional[Path]:
    """
    Process background music according to the selected mode.

    Args:
        audio_path: Path to the original_audio.wav file.
        job_dir:    Job output directory (for demucs output).
        mode:       BGM mode override; uses config BGM_MODE if None.
        log:        Logging callback.

    Returns:
        Path to no_vocal.wav (bgm-only track) if mode produces one,
        otherwise None (caller uses ducked/original audio for mixing).
    """
    mode = mode or BGM_MODE

    if mode == "none":
        log("   BGM mode: none — skipping BGM processing")
        return None

    elif mode == "duck":
        log(f"   BGM mode: duck — reducing volume {BGM_DUCK_DB}dB...")
        ducked_path = job_dir / "audio_ducked.wav"
        _duck_audio(audio_path, ducked_path, BGM_DUCK_DB)
        log(f"   ✓ Ducked audio saved: {ducked_path.name}")
        return ducked_path

    elif mode == "demucs":
        log("   BGM mode: demucs — separating vocal/BGM with AI...")
        no_vocal = _run_demucs(audio_path, job_dir, log)
        if no_vocal:
            log(f"   ✓ BGM track saved: {no_vocal.name}")
        return no_vocal

    else:
        log(f"   ⚠️  Unknown BGM mode '{mode}', skipping.")
        return None


def _duck_audio(input_path: Path, output_path: Path, db_reduction: float) -> None:
    """Reduce audio volume by the specified number of dB."""
    # Convert dB reduction to a linear volume multiplier
    # volume filter accepts dB: e.g. volume=-12dB
    cmd = [
        FFMPEG_PATH, "-y",
        "-i", str(input_path),
        "-af", f"volume={db_reduction}dB",
        "-acodec", "pcm_s16le",
        "-ar", "44100",
        "-ac", "2",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg duck audio failed:\n{result.stderr}")


def _run_demucs(
    audio_path: Path,
    job_dir: Path,
    log=print,
) -> Optional[Path]:
    """
    Run demucs to separate vocals from background music.
    Returns path to the no_vocals.wav file.

    Requires: pip install demucs (+ PyTorch)
    """
    import importlib.util
    if importlib.util.find_spec("demucs") is None:
        log("   ⚠️  demucs not installed (pip install demucs). Falling back to duck mode.")
        ducked_path = job_dir / "audio_ducked.wav"
        _duck_audio(audio_path, ducked_path, BGM_DUCK_DB)
        return ducked_path

    demucs_out = job_dir / "demucs_out"
    demucs_out.mkdir(parents=True, exist_ok=True)

    # Convert to stereo 44.1kHz WAV first (demucs requirement)
    stereo_wav = job_dir / "audio_stereo.wav"
    _convert_to_stereo(audio_path, stereo_wav)

    cmd = [
        sys.executable, "-m", "demucs",
        "--two-stems", "vocals",       # Only separate vocals vs. no-vocals
        "--out", str(demucs_out),
        "--mp3",                       # Faster output; we'll convert back to WAV
        str(stereo_wav),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        log(f"   ⚠️  demucs failed: {result.stderr[:300]}")
        # Fallback to duck
        ducked_path = job_dir / "audio_ducked.wav"
        _duck_audio(audio_path, ducked_path, BGM_DUCK_DB)
        return ducked_path

    # Demucs output structure: demucs_out/htdemucs/audio_stereo/no_vocals.mp3
    no_vocal_mp3 = next(demucs_out.rglob("no_vocals.mp3"), None)
    no_vocal_wav = next(demucs_out.rglob("no_vocals.wav"), None)

    src = no_vocal_mp3 or no_vocal_wav
    if not src:
        log("   ⚠️  demucs output not found. Falling back to duck mode.")
        ducked_path = job_dir / "audio_ducked.wav"
        _duck_audio(audio_path, ducked_path, BGM_DUCK_DB)
        return ducked_path

    # Convert to WAV and place in job_dir
    no_vocal_out = job_dir / "no_vocal.wav"
    _convert_to_stereo(src, no_vocal_out)
    return no_vocal_out


def _convert_to_stereo(input_path: Path, output_path: Path) -> None:
    """Convert any audio to stereo 44.1kHz WAV."""
    cmd = [
        FFMPEG_PATH, "-y",
        "-i", str(input_path),
        "-ac", "2",
        "-ar", "44100",
        "-acodec", "pcm_s16le",
        str(output_path),
    ]
    subprocess.run(cmd, capture_output=True, check=True)


def strip_audio_from_video(
    video_path: Path,
    job_id: str,
    scratch_dir: Path = SCRATCH_DIR,
) -> Path:
    """Create a copy of the video with the original audio removed (muted)."""
    scratch_dir = Path(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    muted_path = scratch_dir / f"{job_id}_muted.mp4"

    cmd = [
        FFMPEG_PATH, "-y",
        "-i", str(video_path),
        "-c:v", "copy",
        "-an",
        str(muted_path),
    ]

    result = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg video strip failed:\n{result.stderr}")

    return muted_path


def get_video_duration(video_path: Path) -> float:
    """Get the duration of a video file in seconds using ffprobe."""
    ffprobe = shutil.which("ffprobe") or "ffprobe"

    cmd = [
        ffprobe,
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0
