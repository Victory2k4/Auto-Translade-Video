"""
src/audio_merger.py
Merges all TTS segment audio files into a single audio_vi_full.wav track,
optionally mixed with the background music track.

Features:
  - Fit timeline: each segment placed at its original timestamp (adelay).
  - Overlap avoidance: segments are trimmed if they would overflow into the next.
  - Optional slow-down: apply atempo=0.92 to the final mix if needed.
  - BGM mix: blend no_vocal.wav / audio_ducked.wav with TTS audio.
"""

import subprocess
from pathlib import Path
from typing import List, Optional, Callable

from config import FFMPEG_PATH


def build_audio_vi_full(
    segments: List[dict],
    video_duration: float,
    job_dir: Path,
    bgm_path: Optional[Path] = None,
    slow_down: bool = False,
    log: Callable[[str], None] = print,
) -> Path:
    """
    Build the final Vietnamese audio track (audio_vi_full.wav).

    Args:
        segments:       Segment dicts with 'start', 'end', 'tts_path'.
        video_duration: Total video duration in seconds.
        job_dir:        Job output directory.
        bgm_path:       Optional path to BGM/ducked audio track.
        slow_down:      If True, apply atempo=0.92 to slow TTS track.
        log:            Logging callback.

    Returns:
        Path to audio_vi_full.wav.
    """
    output_path = job_dir / "audio_vi_full.wav"

    valid_segs = [
        s for s in segments
        if s.get("tts_path") and Path(s["tts_path"]).exists()
    ]

    if not valid_segs:
        log("   ⚠️  No TTS segments found — creating silent audio track")
        _create_silent_audio(output_path, video_duration)
        return output_path

    log(f"   Merging {len(valid_segs)} TTS segments into timeline...")

    # Step 1: Build TTS-only track (segments placed at timestamps)
    tts_track = job_dir / "tts_track_raw.wav"
    _build_tts_track(valid_segs, video_duration, tts_track, slow_down, log)

    # Step 2: Mix TTS + BGM if provided
    if bgm_path and bgm_path.exists():
        log(f"   Mixing TTS with BGM: {bgm_path.name}")
        _mix_tts_with_bgm(tts_track, bgm_path, video_duration, output_path)
    else:
        log("   No BGM track — using TTS audio only")
        # Just copy tts_track to output
        import shutil
        shutil.copy2(tts_track, output_path)

    log(f"   ✓ Final audio: {output_path.name}")
    return output_path


def _build_tts_track(
    segments: List[dict],
    video_duration: float,
    output_path: Path,
    slow_down: bool,
    log: Callable,
) -> None:
    """
    Place each TTS segment at its original start timestamp using FFmpeg adelay.
    Avoids overlap by trimming segments that would run into the next one.
    """
    inputs = []
    filter_parts = []
    mix_labels = []

    for i, seg in enumerate(segments):
        delay_ms = int(seg["start"] * 1000)
        tts_path = seg["tts_path"]

        # Calculate max allowed duration for this segment
        if i + 1 < len(segments):
            next_start = segments[i + 1]["start"]
            max_dur = next_start - seg["start"]
        else:
            max_dur = video_duration - seg["start"]

        max_dur = max(max_dur, 0.1)  # at least 100ms

        inputs += ["-i", tts_path]
        # Trim to max_dur, then apply delay, then pad to full video duration
        filter_parts.append(
            f"[{i}]atrim=end={max_dur:.3f},"
            f"adelay={delay_ms}|{delay_ms},"
            f"apad=whole_dur={video_duration:.3f}[a{i}]"
        )
        mix_labels.append(f"[a{i}]")

    filter_complex = ";".join(filter_parts)
    n = len(segments)
    filter_complex += f";{''.join(mix_labels)}amix=inputs={n}:normalize=0[mixed]"

    # Optional: slow down the track by 10% (atempo=0.92)
    if slow_down:
        log("   Applying slow-down (atempo=0.92)...")
        filter_complex += ";[mixed]atempo=0.92[out]"
        map_label = "[out]"
    else:
        map_label = "[mixed]"

    cmd = [
        FFMPEG_PATH, "-y",
        *inputs,
        "-filter_complex", filter_complex,
        "-map", map_label,
        "-acodec", "pcm_s16le",
        "-ar", "44100",
        "-ac", "2",
        "-t", str(video_duration),
        str(output_path),
    ]

    result = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg TTS track build failed:\n{result.stderr}")


def _mix_tts_with_bgm(
    tts_path: Path,
    bgm_path: Path,
    video_duration: float,
    output_path: Path,
) -> None:
    """Mix TTS speech audio with the background music track."""
    # Ensure BGM matches video duration; TTS takes priority (normalize=0 keeps levels)
    cmd = [
        FFMPEG_PATH, "-y",
        "-i", str(tts_path),
        "-i", str(bgm_path),
        "-filter_complex",
        f"[0][1]amix=inputs=2:normalize=0:dropout_transition=0[out]",
        "-map", "[out]",
        "-acodec", "pcm_s16le",
        "-ar", "44100",
        "-ac", "2",
        "-t", str(video_duration),
        str(output_path),
    ]
    result = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg BGM mix failed:\n{result.stderr}")


def _create_silent_audio(output_path: Path, duration: float) -> None:
    """Create a silent audio file of given duration."""
    cmd = [
        FFMPEG_PATH, "-y",
        "-f", "lavfi",
        "-i", f"anullsrc=r=44100:cl=stereo",
        "-t", str(duration),
        "-acodec", "pcm_s16le",
        str(output_path),
    ]
    subprocess.run(cmd, capture_output=True)
