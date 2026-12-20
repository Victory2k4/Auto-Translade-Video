"""
src/subtitle_formatter.py
Subtitle formatting, styling, and video burning utilities.

Features:
  - Smart line breaking for long subtitle text
  - Merge short fragmented segments
  - Generate SRT and ASS subtitle files with style presets
  - Burn subtitles into video using FFmpeg
  - Bilingual subtitle support (original + Vietnamese)

Style presets:
  tiktok_yellow  — Bold yellow text with black outline (TikTok/Reels viral)
  clean_white    — White text with semi-transparent background box (YouTube/Film)
  bilingual      — Two-line: small white original + large yellow Vietnamese
"""

import re
import subprocess
from pathlib import Path
from typing import List, Optional, Callable

from config import FFMPEG_PATH


# ─── Style Presets (ASS format) ───────────────────────────────────────────────
# ASS color format: &HAABBGGRR& (AA=alpha: 00=opaque, FF=transparent)

ASS_HEADER_TEMPLATE = """\
[Script Info]
Title: Auto-Translate-Video Subtitles
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{styles}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

STYLE_PRESETS = {
    "tiktok_yellow": {
        "description": "Bold yellow text with thick black outline — TikTok/Reels viral style",
        "styles": [
            "Style: Default,Arial,48,&H0000D7FF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1.5,2,30,30,60,1"
        ],
    },
    "clean_white": {
        "description": "Bold white text with solid black outline — crystal clear on any background",
        "styles": [
            "Style: Default,Arial,46,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1.5,2,30,30,55,1"
        ],
    },
    "bilingual": {
        "description": "Two-line: small white original + large yellow Vietnamese",
        "styles": [
            "Style: Original,Arial,32,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2.5,1,2,30,30,100,1",
            "Style: Vietnamese,Arial,46,&H0000D7FF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3.5,1.5,2,30,30,50,1",
        ],
    },
}


# ─── Smart Line Breaking ─────────────────────────────────────────────────────

# Vietnamese break words (conjunctions, prepositions)
_VI_BREAK_WORDS = {
    "và", "nhưng", "hoặc", "hay", "vì", "nên", "mà", "thì",
    "để", "khi", "nếu", "tuy", "do", "bởi", "rồi", "sau",
    "trước", "trong", "ngoài", "với", "bằng", "cùng",
}

# English break words
_EN_BREAK_WORDS = {
    "and", "but", "or", "because", "so", "then", "when",
    "if", "that", "which", "where", "while", "after", "before",
    "with", "from", "into", "for", "about", "like",
}


def split_long_lines(
    segments: List[dict],
    max_chars: int = 42,
    text_key: str = "text_vi",
) -> List[dict]:
    """
    Split subtitle lines that exceed max_chars into multiple shorter lines.
    Breaks at natural points: commas, conjunctions, prepositions.

    Args:
        segments:   List of segment dicts.
        max_chars:  Maximum characters per line.
        text_key:   Key to read/write text from segments.

    Returns:
        Segments with long lines split into multi-line text (joined by \\n).
    """
    result = []
    for seg in segments:
        text = seg.get(text_key, "").strip()
        if not text or len(text) <= max_chars:
            result.append(seg)
            continue

        lines = _smart_break(text, max_chars)
        new_seg = seg.copy()
        new_seg[text_key] = "\n".join(lines)
        result.append(new_seg)

    return result


def _smart_break(text: str, max_chars: int) -> List[str]:
    """Break text into lines of max_chars, splitting at natural break points."""
    if len(text) <= max_chars:
        return [text]

    mid = len(text) // 2
    best_pos = -1
    best_dist = len(text)

    # Strategy 1: Split at punctuation nearest to middle
    for i, ch in enumerate(text):
        if ch in (",", "，", ";", "；", ":", "：", "–", "—"):
            dist = abs(i - mid)
            if dist < best_dist:
                best_pos = i + 1
                best_dist = dist

    # Strategy 2: Split at conjunction/preposition nearest to middle
    words = text.split()
    char_pos = 0
    for word in words:
        word_lower = word.lower().strip(".,;:!?\"'")
        if word_lower in _VI_BREAK_WORDS or word_lower in _EN_BREAK_WORDS:
            word_start = text.find(word, max(0, char_pos - 1))
            if word_start > 0:
                dist = abs(word_start - mid)
                if dist < best_dist:
                    best_pos = word_start
                    best_dist = dist
        char_pos += len(word) + 1

    # Strategy 3: Split at space nearest to middle
    if best_pos == -1 or best_dist > len(text) * 0.4:
        for offset in range(0, mid):
            if mid - offset >= 0 and text[mid - offset] == " ":
                best_pos = mid - offset + 1
                break
            if mid + offset < len(text) and text[mid + offset] == " ":
                best_pos = mid + offset + 1
                break

    if best_pos <= 0 or best_pos >= len(text) - 1:
        return [text]  # Can't break, return as-is

    line1 = text[:best_pos].strip()
    line2 = text[best_pos:].strip()

    # Recursively break if still too long (max 3 lines total)
    result = []
    if len(line1) > max_chars:
        result.extend(_smart_break(line1, max_chars))
    else:
        result.append(line1)

    if len(line2) > max_chars:
        result.extend(_smart_break(line2, max_chars))
    else:
        result.append(line2)

    return result[:3]  # Cap at 3 lines


# ─── Segment Merging ─────────────────────────────────────────────────────────

def merge_short_segments(
    segments: List[dict],
    min_duration: float = 1.0,
    max_gap: float = 0.3,
    max_merged_duration: float = 8.0,
    text_key: str = "text_vi",
) -> List[dict]:
    """
    Merge adjacent short segments to reduce subtitle flickering.
    Only merges if gap between segments is small and merged result isn't too long.

    Args:
        segments:             List of segment dicts.
        min_duration:         Only consider merging segments shorter than this (seconds).
        max_gap:              Maximum gap between segments to consider merging (seconds).
        max_merged_duration:  Don't merge if result would exceed this duration (seconds).
        text_key:             Key to read text from segments.

    Returns:
        List of merged segments.
    """
    if not segments:
        return []

    merged = []
    current = segments[0].copy()

    for next_seg in segments[1:]:
        cur_dur = current["end"] - current["start"]
        gap = next_seg["start"] - current["end"]
        merged_dur = next_seg["end"] - current["start"]
        cur_text = current.get(text_key, "")
        next_text = next_seg.get(text_key, "")

        should_merge = (
            cur_dur < min_duration
            and gap <= max_gap
            and merged_dur <= max_merged_duration
            and len(cur_text) + len(next_text) + 1 <= 80
        )

        if should_merge:
            current["end"] = next_seg["end"]
            current[text_key] = (cur_text + " " + next_text).strip()
            # Also merge original text if present
            if "text" in next_seg and "text" in current:
                current["text"] = (current.get("text", "") + " " + next_seg.get("text", "")).strip()
        else:
            merged.append(current)
            current = next_seg.copy()

    merged.append(current)
    return merged


# ─── Whisper Hallucination Filter ──────────────────────────────────────────

_UNCONDITIONAL_HALLUCINATIONS = [
    re.compile(r".*ご視聴ありがとうございました.*", re.IGNORECASE),
    re.compile(r".*最後までご視聴.*", re.IGNORECASE),
    re.compile(r".*チャンネル登録.*", re.IGNORECASE),
    re.compile(r".*高評価.*", re.IGNORECASE),
    re.compile(r".*thank\s*you\s*for\s*watching.*", re.IGNORECASE),
    re.compile(r".*thanks\s*for\s*watching.*", re.IGNORECASE),
    re.compile(r".*please\s*subscribe.*", re.IGNORECASE),
    re.compile(r".*subscribe\s*to\s*(my|our|the)\s*channel.*", re.IGNORECASE),
    re.compile(r".*subtitles?\s*by\s*.*", re.IGNORECASE),
    re.compile(r".*amara\.org.*", re.IGNORECASE),
    re.compile(r".*translated\s*by\s*.*", re.IGNORECASE),
    re.compile(r".*cảm\s*ơn\s*các\s*bạn\s*đã\s*theo\s*dõi.*", re.IGNORECASE),
]

_SLEEP_HALLUCINATION_PATTERN = re.compile(
    r"^[アーあえおはい、,\s\.\…\-]*([おオ]やすみ(なさい)?|Oyasumi(nasai)?|Chúc\s*ngủ\s*ngon|Good\s*night)[!！。.\s\…\-]*$",
    re.IGNORECASE
)

_NOISE_PATTERN = re.compile(r"^[んあえお〜~\.\…\s\-\,\!\?笑]+$")

_SHORT_FILLER_WORDS = {
    # Vietnamese
    "ừ", "u", "uh", "ừm", "um", "a", "à", "á", "ah", "ơ", "ơ kìa", "ô", "ồ", "ôi", "hả",
    "ha", "he", "hê", "hừ", "hử", "ư", "ứ", "ưm", "chẹp", "ặc", "ủa", "oh", "e", "eh",
    # Japanese
    "ん", "あ", "え", "お", "う", "は", "へ", "うん", "あっ", "えっ", "おっ", "うっ",
    "はっ", "へっ", "ふっ", "んー", "あー", "えー", "おー", "うー", "わ", "へえ", "ほ", "ほお",
    # English
    "uh", "um", "ah", "oh", "eh", "ha", "er", "huh", "hm", "hmm", "mhm", "yeah", "yea",
}


def _is_short_filler_text(text: str) -> tuple[bool, bool]:
    """
    Check if a text is made of short filler/grunt words.
    Returns: (is_filler: bool, is_repeated: bool)
    - is_filler: True if text contains only 1-2 filler words (e.g. 'ừ', 'a', 'ん', 'a a a')
    - is_repeated: True if it is repeated continuously (e.g. 'a a a', 'ừm ừm ừm', 'ああああ')
    """
    clean_words = [w for w in re.split(r'[\s,\.\!\?\~\-\…\:\;\"\'\(\)]+', text.strip().lower()) if w]
    if not clean_words:
        return True, False

    # Check if all tokens are filler words or very short vowel sounds (<= 2 chars)
    all_fillers = all(w in _SHORT_FILLER_WORDS or len(w) <= 2 for w in clean_words)
    if not all_fillers:
        return False, False

    # Check if it has internal continuous repetition
    has_repetition = False
    if len(clean_words) >= 3:
        has_repetition = True
    elif len(clean_words) == 2 and clean_words[0] == clean_words[1]:
        has_repetition = True
    elif len(text.strip()) >= 4 and len(set(text.strip().replace(" ", ""))) <= 2:
        has_repetition = True

    return True, has_repetition


def filter_whisper_hallucinations(
    segments: List[dict],
    log: Optional[Callable[[str], None]] = None,
) -> List[dict]:
    """
    Remove Whisper hallucination artifacts generated during silence, background music, or noise:
    - Long-duration 'Oyasumi' / 'Chúc ngủ ngon' loops (duration >= 3.5s)
    - YouTube subscription/outro phrases ('ご視聴ありがとうございました', 'Thank you for watching')
    - Isolated 1-2 word filler noises (isolated 'ừ', 'a', 'ん') sitting alone in silence
      WHILE PRESERVING repeated short words (e.g. 'a a a', 'ừm ừm ừm') and contiguous reaction streams.
    """
    if not segments:
        return []

    cleaned = []
    dropped_count = 0

    for i, seg in enumerate(segments):
        raw_text = seg.get("text", "").strip()
        vi_text = seg.get("text_vi", "").strip()
        check_text = raw_text or vi_text
        dur = float(seg.get("end", 0.0)) - float(seg.get("start", 0.0))
        no_speech = float(seg.get("no_speech_prob", 0.0) or 0.0)

        # 1. High probability non-speech noise (> 75% sure no speech)
        if no_speech >= 0.75:
            dropped_count += 1
            continue

        # 2. Unconditional hallucinations (YouTube outro/sub credit spam)
        if any(pat.search(check_text) for pat in _UNCONDITIONAL_HALLUCINATIONS):
            dropped_count += 1
            continue

        # 3. 'Oyasumi' / 'Chúc ngủ ngon' silence/BGM hallucination
        if _SLEEP_HALLUCINATION_PATTERN.search(check_text):
            if dur >= 3.5 or (cleaned and _SLEEP_HALLUCINATION_PATTERN.search(cleaned[-1].get("text", ""))):
                dropped_count += 1
                continue

        # 4. Filler noise / grunt lasting abnormally long (>= 4.0s)
        if _NOISE_PATTERN.search(check_text) and dur >= 4.0:
            dropped_count += 1
            continue

        # 5. Isolated 1-2 word filler grunts vs continuous repetitions
        is_filler, is_repeated = _is_short_filler_text(check_text)
        if is_filler:
            if is_repeated:
                # Keep continuous repeated grunts ('a a a', 'ừm ừm ừm', 'ああああ')
                pass
            else:
                # Check if contiguous with neighboring short sounds (part of an ongoing reaction)
                is_contiguous = False
                if i > 0:
                    prev_seg = segments[i - 1]
                    gap_prev = float(seg.get("start", 0.0)) - float(prev_seg.get("end", 0.0))
                    prev_text = prev_seg.get("text", "") or prev_seg.get("text_vi", "")
                    prev_is_filler, _ = _is_short_filler_text(prev_text)
                    if gap_prev <= 1.2 and prev_is_filler:
                        is_contiguous = True

                if i < len(segments) - 1:
                    next_seg = segments[i + 1]
                    gap_next = float(next_seg.get("start", 0.0)) - float(seg.get("end", 0.0))
                    next_text = next_seg.get("text", "") or next_seg.get("text_vi", "")
                    next_is_filler, _ = _is_short_filler_text(next_text)
                    if gap_next <= 1.2 and next_is_filler:
                        is_contiguous = True

                # Drop if isolated in silence with no neighboring short words
                if not is_contiguous or no_speech >= 0.40:
                    dropped_count += 1
                    continue

        # 6. Empty segments
        if not check_text:
            continue

        cleaned.append(seg)

    # Re-assign sequential IDs
    for idx, seg in enumerate(cleaned):
        seg["id"] = idx + 1

    if dropped_count > 0 and log:
        log(f"   🧹 Filtered {dropped_count} junk segments (isolated ừ/a noise, Chúc ngủ ngon, outro spam)")

    return cleaned


# ─── Bilingual Segments ──────────────────────────────────────────────────────

def build_bilingual_segments(segments: List[dict]) -> List[dict]:
    """
    Combine original text and Vietnamese translation into bilingual entries.
    Each segment gets a 'text_bilingual' key with both lines.
    """
    result = []
    for seg in segments:
        new_seg = seg.copy()
        original = seg.get("text", "").strip()
        vietnamese = seg.get("text_vi", "").strip()
        if original and vietnamese:
            new_seg["text_bilingual"] = f"{original}\n{vietnamese}"
        else:
            new_seg["text_bilingual"] = vietnamese or original
        result.append(new_seg)
    return result


# ─── SRT Generation ──────────────────────────────────────────────────────────

def generate_srt(
    segments: List[dict],
    output_path: Path,
    text_key: str = "text_vi",
) -> Path:
    """Write segments to a standard SRT subtitle file."""
    output_path = Path(output_path)

    with open(output_path, "w", encoding="utf-8") as f:
        idx = 1
        for seg in segments:
            text = seg.get(text_key, "").strip()
            if not text:
                continue
            f.write(f"{idx}\n")
            f.write(f"{_fmt_srt_time(seg['start'])} --> {_fmt_srt_time(seg['end'])}\n")
            f.write(f"{text}\n\n")
            idx += 1

    return output_path


def _fmt_srt_time(seconds: float) -> str:
    """Format seconds to SRT timestamp: HH:MM:SS,mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# ─── ASS Generation ──────────────────────────────────────────────────────────

def generate_ass(
    segments: List[dict],
    output_path: Path,
    style_preset: str = "clean_white",
    text_key: str = "text_vi",
) -> Path:
    """
    Generate an ASS (Advanced SubStation Alpha) subtitle file with styled text.

    Args:
        segments:      List of segment dicts.
        output_path:   Path to write the ASS file.
        style_preset:  Style preset name: 'tiktok_yellow', 'clean_white', 'bilingual'.
        text_key:      Key to read translated text from segments.

    Returns:
        Path to the generated ASS file.
    """
    output_path = Path(output_path)
    preset = STYLE_PRESETS.get(style_preset, STYLE_PRESETS["clean_white"])

    styles_block = "\n".join(preset["styles"])
    header = ASS_HEADER_TEMPLATE.format(styles=styles_block)

    lines = []
    if style_preset == "bilingual":
        for seg in segments:
            original = seg.get("text", "").strip()
            vietnamese = seg.get("text_vi", "").strip()
            start = _fmt_ass_time(seg["start"])
            end = _fmt_ass_time(seg["end"])
            if original:
                lines.append(
                    f"Dialogue: 0,{start},{end},Original,,0,0,0,,{_ass_escape(original)}"
                )
            if vietnamese:
                lines.append(
                    f"Dialogue: 1,{start},{end},Vietnamese,,0,0,0,,{_ass_escape(vietnamese)}"
                )
    else:
        for seg in segments:
            text = seg.get(text_key, "").strip()
            if not text:
                continue
            start = _fmt_ass_time(seg["start"])
            end = _fmt_ass_time(seg["end"])
            text_escaped = _ass_escape(text)
            lines.append(
                f"Dialogue: 0,{start},{end},Default,,0,0,0,,{text_escaped}"
            )

    with open(output_path, "w", encoding="utf-8-sig") as f:
        f.write(header)
        f.write("\n".join(lines))
        f.write("\n")

    return output_path


def _fmt_ass_time(seconds: float) -> str:
    """Format seconds to ASS timestamp: H:MM:SS.cc"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int((seconds % 1) * 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_escape(text: str) -> str:
    """Escape text for ASS format — convert newlines to \\N."""
    return text.replace("\n", "\\N")


# ─── Burn Subtitles into Video ────────────────────────────────────────────────

def burn_sub_to_video(
    video_path: Path,
    sub_path: Path,
    output_path: Path,
    log: Callable = print,
) -> Path:
    """
    Burn subtitles into a video file using FFmpeg.

    For ASS files: uses -vf "ass=file.ass" (renders styled text).
    For SRT files: uses -vf "subtitles=file.srt" with force_style.

    Note: Burning subtitles requires video re-encoding.
    Uses -preset fast -crf 20 for quality/speed balance.
    Audio is stream-copied (no re-encoding, keeps 100% original quality).

    Args:
        video_path:   Path to the source video file.
        sub_path:     Path to the .srt or .ass subtitle file.
        output_path:  Path for the output video with burned subtitles.
        log:          Logging callback.

    Returns:
        Path to the subtitled video.
    """
    output_path = Path(output_path)
    # Escape path for FFmpeg filter (Windows backslashes + colon)
    sub_path_str = str(sub_path).replace("\\", "/").replace(":", "\\:")

    ext = sub_path.suffix.lower()

    if ext == ".ass":
        vf = f"ass='{sub_path_str}'"
    else:
        vf = (
            f"subtitles='{sub_path_str}':"
            "force_style='FontName=Arial,FontSize=22,"
            "PrimaryColour=&HFFFFFF,OutlineColour=&H000000,Outline=2,"
            "Shadow=1,Alignment=2,MarginV=40'"
        )

    # Write to temp file first, then rename — prevents corrupt partial files
    temp_output = output_path.parent / f".tmp_{output_path.name}"

    cmd = [
        FFMPEG_PATH, "-y",
        "-i", str(video_path),
        "-vf", vf,
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "22",
        "-c:a", "copy",            # Keep original audio — no re-encoding!
        "-movflags", "+faststart", # Move moov atom to front for web streaming
        "-max_muxing_queue_size", "1024",
        str(temp_output),
    ]

    log(f"   Burning subtitles ({ext})...")
    result = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )

    if result.returncode != 0:
        # Clean up temp file on failure
        if temp_output.exists():
            temp_output.unlink()
        raise RuntimeError(f"FFmpeg subtitle burn failed:\n{result.stderr[-500:]}")

    # Get source video duration for validation
    src_dur = None
    try:
        import shutil
        ffp = shutil.which("ffprobe") or "ffprobe"
        dur_res = subprocess.run(
            [ffp, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
            capture_output=True, text=True, timeout=10
        )
        src_dur = float(dur_res.stdout.strip())
    except Exception:
        pass

    # Validate the output file before finalizing
    if not validate_video(temp_output, expected_duration=src_dur):
        if temp_output.exists():
            temp_output.unlink()
        raise RuntimeError(
            "FFmpeg produced an incomplete or corrupt video file. "
            "The output duration does not match the source video."
        )

    # Atomically move temp → final output
    if output_path.exists():
        output_path.unlink()
    temp_output.rename(output_path)

    file_mb = output_path.stat().st_size / (1024 * 1024)
    log(f"   ✓ Subtitled video: {output_path.name} ({file_mb:.1f} MB)")
    return output_path


def validate_video(video_path: Path, expected_duration: Optional[float] = None) -> bool:
    """
    Validate a video file using ffprobe.
    Returns True if the file has a valid video stream, moov atom, and full duration.
    """
    try:
        import shutil
        ffprobe = shutil.which("ffprobe") or "ffprobe"
        result = subprocess.run(
            [
                ffprobe, "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=codec_name,duration",
                "-show_entries", "format=duration",
                "-of", "json",
                str(video_path),
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=30,
        )
        if result.returncode != 0:
            return False
        import json
        data = json.loads(result.stdout)
        # Must have at least one stream and a format section
        streams = data.get("streams", [])
        fmt = data.get("format", {})
        if not streams or not fmt:
            return False
        # Duration must be > 0
        dur = float(fmt.get("duration", 0))
        if dur <= 0.1:
            return False
        # If expected duration provided, verify it is at least 98% of expected duration
        if expected_duration and expected_duration > 5.0:
            if dur < min(expected_duration - 10.0, expected_duration * 0.98):
                return False
        return True
    except Exception:
        return False
