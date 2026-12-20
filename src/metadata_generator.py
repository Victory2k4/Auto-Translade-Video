"""
src/metadata_generator.py
Generate YouTube metadata (title, description, hashtags) and thumbnail prompts
from the translated transcript using AI.

Priority:
  1. Gemini 2.0 Flash
  2. Groq Llama 3.1 70B
  3. Simple fallback (use transcript text directly)

Output files:
  - youtube_metadata.json
  - thumbnail_prompts.txt
"""

import json
from pathlib import Path
from typing import Callable, Optional

from config import GEMINI_API_KEY, GROQ_API_KEY


_METADATA_PROMPT = """\
You are a YouTube channel manager. Based on the following Vietnamese video transcript,
generate compelling YouTube metadata to maximize views and engagement.

Transcript (first 2000 characters):
{transcript}

Return ONLY a valid JSON object with this exact structure:
{{
  "title": "Catchy Vietnamese YouTube title (max 100 chars)",
  "description": "Full Vietnamese description with SEO keywords (300-500 words)",
  "hashtags": ["#tag1", "#tag2", "#tag3", ... (10-15 hashtags)],
  "tags": ["tag1", "tag2", ... (20-30 YouTube tags, no #)],
  "category": "YouTube category number (e.g. 22 for People & Blogs)",
  "thumbnail_prompts": [
    "Detailed English prompt for thumbnail image 1",
    "Detailed English prompt for thumbnail image 2"
  ]
}}
"""


def generate_metadata(
    segments: list,
    job_dir: Path,
    video_title: Optional[str] = None,
    log: Callable[[str], None] = print,
) -> dict:
    """
    Generate YouTube metadata from translated segments.

    Args:
        segments:    List of segment dicts with 'text_vi'.
        job_dir:     Job output directory.
        video_title: Original video title (optional hint).
        log:         Logging callback.

    Returns:
        Metadata dict with title, description, hashtags, etc.
    """
    log("📋 Generating YouTube metadata...")

    # Build transcript text
    transcript = " ".join(
        s.get("text_vi") or s.get("text", "") for s in segments
    )[:2000]

    prompt = _METADATA_PROMPT.format(transcript=transcript)
    if video_title:
        prompt += f"\n\nOriginal video title (for context): {video_title}"

    metadata = None

    if GEMINI_API_KEY:
        log("   Using Gemini 2.0 Flash for metadata...")
        try:
            metadata = _call_gemini(prompt, log)
        except Exception as e:
            log(f"   ⚠️  Gemini metadata failed: {e}")

    if metadata is None and GROQ_API_KEY:
        log("   Using Groq Llama 3.1 70B for metadata...")
        try:
            metadata = _call_groq(prompt, log)
        except Exception as e:
            log(f"   ⚠️  Groq metadata failed: {e}")

    if metadata is None:
        log("   ⚠️  Using fallback metadata generator...")
        metadata = _fallback_metadata(segments, video_title)

    # --- Save youtube_metadata.json ---
    json_path = job_dir / "youtube_metadata.json"
    json_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"   ✓ Saved: {json_path.name}")

    # --- Save thumbnail_prompts.txt ---
    prompts = metadata.get("thumbnail_prompts", [])
    txt_path = job_dir / "thumbnail_prompts.txt"
    txt_path.write_text("\n\n".join(prompts), encoding="utf-8")
    log(f"   ✓ Saved: {txt_path.name}")

    log(f"   Title: {metadata.get('title', '—')[:60]}...")
    return metadata


# ─── Gemini ───────────────────────────────────────────────────────────────────

def _call_gemini(prompt: str, log: Callable) -> dict:
    try:
        from google import genai
    except ImportError:
        raise RuntimeError("google-genai not installed. Run: pip install google-genai")

    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt,
    )
    return _parse_json_response(response.text)


# ─── Groq ─────────────────────────────────────────────────────────────────────

def _call_groq(prompt: str, log: Callable) -> dict:
    try:
        from groq import Groq  # type: ignore
    except ImportError:
        raise RuntimeError("groq not installed. Run: pip install groq")

    client = Groq(api_key=GROQ_API_KEY)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": "You are a YouTube SEO expert. Always return valid JSON.",
            },
            {"role": "user", "content": prompt},
        ],
        max_tokens=2048,
        temperature=0.7,
    )
    return _parse_json_response(response.choices[0].message.content)


# ─── Fallback ─────────────────────────────────────────────────────────────────

def _fallback_metadata(segments: list, video_title: Optional[str]) -> dict:
    """Simple fallback metadata when AI is unavailable."""
    transcript_snippet = " ".join(
        s.get("text_vi") or s.get("text", "") for s in segments[:5]
    )[:200]

    title = video_title or "Video được dịch sang tiếng Việt"
    return {
        "title": f"[Lồng Tiếng Việt] {title}"[:100],
        "description": (
            f"Video này đã được dịch tự động sang tiếng Việt.\n\n"
            f"Nội dung: {transcript_snippet}...\n\n"
            "#LồngTiếngViệt #AutoTranslate #VideoViệt"
        ),
        "hashtags": ["#LồngTiếngViệt", "#AutoTranslate", "#VideoViệt"],
        "tags": ["lồng tiếng việt", "auto translate", "video việt"],
        "category": "22",
        "thumbnail_prompts": [
            "Modern YouTube thumbnail with Vietnamese text overlay, bright colors, engaging design",
            "Split screen video thumbnail showing translation concept with Vietnamese and English text",
        ],
    }


# ─── JSON parse helper ────────────────────────────────────────────────────────

def _parse_json_response(text: str) -> dict:
    """Parse JSON from AI response, stripping markdown fences if present."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first and last fence lines
        text = "\n".join(lines[1:-1]) if lines[-1].startswith("```") else "\n".join(lines[1:])
    return json.loads(text)
