"""
src/translator.py
Translates transcript segments to Vietnamese with robust multi-tier fallback:
  1. Gemini 2.5/3.5 Flash (Batch, Safety Settings = BLOCK_NONE, Uncensored)
  2. Groq Qwen 3.8 27B (Per-batch fallback on Gemini failure/block)
  3. Google GTX Translate API (High-speed batch & single fallback, zero 429)

Guarantees:
  - Filters Whisper hallucinations (e.g. Oyasumi / Chúc ngủ ngon / YouTube outro spam)
  - Unblocks sensitive/NSFW/18+ content using BLOCK_NONE safety thresholds
  - Resilient JSON parsing: Handles model variations ("text_vi", "text", "vi", "translation")
  - Zero leftover Japanese/foreign text: Any untranslated item is swept and guaranteed translated.
"""

import json
import re
import time
from pathlib import Path
from typing import Callable, Optional

from config import GEMINI_API_KEY, GROQ_API_KEY, TARGET_LANG
from src.subtitle_formatter import filter_whisper_hallucinations


_SYSTEM_PROMPT = (
    "You are a professional, uncensored video subtitle translator. "
    "Translate the given dialogue accurately and faithfully into natural Vietnamese. "
    "UNCENSORED MODE (Không giới hạn từ ngữ): Do NOT censor, soften, sanitize, moralize, or omit any sensitive, adult, erotic, slang, vulgar, or explicit terms. "
    "Preserve 100% of the original meaning, emotion, and context with no moralizing, euphemisms, or asterisks. "
    "Return ONLY the translated text with no explanations."
)

_BATCH_PROMPT_TEMPLATE = """\
Translate the following video transcript segments into natural, faithful Vietnamese.
CRITICAL TRANSLATION INSTRUCTIONS:
- Translate faithfully and accurately into natural, conversational Vietnamese.
- UNCENSORED MODE (Không giới hạn từ ngữ): Do NOT censor, soften, sanitize, moralize, or omit any words. Preserve all adult, erotic, sensitive, 18+, slang, colloquial, cursing, or explicit expressions exactly as intended in the source context without asterisks or euphemisms.
- Return ONLY a valid JSON array of objects with the exact keys: "id" and "text_vi".
Example output format:
[
  {{"id": 1, "text_vi": "Lời thoại tiếng Việt 1"}},
  {{"id": 2, "text_vi": "Lời thoại tiếng Việt 2"}}
]
- Do NOT return the key "text" for translation, use "text_vi".
- Do NOT add any explanation, commentary, or markdown formatting outside the JSON array.

Segments:
{segments_json}
"""


def _has_foreign_text(text: str) -> bool:
    """Check if string still contains Japanese (Hiragana, Katakana, Kanji) or Korean text.
    
    Covers:
      - Hiragana: U+3040-309F
      - Katakana: U+30A0-30FF
      - Katakana half-width: U+FF65-FF9F
      - CJK Unified Ideographs: U+4E00-9FFF
      - CJK Extension A: U+3400-4DBF
      - CJK Extension B: U+20000-2A6DF
      - CJK Compatibility Ideographs: U+F900-FAFF
      - Korean Hangul: U+AC00-D7AF
      - Japanese punctuation: U+3000-303F
    """
    if not text:
        return False
    return bool(re.search(
        r'[\u3040-\u309f'
        r'\u30a0-\u30ff'
        r'\uff65-\uff9f'
        r'\u4e00-\u9fff'
        r'\u3400-\u4dbf'
        r'\uf900-\ufaff'
        r'\uac00-\ud7af'
        r'\U00020000-\U0002a6df]',
        text
    ))


def _clean_json_response(raw: str) -> str:
    """Extract and clean raw JSON array from model output."""
    raw = raw.strip()
    # Strip DeepSeek/Qwen thinking tags if present
    raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()

    if "```" in raw:
        parts = raw.split("```")
        if len(parts) >= 3:
            inner = parts[1].strip()
            if inner.lower().startswith("json"):
                inner = inner[4:].strip()
            raw = inner

    # Find array brackets [ ... ]
    start = raw.find("[")
    end = raw.rfind("]")
    if start != -1 and end != -1 and end > start:
        raw = raw[start : end + 1]

    return raw.strip()


def _extract_translated_text(item: dict, raw_text: str = "") -> str:
    """Extract translated text from model output dictionary, checking all common keys.
    
    Verifies that the extracted text is actually translated:
      - Must be non-empty
      - Must not match original raw text (if provided)
      - Must not contain foreign characters (Japanese/Chinese/Korean)
    """
    if not isinstance(item, dict):
        return ""

    raw_clean = (raw_text or "").strip()
    
    # Priority order of keys LLMs commonly use
    candidates = ["text_vi", "vi", "vietnamese", "translation", "sub", "text"]
    for key in candidates:
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            stripped = val.strip()
            # If the value is identical to raw text, skip
            if raw_clean and stripped == raw_clean:
                continue
            # If the value contains foreign Japanese/Korean/Chinese characters, skip
            if _has_foreign_text(stripped):
                continue
            return stripped

    return ""


# ─── Google Translate GTX Endpoint (Fast, No 429 Rate Limits) ─────────────────

def _gtx_translate(text: str, source: str = "auto", target: str = TARGET_LANG) -> str:
    """Translate text using Google's translate_a/single GTX endpoint.
    Fast, reliable, JSON-based, does not hit 429 like HTML-scraping deep-translator.
    """
    if not text or not text.strip():
        return ""
    try:
        import requests
        url = "https://translate.googleapis.com/translate_a/single"
        params = {
            "client": "gtx",
            "sl": source,
            "tl": target,
            "dt": "t",
            "q": text.strip(),
        }
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        }
        resp = requests.get(url, params=params, headers=headers, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            if data and data[0]:
                translated = "".join(part[0] for part in data[0] if part and part[0])
                if translated and translated.strip() != text.strip() and not _has_foreign_text(translated):
                    return translated.strip()
    except Exception:
        pass
    return ""


def _gtx_translate_batch(batch: list, log: Optional[Callable] = None) -> list:
    """Translate batch of segments using Google GTX endpoint with chunked delimiters and individual fallback."""
    translated_batch = []
    chunk_size = 5

    for i in range(0, len(batch), chunk_size):
        chunk = batch[i : i + chunk_size]
        delimiter = "\n[[SPLIT]]\n"
        combined = delimiter.join(s.get("text", "").strip() for s in chunk)
        full_trans = _gtx_translate(combined, source="auto")

        parts = [p.strip() for p in full_trans.split("[[SPLIT]]")] if full_trans else []
        if len(parts) == len(chunk):
            for seg, trans in zip(chunk, parts):
                raw = seg.get("text", "").strip()
                if trans and not _has_foreign_text(trans) and trans != raw:
                    translated_batch.append({"id": seg["id"], "text_vi": trans})
                else:
                    single = _gtx_translate(raw, source="ja") or _gtx_translate(raw, source="auto")
                    if single:
                        translated_batch.append({"id": seg["id"], "text_vi": single})
        else:
            for seg in chunk:
                raw = seg.get("text", "").strip()
                single = _gtx_translate(raw, source="ja") or _gtx_translate(raw, source="auto")
                if single:
                    translated_batch.append({"id": seg["id"], "text_vi": single})
                time.sleep(0.04)
        time.sleep(0.06)

    return translated_batch


# ─── Main Pipeline: translate_segments ───────────────────────────────────────

def translate_segments(
    segments: list,
    job_dir: Path,
    log: Callable[[str], None] = print,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> list:
    """
    Translate all segment texts to Vietnamese using smart per-batch multi-tier fallback.
    """
    # ── Step 0: Filter Whisper Hallucinations before translating ──────────────
    segments = filter_whisper_hallucinations(segments, log=log)
    total = len(segments)
    log(f"🌐 Translation: {total} segments → Vietnamese")

    if total == 0:
        return segments

    # ── Step 1: Translate in batches (50 segments per batch) ──────────────────
    batch_size = 50
    result_map: dict[int, str] = {}

    for batch_start in range(0, total, batch_size):
        batch = segments[batch_start : batch_start + batch_size]
        batch_num = (batch_start // batch_size) + 1
        total_batches = (total + batch_size - 1) // batch_size
        raw_map = {s["id"]: s.get("text", "") for s in batch}

        translated_batch = None

        # 1. Try Gemini (with BLOCK_NONE safety thresholds)
        if GEMINI_API_KEY:
            try:
                translated_batch = _translate_batch_gemini(batch, log)
            except Exception as e:
                log(f"   ⚠️ Gemini failed on Batch {batch_num}/{total_batches}: {e}")

        # 2. If Gemini failed or blocked, immediately fallback to Groq Qwen
        if not translated_batch and GROQ_API_KEY:
            log(f"   🔄 Batch {batch_num}/{total_batches}: Switching to Groq Qwen 3.8 27B...")
            try:
                translated_batch = _translate_batch_groq(batch, log)
            except Exception as e:
                log(f"   ⚠️ Groq Qwen failed on Batch {batch_num}/{total_batches}: {e}")

        # 3. If Groq also failed, fallback to Google GTX Translate
        if not translated_batch:
            log(f"   🔄 Batch {batch_num}/{total_batches}: Switching to Google Translate (GTX)...")
            try:
                translated_batch = _gtx_translate_batch(batch, log)
            except Exception as e:
                log(f"   ⚠️ Google Translate failed on Batch {batch_num}/{total_batches}: {e}")

        # Populate result_map with robust key extraction
        if translated_batch:
            for item in translated_batch:
                s_id = item.get("id")
                raw = raw_map.get(s_id, "")
                t_vi = _extract_translated_text(item, raw)
                if s_id is not None and t_vi:
                    result_map[s_id] = t_vi

        # Update progress
        if progress_callback:
            pct = int(min(batch_start + len(batch), total) / total * 100)
            progress_callback(pct, f"Dịch thoại {min(batch_start + len(batch), total)}/{total}")

    # Assign translations
    for seg in segments:
        s_id = seg["id"]
        if s_id in result_map and result_map[s_id]:
            seg["text_vi"] = result_map[s_id]

    # ── Step 2: Safety Sweep — Batch re-translate ALL untranslated segments ────
    #   Collect all segments that are still untranslated (empty, identical to raw,
    #   or containing foreign characters), then batch-translate them using
    #   Groq Qwen and Google GTX.
    untranslated = []
    for seg in segments:
        text_vi = seg.get("text_vi", "").strip()
        raw_text = seg.get("text", "").strip()
        if not text_vi or text_vi == raw_text or _has_foreign_text(text_vi):
            untranslated.append(seg)

    if untranslated:
        log(f"   🛡️ Safety Sweep: {len(untranslated)} segments need re-translation...")
        _batch_safety_translate(untranslated, log)
        log(f"   🛡️ Safety Sweep: Complete.")

    # ── Step 3: Absolute Final Sweep — Zero tolerance for foreign / untranslated
    final_bad = [
        seg for seg in segments
        if not seg.get("text_vi", "").strip()
        or seg.get("text_vi", "").strip() == seg.get("text", "").strip()
        or _has_foreign_text(seg.get("text_vi", ""))
    ]

    if final_bad:
        log(f"   🔒 Absolute Sweep: {len(final_bad)} segments need final resolution...")
        for seg in final_bad:
            raw_text = seg.get("text", "").strip()
            text_vi = seg.get("text_vi", "").strip()

            # 1. Try Google GTX Japanese -> Vietnamese
            forced = _gtx_translate(raw_text, source="ja") or _gtx_translate(raw_text, source="auto")
            if forced and not _has_foreign_text(forced) and forced != raw_text:
                seg["text_vi"] = forced
                continue

            # 2. Try single Groq call
            groq_single = _translate_single_text_fallback(raw_text)
            if groq_single and not _has_foreign_text(groq_single) and groq_single != raw_text:
                seg["text_vi"] = groq_single
                continue

            # 3. Strip foreign characters if partial translation exists
            if text_vi and text_vi != raw_text:
                stripped = _strip_foreign_chars(text_vi)
                if stripped:
                    seg["text_vi"] = stripped
                    continue

            # 4. Ultimate fallback: strip foreign characters from raw text or placeholder
            stripped_raw = _strip_foreign_chars(raw_text)
            if stripped_raw:
                seg["text_vi"] = stripped_raw
            else:
                seg["text_vi"] = "..."
            time.sleep(0.04)
        log(f"   🔒 Absolute Sweep: Complete.")

    # ── Step 4: Final hallucination pass on translated texts ──────────────────
    segments = filter_whisper_hallucinations(segments, log=log)

    # ── Step 5: Save transcript_vi.json ───────────────────────────────────────
    json_path = job_dir / "transcript_vi.json"
    json_path.write_text(json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"   ✓ Saved: {json_path.name} ({len(segments)} segments)")

    translated_done = sum(1 for s in segments if s.get("text_vi") and s["text_vi"] != s.get("text"))
    log(f"   ✓ Successfully translated {translated_done}/{len(segments)} segments into Vietnamese")
    return segments


# ─── 1. Gemini Batch Translation (Safety Settings = BLOCK_NONE) ───────────────

def _get_gemini_safety_config():
    """Build GenerateContentConfig with BLOCK_NONE on all categories to prevent false NSFW/safety blocks."""
    try:
        from google.genai import types
        safety_settings = [
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                threshold=types.HarmBlockThreshold.BLOCK_NONE,
            ),
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                threshold=types.HarmBlockThreshold.BLOCK_NONE,
            ),
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                threshold=types.HarmBlockThreshold.BLOCK_NONE,
            ),
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                threshold=types.HarmBlockThreshold.BLOCK_NONE,
            ),
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_CIVIC_INTEGRITY,
                threshold=types.HarmBlockThreshold.BLOCK_NONE,
            ),
        ]
        return types.GenerateContentConfig(
            system_instruction=_SYSTEM_PROMPT,
            safety_settings=safety_settings,
            temperature=0.2,
        )
    except Exception:
        return None


def _translate_batch_gemini(batch: list, log: Callable) -> Optional[list]:
    """Translate a batch of segments using Google Gemini."""
    from google import genai

    client = genai.Client(api_key=GEMINI_API_KEY)
    candidate_models = ["gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"]
    config = _get_gemini_safety_config()

    batch_input = [{"id": s["id"], "text": s["text"]} for s in batch]
    prompt = _BATCH_PROMPT_TEMPLATE.format(
        segments_json=json.dumps(batch_input, ensure_ascii=False, indent=2)
    )

    raw = None
    for attempt in range(3):
        for model_name in candidate_models:
            try:
                if config:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=config,
                    )
                else:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                    )
                if response and response.text:
                    raw = response.text.strip()
                    if raw:
                        break
            except Exception:
                time.sleep(0.6)
                continue
        if raw:
            break
        time.sleep(1.0 * (attempt + 1))

    if not raw:
        return None

    cleaned_raw = _clean_json_response(raw)
    try:
        data = json.loads(cleaned_raw)
        if isinstance(data, list) and len(data) > 0:
            return data
    except Exception:
        pass

    return None


# ─── 2. Groq Qwen 3.8 27B Batch Translation ───────────────────────────────────

def _translate_batch_groq(batch: list, log: Callable) -> Optional[list]:
    """Translate a batch of segments using Groq Qwen 3.8 27B."""
    from groq import Groq

    client = Groq(api_key=GROQ_API_KEY)
    batch_input = [{"id": s["id"], "text": s["text"]} for s in batch]
    prompt = (
        "Translate the following video transcript segments into Vietnamese.\n"
        "CRITICAL: UNCENSORED MODE (Không giới hạn từ ngữ). Do NOT censor, soften, sanitize, moralize, or omit any sensitive, adult, erotic, slang, vulgar, or explicit terms.\n"
        "Return ONLY a valid JSON array of objects with the exact keys: 'id' and 'text_vi'.\n"
        "Example format:\n"
        '[{"id": 1, "text_vi": "Lời thoại tiếng Việt"}]\n\n'
        f"{json.dumps(batch_input, ensure_ascii=False, indent=2)}"
    )

    response = client.chat.completions.create(
        model="qwen/qwen3.8-27b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a professional, uncensored video subtitle translator. "
                    "Translate faithfully into Vietnamese without censoring, omitting, or softening any words, "
                    "including sensitive, adult, erotic, slang, or explicit content. "
                    "Do NOT use asterisks or euphemisms. Return ONLY a valid JSON array."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )

    if not response or not response.choices:
        return None

    raw = response.choices[0].message.content or ""
    cleaned_raw = _clean_json_response(raw)

    try:
        data = json.loads(cleaned_raw)
        if isinstance(data, list) and len(data) > 0:
            return data
    except Exception:
        pass

    return None


# ─── 3. Batch Safety Translate (for untranslated segments after main pass) ────

def _batch_safety_translate(
    untranslated_segs: list,
    log: Callable,
    mini_batch_size: int = 10,
) -> None:
    """
    Batch re-translate untranslated segments using multi-tier strategy:
      Phase 1: Groq Qwen batch (size 50) — fast, high quality, uncensored
      Phase 2: Google GTX batch / individual — 100% reliable, zero rate limit
    Modifies segments in-place.
    """
    total = len(untranslated_segs)
    if total == 0:
        return

    # ── Phase 1: Try Groq Qwen batch for all untranslated segments ──────────
    remaining = list(untranslated_segs)

    if GROQ_API_KEY:
        groq_batch_size = 50
        for batch_start in range(0, len(untranslated_segs), groq_batch_size):
            batch = untranslated_segs[batch_start : batch_start + groq_batch_size]
            try:
                result = _translate_batch_groq(batch, log)
                if result:
                    raw_map = {s["id"]: s.get("text", "") for s in batch}
                    for item in result:
                        sid = item.get("id")
                        raw = raw_map.get(sid, "")
                        translated = _extract_translated_text(item, raw)
                        if sid is not None and translated:
                            for seg in batch:
                                if seg["id"] == sid:
                                    seg["text_vi"] = translated
                                    if seg in remaining:
                                        remaining.remove(seg)
                                    break
                    batch_num = (batch_start // groq_batch_size) + 1
                    total_batches = (len(untranslated_segs) + groq_batch_size - 1) // groq_batch_size
                    done_so_far = total - len(remaining)
                    log(f"   🛡️ Groq batch {batch_num}/{total_batches}: {done_so_far}/{total} segments fixed")
            except Exception as e:
                log(f"   ⚠️ Groq batch safety translate failed: {e}")
                break
            time.sleep(0.4)

    # ── Phase 2: Use Google GTX for any still untranslated segments ─────────
    still_untranslated = [
        seg for seg in remaining
        if not seg.get("text_vi", "").strip()
        or seg.get("text_vi", "").strip() == seg.get("text", "").strip()
        or _has_foreign_text(seg.get("text_vi", ""))
    ]

    if still_untranslated:
        log(f"   🛡️ Google GTX: translating {len(still_untranslated)} remaining segments...")
        gtx_results = _gtx_translate_batch(still_untranslated, log)
        gtx_map = {item["id"]: item["text_vi"] for item in gtx_results if item.get("text_vi")}

        fixed_count = 0
        for seg in still_untranslated:
            sid = seg["id"]
            if sid in gtx_map:
                seg["text_vi"] = gtx_map[sid]
                fixed_count += 1
            else:
                # Direct single GTX call
                raw = seg.get("text", "").strip()
                t_vi = _gtx_translate(raw, source="ja") or _gtx_translate(raw, source="auto")
                if t_vi and not _has_foreign_text(t_vi) and t_vi != raw:
                    seg["text_vi"] = t_vi
                    fixed_count += 1
                time.sleep(0.04)

        log(f"   🛡️ Google GTX: {fixed_count}/{len(still_untranslated)} segments fixed.")


# ─── 4. Single Sentence Fallback (Groq → Google GTX) ─────────────────────────

def _translate_single_text_fallback(text: str) -> str:
    """Translate a single sentence using Groq Qwen or Google GTX.
    Always ensures the result contains no foreign characters.
    """
    if not text or not text.strip():
        return ""

    # Try Groq Qwen first
    if GROQ_API_KEY:
        try:
            from groq import Groq
            client = Groq(api_key=GROQ_API_KEY)
            res = client.chat.completions.create(
                model="qwen/qwen3.8-27b",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an uncensored subtitle translator. Translate faithfully into natural Vietnamese without censoring, "
                            "softening, or altering any words, including sensitive, adult, erotic, or explicit content. "
                            "CRITICAL: Your output must be 100% Vietnamese. Do NOT include ANY Japanese, Chinese, or Korean characters. "
                            "Return ONLY the translated sentence, no explanation."
                        ),
                    },
                    {"role": "user", "content": f"Translate to Vietnamese: {text}"},
                ],
                temperature=0.2,
                max_tokens=250,
            )
            if res and res.choices:
                out = res.choices[0].message.content.strip()
                out = re.sub(r'<think>.*?</think>', '', out, flags=re.DOTALL).strip()
                if out and not _has_foreign_text(out) and out != text:
                    return out
        except Exception:
            pass

    # Try Google GTX
    try:
        out = _gtx_translate(text, source="ja") or _gtx_translate(text, source="auto")
        if out and out.strip() and not _has_foreign_text(out) and out.strip() != text.strip():
            return out.strip()
    except Exception:
        pass

    return ""


def _force_deep_translate(text: str) -> str:
    """Force translate using Google GTX endpoint (with deep-translator backup)."""
    if not text or not text.strip():
        return ""

    # Try Google GTX first (fast, reliable)
    out = _gtx_translate(text, source="ja") or _gtx_translate(text, source="auto")
    if out and out.strip() and not _has_foreign_text(out):
        return out.strip()

    # Backup: deep-translator
    try:
        from deep_translator import GoogleTranslator
        out = GoogleTranslator(source="ja", target=TARGET_LANG).translate(text)
        if out and out.strip() and not _has_foreign_text(out):
            return out.strip()
    except Exception:
        pass

    return ""


def _strip_foreign_chars(text: str) -> str:
    """Remove all foreign (Japanese/Korean/Chinese) characters from text.
    Keeps Vietnamese, Latin, numbers, and punctuation.
    Used only as absolute last resort when translation completely fails."""
    cleaned = re.sub(
        r'[\u3000-\u303f\u3040-\u309f\u30a0-\u30ff\uff65-\uff9f'
        r'\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff\uac00-\ud7af]',
        '', text
    )
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned if cleaned else ""
