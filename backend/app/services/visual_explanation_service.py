"""
Optional User-Triggered Multimodal Gemini Figure Explanation Service (Phase 6).

Privacy & cost safeguards:
- Explicit opt-in / user-triggered ONLY (never called automatically on gallery load).
- Validated MIME types (image/png, image/jpeg, image/webp), max bytes (4 MB), and
  max dimension resize copy (1600 px) — original stored image is NEVER modified.
- In-memory TTL cache keyed by (content_hash, question, context_hash, prompt_version, model).
- Never logs API keys or raw image bytes.
- Discloses explicitly that text-only NLI cannot verify image pixels.
"""

import hashlib
import io
import logging
import os
import time
from typing import Any, Dict, Optional, Tuple

from google import genai
from google.genai import types
from PIL import Image

from app.core.config import GEMINI_API_KEY, GEMINI_MAX_RETRIES, GEMINI_MODEL, GEMINI_TIMEOUT_SECONDS
from app.services.notes_service import GeminiServiceError, _build_gemini_client, _classify_gemini_error, _extract_response_text, _extract_usage_metadata

logger = logging.getLogger(__name__)

VISUAL_PROMPT_VERSION = "phase6-vision-v1"
ALLOWED_IMAGE_MIMES = {"image/png", "image/jpeg", "image/webp"}
MAX_IMAGE_BYTES = 4 * 1024 * 1024  # 4 MB
MAX_IMAGE_DIMENSION = 1600
_CACHE_TTL_SECONDS = 3600

_explanation_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}

_VISION_SYSTEM_INSTRUCTION = """You are an expert Academic Tutor analysing a SINGLE textbook figure.
Explain strictly what is visible in the image together with the provided textbook excerpt.

RULES:
1. Distinguish clearly between: `[Visible in Diagram]` vs `[Textbook Context]` vs `[Interpretation]`.
2. NEVER invent unreadable labels, arrows, connections, or numerical values.
3. If text or labels are blurry or absent, explicitly state what is unclear under section 8.
4. Structure your response cleanly using these 8 headings:
## 1. What the Diagram Represents
## 2. Important Components
## 3. Labels and Symbols
## 4. Working or Process
## 5. Relationship to the Textbook Topic
## 6. Important Examination Points
## 7. Source Information
## 8. Unclear or Unreadable Elements"""


def _prepare_inference_image(image_bytes: bytes, mime_type: str) -> Tuple[bytes, str, Tuple[int, int]]:
    norm_mime = (mime_type or "").strip().lower()
    if norm_mime == "image/jpg":
        norm_mime = "image/jpeg"
    if norm_mime not in ALLOWED_IMAGE_MIMES:
        raise ValueError(
            f"Unsupported image MIME type '{mime_type}'. Allowed: {', '.join(sorted(ALLOWED_IMAGE_MIMES))}."
        )
    if not image_bytes:
        raise ValueError("Image data is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError(
            f"Image exceeds maximum multimodal upload limit ({len(image_bytes)} > {MAX_IMAGE_BYTES} bytes)."
        )

    img = Image.open(io.BytesIO(image_bytes))
    orig_size = img.size
    if max(orig_size) > MAX_IMAGE_DIMENSION:
        img = img.copy()
        img.thumbnail((MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION))
        out = io.BytesIO()
        fmt = "PNG" if norm_mime == "image/png" else ("WEBP" if norm_mime == "image/webp" else "JPEG")
        if fmt == "JPEG" and img.mode in ("RGBA", "P", "CMYK"):
            img = img.convert("RGB")
        img.save(out, format=fmt)
        return out.getvalue(), norm_mime, img.size
    return image_bytes, norm_mime, orig_size


def _make_cache_key(
    content_hash: str,
    question: str,
    context_text: str,
    model_name: str,
) -> str:
    payload = f"{content_hash}|{question.strip().lower()}|{hashlib.sha256(context_text.encode('utf-8')).hexdigest()[:16]}|{VISUAL_PROMPT_VERSION}|{model_name}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def explain_textbook_figure(
    image_bytes: bytes,
    mime_type: str,
    figure_meta: Dict[str, Any],
    question: str = "Explain this diagram clearly for exam preparation.",
    context_text: str = "",
    api_key: Optional[str] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """
    Send a single validated textbook figure to a vision-capable Gemini model for
    structured 8-section academic explanation.
    """
    effective_key = (api_key or GEMINI_API_KEY or os.getenv("GEMINI_API_KEY", "")).strip()
    if not effective_key:
        disable_dotenv = os.getenv("STUDYCRAFT_DISABLE_DOTENV", "").strip().lower() in ("1", "true", "yes")
        if not disable_dotenv and "GEMINI_API_KEY" not in os.environ:
            from dotenv import load_dotenv
            from app.core.config import BASE_DIR
            load_dotenv(BASE_DIR / ".env", override=False)
            effective_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not effective_key:
        raise GeminiServiceError(
            "Gemini API Key is missing. Please configure GEMINI_API_KEY in backend/.env.",
            status_code=503,
        )

    safe_bytes, safe_mime, dims = _prepare_inference_image(image_bytes, mime_type)
    content_hash = figure_meta.get("content_hash") or hashlib.sha256(image_bytes).hexdigest()
    model_name = GEMINI_MODEL or "gemini-3.5-flash-lite"

    cache_key = _make_cache_key(content_hash, question, context_text, model_name)
    if use_cache and cache_key in _explanation_cache:
        ts, cached_resp = _explanation_cache[cache_key]
        if time.time() - ts < _CACHE_TTL_SECONDS:
            return {**cached_resp, "cache_hit": True}

    caption = figure_meta.get("original_caption") or figure_meta.get("caption") or "[No original caption detected]"
    fig_num = figure_meta.get("figure_number") or "Unknown"
    page_num = figure_meta.get("page_number") or "Unknown"
    doc_name = figure_meta.get("document_name") or "Textbook"

    prompt_text = (
        f"STUDENT QUESTION: {question.strip()}\n"
        f"SOURCE: {doc_name}, Physical PDF Page {page_num}, Figure {fig_num}\n"
        f"ORIGINAL CAPTION: {caption}\n"
        f"RELEVANT TEXTBOOK CONTEXT:\n{context_text[:1800] or '[No additional excerpt supplied]'}\n\n"
        "Analyse the attached figure following the 8 required headings."
    )

    client = _build_gemini_client(effective_key)
    max_attempts = 1 + max(0, GEMINI_MAX_RETRIES)
    last_msg = "Failed to explain figure with Gemini."
    last_code = 502

    for attempt in range(max_attempts):
        t0 = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[
                    types.Part.from_bytes(data=safe_bytes, mime_type=safe_mime),
                    prompt_text,
                ],
                config=types.GenerateContentConfig(
                    system_instruction=_VISION_SYSTEM_INSTRUCTION,
                    temperature=0.2,
                    max_output_tokens=1400,
                ),
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            text = _extract_response_text(response)
            usage = _extract_usage_metadata(response)
            result = {
                "figure_id": figure_meta.get("id"),
                "document_id": figure_meta.get("document_id"),
                "page_number": figure_meta.get("page_number"),
                "original_caption": figure_meta.get("original_caption") or figure_meta.get("caption"),
                "figure_number": figure_meta.get("figure_number"),
                "model_used": model_name,
                "prompt_version": VISUAL_PROMPT_VERSION,
                "explanation_markdown": text,
                "generation_duration_ms": elapsed_ms,
                "token_usage": usage,
                "inference_dimensions": {"width": dims[0], "height": dims[1]},
                "cache_hit": False,
                "visual_verification_note": (
                    "Text-only NLI cannot directly verify image pixels; "
                    "please inspect the original textbook figure alongside this explanation."
                ),
            }
            if use_cache:
                _explanation_cache[cache_key] = (time.time(), result)
            return result
        except GeminiServiceError:
            raise
        except Exception as exc:
            category, user_msg, status_code = _classify_gemini_error(exc)
            last_msg = user_msg
            last_code = status_code
            if category in ("auth", "bad_request", "quota", "model_unavailable"):
                raise GeminiServiceError(user_msg, status_code=status_code)
            if category in ("transient", "rate_limit", "timeout") and attempt + 1 < max_attempts:
                time.sleep(0.5 * (attempt + 1))
                continue
            raise GeminiServiceError(user_msg, status_code=status_code)

    raise GeminiServiceError(last_msg, status_code=last_code)
