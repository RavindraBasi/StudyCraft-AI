import hashlib
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pypdf

logger = logging.getLogger(__name__)

# Conservative max lengths for untrusted PDF metadata fields
MAX_TITLE_LEN = 300
MAX_AUTHOR_LEN = 250
MAX_SUBJECT_LEN = 400
MAX_KEYWORDS_LEN = 600

# Control characters except standard whitespace (tab/newline/CR normalized away)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_WS_RE = re.compile(r"\s+")
_FILENAME_SEPS_RE = re.compile(r"[_\-]+")


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate the SHA-256 hex digest of a file incrementally without loading it into memory."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while block := f.read(chunk_size):
            hasher.update(block)
    return hasher.hexdigest()


def sanitize_metadata_value(value: Any, max_len: int = 300) -> Optional[str]:
    """
    Safely normalise an untrusted PDF metadata value.
    Returns None when missing, blank, or unparseable.
    Preserves Unicode and legitimate punctuation while removing control chars.
    """
    if value is None:
        return None

    # Resolve pypdf IndirectObject or similar wrappers without executing anything
    try:
        if hasattr(value, "get_object"):
            value = value.get_object()
    except Exception:
        return None

    if isinstance(value, bytes):
        try:
            text = value.decode("utf-8")
        except UnicodeDecodeError:
            text = value.decode("latin-1", errors="replace")
    elif isinstance(value, str):
        text = value
    elif isinstance(value, (int, float, bool)):
        text = str(value)
    else:
        # Ignore lists/dicts/unexpected nested objects rather than dumping repr()
        return None

    text = _CONTROL_CHARS_RE.sub("", text)
    text = _MULTI_WS_RE.sub(" ", text).strip()

    if not text:
        return None

    # Treat placeholder metadata values as unknown rather than inventing content
    if text.lower() in {"untitled", "unknown", "anonymous", "unspecified", "n/a", "none", "null"}:
        return None

    if len(text) > max_len:
        text = text[:max_len].rstrip()

    return text or None


def clean_display_title_from_filename(filename: str) -> str:
    """Derive a clean, human-readable display title from the uploaded filename."""
    safe_name = Path(filename or "").name
    stem = Path(safe_name).stem if safe_name else ""
    cleaned = _CONTROL_CHARS_RE.sub("", stem)
    cleaned = _FILENAME_SEPS_RE.sub(" ", cleaned)
    cleaned = _MULTI_WS_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return "Untitled PDF"
    if len(cleaned) > MAX_TITLE_LEN:
        cleaned = cleaned[:MAX_TITLE_LEN].rstrip()
    return cleaned


def extract_pdf_metadata(file_path: Path, original_filename: str) -> Dict[str, Optional[str]]:
    """
    Extract and normalise embedded PDF document info metadata using pypdf.
    Never invents missing metadata and never calls external services.
    """
    fallback_title = clean_display_title_from_filename(original_filename)
    result: Dict[str, Optional[str]] = {
        "display_title": fallback_title,
        "pdf_title": None,
        "author": None,
        "subject": None,
        "keywords": None,
    }

    try:
        reader = pypdf.PdfReader(str(file_path))
        meta = reader.metadata
        if not meta:
            return result

        def _get_meta(key: str) -> Any:
            try:
                return meta.get(key)
            except Exception:
                return None

        pdf_title = sanitize_metadata_value(_get_meta("/Title"), max_len=MAX_TITLE_LEN)
        author = sanitize_metadata_value(_get_meta("/Author"), max_len=MAX_AUTHOR_LEN)
        subject = sanitize_metadata_value(_get_meta("/Subject"), max_len=MAX_SUBJECT_LEN)
        keywords = sanitize_metadata_value(_get_meta("/Keywords"), max_len=MAX_KEYWORDS_LEN)

        result["pdf_title"] = pdf_title
        result["display_title"] = pdf_title or fallback_title
        result["author"] = author
        result["subject"] = subject
        result["keywords"] = keywords
    except Exception as exc:
        logger.warning("Could not parse PDF metadata for %s: %s", original_filename, type(exc).__name__)

    return result


def build_extraction_warnings(
    total_pages: int,
    extracted_pages_count: int,
    empty_pages_count: int,
    status: str = "",
    indexing_status: str = "",
) -> List[str]:
    """Generate factual, user-facing extraction quality messages (never claiming coverage is accuracy)."""
    warnings: List[str] = []

    if status == "failed":
        warnings.append("Processing failed. You can retry processing or upload the PDF again.")
        return warnings

    if total_pages <= 0:
        warnings.append("No pages were found in this PDF.")
        return warnings

    if extracted_pages_count == 0:
        warnings.append("No selectable text found. This document may contain scanned or image-only pages.")
    elif empty_pages_count > 0:
        warnings.append(
            f"{empty_pages_count} of {total_pages} page(s) contain no extractable text; "
            "this document may contain scanned or image-only pages."
        )
    else:
        warnings.append("Text extraction completed across all pages.")

    if indexing_status == "failed":
        warnings.append("Search indexing failed. Retry processing before searching or generating notes.")

    return warnings


def compute_extraction_quality(
    pages_data: List[Dict[str, Any]],
    image_count: int = 0,
    chunk_count: int = 0,
    status: str = "",
    indexing_status: str = "",
) -> Dict[str, Any]:
    """Compute factual page and character coverage statistics for extracted PDF pages."""
    total_pages = len(pages_data)
    empty_pages_count = sum(1 for p in pages_data if p.get("is_empty"))
    extracted_pages_count = max(0, total_pages - empty_pages_count)
    total_chars = sum(int(p.get("char_count", 0) or 0) for p in pages_data)

    avg_chars_per_page = round(total_chars / total_pages, 1) if total_pages > 0 else 0.0
    text_coverage_pct = round((extracted_pages_count / total_pages) * 100.0, 1) if total_pages > 0 else 0.0

    warnings = build_extraction_warnings(
        total_pages=total_pages,
        extracted_pages_count=extracted_pages_count,
        empty_pages_count=empty_pages_count,
        status=status,
        indexing_status=indexing_status,
    )

    return {
        "total_pages": total_pages,
        "extracted_pages_count": extracted_pages_count,
        "empty_pages_count": empty_pages_count,
        "total_chars": total_chars,
        "avg_chars_per_page": avg_chars_per_page,
        "image_count": int(image_count),
        "chunk_count": int(chunk_count),
        "text_coverage_pct": text_coverage_pct,
        "extraction_warnings": warnings,
    }
