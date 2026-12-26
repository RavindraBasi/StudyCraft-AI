import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf
import pypdf

from app.core.config import MAX_EXTRACTED_CHARS, MAX_PDF_PAGES
from app.services.text_cleaning_service import PROCESSING_VERSION

logger = logging.getLogger(__name__)


class PDFProcessingError(Exception):
    """Custom exception for PDF validation or parsing failures."""
    pass


def validate_pdf_file(file_path: Path) -> Tuple[bool, str]:
    """
    Validates file exists, has PDF magic header, and can be read by pypdf.
    Returns (is_valid, error_reason).
    """
    if not file_path.exists():
        return False, "File does not exist on disk."

    if file_path.stat().st_size == 0:
        return False, "Uploaded file is empty (0 bytes)."

    # Check PDF magic bytes (%PDF-)
    try:
        with open(file_path, "rb") as f:
            header = f.read(5)
            if not header.startswith(b"%PDF-"):
                return False, "File header does not match a valid PDF document (%PDF- magic bytes missing)."
    except Exception as e:
        return False, f"Could not read file header: {str(e)}"

    # Attempt parsing with pypdf
    try:
        reader = pypdf.PdfReader(str(file_path))
        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
                if not decrypted:
                    return False, "PDF is password protected / encrypted."
            except Exception:
                return False, "PDF is password protected / encrypted."

        if len(reader.pages) == 0:
            return False, "PDF document contains 0 pages."
        if len(reader.pages) > MAX_PDF_PAGES:
            return False, f"PDF exceeds maximum allowed page limit ({len(reader.pages)} > {MAX_PDF_PAGES} pages)."

    except Exception as e:
        return False, f"Failed to parse PDF document structure: {str(e)}"

    return True, ""


def extract_printed_page_labels(reader: pypdf.PdfReader) -> List[Optional[str]]:
    """
    Return explicit PDF /PageLabels strings when defined in the PDF catalog.
    Returns None entries when the PDF does not define printed page labels
    (never invents printed labels).
    """
    total = len(reader.pages)
    try:
        root = reader.trailer.get("/Root") if reader.trailer else None
        if root is None:
            return [None] * total
        if hasattr(root, "get_object"):
            root = root.get_object()
        if not isinstance(root, dict) or "/PageLabels" not in root:
            return [None] * total

        labels = list(reader.page_labels)
        if len(labels) != total:
            return [None] * total
        return [str(lbl).strip() or None for lbl in labels]
    except Exception as exc:
        logger.debug("Could not extract PDF /PageLabels: %s", type(exc).__name__)
        return [None] * total


def extract_pages_from_pdf(file_path: Path) -> List[Dict[str, Any]]:
    """
    Extracts text page by page from the PDF preserving original raw text,
    1-based physical page numbers, and explicit printed PDF page labels when present.
    Falls back to PyMuPDF on an individual page only if pypdf yields empty text
    or raises while PyMuPDF extracts selectable text.
    """
    is_valid, error_msg = validate_pdf_file(file_path)
    if not is_valid:
        raise PDFProcessingError(error_msg)

    try:
        reader = pypdf.PdfReader(str(file_path))
        printed_labels = extract_printed_page_labels(reader)
        pages_data: List[Dict[str, Any]] = []
        total_extracted_chars = 0
        mu_doc: Optional[pymupdf.Document] = None

        try:
            for i, page in enumerate(reader.pages):
                page_number = i + 1
                method = "pypdf"
                try:
                    text = page.extract_text() or ""
                except Exception:
                    text = ""

                # Selective PyMuPDF fallback when pypdf fails to read selectable text
                if not text.strip():
                    try:
                        if mu_doc is None:
                            mu_doc = pymupdf.open(str(file_path))
                        mu_text = mu_doc[i].get_text("text") or ""
                        if mu_text.strip():
                            text = mu_text
                            method = "pymupdf_fallback"
                    except Exception:
                        pass

                raw_text = text.strip()
                is_empty = len(raw_text) == 0
                char_count = len(raw_text)
                word_count = len(raw_text.split()) if raw_text else 0
                total_extracted_chars += char_count
                if total_extracted_chars > MAX_EXTRACTED_CHARS:
                    raise PDFProcessingError(
                        f"Extracted textbook text exceeds configured limit ({MAX_EXTRACTED_CHARS} chars)."
                    )

                pages_data.append({
                    "page_number": page_number,
                    "printed_page_label": printed_labels[i] if i < len(printed_labels) else None,
                    "text_content": raw_text,
                    "raw_text": raw_text,
                    "char_count": char_count,
                    "raw_char_count": char_count,
                    "word_count": word_count,
                    "is_empty": is_empty,
                    "extraction_method": method,
                    "processing_version": PROCESSING_VERSION,
                })
        finally:
            if mu_doc is not None:
                mu_doc.close()

        return pages_data

    except Exception as e:
        if isinstance(e, PDFProcessingError):
            raise e
        raise PDFProcessingError(f"Error during page text extraction: {str(e)}")


def create_text_previews(
    pages_data: List[Dict[str, Any]],
    max_previews: int = 5,
    preview_char_limit: int = 200,
) -> List[Dict[str, Any]]:
    """Generates text previews for the first N pages of the extracted PDF."""
    previews = []
    for p in pages_data[:max_previews]:
        page_num = p["page_number"]
        text = p.get("text_content", "")
        is_empty = p.get("is_empty", False)

        if is_empty or not text:
            snippet = "[No selectable text detected / Scanned image page]"
        else:
            snippet = text[:preview_char_limit] + ("..." if len(text) > preview_char_limit else "")

        previews.append({
            "page": page_num,
            "text_snippet": snippet,
            "is_empty": is_empty,
        })

    return previews
