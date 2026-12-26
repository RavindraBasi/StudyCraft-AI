"""
Conservative textbook chapter and section structure detection service for
StudyCraft AI (Phase 2B).

Priority hierarchy:
  1. Embedded PDF bookmarks / outlines (pypdf)
  2. Explicit chapter / unit / appendix / numbered section headings
  3. Layout-aware heading cues via PyMuPDF font size & bold styling
  4. Conservative standalone pattern-based detection

Heuristic confidence labels ('high', 'medium', 'low') describe signal strength
only — they are NOT measured classification accuracy.
No LLM calls are made; unknown chapters and sections remain null.
"""

import logging
import re
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf
import pypdf

logger = logging.getLogger(__name__)

# Priority 2 explicit heading patterns
_CHAPTER_RE = re.compile(
    r"^(?:CHAPTER|Chapter)\s+(\d+|[IVXLCDM]+)\s*(?:[:.\-–—]\s*|\s+)?(.*)$"
)
_UNIT_RE = re.compile(
    r"^(?:UNIT|Unit|PART|Part)\s+(\d+|[IVXLCDM]+)\s*(?:[:.\-–—]\s*|\s+)?(.*)$"
)
_APPENDIX_RE = re.compile(
    r"^(?:APPENDIX|Appendix)\s+([A-Z]|\d+)\s*(?:[:.\-–—]\s*|\s+)?(.*)$"
)
# Nested section: e.g. 2.1 Machine Learning, 2.1.1 Supervised Learning
_NESTED_SECTION_RE = re.compile(r"^(\d+\.\d+(?:\.\d+){0,2})\.?\s+([A-Z][^\n]{1,90})$")
# Top-level numbered heading: e.g. 1. Introduction (strict to avoid numbered sentences)
_NUMBERED_TOP_RE = re.compile(r"^(\d+)\.?\s+([A-Z][A-Za-z0-9 ,:&/\-()']{1,70})$")

# False-positive rejection patterns
_CAPTION_RE = re.compile(
    r"^(?:figure|fig\.|table|algorithm|listing|chart|diagram|equation|eq\.|example|theorem|lemma|corollary)\s*\d*",
    re.IGNORECASE,
)
_BIBLIOGRAPHY_ENTRY_RE = re.compile(r"^\[\d+\]|^\d+\.\s+[A-Z][a-z]+,\s+[A-Z]\.")
_REFERENCES_HEADING_RE = re.compile(r"^(?:\d+\.?\s+)?(?:references|bibliography|works cited)\s*$", re.IGNORECASE)


def _is_valid_heading_title(title: str, allow_terminal_period: bool = False) -> bool:
    t = title.strip()
    if not t or len(t) > 95:
        return False
    if _CAPTION_RE.match(t):
        return False
    if _BIBLIOGRAPHY_ENTRY_RE.match(t):
        return False
    # Reject typical full sentences ending in period/question mark
    if not allow_terminal_period and t.endswith((".", "?", "!", ";", ",")):
        return False
    # Reject lines with too many words (likely body prose)
    if len(t.split()) > 12:
        return False
    return True


def _extract_bookmarks(file_path: Path, page_label_map: Dict[int, Optional[str]]) -> List[Dict[str, Any]]:
    """Priority 1: Extract PDF outlines/bookmarks safely, tolerating malformed entries."""
    entries: List[Dict[str, Any]] = []
    try:
        reader = pypdf.PdfReader(str(file_path))
        outline = getattr(reader, "outline", None)
        if not outline:
            return []

        def _walk(items: Any, level: int = 1, depth_guard: int = 0) -> None:
            if depth_guard > 8 or not isinstance(items, (list, tuple)):
                return
            for item in items:
                if isinstance(item, (list, tuple)):
                    _walk(item, level=min(level + 1, 4), depth_guard=depth_guard + 1)
                    continue
                try:
                    raw_title = getattr(item, "title", None)
                    if not raw_title and isinstance(item, dict):
                        raw_title = item.get("/Title")
                    title = str(raw_title or "").strip()
                    if not title:
                        continue
                    page_idx = reader.get_destination_page_number(item)
                    if page_idx is None or page_idx < 0 or page_idx >= len(reader.pages):
                        continue
                    page_num = int(page_idx) + 1
                    entries.append(_classify_heading_entry(
                        raw_line=title,
                        page_number=page_num,
                        printed_page_label=page_label_map.get(page_num),
                        level=level,
                        method="pdf_bookmark",
                        confidence="high",
                    ))
                except Exception:
                    # Tolerate individual malformed bookmark nodes without aborting
                    continue

        _walk(outline, level=1)
    except Exception as exc:
        logger.warning("Bookmark extraction skipped due to malformed outline: %s", type(exc).__name__)
        return []

    return entries


def _classify_heading_entry(
    raw_line: str,
    page_number: int,
    printed_page_label: Optional[str],
    level: int,
    method: str,
    confidence: str,
) -> Dict[str, Any]:
    """Structure a heading line into chapter/section number & title metadata."""
    line = re.sub(r"\s+", " ", raw_line).strip()
    entry_type = "chapter" if level == 1 else "section"
    number: Optional[str] = None
    title = line

    m = _CHAPTER_RE.match(line)
    if m:
        entry_type = "chapter"
        number = m.group(1)
        rest = m.group(2).strip()
        title = rest or f"Chapter {number}"
        level = 1
    elif (m := _UNIT_RE.match(line)):
        entry_type = "chapter"
        number = m.group(1)
        rest = m.group(2).strip()
        title = rest or line
        level = 1
    elif (m := _APPENDIX_RE.match(line)):
        entry_type = "chapter"
        number = f"Appendix {m.group(1)}"
        rest = m.group(2).strip()
        title = rest or number
        level = 1
    elif (m := _NESTED_SECTION_RE.match(line)):
        entry_type = "section"
        number = m.group(1)
        title = m.group(2).strip()
        level = min(1 + number.count("."), 4)
    elif (m := _NUMBERED_TOP_RE.match(line)):
        number = m.group(1)
        title = m.group(2).strip()
        if level == 1:
            entry_type = "section"
            level = 2

    return {
        "type": entry_type,
        "level": level,
        "number": number,
        "title": title,
        "raw_heading": line,
        "page_number": page_number,
        "printed_page_label": printed_page_label,
        "detection_method": method,
        "confidence": confidence,
    }


def _extract_layout_headings(
    file_path: Path,
    page_label_map: Dict[int, Optional[str]],
) -> List[Dict[str, Any]]:
    """Priority 3: PyMuPDF layout-aware detection using font sizes and bold styling."""
    entries: List[Dict[str, Any]] = []
    try:
        doc = pymupdf.open(str(file_path))
    except Exception as exc:
        logger.warning("PyMuPDF layout scan skipped: %s", type(exc).__name__)
        return []

    try:
        all_sizes: List[float] = []
        page_candidates: List[Tuple[int, float, bool, str]] = []

        for page_idx, page in enumerate(doc):
            pnum = page_idx + 1
            try:
                blocks = page.get_text("dict").get("blocks", [])
            except Exception:
                continue

            for blk in blocks:
                if blk.get("type") != 0:
                    continue
                for line in blk.get("lines", []):
                    spans = line.get("spans", [])
                    if not spans:
                        continue
                    text = "".join(s.get("text", "") for s in spans).strip()
                    if not text:
                        continue
                    max_size = max(float(s.get("size", 0) or 0) for s in spans)
                    is_bold = any(
                        bool(int(s.get("flags", 0) or 0) & 16)
                        or "bold" in str(s.get("font", "")).lower()
                        for s in spans
                    )
                    if max_size > 0:
                        # Weight sizes by character count to estimate body font size reliably
                        weight = min(len(text), 40)
                        all_sizes.extend([round(max_size, 1)] * max(1, weight // 4))
                        page_candidates.append((pnum, max_size, is_bold, text))

        if not all_sizes:
            return []

        body_size = statistics.median(all_sizes)
        in_references = False
        seen_keys = set()

        for pnum, size, is_bold, text in page_candidates:
            if _REFERENCES_HEADING_RE.match(text):
                in_references = True
                continue
            if in_references:
                continue
            if not _is_valid_heading_title(text):
                continue
            if size >= body_size * 1.18 and len(text) <= 85:
                key = (pnum, text.lower())
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                level = 1 if size >= body_size * 1.4 or _CHAPTER_RE.match(text) or _UNIT_RE.match(text) or _APPENDIX_RE.match(text) else 2
                entries.append(_classify_heading_entry(
                    raw_line=text,
                    page_number=pnum,
                    printed_page_label=page_label_map.get(pnum),
                    level=level,
                    method="layout_font",
                    confidence="medium",
                ))
    finally:
        doc.close()

    return entries


def _extract_pattern_headings(
    pages_data: List[Dict[str, Any]],
    page_label_map: Dict[int, Optional[str]],
) -> List[Dict[str, Any]]:
    """Priority 2 & 4: Explicit chapter/unit/appendix/section heading regex detection."""
    entries: List[Dict[str, Any]] = []
    in_references = False
    seen_keys = set()

    for p in pages_data:
        pnum = int(p["page_number"])
        text = p.get("cleaned_text") or p.get("text_content") or ""
        if not text:
            continue

        for raw_line in text.split("\n"):
            line = raw_line.strip()
            if not line:
                continue
            if _REFERENCES_HEADING_RE.match(line):
                in_references = True
                continue
            if in_references:
                # Stop skipping if a brand new explicit Chapter/Appendix begins
                if not (_CHAPTER_RE.match(line) or _APPENDIX_RE.match(line)):
                    continue
                in_references = False

            if len(line) > 95 or _CAPTION_RE.match(line) or _BIBLIOGRAPHY_ENTRY_RE.match(line):
                continue

            if _CHAPTER_RE.match(line) or _UNIT_RE.match(line) or _APPENDIX_RE.match(line):
                key = (pnum, line.lower())
                if key not in seen_keys:
                    seen_keys.add(key)
                    entries.append(_classify_heading_entry(
                        raw_line=line,
                        page_number=pnum,
                        printed_page_label=page_label_map.get(pnum),
                        level=1,
                        method="explicit_heading",
                        confidence="high",
                    ))
            elif _NESTED_SECTION_RE.match(line):
                m = _NESTED_SECTION_RE.match(line)
                if m and _is_valid_heading_title(m.group(2)):
                    key = (pnum, line.lower())
                    if key not in seen_keys:
                        seen_keys.add(key)
                        entries.append(_classify_heading_entry(
                            raw_line=line,
                            page_number=pnum,
                            printed_page_label=page_label_map.get(pnum),
                            level=1 + m.group(1).count("."),
                            method="explicit_heading",
                            confidence="medium",
                        ))
            elif _NUMBERED_TOP_RE.match(line):
                m = _NUMBERED_TOP_RE.match(line)
                if m and _is_valid_heading_title(m.group(2)):
                    title_words = m.group(2).split()
                    # Conservative check: require <= 6 words and title-case/upper start, no trailing period
                    if len(title_words) <= 6 and not m.group(2).endswith("."):
                        key = (pnum, line.lower())
                        if key not in seen_keys:
                            seen_keys.add(key)
                            entries.append(_classify_heading_entry(
                                raw_line=line,
                                page_number=pnum,
                                printed_page_label=page_label_map.get(pnum),
                                level=2,
                                method="pattern_heading",
                                confidence="low",
                            ))

    return entries


def detect_document_structure(
    file_path: Path,
    pages_data: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Detect textbook chapters and sections using the 4-tier hierarchy and assign
    each page its nearest active chapter/section context.
    """
    page_label_map: Dict[int, Optional[str]] = {
        int(p["page_number"]): p.get("printed_page_label") for p in pages_data
    }

    # Priority 1: PDF Bookmarks / Outlines
    headings = _extract_bookmarks(file_path, page_label_map)
    primary_method = "pdf_bookmark" if headings else "none"

    # Priority 2: Explicit chapter / unit / appendix / nested section headings
    if not headings:
        explicit = _extract_pattern_headings(pages_data, page_label_map)
        if explicit:
            headings = explicit
            primary_method = "explicit_heading"

    # Priority 3: PyMuPDF layout-based headings (supplement if nothing found yet)
    if not headings:
        layout_headings = _extract_layout_headings(file_path, page_label_map)
        if layout_headings:
            headings = layout_headings
            primary_method = "layout_font"

    # Sort deterministically by page order preserving discovery order within page
    headings.sort(key=lambda h: h["page_number"])

    # Assign nearest active chapter/section to every page
    page_context: Dict[int, Dict[str, Optional[str]]] = {}
    current_chapter: Optional[str] = None
    current_section: Optional[str] = None

    headings_by_page: Dict[int, List[Dict[str, Any]]] = {}
    for h in headings:
        headings_by_page.setdefault(h["page_number"], []).append(h)

    for p in pages_data:
        pnum = int(p["page_number"])
        for h in headings_by_page.get(pnum, []):
            label = f"{h['number']} {h['title']}".strip() if h.get("number") and not h["title"].startswith(h["number"]) else h["title"]
            if h["type"] == "chapter":
                current_chapter = label
                current_section = None
            else:
                current_section = label
        page_context[pnum] = {
            "chapter_title": current_chapter,
            "section_title": current_section,
        }

    chapters = [h for h in headings if h["type"] == "chapter"]
    sections = [h for h in headings if h["type"] == "section"]

    return {
        "headings": headings,
        "chapters": chapters,
        "sections": sections,
        "chapter_count": len(chapters),
        "section_count": len(sections),
        "primary_method": primary_method,
        "page_context": page_context,
    }
