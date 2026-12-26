"""
Conservative, deterministic, idempotent PDF text cleaning and repeated
header/footer detection service for StudyCraft AI (Phase 2B).

Core rule: never sacrifice original textbook content merely to make extracted
text look cleaner. Original raw text is always preserved separately.
"""

import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

PROCESSING_VERSION = "phase2b-v1"

# Control characters except \t, \n, \r
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Zero-width / BOM / soft hyphen PDF artefacts
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_SOFT_HYPHEN_RE = re.compile(r"\u00ad")

# Hyphenated line break: word-\nword (lowercase continuation only)
_LINE_BREAK_HYPHEN_RE = re.compile(r"\b([A-Za-z]{2,})-[ \t]*\n([a-z]{2,})\b")

# Common legitimate compound prefixes/suffixes whose hyphens must be preserved
_COMPOUND_PREFIXES: Set[str] = {
    "anti", "auto", "back", "bit", "byte", "client", "co", "cross", "data",
    "double", "down", "end", "first", "front", "full", "half", "high", "in",
    "inter", "intra", "key", "line", "long", "low", "meta", "mid", "multi",
    "non", "off", "on", "one", "open", "out", "over", "page", "peer", "point",
    "post", "pre", "re", "read", "real", "second", "self", "semi", "server",
    "short", "single", "state", "step", "sub", "super", "third", "three",
    "time", "two", "type", "under", "up", "user", "well", "word", "write", "zero",
}
_COMPOUND_SUFFIXES: Set[str] = {
    "attention", "aware", "based", "bit", "bound", "byte", "centric", "driven",
    "end", "focused", "free", "friendly", "level", "like", "only", "order",
    "oriented", "rate", "related", "safe", "sensitive", "server", "side",
    "space", "specific", "state", "step", "time", "to", "type", "way", "wise",
}

_HEADING_LIKE_RE = re.compile(
    r"^(?:chapter|unit|section|part|appendix|abstract|introduction|conclusion|references|bibliography)\b"
    r"|^\d+(?:\.\d+){0,3}\.?\s+[A-Z]",
    re.IGNORECASE,
)
_BULLET_RE = re.compile(r"^\s*(?:[-*•◦▪▸–—]|\u2022|\u25e6|\u25aa)\s+")
_NUMBERED_LIST_RE = re.compile(r"^\s*(?:\d+[.)]|\([a-zA-Z0-9]+\)|[a-zA-Z]\))\s+")
_CODE_LINE_RE = re.compile(
    r"^\s*(?:def |class |import |from |return |for |while |if |elif |else:|try:|except|finally:|"
    r"SELECT |INSERT |UPDATE |DELETE |CREATE |public |private |protected |function |const |let |var |"
    r"int |float |double |void |#include|//|/\*|\*/|\{|\}|print\(|console\.log)"
)
_MATH_CHARS_RE = re.compile(r"[=∑∫∏≤≥≠≈≡√±×÷→←↔⇒⇔∈∉⊂⊃∪∩∀∃∂∆∇∞πλμσθΩαβγδε]")
_CAPTION_RE = re.compile(
    r"^\s*(?:figure|fig\.|table|algorithm|listing|theorem|lemma|corollary|definition)\b\s*\d*",
    re.IGNORECASE,
)
_STANDALONE_PAGE_NUM_RE = re.compile(
    r"^\s*(?:[-–—]\s*)?(?:page\s+|p\.\s*)?(?:\d+|[ivxlcdm]+)(?:\s*(?:of|/)\s*\d+)?(?:\s*[-–—])?\s*$",
    re.IGNORECASE,
)
_PROSE_PAGE_REF_RE = re.compile(r"\b(?:see|refer to|shown on|on|from)\s+page\s+\d+\b", re.IGNORECASE)
_ACADEMIC_TERM_RE = re.compile(r"\b(?:is defined as|theorem|lemma|corollary|proof|equation|formula)\b", re.IGNORECASE)


def _should_keep_hyphen(prefix: str, suffix: str) -> bool:
    """Conservatively keep hyphens for known compound words or ambiguous cases."""
    p_low = prefix.lower()
    s_low = suffix.lower()
    if p_low in _COMPOUND_PREFIXES or s_low in _COMPOUND_SUFFIXES:
        return True
    if len(p_low) <= 2 or len(s_low) <= 2:
        return True
    return False


def _is_code_line(line: str) -> bool:
    if not line:
        return False
    if line.startswith(("    ", "\t")) and not _BULLET_RE.match(line):
        return True
    return bool(_CODE_LINE_RE.match(line))


def _is_table_line(line: str) -> bool:
    if not line:
        return False
    if "|" in line and line.count("|") >= 1:
        return True
    if "\t" in line:
        return True
    stripped = line.strip()
    if stripped.endswith((".", "!", "?")):
        return False
    # Require at least two column gaps (3+ spaces) so spaced prose isn't mistaken for a table
    return len(re.findall(r"\S {3,}\S", line)) >= 2


def _is_equation_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    math_hits = len(_MATH_CHARS_RE.findall(stripped))
    if math_hits >= 2:
        return True
    if math_hits == 1 and len(stripped) <= 65 and not stripped.endswith("."):
        # Avoid flagging normal prose containing a single hyphen/arrow casually
        return True
    return False


def _is_structured_line(line: str) -> bool:
    """Return True if line should NOT be merged with adjacent lines."""
    stripped = line.strip()
    if not stripped:
        return True
    if _HEADING_LIKE_RE.match(stripped):
        return True
    if _BULLET_RE.match(line):
        return True
    if _NUMBERED_LIST_RE.match(stripped):
        return True
    if _CAPTION_RE.match(stripped):
        return True
    if _is_code_line(line):
        return True
    if _is_table_line(line):
        return True
    if _is_equation_line(line):
        return True
    return False


def _is_plain_prose_line(line: str) -> bool:
    return bool(line.strip()) and not _is_structured_line(line)


def clean_page_text(text: str) -> str:
    """
    Deterministically and idempotently clean a single page's raw extracted text.
    Preserves Unicode, math symbols, code indentation, tables, lists, headings,
    and paragraph boundaries.
    """
    if not text:
        return ""

    # 1. Normalise line endings and strip unsafe/meaningless PDF artefacts
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    # Soft hyphen followed by newline joins only when wrapping a lowercase word continuation
    cleaned = re.sub(r"([A-Za-z])\u00ad[ \t]*\n[ \t]*([a-z])", r"\1\2", cleaned)
    cleaned = _SOFT_HYPHEN_RE.sub("", cleaned)

    # 2. Conservatively reconstruct hyphenated line breaks (e.g. conges-\ntion -> congestion)
    def _join_hyphen(match: re.Match) -> str:
        prefix, suffix = match.group(1), match.group(2)
        if _should_keep_hyphen(prefix, suffix):
            return f"{prefix}-{suffix}"
        return f"{prefix}{suffix}"

    cleaned = _LINE_BREAK_HYPHEN_RE.sub(_join_hyphen, cleaned)

    # 3. Line-level whitespace normalisation (preserving indentation for code/tables)
    raw_lines = cleaned.split("\n")
    norm_lines: List[str] = []
    for line in raw_lines:
        if not line.strip():
            norm_lines.append("")
            continue
        if _is_code_line(line) or _is_table_line(line):
            # Keep leading indentation and internal column spacing intact
            norm_lines.append(line.rstrip())
        else:
            # Collapse internal runs of multiple spaces inside prose lines
            leading_match = re.match(r"^([ \t]*)", line)
            lead = leading_match.group(1) if leading_match else ""
            body = re.sub(r"[ \t]{2,}", " ", line.strip())
            # Keep minimal indentation only for nested list items
            if _BULLET_RE.match(line) or _NUMBERED_LIST_RE.match(line):
                norm_lines.append(f"{lead}{body}".rstrip())
            else:
                norm_lines.append(body)

    # 4. Reconstruct artificial mid-sentence line breaks in plain prose only
    joined_lines: List[str] = []
    for line in norm_lines:
        if not line:
            joined_lines.append("")
            continue
        if not joined_lines or not joined_lines[-1]:
            joined_lines.append(line)
            continue

        prev = joined_lines[-1]
        prev_ends_sentence = prev.rstrip().endswith((".", "!", "?", ":", ";"))
        # Never merge a standalone page number or copyright/footer token into prose
        is_page_num_line = bool(_STANDALONE_PAGE_NUM_RE.match(line.strip()))
        prev_is_page_num = bool(_STANDALONE_PAGE_NUM_RE.match(prev.strip()))
        # Join only when both lines are plain prose and previous line did not end a sentence
        if (
            not is_page_num_line
            and not prev_is_page_num
            and _is_plain_prose_line(prev)
            and _is_plain_prose_line(line)
            and not prev_ends_sentence
        ):
            # Avoid accidentally merging a short standalone title-like line into prose
            if len(prev) >= 24 or prev[-1].islower() or prev.endswith(",") or line[0].islower():
                joined_lines[-1] = f"{prev.rstrip()} {line.lstrip()}"
            else:
                joined_lines.append(line)
        else:
            joined_lines.append(line)

    result = "\n".join(joined_lines)
    # 5. Collapse 3+ consecutive newlines to a single blank line
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def _normalize_hf_candidate(line: str) -> str:
    """Normalise header/footer text so numbered running headers match across pages."""
    stripped = line.strip()
    norm = re.sub(r"\s+", " ", stripped.lower())
    # Keep distinct explicit chapter/unit headings separate so "Chapter 1: A" and
    # "Chapter 2: A" (or distinct numbered chapter titles) aren't conflated unless verbatim.
    if re.match(r"^(?:chapter|unit|section|appendix)\s+(?:\d+|[ivxlcdm]+)\b", norm):
        return norm
    # Replace digits with '#' so "Page 1 of 10" and "Page 2 of 10" share one signature
    norm = re.sub(r"\d+", "#", norm)
    return norm


def _is_safe_to_strip_as_hf(line: str) -> bool:
    """Strict guard preventing removal of legitimate academic content."""
    stripped = line.strip()
    if not stripped:
        return False
    # Never strip long sentence-like prose
    if len(stripped) > 95:
        return False
    # Never strip figure/table/theorem captions or definitions
    if _CAPTION_RE.match(stripped):
        return False
    if _ACADEMIC_TERM_RE.search(stripped):
        return False
    # Never strip references to page numbers inside sentences
    if _PROSE_PAGE_REF_RE.search(stripped):
        return False
    # Never strip mathematical expressions or code
    if _MATH_CHARS_RE.search(stripped):
        return False
    if _is_code_line(line):
        return False
    # Standalone short numeric/roman page labels are eligible in top/bottom regions
    if _STANDALONE_PAGE_NUM_RE.match(stripped):
        return True
    # Protect explicit body headings like "Chapter 1: Intro" unless very clearly repeated
    if re.match(r"^(?:chapter|unit|section|appendix)\s+\d+\s*[:\-]", stripped, re.IGNORECASE):
        return True  # Eligible only if repeated across threshold of pages (checked by caller)
    return True


def _edge_indices(non_blank_indices: List[int], max_edge_lines: int) -> Tuple[List[int], List[int]]:
    """Select non-overlapping header and footer line indices, shrinking safely on short pages."""
    n = len(non_blank_indices)
    if n == 0:
        return [], []
    if n <= max_edge_lines * 2:
        k = 1 if n >= 3 else 0
        return non_blank_indices[:k], non_blank_indices[-k:] if k else []
    return non_blank_indices[:max_edge_lines], non_blank_indices[-max_edge_lines:]


def detect_and_remove_headers_footers(
    pages_text: List[Dict[str, Any]],
    min_pages: int = 4,
    global_ratio_threshold: float = 0.5,
    parity_ratio_threshold: float = 0.6,
    max_edge_lines: int = 2,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Conservatively detect and remove repeated headers, footers, alternating
    odd/even running headers, and standalone edge page numbers across pages.

    Returns (updated_pages, removed_occurrences).
    Short documents (< min_pages non-empty pages) are left untouched.
    """
    non_empty_pages = [p for p in pages_text if (p.get("text") or "").strip()]
    total_non_empty = len(non_empty_pages)
    if total_non_empty < min_pages:
        return [dict(p) for p in pages_text], []

    # Collect edge-line signatures by (region, norm_sig) across all/odd/even pages
    all_counts: Dict[Tuple[str, str], Set[int]] = defaultdict(set)
    odd_counts: Dict[Tuple[str, str], Set[int]] = defaultdict(set)
    even_counts: Dict[Tuple[str, str], Set[int]] = defaultdict(set)

    page_lines_map: Dict[int, List[str]] = {}
    odd_pages = 0
    even_pages = 0

    for p in non_empty_pages:
        pnum = int(p["page_number"])
        lines = (p.get("text") or "").split("\n")
        page_lines_map[pnum] = lines
        is_odd = (pnum % 2) == 1
        if is_odd:
            odd_pages += 1
        else:
            even_pages += 1

        non_blank_indices = [i for i, ln in enumerate(lines) if ln.strip()]
        header_idxs, footer_idxs = _edge_indices(non_blank_indices, max_edge_lines)

        for idx in header_idxs:
            ln = lines[idx]
            if not _is_safe_to_strip_as_hf(ln):
                continue
            sig = _normalize_hf_candidate(ln)
            all_counts[("header", sig)].add(pnum)
            if is_odd:
                odd_counts[("header", sig)].add(pnum)
            else:
                even_counts[("header", sig)].add(pnum)

        for idx in footer_idxs:
            ln = lines[idx]
            if not _is_safe_to_strip_as_hf(ln):
                continue
            sig = _normalize_hf_candidate(ln)
            all_counts[("footer", sig)].add(pnum)
            if is_odd:
                odd_counts[("footer", sig)].add(pnum)
            else:
                even_counts[("footer", sig)].add(pnum)

    global_min = max(3, math.ceil(total_non_empty * global_ratio_threshold))
    odd_min = max(2, math.ceil(odd_pages * parity_ratio_threshold)) if odd_pages >= 2 else total_non_empty + 1
    even_min = max(2, math.ceil(even_pages * parity_ratio_threshold)) if even_pages >= 2 else total_non_empty + 1

    # Identify confirmed header/footer signatures
    hf_reasons: Dict[Tuple[str, str], str] = {}
    for key, pset in all_counts.items():
        if len(pset) >= global_min:
            hf_reasons[key] = "repeated_global"
    for key, pset in odd_counts.items():
        if key not in hf_reasons and len(pset) >= odd_min:
            hf_reasons[key] = "repeated_odd_pages"
    for key, pset in even_counts.items():
        if key not in hf_reasons and len(pset) >= even_min:
            hf_reasons[key] = "repeated_even_pages"

    removed: List[Dict[str, Any]] = []
    updated_pages: List[Dict[str, Any]] = []

    for p in pages_text:
        pnum = int(p["page_number"])
        raw_t = p.get("text") or ""
        if not raw_t.strip():
            updated_pages.append(dict(p))
            continue

        lines = raw_t.split("\n")
        non_blank_indices = [i for i, ln in enumerate(lines) if ln.strip()]
        h_list, f_list = _edge_indices(non_blank_indices, max_edge_lines)
        header_idxs = set(h_list)
        footer_idxs = set(f_list)
        drop_indices: Set[int] = set()

        for idx in sorted(header_idxs | footer_idxs):
            ln = lines[idx]
            if not _is_safe_to_strip_as_hf(ln):
                continue
            sig = _normalize_hf_candidate(ln)
            is_odd = (pnum % 2) == 1

            # Check standalone edge page number only on very first or very last non-blank line
            if _STANDALONE_PAGE_NUM_RE.match(ln.strip()) and idx in (non_blank_indices[0], non_blank_indices[-1]):
                region = "header" if idx == non_blank_indices[0] else "footer"
                drop_indices.add(idx)
                removed.append({
                    "page_number": pnum,
                    "region": region,
                    "text": ln.strip(),
                    "reason": "standalone_page_number",
                })
                continue

            matched_region: Optional[str] = None
            matched_reason: Optional[str] = None
            if idx in header_idxs and ("header", sig) in hf_reasons:
                r_key = hf_reasons[("header", sig)]
                if (
                    r_key == "repeated_global"
                    or (r_key == "repeated_odd_pages" and is_odd)
                    or (r_key == "repeated_even_pages" and not is_odd)
                ):
                    matched_region, matched_reason = "header", r_key
            elif idx in footer_idxs and ("footer", sig) in hf_reasons:
                r_key = hf_reasons[("footer", sig)]
                if (
                    r_key == "repeated_global"
                    or (r_key == "repeated_odd_pages" and is_odd)
                    or (r_key == "repeated_even_pages" and not is_odd)
                ):
                    matched_region, matched_reason = "footer", r_key

            if matched_region and matched_reason:
                drop_indices.add(idx)
                removed.append({
                    "page_number": pnum,
                    "region": matched_region,
                    "text": ln.strip(),
                    "reason": matched_reason,
                })

        if drop_indices:
            kept_lines = [ln for idx, ln in enumerate(lines) if idx not in drop_indices]
            new_text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()
            new_p = dict(p)
            new_p["text"] = new_text
            updated_pages.append(new_p)
        else:
            updated_pages.append(dict(p))

    return updated_pages, removed


def clean_document_pages(
    pages_data: List[Dict[str, Any]],
    min_pages_for_hf: int = 4,
    max_reduction_ratio: float = 0.35,
) -> Dict[str, Any]:
    """
    Run conservative per-page cleaning + multi-page header/footer detection
    with excessive-removal fallback protection.

    Preserves raw text untouched and returns per-page cleaned output,
    removed header/footer log, warnings, and summary counts.
    """
    stage1_pages: List[Dict[str, Any]] = []
    for p in pages_data:
        raw_t = p.get("raw_text") if p.get("raw_text") is not None else p.get("text_content", "")
        cleaned_t = clean_page_text(raw_t)
        stage1_pages.append({
            "page_number": int(p["page_number"]),
            "raw_text": raw_t,
            "text": cleaned_t,
            "is_empty": len(raw_t.strip()) == 0,
        })

    stage2_pages, removed_hf = detect_and_remove_headers_footers(
        stage1_pages,
        min_pages=min_pages_for_hf,
    )

    warnings: List[str] = []
    total_raw_chars = 0
    total_cleaned_chars = 0
    hf_by_page = Counter(r["page_number"] for r in removed_hf)

    final_pages: List[Dict[str, Any]] = []
    fallback_pages = 0

    for p in stage2_pages:
        pnum = int(p["page_number"])
        raw_t = p["raw_text"]
        cleaned_t = p["text"]
        raw_len = len(raw_t)
        clean_len = len(cleaned_t)
        page_warnings: List[str] = []
        used_fallback = False

        # Excessive-removal safety guardrail: preserve minimally normalised text
        if raw_len >= 50 and (raw_len - clean_len) / raw_len > max_reduction_ratio:
            safe_fallback = clean_page_text(raw_t)
            fallback_len = len(safe_fallback)
            if fallback_len >= 50 and (raw_len - fallback_len) / raw_len > max_reduction_ratio:
                cleaned_t = raw_t.strip()
            else:
                cleaned_t = safe_fallback
            clean_len = len(cleaned_t)
            used_fallback = True
            fallback_pages += 1
            msg = (
                f"Page {pnum}: cleaning would remove more than "
                f"{int(max_reduction_ratio * 100)}% of text; preserved original text."
            )
            page_warnings.append(msg)
            warnings.append(msg)

        if hf_by_page.get(pnum, 0) > 0 and not used_fallback:
            page_warnings.append(f"Removed {hf_by_page[pnum]} repeated header/footer line(s).")

        total_raw_chars += raw_len
        total_cleaned_chars += clean_len
        final_pages.append({
            "page_number": pnum,
            "raw_text": raw_t,
            "cleaned_text": cleaned_t,
            "raw_char_count": raw_len,
            "cleaned_char_count": clean_len,
            "used_raw_fallback": used_fallback,
            "cleaning_warnings": page_warnings,
        })

    reduction_pct = (
        round(((total_raw_chars - total_cleaned_chars) / total_raw_chars) * 100.0, 1)
        if total_raw_chars > 0
        else 0.0
    )

    return {
        "pages": final_pages,
        "removed_headers_footers": removed_hf,
        "removed_hf_count": len(removed_hf),
        "total_raw_chars": total_raw_chars,
        "total_cleaned_chars": total_cleaned_chars,
        "text_reduction_pct": max(0.0, reduction_pct),
        "fallback_pages_count": fallback_pages,
        "warnings": warnings,
        "processing_version": PROCESSING_VERSION,
    }
