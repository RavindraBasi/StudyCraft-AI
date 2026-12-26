"""
Deterministic Academic Claim Extraction Service (Phase 5).

Extracts individual factual claims from generated Markdown answers across all
7 answer modes while distinguishing:
- factual claims (verifiable)
- analogies ([Analogy])
- derived examples ([Derived Example])
- headings & standalone source lists
- questions
- fenced code blocks & pure display math blocks
- non-factual / gap notices ([Not explicitly covered...])
- unparseable fragments (counted explicitly, never silently dropped)

Does NOT call any external LLM for claim extraction.
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple

# Matches canonical chunk IDs (`xxxxxxxx_pN_cM[_hash]`) AND short benchmark IDs (`net_12`, `os_26`, `ml_07`)
_CHUNK_ID_PAT = re.compile(
    r"(?:source_id\s*=\s*|chunk_id\s*=\s*|\[|\(|,\s*|\s)?\b([a-f0-9]{8}_p\d+_c\d+(?:_[a-f0-9]{6,12})?|[a-z]{2,8}_\d{1,3})\b",
    re.IGNORECASE,
)

# Bracketed or parenthesized citation groups to inspect & strip before NLI hypothesis scoring
_CITATION_GROUP_RE = re.compile(
    r"\[(?:[^\]]*?(?:[a-f0-9]{8}_p\d+_c\d+|[a-z]{2,8}_\d{1,3})[^\]]*)\]"
    r"|\((?:[^)]*?(?:[a-f0-9]{8}_p\d+_c\d+|[a-z]{2,8}_\d{1,3}|p\.\s*\d+|page\s+\d+)[^)]*)\)",
    re.IGNORECASE,
)

_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$")
_BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+(.*)$")
_SOURCE_LINE_RE = re.compile(r"^\s*\*{0,2}(?:sources?|source pages|references?)\s*:?\*{0,2}", re.IGNORECASE)
_ABBREV_END_RE = re.compile(r"(?:\b(?:e\.g|i\.e|vs|etc|fig|eq|dr|mr|ms|prof|no|p|pp|ch|sec|al)\.|(?<=\d)\.)\s*$", re.IGNORECASE)

_NOT_COVERED_MARKERS = (
    "[not explicitly covered",
    "[not covered",
    "not explicitly covered in the provided textbook",
    "lacks sufficient textbook evidence",
)


def extract_citations_from_text(text: str, known_ids: Optional[Set[str]] = None) -> List[str]:
    """
    Extract unique citation IDs from a text fragment.
    - Always extracts standard chunk-ID shape (`xxxxxxxx_pN_cM`).
    - Extracts short IDs (e.g. `net_12`) when inside a citation group or present in known_ids.
    """
    if not text:
        return []
    found: List[str] = []
    seen: Set[str] = set()
    known_low = {k.lower() for k in (known_ids or set())}

    def _add(raw_id: str):
        low = raw_id.lower()
        if low not in seen:
            seen.add(low)
            found.append(raw_id)

    # First inspect explicit bracketed/parenthesized citation groups
    for grp in _CITATION_GROUP_RE.finditer(text):
        for m in _CHUNK_ID_PAT.finditer(grp.group(0)):
            tok = m.group(1)
            if "_p" in tok.lower() or tok.lower() in known_low or re.match(r"^[a-z]{2,8}_\d{1,3}$", tok.lower()):
                _add(tok)

    # Also catch inline `source_id=...` or bare `xxxxxxxx_pN_cM` outside brackets
    for m in re.finditer(r"(?:source_id\s*=\s*|chunk_id\s*=\s*)([a-zA-Z0-9_]+)", text, re.IGNORECASE):
        _add(m.group(1))
    for m in re.finditer(r"\b([a-f0-9]{8}_p\d+_c\d+(?:_[a-f0-9]{6,12})?)\b", text, re.IGNORECASE):
        _add(m.group(1))
    if known_low:
        for m in re.finditer(r"\b([a-zA-Z0-9_]{3,40})\b", text):
            if m.group(1).lower() in known_low:
                _add(m.group(1))

    return found


def strip_citations_for_nli(text: str) -> str:
    """Remove bracketed/parenthesized citation tokens & markdown emphasis for clean NLI hypothesis."""
    cleaned = _CITATION_GROUP_RE.sub("", text or "")
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\*([^*]+)\*", r"\1", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _split_sentences_conservative(text: str) -> List[str]:
    """
    Split paragraph into atomic sentences/claims while respecting abbreviations,
    decimals, inline code, and inline LaTeX ($...$).
    """
    if not text or not text.strip():
        return []
    parts: List[str] = []
    buf: List[str] = []
    in_code = False
    in_math = False
    n = len(text)
    i = 0

    while i < n:
        ch = text[i]
        if ch == "`":
            in_code = not in_code
            buf.append(ch)
            i += 1
            continue
        if ch == "$" and not in_code:
            # Handle $$ as toggle
            if i + 1 < n and text[i + 1] == "$":
                in_math = not in_math
                buf.append("$$")
                i += 2
                continue
            in_math = not in_math
            buf.append(ch)
            i += 1
            continue

        buf.append(ch)
        if not in_code and not in_math and ch in ".!;":
            next_ch = text[i + 1] if i + 1 < n else ""
            if next_ch == "" or next_ch.isspace():
                cur = "".join(buf)
                # Avoid splitting on abbreviations or decimal numbers
                if ch == "." and _ABBREV_END_RE.search(cur):
                    i += 1
                    continue
                if cur.strip():
                    parts.append(cur.strip())
                buf = []
        i += 1

    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _classify_claim_type(raw_text: str, section_name: str) -> str:
    low = raw_text.lower()
    sec_low = (section_name or "").lower()
    if any(m in low for m in _NOT_COVERED_MARKERS):
        return "non_factual"
    if "[analogy]" in low or "analogy" in sec_low:
        return "analogy"
    if "[derived example]" in low or "derived example" in low:
        return "derived_example"
    if raw_text.strip().endswith("?"):
        return "question"
    if raw_text.strip().startswith("$$") and raw_text.strip().endswith("$$"):
        return "math_formula"
    # Very short fragments (< 4 words and no digits/math) are non-verifiable labels
    stripped = strip_citations_for_nli(raw_text)
    if len(stripped.split()) < 4 and not re.search(r"[\d=+\-*/]", stripped):
        return "unparseable"
    return "factual"


def extract_claims(
    markdown_text: str,
    known_source_ids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """
    Deterministically extract structured claims from generated Markdown notes.
    Returns claims list, per-type counts, extraction coverage, and unparseable count.
    """
    if not markdown_text or not markdown_text.strip():
        return {
            "claims": [],
            "total_extracted_claims": 0,
            "verifiable_factual_claims": 0,
            "skipped_counts": {},
            "unparseable_count": 0,
            "extraction_coverage_pct": 0.0,
        }

    claims: List[Dict[str, Any]] = []
    skipped_counts: Dict[str, int] = {
        "headings": 0,
        "code_blocks": 0,
        "display_math": 0,
        "source_lines": 0,
        "analogies": 0,
        "derived_examples": 0,
        "questions": 0,
        "non_factual": 0,
        "unparseable": 0,
    }
    current_section = "Overview"
    lines = markdown_text.splitlines()
    char_cursor = 0
    in_code_fence = False
    in_display_math = False
    claim_seq = 0
    i = 0

    def _push_claim(raw_piece: str, line_offset: int, section: str, origin: str):
        nonlocal claim_seq
        piece = raw_piece.strip()
        if not piece:
            return
        # Skip pure source-reference lines inside body
        if _SOURCE_LINE_RE.match(piece) and "source pages" in section.lower():
            skipped_counts["source_lines"] += 1
            return
        if _SOURCE_LINE_RE.match(piece) and origin != "table":
            skipped_counts["source_lines"] += 1
            return

        c_type = _classify_claim_type(piece, section)
        if c_type == "analogy":
            skipped_counts["analogies"] += 1
        elif c_type == "derived_example":
            skipped_counts["derived_examples"] += 1
        elif c_type == "question":
            skipped_counts["questions"] += 1
        elif c_type == "non_factual":
            skipped_counts["non_factual"] += 1
        elif c_type == "unparseable":
            skipped_counts["unparseable"] += 1
            return

        claim_seq += 1
        cited = extract_citations_from_text(piece, known_ids=known_source_ids)
        clean_hyp = strip_citations_for_nli(piece)
        claims.append({
            "claim_id": f"clm_{claim_seq:03d}",
            "text": piece,
            "hypothesis_text": clean_hyp,
            "section_name": section,
            "origin": origin,
            "claim_type": c_type,
            "verifiable": c_type == "factual",
            "cited_source_ids": cited,
            "char_start": line_offset,
            "char_end": line_offset + len(raw_piece),
        })

    while i < len(lines):
        line = lines[i]
        line_start = char_cursor
        char_cursor += len(line) + 1
        stripped = line.strip()

        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            if in_code_fence:
                skipped_counts["code_blocks"] += 1
            i += 1
            continue
        if in_code_fence:
            i += 1
            continue

        if stripped == "$$":
            in_display_math = not in_display_math
            if in_display_math:
                skipped_counts["display_math"] += 1
            i += 1
            continue
        if in_display_math or (stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4):
            if not in_display_math:
                skipped_counts["display_math"] += 1
            i += 1
            continue

        if not stripped:
            i += 1
            continue

        hm = _HEADING_RE.match(line)
        if hm:
            current_section = hm.group(2).strip()
            skipped_counts["headings"] += 1
            i += 1
            continue

        # Skip standalone Sources section content
        if current_section.lower().startswith(("8. source", "source pages", "sources")):
            skipped_counts["source_lines"] += 1
            i += 1
            continue

        # Comparison / Markdown pipe tables
        if i + 1 < len(lines) and "|" in line and _TABLE_SEP_RE.match(lines[i + 1]):
            headers = [c.strip() for c in line.strip().strip("|").split("|")]
            char_cursor += len(lines[i + 1]) + 1
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                row_line = lines[i]
                row_offset = char_cursor
                char_cursor += len(row_line) + 1
                cells = [c.strip() for c in row_line.strip().strip("|").split("|")]
                criterion = cells[0] if cells else ""
                for col_idx in range(1, min(len(headers), len(cells))):
                    val = cells[col_idx]
                    if not val or val in ("-", "—"):
                        continue
                    sentence = f"{headers[col_idx]} ({criterion}): {val}"
                    _push_claim(sentence, row_offset, current_section, origin="table")
                i += 1
            continue

        bm = _BULLET_RE.match(line)
        if bm:
            body = bm.group(1).strip()
            # Split multi-sentence bullets conservatively
            for seg in _split_sentences_conservative(body):
                _push_claim(seg, line_start, current_section, origin="bullet")
            i += 1
            continue

        # Normal paragraph line
        for seg in _split_sentences_conservative(stripped):
            _push_claim(seg, line_start, current_section, origin="paragraph")
        i += 1

    factual_count = sum(1 for c in claims if c["verifiable"])
    total_considered = factual_count + skipped_counts["unparseable"]
    coverage_pct = (
        round((factual_count / total_considered) * 100.0, 1)
        if total_considered > 0
        else 100.0
    )

    return {
        "claims": claims,
        "total_extracted_claims": len(claims),
        "verifiable_factual_claims": factual_count,
        "skipped_counts": skipped_counts,
        "unparseable_count": skipped_counts["unparseable"],
        "extraction_coverage_pct": coverage_pct,
    }
