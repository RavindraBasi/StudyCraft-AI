"""
Structure-aware, token-aware academic text chunking service for StudyCraft AI
(Phase 2C).

Retains the original character-based sentence-aware strategy ('char_sentence')
for evaluation comparison and backward compatibility alongside the new default
'structure_token_aware' strategy.

Verified embedding model constraints (Xenova/all-MiniLM-L6-v2):
- ONNX hard positional limit: 512 tokens
- Runtime embedding window: 256 tokens (including [CLS] and [SEP])
- Special tokens overhead: 2 tokens
"""

import hashlib
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from app.core.config import (
    CHUNKING_MAX_TOKENS,
    CHUNKING_MIN_TOKENS,
    CHUNKING_OVERLAP_TOKENS,
    CHUNKING_STRATEGY,
    CHUNKING_TARGET_TOKENS,
    CHUNKING_VERSION,
    EMBEDDING_MAX_SEQ_LENGTH,
)
from app.services.vector_service import (
    SPECIAL_TOKENS_COUNT,
    count_embedding_tokens,
    get_counting_tokenizer,
)

# Common abbreviations to prevent premature sentence splitting
ABBREVIATIONS = {
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "vs", "etc", "fig",
    "e.g", "i.e", "al", "approx", "dept", "vol", "no", "gen", "rep", "sen",
}

_BULLET_RE = re.compile(r"^\s*(?:[-*•◦▪▸–—])\s+")
_NUMBERED_LIST_RE = re.compile(r"^\s*(?:\d+[.)]|\([a-zA-Z0-9]+\)|[a-zA-Z]\))\s+")
_CODE_LINE_RE = re.compile(
    r"^\s*(?:def |class |import |from |return |for |while |if |elif |else:|try:|except|finally:|"
    r"SELECT |INSERT |UPDATE |DELETE |CREATE |public |private |protected |function |const |let |var |"
    r"int |float |double |void |#include|//|/\*|\*/|\{|\}|print\(|console\.log)"
)
_TABLE_GAP_RE = re.compile(r"\S {3,}\S")
_MATH_CHARS_RE = re.compile(r"[=∑∫∏≤≥≠≈≡√±×÷→←↔⇒⇔∈∉⊂⊃∪∩∀∃∂∆∇∞πλμσθΩαβγδε]")
_CAPTION_RE = re.compile(r"^\s*(?:figure|fig\.|table)\b\s*\d*", re.IGNORECASE)
_ALGO_RE = re.compile(r"^\s*(?:algorithm\b\s*\d*|procedure\b|pseudocode\b|step\s+\d+:)", re.IGNORECASE)
_DEFINITION_RE = re.compile(r"\b(?:is defined as|refers to|definition\s*:|denotes the|means that)\b", re.IGNORECASE)
_EXAMPLE_RE = re.compile(r"^\s*(?:example\b\s*\d*|for example|e\.g\.,|consider the following)", re.IGNORECASE)
_EXPLANATION_RE = re.compile(r"\b(?:because|therefore|this works by|in other words|as a result|works as follows)\b", re.IGNORECASE)
_HEADING_LINE_RE = re.compile(
    r"^(?:CHAPTER|Chapter|UNIT|Unit|PART|Part|APPENDIX|Appendix)\s+(?:\d+|[IVXLCDM]+|[A-Z])\b"
    r"|^\d+(?:\.\d+){1,3}\.?\s+[A-Z]"
)


def clean_extracted_text(text: str) -> str:
    """Normalizes extracted PDF text while preserving paragraph and punctuation boundaries."""
    if not text:
        return ""
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text_into_sentences(text: str) -> List[str]:
    """Splits text into cohesive sentences while protecting abbreviations and decimals."""
    cleaned = clean_extracted_text(text)
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    all_sentences: List[str] = []

    for para in paragraphs:
        raw_splits = re.split(r"([.!?]+\s+)", para)
        reconstructed: List[str] = []
        temp_sentence = ""

        for i in range(0, len(raw_splits), 2):
            part = raw_splits[i]
            delim = raw_splits[i + 1] if i + 1 < len(raw_splits) else ""
            candidate = temp_sentence + part + delim

            words = candidate.strip().split()
            last_word = words[-1].lower().rstrip(".!?") if words else ""
            is_abbrev = last_word in ABBREVIATIONS
            is_single_letter = len(last_word) == 1 and last_word.isalpha()

            if (is_abbrev or is_single_letter) and delim:
                temp_sentence = candidate
            else:
                if candidate.strip():
                    reconstructed.append(candidate.strip())
                temp_sentence = ""

        if temp_sentence.strip():
            reconstructed.append(temp_sentence.strip())

        all_sentences.extend(reconstructed)

    return all_sentences


def _subdivide_oversized_sentence(sentence: str, max_chars: int) -> List[str]:
    """Legacy character-based fallback splitter for oversized sentences."""
    if len(sentence) <= max_chars:
        return [sentence]

    clause_splits = re.split(r"([;,]\s+)", sentence)
    if len(clause_splits) > 1:
        sub_chunks = []
        current = ""
        for i in range(0, len(clause_splits), 2):
            part = clause_splits[i]
            delim = clause_splits[i + 1] if i + 1 < len(clause_splits) else ""
            segment = part + delim
            if len(current) + len(segment) > max_chars and current:
                sub_chunks.append(current.strip())
                current = segment
            else:
                current += segment
        if current.strip():
            sub_chunks.append(current.strip())
        if all(len(sc) <= max_chars for sc in sub_chunks):
            return sub_chunks

    words = sentence.split()
    sub_chunks = []
    current_words = []
    current_len = 0
    for word in words:
        if current_len + len(word) + 1 > max_chars and current_words:
            sub_chunks.append(" ".join(current_words))
            current_words = [word]
            current_len = len(word)
        else:
            current_words.append(word)
            current_len += len(word) + 1
    if current_words:
        sub_chunks.append(" ".join(current_words))
    return sub_chunks


def _split_by_token_budget(text: str, max_content_tokens: int) -> List[str]:
    """
    Deterministic token-aware fallback splitter guaranteeing every returned slice
    satisfies count_embedding_tokens(slice, include_special_tokens=False) <= max_content_tokens
    and always makes forward progress (no infinite loops).
    """
    stripped = text.strip()
    if not stripped:
        return []
    safe_budget = max(8, int(max_content_tokens))
    if count_embedding_tokens(stripped, include_special_tokens=False) <= safe_budget:
        return [stripped]

    # Prefer splitting on words first when possible
    words = stripped.split()
    if len(words) > 1:
        pieces: List[str] = []
        cur_words: List[str] = []
        for word in words:
            candidate = " ".join(cur_words + [word]) if cur_words else word
            if count_embedding_tokens(candidate, include_special_tokens=False) <= safe_budget:
                cur_words.append(word)
            else:
                if cur_words:
                    pieces.append(" ".join(cur_words))
                    cur_words = []
                # If a single word/identifier itself exceeds safe_budget, fall back to token slices
                if count_embedding_tokens(word, include_special_tokens=False) > safe_budget:
                    pieces.extend(_split_single_word_by_tokens(word, safe_budget))
                else:
                    cur_words = [word]
        if cur_words:
            pieces.append(" ".join(cur_words))
        return [p for p in pieces if p.strip()]

    return _split_single_word_by_tokens(stripped, safe_budget)


def _split_single_word_by_tokens(word: str, max_content_tokens: int) -> List[str]:
    """Character-binary-search fallback for single massive identifiers/strings."""
    pieces: List[str] = []
    start = 0
    n = len(word)
    while start < n:
        lo, hi = start + 1, n
        best = start + 1
        while lo <= hi:
            mid = (lo + hi) // 2
            seg = word[start:mid]
            if count_embedding_tokens(seg, include_special_tokens=False) <= max_content_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        # Guarantee progress even on unusual multibyte glyphs
        if best <= start:
            best = start + 1
        piece = word[start:best].strip()
        if piece:
            pieces.append(piece)
        start = best
    return pieces


def _make_deterministic_chunk_id(
    doc_id: str,
    page_start: int,
    page_end: int,
    chunk_index: int,
    strategy: str,
    version: str,
    config_tag: str,
    text: str,
) -> str:
    """Stable, collision-resistant chunk identifier derived from identity, config & content."""
    prefix = doc_id[:8] if len(doc_id) >= 8 else doc_id
    payload = f"{doc_id}|{version}|{strategy}|{config_tag}|{chunk_index}|{page_start}-{page_end}|{text}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_p{page_start}_c{chunk_index}_{digest}"


def _is_code_line(line: str) -> bool:
    if line.startswith(("    ", "\t")) and not _BULLET_RE.match(line):
        return True
    return bool(_CODE_LINE_RE.match(line))


def _is_table_line(line: str) -> bool:
    if "|" in line or "\t" in line:
        return True
    stripped = line.strip()
    if stripped.endswith((".", "!", "?")):
        return False
    return len(_TABLE_GAP_RE.findall(line)) >= 2


def _is_list_line(line: str) -> bool:
    return bool(_BULLET_RE.match(line) or _NUMBERED_LIST_RE.match(line))


def _is_equation_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    hits = len(_MATH_CHARS_RE.findall(stripped))
    return hits >= 2 or (hits == 1 and len(stripped) <= 70 and not stripped.endswith("."))


def _classify_block_kind(block_text: str) -> str:
    lines = [ln for ln in block_text.split("\n") if ln.strip()]
    if not lines:
        return "general"
    first = lines[0].strip()
    if _CAPTION_RE.match(first):
        return "figure_caption"
    if _ALGO_RE.match(first):
        return "algorithm"
    code_lines = sum(1 for ln in lines if _is_code_line(ln))
    if code_lines >= max(1, len(lines) // 2 + (len(lines) % 2)):
        return "code"
    table_lines = sum(1 for ln in lines if _is_table_line(ln))
    if table_lines >= max(2, len(lines) // 2):
        return "table"
    list_lines = sum(1 for ln in lines if _is_list_line(ln))
    if list_lines >= max(1, len(lines) // 2 + (len(lines) % 2)) and list_lines > 0:
        return "list"
    eq_lines = sum(1 for ln in lines if _is_equation_line(ln))
    if eq_lines >= max(1, len(lines) // 2 + (len(lines) % 2)):
        return "equation"
    if _EXAMPLE_RE.search(block_text):
        return "example"
    if _DEFINITION_RE.search(block_text):
        return "definition"
    if _EXPLANATION_RE.search(block_text):
        return "explanation"
    return "general"


def classify_chunk_content(text: str) -> str:
    """
    Lightweight deterministic academic content classifier.
    Uses conservative heuristics and never discards content.
    """
    if not text or not text.strip():
        return "general"
    blocks = [b.strip() for b in re.split(r"\n{2,}", text.strip()) if b.strip()]
    if not blocks:
        return "general"
    kinds: List[str] = [_classify_block_kind(b) for b in blocks]
    non_general = [k for k in kinds if k != "general"]
    if not non_general:
        return "general"
    unique = set(non_general)
    if len(unique) == 1:
        return next(iter(unique))
    # Prefer the more specific pedagogical label when paired with prose
    for priority in ("code", "table", "algorithm", "definition", "example", "equation", "figure_caption", "list"):
        if priority in unique and len(unique) == 2 and "explanation" in unique:
            return priority
    return "mixed"


def _segment_page_into_blocks(text: str) -> List[Dict[str, Any]]:
    """
    Segment a single page into cohesive atomic blocks (code blocks, tables, lists,
    captions, equations, paragraphs) without losing content or line structure.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: List[Dict[str, Any]] = []
    cur_lines: List[str] = []
    cur_kind: Optional[str] = None

    def _flush() -> None:
        nonlocal cur_lines, cur_kind
        joined = "\n".join(cur_lines).strip()
        if joined:
            blocks.append({
                "text": joined,
                "kind": cur_kind or _classify_block_kind(joined),
            })
        cur_lines = []
        cur_kind = None

    for line in lines:
        if not line.strip():
            _flush()
            continue

        stripped = line.strip()
        if _HEADING_LINE_RE.match(stripped):
            _flush()
            blocks.append({"text": stripped, "kind": "heading"})
            continue

        if _is_code_line(line):
            line_kind = "code"
        elif _is_table_line(line):
            line_kind = "table"
        elif _is_list_line(line):
            line_kind = "list"
        elif _CAPTION_RE.match(stripped):
            line_kind = "figure_caption"
        elif _is_equation_line(line):
            line_kind = "equation"
        else:
            line_kind = "prose"

        if cur_kind is None:
            cur_kind = line_kind
            cur_lines.append(line)
        elif cur_kind == line_kind or (cur_kind == "list" and line_kind == "list"):
            cur_lines.append(line)
        else:
            _flush()
            cur_kind = line_kind
            cur_lines.append(line)

    _flush()
    return blocks


def _split_block_into_atoms(block: Dict[str, Any], max_content_tokens: int) -> List[Dict[str, Any]]:
    """
    If a block fits within max_content_tokens, keep it intact!
    Otherwise split by lines (code/table/list) or sentences, then token fallback.
    """
    text = block["text"].strip()
    kind = block["kind"]
    if not text:
        return []
    if count_embedding_tokens(text, include_special_tokens=False) <= max_content_tokens:
        return [{"text": text, "kind": kind}]

    atoms: List[Dict[str, Any]] = []
    if kind in ("code", "table", "list", "equation"):
        sub_units = [ln for ln in text.split("\n") if ln.strip()]
    else:
        sub_units = split_text_into_sentences(text)
        if not sub_units:
            sub_units = [ln.strip() for ln in text.split("\n") if ln.strip()]

    for unit in sub_units:
        if count_embedding_tokens(unit, include_special_tokens=False) <= max_content_tokens:
            atoms.append({"text": unit, "kind": kind})
        else:
            for slice_text in _split_by_token_budget(unit, max_content_tokens):
                atoms.append({"text": slice_text, "kind": kind})
    return atoms


def _chunk_char_sentence_legacy(
    pages_data: List[Dict[str, Any]],
    document_name: str,
    doc_id: str,
    target_chunk_size: int = 500,
    chunk_overlap: int = 60,
    document_title: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Original Phase 1/2B character-based sentence-aware chunker (retained for baseline/compat)."""
    chunks: List[Dict[str, Any]] = []
    global_chunk_index = 0
    clean_doc_prefix = doc_id[:8] if len(doc_id) >= 8 else doc_id

    for page in pages_data:
        page_number = page.get("page_number") or page.get("page") or 1
        text_content = page.get("text_content") or page.get("text") or ""
        if not text_content or page.get("is_empty"):
            continue

        raw_sentences = split_text_into_sentences(text_content)
        if not raw_sentences:
            continue

        sentences: List[str] = []
        for s in raw_sentences:
            if len(s) > target_chunk_size:
                sentences.extend(_subdivide_oversized_sentence(s, target_chunk_size))
            else:
                sentences.append(s)

        current_chunk_sentences: List[str] = []
        current_chunk_len = 0

        for sentence in sentences:
            sentence_len = len(sentence)
            if current_chunk_len + sentence_len > target_chunk_size and current_chunk_sentences:
                chunk_text = " ".join(current_chunk_sentences).strip()
                chunk_id = f"{clean_doc_prefix}_p{page_number}_c{global_chunk_index}"
                tok_count = count_embedding_tokens(chunk_text, include_special_tokens=True)
                chunks.append({
                    "chunk_id": chunk_id,
                    "document_name": document_name,
                    "document_title": document_title,
                    "page_number": page_number,
                    "page_start": page_number,
                    "page_end": page_number,
                    "source_pages": [page_number],
                    "printed_page_labels": [page["printed_page_label"]] if page.get("printed_page_label") else [],
                    "chunk_index": global_chunk_index,
                    "text": chunk_text,
                    "char_count": len(chunk_text),
                    "word_count": len(chunk_text.split()),
                    "token_count": tok_count,
                    "overlap_tokens": 0,
                    "chapter_title": page.get("chapter_title"),
                    "section_title": page.get("section_title"),
                    "content_type": classify_chunk_content(chunk_text),
                    "chunking_strategy": "char_sentence",
                    "chunking_version": "legacy-v1",
                })
                global_chunk_index += 1

                overlap_len = 0
                overlap_sentences: List[str] = []
                for prev_sentence in reversed(current_chunk_sentences):
                    if overlap_len + len(prev_sentence) <= chunk_overlap:
                        overlap_sentences.insert(0, prev_sentence)
                        overlap_len += len(prev_sentence) + 1
                    else:
                        break
                current_chunk_sentences = overlap_sentences + [sentence]
                current_chunk_len = sum(len(s) + 1 for s in current_chunk_sentences)
            else:
                current_chunk_sentences.append(sentence)
                current_chunk_len += sentence_len + 1

        if current_chunk_sentences:
            chunk_text = " ".join(current_chunk_sentences).strip()
            chunk_id = f"{clean_doc_prefix}_p{page_number}_c{global_chunk_index}"
            tok_count = count_embedding_tokens(chunk_text, include_special_tokens=True)
            chunks.append({
                "chunk_id": chunk_id,
                "document_name": document_name,
                "document_title": document_title,
                "page_number": page_number,
                "page_start": page_number,
                "page_end": page_number,
                "source_pages": [page_number],
                "printed_page_labels": [page["printed_page_label"]] if page.get("printed_page_label") else [],
                "chunk_index": global_chunk_index,
                "text": chunk_text,
                "char_count": len(chunk_text),
                "word_count": len(chunk_text.split()),
                "token_count": tok_count,
                "overlap_tokens": 0,
                "chapter_title": page.get("chapter_title"),
                "section_title": page.get("section_title"),
                "content_type": classify_chunk_content(chunk_text),
                "chunking_strategy": "char_sentence",
                "chunking_version": "legacy-v1",
            })
            global_chunk_index += 1

    return chunks


def _group_pages_by_structure(pages_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Group consecutive pages that share the same logical (chapter_title, section_title).
    When no structure headings are present (both None), keep pages separate so page
    boundaries remain strict and traceable.
    """
    groups: List[Dict[str, Any]] = []
    for page in pages_data:
        pnum = int(page.get("page_number") or page.get("page") or 1)
        text = (page.get("text_content") or page.get("text") or "").strip()
        if not text or page.get("is_empty"):
            continue
        chap = page.get("chapter_title") or None
        sec = page.get("section_title") or None
        has_structure = bool(chap or sec)
        printed = page.get("printed_page_label") or None

        if (
            groups
            and has_structure
            and groups[-1]["chapter_title"] == chap
            and groups[-1]["section_title"] == sec
        ):
            groups[-1]["pages"].append({"page_number": pnum, "printed_page_label": printed, "text": text})
        else:
            groups.append({
                "chapter_title": chap,
                "section_title": sec,
                "pages": [{"page_number": pnum, "printed_page_label": printed, "text": text}],
            })
    return groups


def _join_atoms(atoms: List[Dict[str, Any]]) -> str:
    """Join block/sentence atoms with clean separators preserving code/list formatting."""
    if not atoms:
        return ""
    parts: List[str] = [atoms[0]["text"]]
    for prev, cur in zip(atoms, atoms[1:]):
        if prev["kind"] in ("code", "table", "list", "equation") and cur["kind"] == prev["kind"]:
            parts.append("\n" + cur["text"])
        else:
            parts.append("\n\n" + cur["text"])
    return "".join(parts).strip()


def _chunk_structure_token_aware(
    pages_data: List[Dict[str, Any]],
    document_name: str,
    doc_id: str,
    target_tokens: int = CHUNKING_TARGET_TOKENS,
    max_tokens: int = CHUNKING_MAX_TOKENS,
    min_tokens: int = CHUNKING_MIN_TOKENS,
    overlap_tokens: int = CHUNKING_OVERLAP_TOKENS,
    max_seq_length: int = EMBEDDING_MAX_SEQ_LENGTH,
    document_title: Optional[str] = None,
    version: str = CHUNKING_VERSION,
) -> List[Dict[str, Any]]:
    """
    Structure-aware, token-aware academic chunker.
    Respects chapter/section boundaries, keeps definitions/code/tables/lists/captions
    cohesive, enforces exact MiniLM token limits (including special tokens), and
    applies bounded within-section overlap.
    """
    effective_max_seq = min(int(max_seq_length), 512)
    safe_max_total = max(32, min(int(max_tokens), effective_max_seq))
    max_content_tokens = max(16, safe_max_total - SPECIAL_TOKENS_COUNT)
    safe_target_content = max(16, min(int(target_tokens), max_content_tokens))
    safe_overlap_content = max(0, min(int(overlap_tokens), max_content_tokens // 3))
    safe_min_content = max(1, min(int(min_tokens), safe_target_content))

    config_tag = f"t{safe_target_content}_m{safe_max_total}_o{safe_overlap_content}"
    groups = _group_pages_by_structure(pages_data)

    chunks: List[Dict[str, Any]] = []
    global_idx = 0

    for group in groups:
        chap = group["chapter_title"]
        sec = group["section_title"]

        # Build flat stream of atoms tagged with exact source page provenance
        stream: List[Dict[str, Any]] = []
        for p in group["pages"]:
            pnum = p["page_number"]
            printed = p["printed_page_label"]
            for block in _segment_page_into_blocks(p["text"]):
                for atom in _split_block_into_atoms(block, max_content_tokens):
                    stream.append({
                        "text": atom["text"],
                        "kind": atom["kind"],
                        "page_number": pnum,
                        "printed_page_label": printed,
                    })

        if not stream:
            continue

        cur_atoms: List[Dict[str, Any]] = []
        cur_overlap_tokens = 0
        has_new_atom = False

        def _emit_chunk(atoms_to_emit: List[Dict[str, Any]], ov_tokens: int) -> None:
            nonlocal global_idx
            text = _join_atoms(atoms_to_emit)
            if not text:
                return
            # Final hard safety check: never emit a chunk over safe_max_total (incl. special tokens)
            tok_total = count_embedding_tokens(text, include_special_tokens=True)
            if tok_total > safe_max_total:
                for sub_text in _split_by_token_budget(text, max_content_tokens):
                    _emit_single_text(sub_text, atoms_to_emit, 0)
                return
            _emit_single_text(text, atoms_to_emit, ov_tokens)

        def _emit_single_text(text: str, atoms_ref: List[Dict[str, Any]], ov_tokens: int) -> None:
            nonlocal global_idx
            clean_t = text.strip()
            if not clean_t:
                return
            src_pages = sorted({a["page_number"] for a in atoms_ref})
            printed_labels: List[str] = []
            seen_lbl: Set[str] = set()
            for a in atoms_ref:
                lbl = a.get("printed_page_label")
                if lbl and lbl not in seen_lbl:
                    seen_lbl.add(lbl)
                    printed_labels.append(lbl)
            p_start = src_pages[0]
            p_end = src_pages[-1]
            tok_count = count_embedding_tokens(clean_t, include_special_tokens=True)
            chunk_id = _make_deterministic_chunk_id(
                doc_id=doc_id,
                page_start=p_start,
                page_end=p_end,
                chunk_index=global_idx,
                strategy="structure_token_aware",
                version=version,
                config_tag=config_tag,
                text=clean_t,
            )
            chunks.append({
                "chunk_id": chunk_id,
                "document_name": document_name,
                "document_title": document_title,
                "page_number": p_start,
                "page_start": p_start,
                "page_end": p_end,
                "source_pages": src_pages,
                "printed_page_labels": printed_labels,
                "chunk_index": global_idx,
                "text": clean_t,
                "char_count": len(clean_t),
                "word_count": len(clean_t.split()),
                "token_count": tok_count,
                "overlap_tokens": int(ov_tokens),
                "chapter_title": chap,
                "section_title": sec,
                "content_type": classify_chunk_content(clean_t),
                "chunking_strategy": "structure_token_aware",
                "chunking_version": version,
            })
            global_idx += 1

        for atom in stream:
            if not cur_atoms:
                cur_atoms = [atom]
                cur_overlap_tokens = 0
                has_new_atom = True
                continue

            # Keep explicit headings attached to their following content when they fit
            prev_is_heading = len(cur_atoms) == 1 and cur_atoms[0]["kind"] == "heading"
            candidate_text = _join_atoms(cur_atoms + [atom])
            cand_content_tokens = count_embedding_tokens(candidate_text, include_special_tokens=False)

            cur_text = _join_atoms(cur_atoms)
            cur_content_tokens = count_embedding_tokens(cur_text, include_special_tokens=False)

            fits_target = cand_content_tokens <= safe_target_content
            fits_max = cand_content_tokens <= max_content_tokens

            if fits_target or (prev_is_heading and fits_max) or (cur_content_tokens < safe_min_content and fits_max):
                cur_atoms.append(atom)
                has_new_atom = True
                continue

            # Emit current chunk only if it has fresh non-overlap content
            if has_new_atom:
                _emit_chunk(cur_atoms, cur_overlap_tokens)

            # Build bounded complete-atom overlap strictly inside this section group
            overlap_atoms: List[Dict[str, Any]] = []
            if safe_overlap_content > 0:
                acc_ov = 0
                for prev_atom in reversed(cur_atoms):
                    if prev_atom["kind"] == "heading":
                        continue
                    atom_tok = count_embedding_tokens(prev_atom["text"], include_special_tokens=False)
                    if atom_tok == 0 or acc_ov + atom_tok > safe_overlap_content:
                        break
                    overlap_atoms.insert(0, prev_atom)
                    acc_ov += atom_tok

                # Ensure overlap + new atom actually fits within max_content_tokens
                while overlap_atoms:
                    test_text = _join_atoms(overlap_atoms + [atom])
                    if count_embedding_tokens(test_text, include_special_tokens=False) <= max_content_tokens:
                        break
                    overlap_atoms.pop(0)

            actual_ov = (
                count_embedding_tokens(_join_atoms(overlap_atoms), include_special_tokens=False)
                if overlap_atoms
                else 0
            )
            cur_atoms = overlap_atoms + [atom]
            cur_overlap_tokens = actual_ov
            has_new_atom = True

        # Flush final chunk only if it contains non-overlap content
        if cur_atoms and has_new_atom:
            _emit_chunk(cur_atoms, cur_overlap_tokens)

    return chunks


def chunk_document_pages(
    pages_data: List[Dict[str, Any]],
    document_name: str,
    doc_id: str,
    target_chunk_size: int = 500,
    chunk_overlap: int = 60,
    strategy: str = CHUNKING_STRATEGY,
    target_tokens: int = CHUNKING_TARGET_TOKENS,
    max_tokens: int = CHUNKING_MAX_TOKENS,
    min_tokens: int = CHUNKING_MIN_TOKENS,
    overlap_tokens: int = CHUNKING_OVERLAP_TOKENS,
    document_title: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Segment extracted textbook pages into chunks using either the default
    'structure_token_aware' strategy (Phase 2C) or the legacy 'char_sentence'
    character-based baseline strategy.
    """
    if strategy == "char_sentence":
        return _chunk_char_sentence_legacy(
            pages_data=pages_data,
            document_name=document_name,
            doc_id=doc_id,
            target_chunk_size=target_chunk_size,
            chunk_overlap=chunk_overlap,
            document_title=document_title,
        )

    return _chunk_structure_token_aware(
        pages_data=pages_data,
        document_name=document_name,
        doc_id=doc_id,
        target_tokens=target_tokens,
        max_tokens=max_tokens,
        min_tokens=min_tokens,
        overlap_tokens=overlap_tokens,
        max_seq_length=EMBEDDING_MAX_SEQ_LENGTH,
        document_title=document_title,
    )
