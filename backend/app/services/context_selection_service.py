"""
Context Selection, Deduplication, MMR Diversity & Token Budgeting Service (Phase 3C).

Runs AFTER retrieval and cross-encoder reranking and BEFORE Gemini prompt construction.

Key guarantees:
- Original stored chunks are NEVER mutated or summarised.
- Duplicate chunk IDs and high-overlap near-duplicates are removed conservatively so
  distinct academic concepts sharing terminology are preserved.
- Maximal Marginal Relevance (MMR) normalizes relevance scores to [0, 1] before
  combining with [0, 1] inter-passage similarity — never mixes raw logits directly
  with cosine similarities.
- Context token budgeting clearly labels its Gemini-oriented estimate as
  `estimated_chars_div_4` (distinct from MiniLM embedding tokens and cross-encoder tokens).
- Complete academic blocks (equations, code, definitions) are kept whole — never sliced
  mid-block.
"""

import math
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Conservative Gemini input estimation (chars / 4.0) — explicitly NOT an exact tokenizer.
ESTIMATED_CHARS_PER_TOKEN = 4.0
DEFAULT_SYSTEM_RESERVE_TOKENS = 280
DEFAULT_PROMPT_OVERHEAD_TOKENS = 160
DEFAULT_OUTPUT_RESERVE_TOKENS = 1200

_WORD_RE = re.compile(r"[a-z0-9_]+")


def estimate_context_tokens(text: str) -> int:
    """Conservative Gemini-oriented token estimate using ceil(len(text) / 4)."""
    if not text:
        return 0
    return int(math.ceil(len(text) / ESTIMATED_CHARS_PER_TOKEN))


def _tokenize_for_overlap(text: str) -> set:
    return set(_WORD_RE.findall((text or "").lower()))


def _jaccard_similarity(a: str, b: str) -> float:
    sa = _tokenize_for_overlap(a)
    sb = _tokenize_for_overlap(b)
    if not sa or not sb:
        return 0.0
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


def _cosine_similarity_vecs(v1: Sequence[float], v2: Sequence[float]) -> float:
    a = np.asarray(v1, dtype=np.float32)
    b = np.asarray(v2, dtype=np.float32)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    raw = float(np.dot(a, b) / (na * nb))
    # Clamp cosine similarity into [0, 1] for MMR penalty
    return max(0.0, min(1.0, raw))


def _passage_similarity(
    c1: Dict[str, Any],
    c2: Dict[str, Any],
    vectors_by_id: Optional[Dict[str, Sequence[float]]] = None,
) -> float:
    id1 = str(c1.get("chunk_id") or "")
    id2 = str(c2.get("chunk_id") or "")
    if vectors_by_id and id1 in vectors_by_id and id2 in vectors_by_id:
        return _cosine_similarity_vecs(vectors_by_id[id1], vectors_by_id[id2])
    return _jaccard_similarity(str(c1.get("text") or ""), str(c2.get("text") or ""))


def _extract_primary_relevance(candidates: List[Dict[str, Any]]) -> List[float]:
    """
    Pick one consistent relevance scale across candidates and min-max normalize to [0, 1].
    Priority: reranker_score -> rrf_score -> dense_similarity -> sparse_score -> rank inverse.
    """
    if not candidates:
        return []
    if all(c.get("reranker_score") is not None for c in candidates):
        raw = [float(c["reranker_score"]) for c in candidates]
    elif all(c.get("rrf_score") is not None for c in candidates):
        raw = [float(c["rrf_score"]) for c in candidates]
    elif all(c.get("dense_similarity") is not None for c in candidates):
        raw = [float(c["dense_similarity"]) for c in candidates]
    elif all(c.get("sparse_score") is not None for c in candidates):
        raw = [float(c["sparse_score"]) for c in candidates]
    else:
        n = len(candidates)
        raw = [float(n - i) for i in range(n)]

    lo = min(raw)
    hi = max(raw)
    if hi - lo <= 1e-12:
        return [1.0 for _ in raw]
    return [(v - lo) / (hi - lo) for v in raw]


def _format_chunk_context_block(chunk: Dict[str, Any]) -> str:
    """Estimate formatted excerpt block size matching notes_service prompt formatting."""
    return (
        f"--- [EXCERPT | Document: {chunk.get('document_name', '')} | "
        f"Page: {chunk.get('page_number', 1)} | "
        f"Relevance: {chunk.get('relevance_percentage', '')}] ---\n"
        f"{chunk.get('text', '')}\n"
    )


def _compute_avg_pairwise_similarity(
    chunks: List[Dict[str, Any]],
    vectors_by_id: Optional[Dict[str, Sequence[float]]] = None,
) -> float:
    n = len(chunks)
    if n < 2:
        return 0.0
    total = 0.0
    pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += _passage_similarity(chunks[i], chunks[j], vectors_by_id)
            pairs += 1
    return round(total / pairs, 4) if pairs > 0 else 0.0


def _contains_protected_block(text: str) -> bool:
    """Detect code, formulas, or definitions so budgets keep them intact."""
    if not text:
        return False
    lower = text.lower()
    if any(tok in lower for tok in ("def ", "class ", "while (", "return ", "for (", "```")):
        return True
    if any(sym in text for sym in ("=", "∑", "∫", "λ", "σ", "α", "β", "√", "≤", "≥")):
        return True
    return False


def select_context_chunks(
    candidates: List[Dict[str, Any]],
    query: str = "",
    max_chunks: Optional[int] = None,
    enable_dedup: bool = True,
    near_dup_threshold: float = 0.85,
    enable_mmr: bool = False,
    mmr_lambda: float = 0.7,
    context_token_budget: Optional[int] = None,
    system_reserve_tokens: int = DEFAULT_SYSTEM_RESERVE_TOKENS,
    prompt_overhead_tokens: int = DEFAULT_PROMPT_OVERHEAD_TOKENS,
    vectors_by_id: Optional[Dict[str, Sequence[float]]] = None,
) -> Dict[str, Any]:
    """
    Select an optimal, non-redundant, source-traceable set of context chunks.

    Returns dict with:
      selected_chunks, excluded_chunks, duplicate_removed_count, selected_count,
      excluded_count, estimated_context_tokens, token_count_method,
      context_budget_tokens, available_context_tokens, budget_violated,
      mmr_applied, mmr_lambda, avg_pairwise_similarity, selection_duration_ms.
    """
    t0 = time.perf_counter()
    if not candidates:
        return {
            "selected_chunks": [],
            "excluded_chunks": [],
            "duplicate_removed_count": 0,
            "selected_count": 0,
            "excluded_count": 0,
            "estimated_context_tokens": 0,
            "token_count_method": "estimated_chars_div_4",
            "context_budget_tokens": context_token_budget,
            "available_context_tokens": context_token_budget,
            "budget_violated": False,
            "mmr_applied": False,
            "mmr_lambda": float(mmr_lambda) if enable_mmr else None,
            "avg_pairwise_similarity": 0.0,
            "selection_duration_ms": 0.0,
        }

    eff_limit = len(candidates) if max_chunks is None else max(1, int(max_chunks))
    eff_lambda = max(0.0, min(1.0, float(mmr_lambda)))
    eff_dup_thresh = max(0.5, min(1.0, float(near_dup_threshold)))

    excluded: List[Dict[str, Any]] = []
    deduped: List[Dict[str, Any]] = []
    seen_ids = set()
    dup_removed = 0

    # Stage 1: Exact ID dedup + conservative near-duplicate lexical removal
    for c in candidates:
        cid = str(c.get("chunk_id") or "")
        txt = str(c.get("text") or "").strip()
        if not txt:
            excl = dict(c)
            excl["exclusion_reason"] = "empty_text"
            excluded.append(excl)
            continue

        if cid and cid in seen_ids:
            dup_removed += 1
            excl = dict(c)
            excl["exclusion_reason"] = "duplicate_chunk_id"
            excluded.append(excl)
            continue

        if enable_dedup and deduped:
            max_lex_sim = max(
                _jaccard_similarity(txt, str(prev.get("text") or ""))
                for prev in deduped
            )
            if max_lex_sim >= eff_dup_thresh:
                dup_removed += 1
                excl = dict(c)
                excl["exclusion_reason"] = "near_duplicate_text"
                excl["overlap_similarity"] = round(max_lex_sim, 4)
                excluded.append(excl)
                continue

        if cid:
            seen_ids.add(cid)
        deduped.append(dict(c))

    # Stage 2: Optional MMR Diversity Re-ordering (normalized relevance vs similarity)
    ordered = deduped
    mmr_applied = False
    if enable_mmr and len(deduped) > 1:
        norm_rels = _extract_primary_relevance(deduped)
        remaining_indices = list(range(len(deduped)))
        selected_indices: List[int] = []

        # Pick highest normalized relevance candidate first (deterministic tie-break: earlier index)
        first_idx = max(remaining_indices, key=lambda i: (norm_rels[i], -i))
        selected_indices.append(first_idx)
        remaining_indices.remove(first_idx)

        target_pool = min(len(deduped), eff_limit)
        while remaining_indices and len(selected_indices) < target_pool:
            best_idx = None
            best_mmr = -1e9
            for idx in remaining_indices:
                rel_score = norm_rels[idx]
                max_sim = max(
                    _passage_similarity(deduped[idx], deduped[s_idx], vectors_by_id)
                    for s_idx in selected_indices
                )
                mmr_score = (eff_lambda * rel_score) - ((1.0 - eff_lambda) * max_sim)
                if mmr_score > best_mmr + 1e-12:
                    best_mmr = mmr_score
                    best_idx = idx
            if best_idx is None:
                break
            deduped[best_idx]["mmr_score"] = round(float(best_mmr), 4)
            selected_indices.append(best_idx)
            remaining_indices.remove(best_idx)

        deduped[first_idx]["mmr_score"] = round(float(eff_lambda * norm_rels[first_idx]), 4)
        ordered = [deduped[i] for i in selected_indices] + [deduped[i] for i in remaining_indices]
        mmr_applied = True

    # Stage 3: Context Token Budgeting (whole blocks only, never slice equations/code)
    available_tokens: Optional[int] = None
    if context_token_budget is not None:
        query_tok = estimate_context_tokens(query)
        available_tokens = max(
            0,
            int(context_token_budget) - max(0, int(system_reserve_tokens)) - max(0, int(prompt_overhead_tokens)) - query_tok,
        )

    selected: List[Dict[str, Any]] = []
    used_tokens = 0
    for c in ordered:
        if len(selected) >= eff_limit:
            excl = dict(c)
            excl["exclusion_reason"] = "max_chunks_limit"
            excluded.append(excl)
            continue

        block_tokens = estimate_context_tokens(_format_chunk_context_block(c))
        if available_tokens is not None and used_tokens + block_tokens > available_tokens:
            excl = dict(c)
            excl["exclusion_reason"] = "context_token_budget"
            excl["estimated_tokens"] = block_tokens
            excl["contains_protected_block"] = _contains_protected_block(str(c.get("text") or ""))
            excluded.append(excl)
            continue

        c_out = dict(c)
        c_out["estimated_tokens"] = block_tokens
        selected.append(c_out)
        used_tokens += block_tokens

    budget_violated = bool(available_tokens is not None and used_tokens > available_tokens)
    avg_sim = _compute_avg_pairwise_similarity(selected, vectors_by_id)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "selected_chunks": selected,
        "excluded_chunks": excluded,
        "duplicate_removed_count": dup_removed,
        "selected_count": len(selected),
        "excluded_count": len(excluded),
        "estimated_context_tokens": used_tokens,
        "token_count_method": "estimated_chars_div_4",
        "context_budget_tokens": context_token_budget,
        "available_context_tokens": available_tokens,
        "budget_violated": budget_violated,
        "mmr_applied": mmr_applied,
        "mmr_lambda": eff_lambda if mmr_applied else None,
        "avg_pairwise_similarity": avg_sim,
        "selection_duration_ms": elapsed_ms,
    }
