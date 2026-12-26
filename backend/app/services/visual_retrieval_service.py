"""
Semantic Figure Indexing & Retrieval Service (Phase 6).

Uses a dedicated ChromaDB collection (`textbook_figures`) reusing the existing
Xenova/all-MiniLM-L6-v2 ONNX embedding model — strictly isolated from `textbook_chunks`.

NOTE: Embeddings are computed over figure TEXT metadata (original caption, figure number,
chapter/section, visual type, surrounding text), NOT pixel-based image embeddings.
"""

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from app.services.vector_service import get_chroma_client, get_embedding_function

logger = logging.getLogger(__name__)

FIGURES_COLLECTION_NAME = "textbook_figures"
_WORD_RE = re.compile(r"[a-z0-9_]+")


def get_figures_collection():
    client = get_chroma_client()
    ef = get_embedding_function()
    return client.get_or_create_collection(
        name=FIGURES_COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )


def build_figure_search_text(fig: Dict[str, Any]) -> str:
    """Build deterministic searchable text for a figure from text metadata only."""
    parts = []
    if fig.get("figure_number"):
        parts.append(f"Figure {fig['figure_number']}")
    if fig.get("original_caption") or fig.get("caption"):
        parts.append(str(fig.get("original_caption") or fig.get("caption")))
    if fig.get("visual_type") and fig.get("visual_type") != "unknown":
        parts.append(f"type: {fig['visual_type'].replace('_', ' ')}")
    if fig.get("chapter_title"):
        parts.append(str(fig["chapter_title"]))
    if fig.get("section_title"):
        parts.append(str(fig["section_title"]))
    if fig.get("surrounding_text"):
        parts.append(str(fig["surrounding_text"])[:220])
    return " | ".join(p.strip() for p in parts if p and str(p).strip())


def index_document_figures(document_id: str, figures: List[Dict[str, Any]]) -> Dict[str, int]:
    """
    Safe staged indexing of a document's figures into the isolated `textbook_figures`
    ChromaDB collection. Removes stale vectors only after replacement succeeds.
    """
    col = get_figures_collection()
    existing = col.get(where={"document_id": document_id}, include=[])
    old_ids: Set[str] = set(existing.get("ids") or [])

    ids: List[str] = []
    docs: List[str] = []
    metas: List[Dict[str, Any]] = []
    for f in figures:
        fid = str(f.get("id") or "")
        stxt = build_figure_search_text(f)
        if not fid or not stxt:
            continue
        ids.append(fid)
        docs.append(stxt[:900])
        metas.append({
            "figure_id": fid,
            "document_id": str(document_id),
            "page_number": int(f.get("page_number") or 1),
            "printed_page_label": str(f.get("printed_page_label") or ""),
            "figure_number": str(f.get("figure_number") or ""),
            "visual_type": str(f.get("visual_type") or "unknown"),
            "extraction_method": str(f.get("extraction_method") or "embedded_raster"),
            "chapter_title": str(f.get("chapter_title") or ""),
            "section_title": str(f.get("section_title") or ""),
            "caption": str(f.get("original_caption") or f.get("caption") or "")[:400],
            "image_url": str(f.get("image_url") or ""),
        })

    new_id_set = set(ids)
    if ids:
        col.upsert(ids=ids, documents=docs, metadatas=metas)
    stale_ids = old_ids - new_id_set
    if stale_ids:
        col.delete(ids=sorted(stale_ids))
    return {"indexed": len(ids), "deleted_stale": len(stale_ids)}


def delete_document_figure_vectors(document_id: str) -> None:
    try:
        col = get_figures_collection()
        existing = col.get(where={"document_id": document_id}, include=[])
        ids = existing.get("ids") or []
        if ids:
            col.delete(ids=ids)
    except Exception:
        logger.warning("Failed to delete figure vectors for doc_id=%s", document_id)


def _keyword_score(query: str, text: str) -> float:
    q_toks = set(_WORD_RE.findall((query or "").lower()))
    if not q_toks:
        return 0.0
    t_toks = set(_WORD_RE.findall((text or "").lower()))
    return len(q_toks & t_toks) / len(q_toks)


def search_figures(
    query: str,
    figures: List[Dict[str, Any]],
    top_k: int = 5,
    document_id: Optional[str] = None,
    visual_type: Optional[str] = None,
    cited_pages: Optional[Set[int]] = None,
    method: str = "combined",
    min_semantic_similarity: float = 0.25,
) -> List[Dict[str, Any]]:
    """
    Retrieve relevant figures using:
      - `page_based`: existing page proximity baseline
      - `keyword`: caption + metadata keyword matching
      - `semantic`: MiniLM caption/context embedding search (`textbook_figures` collection)
      - `combined`: RRF fusion over semantic + keyword + page/chunk proximity

    Returns [] honestly when no figure satisfies relevance criteria.
    """
    if not figures:
        return []

    filtered = [
        f for f in figures
        if (not document_id or f.get("document_id") == document_id)
        and (not visual_type or (f.get("visual_type") or "unknown") == visual_type)
    ]
    if not filtered:
        return []

    fig_by_id = {str(f["id"]): f for f in filtered}

    if method == "page_based":
        pages = cited_pages or set()
        hits = [dict(f, retrieval_method="page_based") for f in filtered if not pages or f.get("page_number") in pages]
        return hits[: max(1, int(top_k))]

    # Keyword ranking
    kw_scored = []
    for f in filtered:
        stxt = build_figure_search_text(f)
        score = _keyword_score(query, stxt)
        if score > 0:
            kw_scored.append((score, str(f["id"])))
    kw_scored.sort(key=lambda x: (-x[0], x[1]))

    if method == "keyword":
        return [
            {**fig_by_id[fid], "keyword_score": round(sc, 4), "retrieval_method": "keyword"}
            for sc, fid in kw_scored[: max(1, int(top_k))]
        ]

    # Semantic ranking via isolated ChromaDB figure collection
    sem_scored = []
    try:
        col = get_figures_collection()
        where_clause: Optional[Dict[str, Any]] = None
        if document_id and visual_type:
            where_clause = {"$and": [{"document_id": document_id}, {"visual_type": visual_type}]}
        elif document_id:
            where_clause = {"document_id": document_id}
        elif visual_type:
            where_clause = {"visual_type": visual_type}

        n_res = min(max(top_k * 3, 15), max(1, col.count()))
        res = col.query(query_texts=[query], n_results=n_res, where=where_clause)
        res_ids = (res.get("ids") or [[]])[0]
        res_dists = (res.get("distances") or [[]])[0]
        for fid, dist in zip(res_ids, res_dists):
            if fid in fig_by_id:
                sim = max(0.0, min(1.0, 1.0 - float(dist)))
                if sim >= min_semantic_similarity:
                    sem_scored.append((sim, fid))
    except Exception:
        logger.debug("Semantic figure search skipped/unavailable; using keyword signal")

    if method == "semantic":
        return [
            {**fig_by_id[fid], "semantic_similarity": round(sim, 4), "retrieval_method": "semantic"}
            for sim, fid in sem_scored[: max(1, int(top_k))]
        ]

    # Combined: RRF across semantic, keyword, and cited-page proximity (no raw-score mixing!)
    rrf_k = 60
    rrf_scores: Dict[str, float] = {}
    sem_map = {fid: sim for sim, fid in sem_scored}
    kw_map = {fid: sc for sc, fid in kw_scored}

    for rank, (_, fid) in enumerate(sem_scored, start=1):
        rrf_scores[fid] = rrf_scores.get(fid, 0.0) + (1.0 / (rrf_k + rank))
    for rank, (_, fid) in enumerate(kw_scored, start=1):
        rrf_scores[fid] = rrf_scores.get(fid, 0.0) + (1.0 / (rrf_k + rank))

    if cited_pages:
        page_hits = [fid for fid, f in fig_by_id.items() if f.get("page_number") in cited_pages and fid in rrf_scores]
        for rank, fid in enumerate(page_hits, start=1):
            rrf_scores[fid] += 0.5 / (rrf_k + rank)

    if not rrf_scores:
        return []

    ranked = sorted(rrf_scores.items(), key=lambda x: (-x[1], x[0]))
    out = []
    for fid, sc in ranked[: max(1, int(top_k))]:
        item = dict(fig_by_id[fid])
        item["retrieval_method"] = "combined"
        item["rrf_score"] = round(float(sc), 6)
        item["semantic_similarity"] = round(sem_map[fid], 4) if fid in sem_map else None
        item["keyword_score"] = round(kw_map[fid], 4) if fid in kw_map else None
        out.append(item)
    return out
