"""
Hybrid Retrieval & Reciprocal Rank Fusion (RRF) Service (Phase 3A).

Combines:
  - Dense semantic candidates (Xenova/all-MiniLM-L6-v2 + ChromaDB cosine search)
  - Sparse keyword candidates (SQLite FTS5 BM25)

Using standard Reciprocal Rank Fusion:
  RRF(d) = sum(1 / (k + rank_i(d)))

Raw BM25 scores and cosine similarity scores are NEVER directly added together.
"""

import logging
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from sqlalchemy.orm import Session

from app.core.config import (
    DENSE_CANDIDATE_K,
    RELEVANCE_FILTER_ENABLED,
    RELEVANCE_THRESHOLD,
    RERANKER_BATCH_SIZE,
    RERANKER_CANDIDATE_K,
    RERANKER_MAX_SEQ_LENGTH,
    RERANKER_MODEL,
    RERANKER_TIMEOUT,
    RERANKING_ENABLED,
    RETRIEVAL_STRATEGY,
    RETRIEVAL_TOP_K,
    RRF_K,
    SPARSE_CANDIDATE_K,
)
from app.services.reranking_service import rerank_candidates
from app.services.sparse_retrieval_service import search_sparse_chunks
from app.services.vector_service import search_similar_chunks

logger = logging.getLogger(__name__)

VALID_STRATEGIES = {"dense", "sparse", "hybrid"}
ELIGIBLE_STATUSES = ("ready", "extracted")
INSUFFICIENT_EVIDENCE_MESSAGE = (
    "The selected textbooks do not contain sufficient relevant information for this topic."
)


class RetrievalServiceError(Exception):
    """Raised when the requested retrieval pipeline cannot complete safely."""

    def __init__(self, message: str, status_code: int = 503):
        super().__init__(message)
        self.status_code = status_code


def _filter_eligible_chunks(candidates: List[Dict[str, Any]], db: Session) -> List[Dict[str, Any]]:
    """Defensively exclude chunks belonging to failed/deleted/ineligible documents."""
    if not candidates:
        return []
    doc_ids = {c.get("document_id") for c in candidates if c.get("document_id")}
    if not doc_ids:
        return candidates

    from app.models.db_models import Document

    eligible_ids: Set[str] = {
        row[0]
        for row in db.query(Document.id)
        .filter(
            Document.id.in_(doc_ids),
            Document.status.in_(ELIGIBLE_STATUSES),
            Document.indexing_status != "failed",
        )
        .all()
    }
    return [c for c in candidates if not c.get("document_id") or c["document_id"] in eligible_ids]


def compute_rrf_fusion(
    dense_results: List[Dict[str, Any]],
    sparse_results: List[Dict[str, Any]],
    rrf_k: int = 60,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Fuse dense and sparse ranked candidate lists via Reciprocal Rank Fusion (RRF).
    - Deduplicates strictly by `chunk_id`.
    - Preserves candidates appearing in only one list.
    - Uses deterministic tie-breaking: (-rrf_score, best_single_rank, chunk_id).
    """
    safe_k = max(1, int(rrf_k))
    merged: Dict[str, Dict[str, Any]] = {}

    for rank, item in enumerate(dense_results, start=1):
        cid = item["chunk_id"]
        entry = dict(item)
        entry["dense_rank"] = rank
        entry["dense_similarity"] = float(item.get("similarity_score", 0.0))
        entry["sparse_rank"] = None
        entry["sparse_score"] = None
        entry["rrf_score"] = 1.0 / (safe_k + rank)
        entry["retrieval_strategy"] = "hybrid"
        entry["retrieval_sources"] = ["dense"]
        merged[cid] = entry

    for rank, item in enumerate(sparse_results, start=1):
        cid = item["chunk_id"]
        sparse_contrib = 1.0 / (safe_k + rank)
        if cid in merged:
            entry = merged[cid]
            entry["sparse_rank"] = rank
            entry["sparse_score"] = float(item.get("sparse_score", 0.0))
            entry["rrf_score"] = entry["rrf_score"] + sparse_contrib
            if "sparse" not in entry["retrieval_sources"]:
                entry["retrieval_sources"].append("sparse")
            # Backfill any richer metadata missing from dense metadata
            for field in ("document_title", "chapter_title", "section_title", "content_type", "token_count"):
                if not entry.get(field) and item.get(field) is not None:
                    entry[field] = item[field]
        else:
            entry = dict(item)
            entry["dense_rank"] = None
            entry["dense_similarity"] = None
            entry["sparse_rank"] = rank
            entry["sparse_score"] = float(item.get("sparse_score", 0.0))
            entry["rrf_score"] = sparse_contrib
            entry["retrieval_strategy"] = "hybrid"
            entry["retrieval_sources"] = ["sparse"]
            merged[cid] = entry

    def _sort_key(item: Dict[str, Any]):
        ranks = [r for r in (item.get("dense_rank"), item.get("sparse_rank")) if r is not None]
        best_rank = min(ranks) if ranks else 10**9
        return (-item["rrf_score"], best_rank, item["chunk_id"])

    ranked = sorted(merged.values(), key=_sort_key)
    for item in ranked:
        item["rrf_score"] = round(float(item["rrf_score"]), 6)
    return ranked[: max(0, int(top_k))]


def _normalize_dense_candidates(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for rank, item in enumerate(candidates, start=1):
        entry = dict(item)
        entry["dense_rank"] = rank
        entry["dense_similarity"] = float(item.get("similarity_score", 0.0))
        entry["sparse_rank"] = None
        entry["sparse_score"] = None
        entry["rrf_score"] = None
        entry["retrieval_strategy"] = "dense"
        entry["retrieval_sources"] = ["dense"]
        out.append(entry)
    return out


def apply_relevance_filter(
    candidates: List[Dict[str, Any]],
    threshold: float,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Filter reranked candidates using a cross-encoder logit threshold.
    Returns (accepted_candidates, filtered_out_count).
    Candidates without a reranker_score are NOT rejected here so missing
    reranker scores never masquerade as irrelevant textbook content.
    """
    accepted: List[Dict[str, Any]] = []
    filtered_out = 0
    for item in candidates:
        score = item.get("reranker_score")
        if score is None:
            item["filtered_out"] = False
            accepted.append(item)
        elif float(score) >= float(threshold):
            item["filtered_out"] = False
            accepted.append(item)
        else:
            item["filtered_out"] = True
            filtered_out += 1
    return accepted, filtered_out


def retrieve_chunks(
    query: str,
    top_k: int = RETRIEVAL_TOP_K,
    document_id: Optional[str] = None,
    strategy: Optional[str] = None,
    dense_k: Optional[int] = None,
    sparse_k: Optional[int] = None,
    rrf_k: Optional[int] = None,
    rerank: Optional[bool] = None,
    candidate_k: Optional[int] = None,
    relevance_filter: Optional[bool] = None,
    relevance_threshold: Optional[float] = None,
    db: Optional[Session] = None,
) -> Dict[str, Any]:
    """
    Unified retrieval interface supporting 'dense', 'sparse', and 'hybrid' (RRF),
    followed by optional local ONNX cross-encoder reranking, optional relevance
    filtering, and explicit evidence-status reporting.
    """
    req_strategy = (strategy or RETRIEVAL_STRATEGY or "hybrid").strip().lower()
    if req_strategy not in VALID_STRATEGIES:
        raise ValueError(
            f"Invalid retrieval strategy '{req_strategy}'. "
            "Supported strategies are: dense, sparse, hybrid."
        )

    eff_top_k = max(1, int(top_k))
    eff_rerank = RERANKING_ENABLED if rerank is None else bool(rerank)
    eff_filter = RELEVANCE_FILTER_ENABLED if relevance_filter is None else bool(relevance_filter)
    eff_threshold = (
        float(RELEVANCE_THRESHOLD) if relevance_threshold is None else float(relevance_threshold)
    )
    eff_candidate_k = max(
        eff_top_k,
        int(candidate_k if candidate_k is not None else RERANKER_CANDIDATE_K),
    )
    pool_k = eff_candidate_k if eff_rerank else eff_top_k

    eff_dense_k = max(pool_k, int(dense_k if dense_k is not None else DENSE_CANDIDATE_K))
    eff_sparse_k = max(pool_k, int(sparse_k if sparse_k is not None else SPARSE_CANDIDATE_K))
    eff_rrf_k = max(1, int(rrf_k if rrf_k is not None else RRF_K))

    if not query or not query.strip():
        return {
            "query": query or "",
            "requested_strategy": req_strategy,
            "actual_strategy": req_strategy,
            "degraded": False,
            "degraded_reason": None,
            "rrf_k": eff_rrf_k if req_strategy == "hybrid" else None,
            "search_duration_ms": 0.0,
            "reranking_requested": eff_rerank,
            "reranking_applied": False,
            "reranking_degraded": False,
            "reranking_reason": None,
            "reranker_model": RERANKER_MODEL if eff_rerank else None,
            "reranking_duration_ms": 0.0,
            "relevance_filter_enabled": eff_filter,
            "relevance_threshold": eff_threshold if eff_filter else None,
            "candidates_before_filter": 0,
            "candidates_after_filter": 0,
            "filtered_out_count": 0,
            "evidence_status": "insufficient_evidence",
            "evidence_message": INSUFFICIENT_EVIDENCE_MESSAGE,
            "total_results": 0,
            "results": [],
        }

    own_db = False
    if db is None:
        from app.core.database import SessionLocal
        db = SessionLocal()
        own_db = True

    t0 = time.perf_counter()
    try:
        dense_candidates: List[Dict[str, Any]] = []
        sparse_candidates: List[Dict[str, Any]] = []
        dense_error: Optional[Exception] = None
        sparse_error: Optional[Exception] = None

        if req_strategy in ("dense", "hybrid"):
            try:
                raw_dense = search_similar_chunks(
                    query=query.strip(),
                    top_k=eff_dense_k if req_strategy == "hybrid" else pool_k,
                    document_id=document_id,
                )
                dense_candidates = _normalize_dense_candidates(_filter_eligible_chunks(raw_dense, db))
            except Exception as exc:
                dense_error = exc
                logger.exception("Dense retrieval failed for strategy=%s", req_strategy)

        if req_strategy in ("sparse", "hybrid"):
            try:
                sparse_candidates = search_sparse_chunks(
                    query=query.strip(),
                    top_k=eff_sparse_k if req_strategy == "hybrid" else pool_k,
                    document_id=document_id,
                    db=db,
                )
            except Exception as exc:
                sparse_error = exc
                logger.exception("Sparse BM25 retrieval failed for strategy=%s", req_strategy)

        degraded = False
        degraded_reason: Optional[str] = None
        actual_strategy = req_strategy
        candidate_pool: List[Dict[str, Any]] = []

        if req_strategy == "dense":
            if dense_error is not None:
                raise RetrievalServiceError(
                    "Semantic (dense) search is temporarily unavailable.", status_code=503
                )
            candidate_pool = dense_candidates[:pool_k]

        elif req_strategy == "sparse":
            if sparse_error is not None:
                raise RetrievalServiceError(
                    "Keyword (BM25) search is temporarily unavailable.", status_code=503
                )
            candidate_pool = sparse_candidates[:pool_k]

        else:  # hybrid
            if dense_error is not None and sparse_error is not None:
                raise RetrievalServiceError(
                    "Both semantic and keyword search engines are temporarily unavailable.",
                    status_code=503,
                )
            if dense_error is not None:
                actual_strategy = "sparse"
                degraded = True
                degraded_reason = "Semantic search was unavailable; fell back to keyword (BM25) search."
                candidate_pool = sparse_candidates[:pool_k]
            elif sparse_error is not None:
                actual_strategy = "dense"
                degraded = True
                degraded_reason = "Keyword (BM25) search was unavailable; fell back to semantic search."
                candidate_pool = dense_candidates[:pool_k]
            else:
                candidate_pool = compute_rrf_fusion(
                    dense_results=dense_candidates,
                    sparse_results=sparse_candidates,
                    rrf_k=eff_rrf_k,
                    top_k=pool_k,
                )

        # Stage 2: Optional Cross-Encoder Reranking
        reranking_applied = False
        reranking_degraded = False
        reranking_reason: Optional[str] = None
        reranker_model_used: Optional[str] = RERANKER_MODEL if eff_rerank else None
        reranking_duration_ms = 0.0

        if eff_rerank and candidate_pool:
            rr = rerank_candidates(
                query=query.strip(),
                candidates=candidate_pool,
                model_name=RERANKER_MODEL,
                batch_size=RERANKER_BATCH_SIZE,
                max_seq_length=RERANKER_MAX_SEQ_LENGTH,
                timeout_seconds=RERANKER_TIMEOUT,
            )
            candidate_pool = rr["results"]
            reranking_applied = rr["reranking_applied"]
            reranking_degraded = rr["reranking_degraded"]
            reranking_reason = rr["reranking_reason"]
            reranker_model_used = rr["reranker_model"]
            reranking_duration_ms = rr["reranking_duration_ms"]
            if reranking_degraded:
                degraded = True
                degraded_reason = (
                    f"{degraded_reason} {reranking_reason}".strip()
                    if degraded_reason
                    else reranking_reason
                )
        else:
            for pre_rank, item in enumerate(candidate_pool, start=1):
                item["pre_rerank_rank"] = pre_rank

        # Stage 3: Optional Relevance Filtering (only when reranker actually produced logits)
        candidates_before_filter = len(candidate_pool)
        filtered_out_count = 0
        if eff_filter and reranking_applied:
            candidate_pool, filtered_out_count = apply_relevance_filter(
                candidate_pool, threshold=eff_threshold
            )
        candidates_after_filter = len(candidate_pool)

        final_results = candidate_pool[:eff_top_k]

        # Stage 4: Evidence Status Classification
        # Never treat reranker failure as insufficient textbook evidence.
        if reranking_degraded or (degraded and final_results):
            evidence_status = "retrieval_degraded"
            evidence_message = degraded_reason
        elif not final_results:
            evidence_status = "insufficient_evidence"
            evidence_message = INSUFFICIENT_EVIDENCE_MESSAGE
        else:
            evidence_status = "sufficient_evidence"
            evidence_message = None

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "query": query,
            "requested_strategy": req_strategy,
            "actual_strategy": actual_strategy,
            "degraded": degraded,
            "degraded_reason": degraded_reason,
            "rrf_k": eff_rrf_k if actual_strategy == "hybrid" else None,
            "search_duration_ms": elapsed_ms,
            "reranking_requested": eff_rerank,
            "reranking_applied": reranking_applied,
            "reranking_degraded": reranking_degraded,
            "reranking_reason": reranking_reason,
            "reranker_model": reranker_model_used,
            "reranking_duration_ms": reranking_duration_ms,
            "relevance_filter_enabled": eff_filter,
            "relevance_threshold": eff_threshold if eff_filter else None,
            "candidates_before_filter": candidates_before_filter,
            "candidates_after_filter": candidates_after_filter,
            "filtered_out_count": filtered_out_count,
            "evidence_status": evidence_status,
            "evidence_message": evidence_message,
            "total_results": len(final_results),
            "results": final_results,
        }
    finally:
        if own_db:
            db.close()
