"""
Reproducible Phase 2C Chunking Evaluation Harness.

Compares:
  A. Legacy character-based sentence-aware chunking ('char_sentence': 500 chars / 60 overlap)
  B. New structure-aware, token-aware chunking ('structure_token_aware': 180 target / 240 max / 28 overlap)

Uses identical synthetic textbook pages, the exact local Xenova/all-MiniLM-L6-v2
ONNX embedding model, cosine similarity in isolated temporary ChromaDB storage,
and a fixed set of labelled retrieval queries with ground-truth source pages.

Exports JSON report to backend/evaluation/results_phase2c.json.
"""

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

_EVAL_TMP = tempfile.mkdtemp(prefix="studycraft_eval_p2c_")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_EVAL_TMP) / 'eval.db'}"
os.environ["STORAGE_DIR"] = str(Path(_EVAL_TMP) / "storage")
os.environ["CHROMA_DIR"] = str(Path(_EVAL_TMP) / "storage" / "chromadb")

from app.services.chunking_service import chunk_document_pages  # noqa: E402
from app.services.vector_service import (  # noqa: E402
    EMBEDDING_DIMENSION,
    MODEL_HARD_MAX_SEQ_LENGTH,
    count_embedding_tokens,
    get_chunks_collection,
    index_chunks,
    search_similar_chunks,
)

EMBEDDING_MAX_SEQ = 256

# Synthetic labelled multi-topic textbook fixture (8 pages)
FIXTURE_PAGES: List[Dict[str, Any]] = [
    {
        "page_number": 1,
        "printed_page_label": "1",
        "chapter_title": "Chapter 1: Transport Layer",
        "section_title": "1.1 TCP Congestion Control",
        "text_content": (
            "TCP congestion control is defined as the mechanism that prevents a sender from overwhelming "
            "the network core by dynamically adjusting the congestion window cwnd. Slow start initializes "
            "cwnd to 1 MSS and doubles it each round-trip time until reaching ssthresh.\n\n"
            "Example: If ssthresh is 16 MSS, cwnd progresses through 1, 2, 4, 8, and 16 MSS during slow start."
        ),
    },
    {
        "page_number": 2,
        "printed_page_label": "2",
        "chapter_title": "Chapter 1: Transport Layer",
        "section_title": "1.1 TCP Congestion Control",
        "text_content": (
            "Once cwnd reaches ssthresh, TCP enters congestion avoidance using Additive Increase Multiplicative "
            "Decrease (AIMD). Each RTT without loss increases cwnd by 1 MSS, while packet loss halves ssthresh "
            "and reduces the sending rate sharply.\n\n"
            "def aimd_step(cwnd, ssthresh, loss_detected):\n"
            "    if loss_detected:\n"
            "        return max(1, cwnd // 2), max(1, cwnd // 2)\n"
            "    return (cwnd * 2 if cwnd < ssthresh else cwnd + 1), ssthresh"
        ),
    },
    {
        "page_number": 3,
        "printed_page_label": "3",
        "chapter_title": "Chapter 1: Transport Layer",
        "section_title": "1.2 UDP Protocol",
        "text_content": (
            "UDP is defined as a lightweight, connectionless transport protocol with an 8-byte header. "
            "It provides best-effort datagram delivery without handshake latency, ordering guarantees, or "
            "retransmission. Real-time streaming and DNS lookups frequently rely on UDP."
        ),
    },
    {
        "page_number": 4,
        "printed_page_label": "4",
        "chapter_title": "Chapter 2: Database Systems",
        "section_title": "2.1 Relational Normalization",
        "text_content": (
            "Normalization refers to decomposing relational tables to remove insertion, update, and deletion "
            "anomalies. First Normal Form requires atomic attribute values. Second Normal Form removes partial "
            "dependencies on composite primary keys.\n\n"
            "- 1NF: atomic values only\n"
            "- 2NF: no partial key dependencies\n"
            "- 3NF: no transitive dependencies\n"
            "- BCNF: every determinant is a candidate key"
        ),
    },
    {
        "page_number": 5,
        "printed_page_label": "5",
        "chapter_title": "Chapter 2: Database Systems",
        "section_title": "2.2 B-Tree Indexing",
        "text_content": (
            "A B-Tree index is defined as a balanced multi-way search tree that keeps keys sorted for logarithmic "
            "search, range scans, and sequential access on disk blocks. Internal nodes store separator keys and "
            "child pointers while leaf nodes reference record addresses.\n\n"
            "Algorithm: RangeSearch(node, low, high) descends to the leftmost leaf >= low and scans forward until > high."
        ),
    },
    {
        "page_number": 6,
        "printed_page_label": "6",
        "chapter_title": "Chapter 3: Machine Learning",
        "section_title": "3.1 Linear Regression",
        "text_content": (
            "Linear regression models a continuous scalar target as an affine combination of input features: "
            "y_hat = wᵀx + b. Parameters are estimated by minimizing mean squared error MSE = (1/n) ∑ (yᵢ - y_hatᵢ)².\n\n"
            "Gradient descent iteratively updates weights w := w - η ∇MSE(w) where η denotes the learning rate."
        ),
    },
    {
        "page_number": 7,
        "printed_page_label": "7",
        "chapter_title": "Chapter 3: Machine Learning",
        "section_title": "3.2 Decision Trees",
        "text_content": (
            "Decision trees recursively partition feature space to reduce impurity measured by Gini index or "
            "Shannon entropy H(S) = -∑ pᵢ log₂(pᵢ). Information gain selects the split yielding the largest "
            "reduction in expected entropy."
        ),
    },
    {
        "page_number": 8,
        "printed_page_label": "8",
        "chapter_title": None,
        "section_title": None,
        "text_content": (
            "Appendix notes without formal headings: cryptographic hash functions such as SHA-256 map arbitrary "
            "byte streams to fixed 256-bit digests with collision resistance and preimage resistance."
        ),
    },
]

# Fixed evaluation queries with ground-truth physical source pages
EVAL_QUERIES = [
    {"query": "TCP slow start ssthresh progression", "relevant_pages": {1}},
    {"query": "AIMD python pseudocode loss_detected", "relevant_pages": {2}},
    {"query": "UDP 8-byte header DNS streaming", "relevant_pages": {3}},
    {"query": "BCNF candidate key normal forms anomalies", "relevant_pages": {4}},
    {"query": "B-Tree range scan balanced search tree", "relevant_pages": {5}},
    {"query": "mean squared error gradient descent update", "relevant_pages": {6}},
    {"query": "Shannon entropy information gain decision tree", "relevant_pages": {7}},
    {"query": "SHA-256 fixed digest collision resistance", "relevant_pages": {8}},
]

DEFINITION_SNIPPETS = [
    "TCP congestion control is defined as the mechanism that prevents a sender from overwhelming",
    "UDP is defined as a lightweight, connectionless transport protocol with an 8-byte header.",
    "Normalization refers to decomposing relational tables to remove insertion, update, and deletion",
    "A B-Tree index is defined as a balanced multi-way search tree",
]


def _evaluate_strategy(strategy: str) -> Dict[str, Any]:
    col_name = f"eval_{strategy}"
    doc_id = f"eval_doc_{strategy}"

    t0 = time.perf_counter()
    chunks = chunk_document_pages(
        pages_data=FIXTURE_PAGES,
        document_name="synthetic_eval_book.pdf",
        doc_id=doc_id,
        target_chunk_size=500,
        chunk_overlap=60,
        strategy=strategy,
    )
    chunk_ms = (time.perf_counter() - t0) * 1000

    for c in chunks:
        c["document_id"] = doc_id

    tok_counts = [count_embedding_tokens(c["text"], include_special_tokens=True) for c in chunks]
    budget_violations = sum(1 for t in tok_counts if t > EMBEDDING_MAX_SEQ)
    empty_chunks = sum(1 for c in chunks if not c["text"].strip())

    # Boundary violations
    cross_chapter = 0
    cross_section = 0
    page_chap = {p["page_number"]: p["chapter_title"] for p in FIXTURE_PAGES}
    page_sec = {p["page_number"]: p["section_title"] for p in FIXTURE_PAGES}
    for c in chunks:
        pages = c.get("source_pages") or [c["page_number"]]
        chaps = {page_chap.get(p) for p in pages}
        secs = {page_sec.get(p) for p in pages}
        if len(chaps) > 1:
            cross_chapter += 1
        if len(secs) > 1:
            cross_section += 1

    # Duplicate-token overhead (sum of overlap tokens / sum of chunk tokens)
    total_chunk_tokens = sum(tok_counts)
    total_overlap_tokens = sum(int(c.get("overlap_tokens") or 0) for c in chunks)
    dup_overhead_pct = round((total_overlap_tokens / total_chunk_tokens) * 100.0, 2) if total_chunk_tokens else 0.0

    # Definition preservation (complete definition snippet intact inside a single chunk)
    defs_intact = sum(
        1 for d in DEFINITION_SNIPPETS if any(d in c["text"] for c in chunks)
    )

    # Source page traceability
    traceable = sum(1 for c in chunks if (c.get("source_pages") or [c.get("page_number")]))
    trace_pct = round((traceable / len(chunks)) * 100.0, 1) if chunks else 0.0

    # Embedding & indexing time (disable strict validate_tokens ONLY for legacy baseline measurement)
    t1 = time.perf_counter()
    index_chunks(chunks, collection_name=col_name, validate_tokens=(strategy != "char_sentence"))
    embed_ms = (time.perf_counter() - t1) * 1000

    # Retrieval evaluation at page level (consistent across different chunk counts)
    recall_at_1 = 0
    recall_at_3 = 0
    mrr_sum = 0.0
    query_details: List[Dict[str, Any]] = []

    for q in EVAL_QUERIES:
        hits = search_similar_chunks(q["query"], top_k=3, collection_name=col_name)
        seen_pages: List[int] = []
        for h in hits:
            for p in (h.get("source_pages") or [h["page_number"]]):
                if p not in seen_pages:
                    seen_pages.append(p)
        rel = q["relevant_pages"]
        r1 = 1 if (seen_pages[:1] and seen_pages[0] in rel) else 0
        r3 = 1 if any(p in rel for p in seen_pages[:3]) else 0
        rr = 0.0
        for rank, p in enumerate(seen_pages, 1):
            if p in rel:
                rr = 1.0 / rank
                break
        recall_at_1 += r1
        recall_at_3 += r3
        mrr_sum += rr
        query_details.append({
            "query": q["query"],
            "expected_pages": sorted(rel),
            "retrieved_pages": seen_pages[:3],
            "reciprocal_rank": round(rr, 4),
        })

    n_q = len(EVAL_QUERIES)
    return {
        "strategy": strategy,
        "total_chunks": len(chunks),
        "avg_tokens": round(sum(tok_counts) / len(tok_counts), 1) if tok_counts else 0.0,
        "min_tokens": min(tok_counts) if tok_counts else 0,
        "max_tokens": max(tok_counts) if tok_counts else 0,
        "token_budget_violations": budget_violations,
        "empty_chunks": empty_chunks,
        "cross_chapter_violations": cross_chapter,
        "cross_section_violations": cross_section,
        "duplicate_overlap_tokens": total_overlap_tokens,
        "duplicate_overlap_pct": dup_overhead_pct,
        "definitions_preserved": f"{defs_intact}/{len(DEFINITION_SNIPPETS)}",
        "source_page_traceability_pct": trace_pct,
        "chunking_time_ms": round(chunk_ms, 2),
        "embedding_indexing_time_ms": round(embed_ms, 2),
        "recall_at_1": round(recall_at_1 / n_q, 4),
        "recall_at_3": round(recall_at_3 / n_q, 4),
        "mrr": round(mrr_sum / n_q, 4),
        "queries": query_details,
    }


def main():
    try:
        baseline = _evaluate_strategy("char_sentence")
        new_strat = _evaluate_strategy("structure_token_aware")

        report = {
            "model": "Xenova/all-MiniLM-L6-v2",
            "onnx_hard_max_seq_length": MODEL_HARD_MAX_SEQ_LENGTH,
            "runtime_max_seq_length": EMBEDDING_MAX_SEQ,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "dataset": {
                "pages": len(FIXTURE_PAGES),
                "queries": len(EVAL_QUERIES),
                "note": "Small synthetic labelled textbook fixture; not a production-scale benchmark.",
            },
            "baseline_char_sentence": baseline,
            "new_structure_token_aware": new_strat,
        }

        out_path = Path(__file__).resolve().parent / "results_phase2c.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({
            "baseline": {k: v for k, v in baseline.items() if k != "queries"},
            "new": {k: v for k, v in new_strat.items() if k != "queries"},
            "saved_to": str(out_path),
        }, indent=2))
    finally:
        shutil.rmtree(_EVAL_TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
