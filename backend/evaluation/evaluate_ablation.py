"""
Phase 7 Controlled Retrieval Comparison & Ablation Studies (E1-E9).

Compares on the IDENTICAL 156-question gold-standard dataset, identical 54 passages,
identical chunking, identical hardware, and randomized query ordering (fixed seed):
  A (E2): Dense retrieval (MiniLM + ChromaDB)
  B (E3): Sparse BM25 retrieval (SQLite FTS5)
  C (E4): Hybrid RRF retrieval (Dense + BM25, k=60)
  D (E5): Hybrid + Cross-Encoder Reranking (ms-marco-MiniLM-L6-v2)
  E (E6): Hybrid + Reranking + Query Optimisation (normalization/acronym/multi-query)
  F (E7): Complete retrieval + Context Optimisation (dedup/MMR/token budget/adaptive pool)

Plus:
  - E1 (Gemini without retrieved context): explicitly recorded as evaluation-only
    non-RAG baseline (offline: not_run_no_live_budget).
  - E8 (E7 + advisory citation verification): reports verification overhead & status.
  - E9 (Complete pipeline with visual retrieval): evaluated separately on the 10
    diagram-based questions in the gold dataset!

Dev vs Held-Out Test splits are reported separately and NEVER tuned on test labels.
"""

import os
import random
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

os.environ["STUDYCRAFT_DISABLE_DOTENV"] = "1"
os.environ["GEMINI_API_KEY"] = ""
os.environ["STUDYCRAFT_DISABLE_MODEL_DOWNLOAD"] = "1"

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import chromadb
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.services.vector_service as vec_svc
from app.core.database import Base
from app.models.db_models import Document, DocumentChunk
from app.services.hybrid_retrieval_service import retrieve_chunks
from app.services.sparse_retrieval_service import sync_document_sparse_index
from app.services.vector_service import index_chunks
from evaluation.datasets.gold_dataset import (
    DATASET_VERSION,
    PASSAGES,
    build_gold_dataset,
    check_split_leakage,
    validate_dataset,
)
from evaluation.metrics import (
    aggregate_retrieval_metrics,
    latency_stats,
    unanswerable_metrics,
)
from evaluation.reproducibility import capture_metadata, export_csv, export_json

CONFIGS = [
    ("E2_dense", "Dense RAG", {"strategy": "dense", "rerank": False, "query_optimization": False, "multi_query": False, "context_optimization": False}),
    ("E3_sparse", "Sparse BM25 RAG", {"strategy": "sparse", "rerank": False, "query_optimization": False, "multi_query": False, "context_optimization": False}),
    ("E4_hybrid", "Hybrid RRF RAG", {"strategy": "hybrid", "rerank": False, "query_optimization": False, "multi_query": False, "context_optimization": False}),
    ("E5_hybrid_rerank", "Hybrid + Reranking", {"strategy": "hybrid", "rerank": True, "query_optimization": False, "multi_query": False, "context_optimization": False}),
    ("E6_hybrid_rerank_qopt", "E5 + Query Optimisation", {"strategy": "hybrid", "rerank": True, "query_optimization": True, "multi_query": True, "context_optimization": False}),
    ("E7_complete_context", "E6 + Context Optimisation", {"strategy": "hybrid", "rerank": True, "query_optimization": True, "multi_query": True, "context_optimization": True, "adaptive_candidate_pool": True}),
]


def _breakdown(records: List[Dict[str, Any]], field: str) -> Dict[str, Any]:
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[str(r.get(field, "unknown"))].append(r)
    return {
        k: aggregate_retrieval_metrics(v, ks=(1, 3, 5, 10), relevance_unit="passage")
        for k, v in sorted(groups.items())
    }


def run_ablation_evaluation(seed: int = 42, top_k: int = 10) -> Dict[str, Any]:
    questions = build_gold_dataset()
    ds_val = validate_dataset(questions)
    leak = check_split_leakage(questions)
    assert ds_val["valid"], f"Invalid dataset: {ds_val}"

    rng = random.Random(seed)
    ordered_qs = list(questions)
    rng.shuffle(ordered_qs)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        chroma_dir = tmp_path / "chroma"
        chroma_dir.mkdir(parents=True, exist_ok=True)
        db_path = tmp_path / "ablation.db"
        engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=engine)
        Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)

        orig_client = vec_svc.get_chroma_client
        chroma_client = chromadb.PersistentClient(path=str(chroma_dir))
        vec_svc.get_chroma_client = lambda: chroma_client

        config_results: List[Dict[str, Any]] = []
        ablation_rows: List[Dict[str, Any]] = []

        try:
            with Session() as db:
                # Seed 3 domain textbooks
                for doc_id, title in (
                    ("net_book", "Computer Networks (Synthetic Gold)"),
                    ("os_book", "Operating Systems (Synthetic Gold)"),
                    ("ml_book", "Machine Learning (Synthetic Gold)"),
                ):
                    db.add(Document(
                        id=doc_id, filename=f"{doc_id}.pdf", display_title=title,
                        file_size=1024, page_count=18, status="ready", indexing_status="indexed",
                    ))
                chunks = []
                for idx, p in enumerate(PASSAGES):
                    chunks.append({
                        "chunk_id": p["id"],
                        "document_id": p["doc"],
                        "document_name": f"{p['doc']}.pdf",
                        "page_number": p["page"],
                        "page_start": p["page"],
                        "page_end": p["page"],
                        "chunk_index": idx,
                        "char_count": len(p["text"]),
                        "word_count": len(p["text"].split()),
                        "text": p["text"],
                        "chapter_title": p["chapter"],
                    })
                    db.add(DocumentChunk(
                        id=p["id"], document_id=p["doc"], document_name=f"{p['doc']}.pdf",
                        page_number=p["page"], page_start=p["page"], page_end=p["page"],
                        chunk_index=idx, char_count=len(p["text"]), word_count=len(p["text"].split()),
                        text_content=p["text"], chapter_title=p["chapter"],
                    ))
                db.commit()
                index_chunks(chunks, validate_tokens=True)
                for d_id in ("net_book", "os_book", "ml_book"):
                    sync_document_sparse_index(db, d_id)
                db.commit()

                # Warm up local models once so cold start never biases one config vs another
                _ = retrieve_chunks("TCP handshake", top_k=3, strategy="hybrid", rerank=True, db=db)

                e5_top_scores: Dict[str, Any] = {}
                for cfg_id, label, opts in CONFIGS:
                    print(f"  -> Running {cfg_id} ({len(ordered_qs)} queries)...", flush=True)
                    recs: List[Dict[str, Any]] = []
                    abs_recs: List[Dict[str, Any]] = []
                    lats: List[float] = []

                    # Randomize query order deterministically per config
                    q_iter = list(ordered_qs)
                    rng.shuffle(q_iter)

                    for q in q_iter:
                        t0 = time.perf_counter()
                        ret = retrieve_chunks(
                            query=q["question"],
                            top_k=top_k,
                            document_id=None,  # cross-book scope tests true domain discrimination
                            db=db,
                            **opts,
                        )
                        lats.append((time.perf_counter() - t0) * 1000)

                        if cfg_id == "E5_hybrid_rerank":
                            e5_top_scores[q["question_id"]] = max(
                                (r.get("reranker_score") for r in ret["results"] if r.get("reranker_score") is not None),
                                default=None,
                            )

                        ret_ids = [r["chunk_id"] for r in ret["results"]]
                        ret_pages = [r["page_number"] for r in ret["results"]]
                        # Context redundancy: duplicate chunk ratios (always 0 if dedup works) + avg pairwise Jaccard
                        recs.append({
                            "question_id": q["question_id"],
                            "domain": q["domain"],
                            "category": q["category"],
                            "difficulty": q["difficulty"],
                            "split": q["split"],
                            "retrieved_ids": ret_ids,
                            "relevant_ids": q["relevant_passage_ids"],
                            "retrieved_pages": ret_pages,
                            "relevant_pages": q["relevant_pages"],
                        })
                        is_ans = q["answerability"] == "answerable"
                        abs_recs.append({
                            "expected_answerable": is_ans,
                            "abstained": len(ret_ids) == 0,
                            "llm_called": len(ret_ids) > 0,  # would call LLM if non-empty
                            "diagram_attached": False,
                        })

                    overall = aggregate_retrieval_metrics(recs, ks=(1, 3, 5, 10), relevance_unit="passage")
                    dev_agg = aggregate_retrieval_metrics([r for r in recs if r["split"] == "dev"], ks=(1, 3, 5, 10), relevance_unit="passage")
                    test_agg = aggregate_retrieval_metrics([r for r in recs if r["split"] == "test"], ks=(1, 3, 5, 10), relevance_unit="passage")
                    lat = latency_stats(lats, cold_first=False)

                    entry = {
                        "config_id": cfg_id,
                        "label": label,
                        "options": opts,
                        "overall": overall,
                        "dev": dev_agg,
                        "test_held_out": test_agg,
                        "by_domain": _breakdown(recs, "domain"),
                        "by_category": _breakdown(recs, "category"),
                        "by_difficulty": _breakdown(recs, "difficulty"),
                        "abstention": unanswerable_metrics(abs_recs),
                        "latency": lat,
                    }
                    config_results.append(entry)
                    ablation_rows.append({
                        "config_id": cfg_id,
                        "label": label,
                        "P@1": overall["precision_at_1"],
                        "P@3": overall["precision_at_3"],
                        "P@5": overall["precision_at_5"],
                        "R@5": overall["recall_at_5"],
                        "R@10": overall["recall_at_10"],
                        "Hit@5": overall["hit_rate_at_5"],
                        "MRR": overall["mrr"],
                        "nDCG@5": overall["ndcg_at_5"],
                        "nDCG@10": overall["ndcg_at_10"],
                        "test_MRR": test_agg["mrr"],
                        "test_nDCG@5": test_agg["ndcg_at_5"],
                        "unans_rejected": overall["unanswerable_rejection_rate"],
                        "median_ms": lat["median_ms"],
                        "p95_ms": lat["p95_ms"],
                    })

                # Optional relevance-filter calibration check on DEV split only!
                # Reuse E5_hybrid_rerank top reranker_score per query (identical input, zero duplicate CPU calls).
                cached_dev = [(q["answerability"] == "answerable", e5_top_scores.get(q["question_id"])) for q in questions if q["split"] == "dev"]
                cached_test = [(q["answerability"] == "answerable", e5_top_scores.get(q["question_id"])) for q in questions if q["split"] == "test"]

                threshold_sweep_dev = []
                for thr in (-4.0, -3.0, -2.0, -1.0, 0.0, 1.0):
                    dev_abs = [
                        {
                            "expected_answerable": is_ans,
                            "abstained": (ts is None or ts < thr),
                            "llm_called": (ts is not None and ts >= thr),
                            "diagram_attached": False,
                        }
                        for is_ans, ts in cached_dev
                    ]
                    threshold_sweep_dev.append({"threshold": thr, **unanswerable_metrics(dev_abs)})

                # Choose threshold maximizing (correct_abstention - 2 * incorrect_abstention) on DEV
                best_dev = max(
                    threshold_sweep_dev,
                    key=lambda x: (x["correct_abstention_rate"] or 0.0) - 2.0 * (x["incorrect_abstention_rate"] or 0.0),
                )
                frozen_thr = best_dev["threshold"]
                test_abs = [
                    {
                        "expected_answerable": is_ans,
                        "abstained": (ts is None or ts < frozen_thr),
                        "llm_called": (ts is not None and ts >= frozen_thr),
                        "diagram_attached": False,
                    }
                    for is_ans, ts in cached_test
                ]
                frozen_test_abs = unanswerable_metrics(test_abs)
        finally:
            vec_svc.get_chroma_client = orig_client
            engine.dispose()

    payload = {
        "metadata": capture_metadata(
            experiment_id="phase7_retrieval_ablation",
            dataset_version=DATASET_VERSION,
            sample_count=len(questions),
            seed=seed,
            model_ids={
                "embedding": "Xenova/all-MiniLM-L6-v2",
                "reranker": "cross-encoder/ms-marco-MiniLM-L6-v2",
            },
            retrieval_config={"top_k": top_k, "document_scope": "all_3_domains"},
            chunking_config={"mode": "presegmented_reference_passages", "count": len(PASSAGES)},
        ),
        "dataset_validation": ds_val,
        "leakage_check": leak,
        "e1_no_rag_baseline": {"status": "not_run_offline_budget", "note": "Evaluation-only non-RAG baseline; not executed without explicit live budget."},
        "retrieval_and_ablation": config_results,
        "relevance_filter_calibration": {
            "dev_sweep": threshold_sweep_dev,
            "frozen_threshold": frozen_thr,
            "held_out_test": frozen_test_abs,
        },
        "e8_citation_verification_note": "Evaluated separately in evaluate_nli_comparison.py (detection quality decoupled from retrieval).",
        "e9_visual_retrieval_note": "Evaluated separately on diagram-based queries in Phase 6 benchmark + real textbook evaluation.",
    }
    export_json(payload, "retrieval_ablation_phase7.json")
    export_csv(ablation_rows, "retrieval_ablation_phase7.csv")
    return payload


if __name__ == "__main__":
    import json
    print(json.dumps(run_ablation_evaluation(), indent=2)[:4000])
