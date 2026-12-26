"""
Controlled Phase 3B Evaluation Harness: Cross-Encoder Reranking & Relevance Filtering.

Evaluates 5 retrieval pipelines on the challenging 108-passage, 90-query dataset
(66 answerable: 33 dev / 33 test; 24 no-answer: 12 dev / 12 test):
  A. Dense-only (Xenova/all-MiniLM-L6-v2 + ChromaDB cosine)
  B. BM25-only (SQLite FTS5)
  C. Hybrid RRF (k=60)
  D. Hybrid RRF + Cross-Encoder Reranking (cross-encoder/ms-marco-MiniLM-L6-v2 ONNX)
  E. Hybrid RRF + Reranking + Dev-Calibrated Relevance Filter

Strictly separates dev-split threshold selection from held-out test-split evaluation.
Separates cold-start model loading from warm-query repeated shuffled timings.
Exports JSON results to backend/evaluation/results_phase3b.json.
"""

import json
import math
import os
import platform
import random
import shutil
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

os.environ["STUDYCRAFT_DISABLE_DOTENV"] = "1"
os.environ["GEMINI_API_KEY"] = ""

_EVAL_TMP = tempfile.mkdtemp(prefix="studycraft_eval_p3b_")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_EVAL_TMP) / 'eval_p3b.db'}"
os.environ["STORAGE_DIR"] = str(Path(_EVAL_TMP) / "storage")
os.environ["CHROMA_DIR"] = str(Path(_EVAL_TMP) / "storage" / "chromadb")
os.environ["UPLOAD_DIR"] = str(Path(_EVAL_TMP) / "storage" / "uploads")
os.environ["IMAGES_DIR"] = str(Path(_EVAL_TMP) / "storage" / "images")

from app.core.database import Base, SessionLocal, engine  # noqa: E402
from app.models.db_models import Document, DocumentChunk  # noqa: E402
from app.services.hybrid_retrieval_service import retrieve_chunks  # noqa: E402
from app.services.reranking_service import get_reranker, rerank_candidates  # noqa: E402
from app.services.sparse_retrieval_service import backfill_sparse_index, ensure_fts_schema  # noqa: E402
from app.services.vector_service import get_embedding_function, index_chunks  # noqa: E402
from evaluation.benchmark_phase3b_data import (  # noqa: E402
    ANSWERABLE_QUERIES,
    BENCHMARK_PASSAGES,
    NO_ANSWER_QUERIES,
)


def _dcg_at_k(gains: List[int], k: int) -> float:
    return sum(((2 ** g - 1) / math.log2(idx + 2)) for idx, g in enumerate(gains[:k]))


def _compute_graded_metrics(retrieved_ids: List[str], rel_map: Dict[str, int]) -> Dict[str, float]:
    binary_rels = [1 if cid in rel_map and rel_map[cid] > 0 else 0 for cid in retrieved_ids]
    gains = [int(rel_map.get(cid, 0)) for cid in retrieved_ids]
    n_rel = sum(1 for g in rel_map.values() if g > 0)

    p1 = sum(binary_rels[:1]) / 1.0
    p3 = sum(binary_rels[:3]) / 3.0
    p5 = sum(binary_rels[:5]) / 5.0
    r1 = sum(binary_rels[:1]) / n_rel
    r3 = sum(binary_rels[:3]) / n_rel
    r5 = sum(binary_rels[:5]) / n_rel
    hr1 = 1.0 if sum(binary_rels[:1]) > 0 else 0.0
    hr3 = 1.0 if sum(binary_rels[:3]) > 0 else 0.0
    hr5 = 1.0 if sum(binary_rels[:5]) > 0 else 0.0

    rr = 0.0
    for idx, flag in enumerate(binary_rels, start=1):
        if flag == 1:
            rr = 1.0 / idx
            break

    ideal_gains = sorted(rel_map.values(), reverse=True)
    idcg5 = _dcg_at_k(ideal_gains, 5)
    ndcg5 = (_dcg_at_k(gains, 5) / idcg5) if idcg5 > 0 else 0.0
    return {
        "p1": p1, "p3": p3, "p5": p5,
        "r1": r1, "r3": r3, "r5": r5,
        "hr1": hr1, "hr3": hr3, "hr5": hr5,
        "mrr": rr, "ndcg5": ndcg5,
    }


def _aggregate(rows: List[Dict[str, float]]) -> Dict[str, float]:
    keys = ["p1", "p3", "p5", "r1", "r3", "r5", "hr1", "hr3", "hr5", "mrr", "ndcg5"]
    if not rows:
        return {k: 0.0 for k in keys}
    return {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys}


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil((pct / 100.0) * len(s))) - 1))
    return round(s[idx], 2)


def _compute_filter_metrics(
    ans_top_scores: List[float],
    noans_top_scores: List[float],
    threshold: float,
) -> Dict[str, float]:
    n_ans = len(ans_top_scores)
    n_noans = len(noans_top_scores)
    tp = sum(1 for s in ans_top_scores if s >= threshold)  # accepted answerable
    fn = n_ans - tp                                         # falsely rejected answerable
    tn = sum(1 for s in noans_top_scores if s < threshold)  # rejected no-answer
    fp = n_noans - tn                                       # falsely accepted no-answer

    total = n_ans + n_noans
    accepted = tp + fp
    rejection_rate = (tn / n_noans) if n_noans > 0 else 0.0
    false_rejection_rate = (fn / n_ans) if n_ans > 0 else 0.0
    accept_precision = (tp / accepted) if accepted > 0 else 1.0
    accept_recall = (tp / n_ans) if n_ans > 0 else 0.0
    coverage = (accepted / total) if total > 0 else 0.0
    risk = (fp / accepted) if accepted > 0 else 0.0
    # Balanced F1 between accepting answerable and rejecting no-answer
    bal_acc = 0.5 * (rejection_rate + (1.0 - false_rejection_rate))
    return {
        "threshold": round(threshold, 2),
        "no_answer_rejection_rate": round(rejection_rate, 4),
        "false_rejection_rate": round(false_rejection_rate, 4),
        "evidence_acceptance_precision": round(accept_precision, 4),
        "evidence_acceptance_recall": round(accept_recall, 4),
        "coverage": round(coverage, 4),
        "risk": round(risk, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
    }


def _seed_corpus() -> Dict[str, Any]:
    Base.metadata.create_all(bind=engine)
    ensure_fts_schema(engine)
    db = SessionLocal()
    chroma_chunks: List[Dict[str, Any]] = []
    try:
        for doc_id, fname, title in [
            ("doc_net", "computer_networks.pdf", "Computer Networks"),
            ("doc_os", "operating_systems.pdf", "Operating Systems"),
            ("doc_ml", "machine_learning.pdf", "Machine Learning"),
        ]:
            db.add(Document(
                id=doc_id, filename=fname, display_title=title,
                file_size=4096, page_count=36, status="ready",
                indexing_status="indexed", chunk_count=36,
            ))

        for item in BENCHMARK_PASSAGES:
            cid = item["id"]
            txt = item["text"]
            db.add(DocumentChunk(
                id=cid,
                document_id=item["doc"],
                document_name=item["name"],
                page_number=item["page"],
                page_start=item["page"],
                page_end=item["page"],
                source_pages_json=json.dumps([item["page"]]),
                chunk_index=item["page"] - 1,
                char_count=len(txt),
                word_count=len(txt.split()),
                text_content=txt,
                chapter_title=item["chap"],
                section_title=item["sec"],
                chunking_strategy="benchmark",
                chunking_version="p3b-eval",
            ))
            chroma_chunks.append({
                "chunk_id": cid,
                "document_id": item["doc"],
                "document_name": item["name"],
                "document_title": item["chap"],
                "page_number": item["page"],
                "page_start": item["page"],
                "page_end": item["page"],
                "source_pages": [item["page"]],
                "chunk_index": item["page"] - 1,
                "text": txt,
                "char_count": len(txt),
                "word_count": len(txt.split()),
                "chapter_title": item["chap"],
                "section_title": item["sec"],
                "chunking_strategy": "benchmark",
                "chunking_version": "p3b-eval",
            })
        db.commit()
    finally:
        db.close()

    t_sp0 = time.perf_counter()
    backfill_sparse_index(engine)
    sparse_build_ms = round((time.perf_counter() - t_sp0) * 1000, 2)

    # Measure cold-start loading separately for both ONNX models
    t_emb_cold = time.perf_counter()
    ef = get_embedding_function()
    _ = ef(["cold start warmup"])
    embed_cold_load_ms = round((time.perf_counter() - t_emb_cold) * 1000, 2)

    t_rr_cold = time.perf_counter()
    rr = get_reranker()
    _ = rr.score_pairs("cold start warmup", ["warmup passage text"], batch_size=1)
    rerank_cold_load_ms = round((time.perf_counter() - t_rr_cold) * 1000, 2)

    t_idx0 = time.perf_counter()
    index_chunks(chroma_chunks, validate_tokens=True)
    dense_build_ms = round((time.perf_counter() - t_idx0) * 1000, 2)

    return {
        "sparse_build_ms": sparse_build_ms,
        "dense_build_ms": dense_build_ms,
        "embedding_cold_start_ms": embed_cold_load_ms,
        "reranker_cold_start_ms": rerank_cold_load_ms,
        "reranker_model_load_only_ms": rr.load_duration_ms,
        "reranker_model_name": rr.model_name,
        "reranker_onnx_bytes": 91011230,
    }


def main():
    try:
        build_info = _seed_corpus()
        rng = random.Random(42)

        db = SessionLocal()
        try:
            # 1. Warm up hybrid & reranker pipelines
            retrieve_chunks("TCP congestion control warmup", top_k=5, strategy="hybrid", rerank=True, db=db)

            strategies_cfg = [
                ("dense", "dense", False),
                ("sparse", "sparse", False),
                ("hybrid", "hybrid", False),
                ("hybrid_rerank", "hybrid", True),
            ]

            latencies: Dict[str, List[float]] = {k: [] for k, _, _ in strategies_cfg}
            rerank_only_ms: List[float] = []
            metrics_all: Dict[str, List[Dict[str, float]]] = {k: [] for k, _, _ in strategies_cfg}
            metrics_dev: Dict[str, List[Dict[str, float]]] = {k: [] for k, _, _ in strategies_cfg}
            metrics_test: Dict[str, List[Dict[str, float]]] = {k: [] for k, _, _ in strategies_cfg}
            by_cat: Dict[str, Dict[str, List[Dict[str, float]]]] = {k: defaultdict(list) for k, _, _ in strategies_cfg}

            candidate_recall_20 = 0
            dev_ans_scores: List[float] = []
            test_ans_scores: List[float] = []
            dev_noans_scores: List[float] = []
            test_noans_scores: List[float] = []
            before_after_changes: List[Dict[str, Any]] = []
            per_query_records: List[Dict[str, Any]] = []

            # Repeated shuffled pass for controlled timing (2 passes for rerank speed, 120-264 samples)
            REPEATS = 2
            for rep in range(REPEATS):
                for q in ANSWERABLE_QUERIES:
                    order = list(strategies_cfg)
                    rng.shuffle(order)
                    q_out: Dict[str, Any] = {}
                    for key, strat, do_rerank in order:
                        t0 = time.perf_counter()
                        res = retrieve_chunks(
                            query=q["query"],
                            top_k=5,
                            strategy=strat,
                            dense_k=20,
                            sparse_k=20,
                            rrf_k=60,
                            rerank=do_rerank,
                            candidate_k=20,
                            relevance_filter=False,
                            db=db,
                        )
                        ms = (time.perf_counter() - t0) * 1000
                        latencies[key].append(ms)
                        if key == "hybrid_rerank" and res.get("reranking_duration_ms") is not None:
                            rerank_only_ms.append(float(res["reranking_duration_ms"]))
                        if rep == 0:
                            ids = [r["chunk_id"] for r in res["results"]]
                            m = _compute_graded_metrics(ids, q["rel"])
                            metrics_all[key].append(m)
                            by_cat[key][q["cat"]].append(m)
                            if q["split"] == "dev":
                                metrics_dev[key].append(m)
                            else:
                                metrics_test[key].append(m)
                            q_out[key] = res

                    if rep == 0:
                        # Check candidate pool recall@20 for hybrid before reranking
                        pool = retrieve_chunks(
                            query=q["query"], top_k=20, strategy="hybrid",
                            dense_k=20, sparse_k=20, rrf_k=60, rerank=False, db=db
                        )["results"]
                        pool_ids: Set[str] = {r["chunk_id"] for r in pool}
                        if any(rid in pool_ids for rid in q["rel"]):
                            candidate_recall_20 += 1

                        rr_top = q_out["hybrid_rerank"]["results"]
                        hy_top = q_out["hybrid"]["results"]
                        if rr_top:
                            top_score = float(rr_top[0]["reranker_score"])
                            if q["split"] == "dev":
                                dev_ans_scores.append(top_score)
                            else:
                                test_ans_scores.append(top_score)

                        hy_id1 = hy_top[0]["chunk_id"] if hy_top else None
                        rr_id1 = rr_top[0]["chunk_id"] if rr_top else None
                        if hy_id1 != rr_id1:
                            before_after_changes.append({
                                "id": q["id"],
                                "split": q["split"],
                                "cat": q["cat"],
                                "query": q["query"],
                                "relevant": list(q["rel"].keys()),
                                "hybrid_top1": hy_id1,
                                "hybrid_top3": [r["chunk_id"] for r in hy_top[:3]],
                                "rerank_top1": rr_id1,
                                "rerank_top3": [
                                    {
                                        "id": r["chunk_id"],
                                        "logit": r["reranker_score"],
                                        "from_rank": r.get("pre_rerank_rank"),
                                    }
                                    for r in rr_top[:3]
                                ],
                                "improved_top1": (rr_id1 in q["rel"]) and (hy_id1 not in q["rel"]),
                                "worsened_top1": (hy_id1 in q["rel"]) and (rr_id1 not in q["rel"]),
                            })
                        per_query_records.append({
                            "id": q["id"],
                            "split": q["split"],
                            "cat": q["cat"],
                            "hybrid_top1": hy_id1,
                            "rerank_top1": rr_id1,
                            "top_logit": rr_top[0]["reranker_score"] if rr_top else None,
                            "hy_rr": round(_compute_graded_metrics([r["chunk_id"] for r in hy_top], q["rel"])["mrr"], 4),
                            "rr_rr": round(_compute_graded_metrics([r["chunk_id"] for r in rr_top], q["rel"])["mrr"], 4),
                        })

            # Evaluate 24 no-answer queries
            noans_sparse_zero = 0
            noans_details = []
            for q in NO_ANSWER_QUERIES:
                sp = retrieve_chunks(query=q["query"], top_k=5, strategy="sparse", rerank=False, db=db)
                if sp["total_results"] == 0:
                    noans_sparse_zero += 1
                rr_res = retrieve_chunks(
                    query=q["query"], top_k=5, strategy="hybrid",
                    dense_k=20, sparse_k=20, rrf_k=60, rerank=True,
                    candidate_k=20, relevance_filter=False, db=db,
                )
                top_logit = float(rr_res["results"][0]["reranker_score"]) if rr_res["results"] else -999.0
                top_cos = rr_res["results"][0].get("dense_similarity") if rr_res["results"] else None
                if q["split"] == "dev":
                    dev_noans_scores.append(top_logit)
                else:
                    test_noans_scores.append(top_logit)
                noans_details.append({
                    "id": q["id"], "split": q["split"], "cat": q["cat"],
                    "query": q["query"], "top_logit": round(top_logit, 4),
                    "top_dense_cosine": top_cos,
                    "sparse_results": sp["total_results"],
                })

            # 2. Dev-split threshold calibration (NEVER touch test split during selection!)
            grid = [round(-6.0 + 0.5 * i, 2) for i in range(25)]  # -6.0 .. +6.0
            dev_sweep = [_compute_filter_metrics(dev_ans_scores, dev_noans_scores, th) for th in grid]
            # Pick best balanced accuracy; tie-break preferring lower false rejection rate
            best_dev = max(
                dev_sweep,
                key=lambda row: (row["balanced_accuracy"], -row["false_rejection_rate"], row["threshold"]),
            )
            chosen_threshold = best_dev["threshold"]
            heldout_test_filter = _compute_filter_metrics(test_ans_scores, test_noans_scores, chosen_threshold)

            # Evaluate Strategy E (Hybrid + Rerank + Chosen Threshold) on ALL & TEST splits
            e_all, e_dev, e_test = [], [], []
            for q in ANSWERABLE_QUERIES:
                res_e = retrieve_chunks(
                    query=q["query"], top_k=5, strategy="hybrid",
                    dense_k=20, sparse_k=20, rrf_k=60, rerank=True,
                    candidate_k=20, relevance_filter=True,
                    relevance_threshold=chosen_threshold, db=db,
                )
                m_e = _compute_graded_metrics([r["chunk_id"] for r in res_e["results"]], q["rel"])
                e_all.append(m_e)
                if q["split"] == "dev":
                    e_dev.append(m_e)
                else:
                    e_test.append(m_e)

            # 3. Candidate pool size sweep (5, 10, 20) on test split for latency vs quality
            pool_sweep = {}
            for ck in (5, 10, 20):
                p_lat, p_rows = [], []
                for q in ANSWERABLE_QUERIES:
                    if q["split"] != "test":
                        continue
                    t0 = time.perf_counter()
                    res_p = retrieve_chunks(
                        query=q["query"], top_k=5, strategy="hybrid",
                        dense_k=max(20, ck), sparse_k=max(20, ck), rrf_k=60,
                        rerank=True, candidate_k=ck, relevance_filter=False, db=db,
                    )
                    p_lat.append((time.perf_counter() - t0) * 1000)
                    p_rows.append(_compute_graded_metrics([r["chunk_id"] for r in res_p["results"]], q["rel"]))
                pool_sweep[str(ck)] = {
                    "candidate_k": ck,
                    "test_metrics": _aggregate(p_rows),
                    "median_ms": round(statistics.median(p_lat), 2),
                    "p95_ms": _percentile(p_lat, 95),
                }

            # 4. Batch size latency sweep (batch_size 1, 4, 8, 16) on 20 candidate pairs
            sample_q = ANSWERABLE_QUERIES[0]["query"]
            sample_passages = [p["text"] for p in BENCHMARK_PASSAGES[:20]]
            rr = get_reranker()
            batch_sweep = {}
            for bs in (1, 4, 8, 16):
                runs = []
                for _ in range(5):
                    tb = time.perf_counter()
                    rr.score_pairs(sample_q, sample_passages, batch_size=bs)
                    runs.append((time.perf_counter() - tb) * 1000)
                batch_sweep[str(bs)] = {
                    "batch_size": bs,
                    "pairs": 20,
                    "median_ms": round(statistics.median(runs), 2),
                    "p95_ms": _percentile(runs, 95),
                }
        finally:
            db.close()

        summary = {
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "cpu_count": os.cpu_count(),
                "random_seed": 42,
                "repeats_per_query": 2,
            },
            "dataset": {
                "domains": ["Computer Networks", "Operating Systems", "Machine Learning"],
                "passages": len(BENCHMARK_PASSAGES),
                "answerable_queries": len(ANSWERABLE_QUERIES),
                "dev_answerable": sum(1 for q in ANSWERABLE_QUERIES if q["split"] == "dev"),
                "test_answerable": sum(1 for q in ANSWERABLE_QUERIES if q["split"] == "test"),
                "no_answer_queries": len(NO_ANSWER_QUERIES),
                "dev_no_answer": sum(1 for q in NO_ANSWER_QUERIES if q["split"] == "dev"),
                "test_no_answer": sum(1 for q in NO_ANSWER_QUERIES if q["split"] == "test"),
                "candidate_recall_at_20": round(candidate_recall_20 / len(ANSWERABLE_QUERIES), 4),
            },
            "build_and_models": build_info,
            "strategies": {
                key: {
                    "aggregate": _aggregate(metrics_all[key]),
                    "dev": _aggregate(metrics_dev[key]),
                    "test": _aggregate(metrics_test[key]),
                    "by_category": {cat: _aggregate(vals) for cat, vals in sorted(by_cat[key].items())},
                    "latency_ms": {
                        "samples": len(latencies[key]),
                        "median": round(statistics.median(latencies[key]), 2),
                        "p95": _percentile(latencies[key], 95),
                        "mean": round(statistics.mean(latencies[key]), 2),
                    },
                }
                for key, _, _ in strategies_cfg
            },
            "reranker_only_latency_ms": {
                "samples": len(rerank_only_ms),
                "median": round(statistics.median(rerank_only_ms), 2),
                "p95": _percentile(rerank_only_ms, 95),
                "mean": round(statistics.mean(rerank_only_ms), 2),
            },
            "relevance_filtering": {
                "chosen_threshold_from_dev": chosen_threshold,
                "dev_metrics_at_chosen": best_dev,
                "heldout_test_metrics_at_chosen": heldout_test_filter,
                "dev_sweep": dev_sweep,
                "strategy_e_hybrid_rerank_filtered": {
                    "aggregate": _aggregate(e_all),
                    "dev": _aggregate(e_dev),
                    "test": _aggregate(e_test),
                },
                "sparse_no_answer_zero_results": f"{noans_sparse_zero}/{len(NO_ANSWER_QUERIES)}",
                "no_answer_details": noans_details,
            },
            "candidate_pool_sweep": pool_sweep,
            "batch_size_sweep": batch_sweep,
            "before_after_top1_changes": before_after_changes,
            "per_query": per_query_records,
        }

        out_path = Path(__file__).resolve().parent / "results_phase3b.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        compact = {
            "candidate_recall_at_20": summary["dataset"]["candidate_recall_at_20"],
            "build_and_models": build_info,
            "strategies": {
                k: {
                    "agg": summary["strategies"][k]["aggregate"],
                    "test": summary["strategies"][k]["test"],
                    "lat_ms": summary["strategies"][k]["latency_ms"],
                }
                for k, _, _ in strategies_cfg
            },
            "strategy_e_test": summary["relevance_filtering"]["strategy_e_hybrid_rerank_filtered"]["test"],
            "reranker_only_latency_ms": summary["reranker_only_latency_ms"],
            "chosen_threshold": chosen_threshold,
            "dev_filter": best_dev,
            "test_filter": heldout_test_filter,
            "top1_changes_count": len(before_after_changes),
            "improved_top1": sum(1 for c in before_after_changes if c["improved_top1"]),
            "worsened_top1": sum(1 for c in before_after_changes if c["worsened_top1"]),
            "pool_sweep": pool_sweep,
            "batch_sweep": batch_sweep,
        }
        print(json.dumps(compact, indent=2))
    finally:
        engine.dispose()
        shutil.rmtree(_EVAL_TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
