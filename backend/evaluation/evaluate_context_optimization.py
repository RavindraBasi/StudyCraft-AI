"""
Controlled Phase 3C Ablation & Performance Evaluation Harness.

Evaluates on the Phase 3B 108-passage / 90-query synthetic academic benchmark
(66 answerable: 33 dev / 33 test; 24 no-answer: 12 dev / 12 test).
NOTE: Disclosed honestly as synthetic academic material (no licensed external
real-textbook corpus is bundled in this repository).

Compares:
  A. Hybrid + Reranking (Phase 3B baseline)
  B. Query normalisation & acronym expansion + Hybrid + Reranking
  C. Multi-query variant retrieval + Hybrid + Reranking
  D. Hybrid + Reranking + Context deduplication
  E. Hybrid + Reranking + MMR (lambda sweep 0.5, 0.7, 0.9) + Token budgeting
  F. Complete optimised pipeline (Query opt + Multi-query + Hybrid + Rerank + Context opt)

Also compares:
  - Full-precision ONNX (onnx/model.onnx, 91.0 MB) vs
    Quantized AVX2 ONNX (onnx/model_quint8_avx2.onnx, 23.2 MB)
  - Fixed candidate pools (K=5, 10, 20) vs Adaptive candidate pool
  - Redundant context reduction & strict token budget enforcement

Exports results to backend/evaluation/results_phase3c.json.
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
from pathlib import Path
from typing import Any, Dict, List

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

os.environ["STUDYCRAFT_DISABLE_DOTENV"] = "1"
os.environ["STUDYCRAFT_DISABLE_MODEL_DOWNLOAD"] = "1"
os.environ["GEMINI_API_KEY"] = ""

_EVAL_TMP = tempfile.mkdtemp(prefix="studycraft_eval_p3c_")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_EVAL_TMP) / 'eval_p3c.db'}"
os.environ["STORAGE_DIR"] = str(Path(_EVAL_TMP) / "storage")
os.environ["CHROMA_DIR"] = str(Path(_EVAL_TMP) / "storage" / "chromadb")
os.environ["UPLOAD_DIR"] = str(Path(_EVAL_TMP) / "storage" / "uploads")
os.environ["IMAGES_DIR"] = str(Path(_EVAL_TMP) / "storage" / "images")

from app.core.database import Base, SessionLocal, engine  # noqa: E402
from app.models.db_models import Document, DocumentChunk  # noqa: E402
from app.services.context_selection_service import select_context_chunks  # noqa: E402
from app.services.hybrid_retrieval_service import retrieve_chunks  # noqa: E402
from app.services.reranking_service import OnnxCrossEncoderReranker, get_reranker  # noqa: E402
from app.services.sparse_retrieval_service import backfill_sparse_index, ensure_fts_schema  # noqa: E402
from app.services.vector_service import get_embedding_function, index_chunks  # noqa: E402
from evaluation.benchmark_phase3b_data import (  # noqa: E402
    ANSWERABLE_QUERIES,
    BENCHMARK_PASSAGES,
    NO_ANSWER_QUERIES,
)
from evaluation.evaluate_reranking import (  # noqa: E402
    _aggregate,
    _compute_filter_metrics,
    _compute_graded_metrics,
    _percentile,
)


def _seed_corpus() -> None:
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
                chunking_version="p3c-eval",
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
                "chunking_version": "p3c-eval",
            })
        db.commit()
    finally:
        db.close()

    backfill_sparse_index(engine)
    ef = get_embedding_function()
    _ = ef(["warmup"])
    index_chunks(chroma_chunks, validate_tokens=True)
    rr = get_reranker()
    _ = rr.score_pairs("warmup", ["warmup passage"], batch_size=1)


def _multi_concept_coverage(retrieved_ids: List[str], rel_map: Dict[str, int]) -> float:
    rel_keys = set(rel_map.keys())
    if len(rel_keys) <= 1:
        return 1.0 if (rel_keys & set(retrieved_ids)) else 0.0
    return len(rel_keys & set(retrieved_ids)) / len(rel_keys)


def _benchmark_reranker_variant(onnx_filename: str, db, sample_queries) -> Dict[str, Any]:
    """Compare full-precision vs quantized ONNX reranker artifact cleanly."""
    try:
        t_load0 = time.perf_counter()
        rr = OnnxCrossEncoderReranker(onnx_filename=onnx_filename)
        load_ms = round((time.perf_counter() - t_load0) * 1000, 2)
        # Warmup
        _ = rr.score_pairs("warmup query", ["warmup text"], batch_size=1)
    except Exception as exc:
        return {"available": False, "onnx_file": onnx_filename, "error": str(exc)}

    lat_ms = []
    rows = []
    ans_logits = []
    noans_logits = []

    for q in sample_queries:
        pool = retrieve_chunks(
            query=q["query"], top_k=20, strategy="hybrid",
            rerank=False, context_optimization=False, db=db,
        )["results"]
        passages = [f"{p.get('chapter_title', '')} — {p.get('section_title', '')}: {p['text']}" for p in pool]
        t0 = time.perf_counter()
        scores, _ = rr.score_pairs(q["query"], passages, batch_size=8)
        lat_ms.append((time.perf_counter() - t0) * 1000)

        paired = sorted(zip(scores, pool), key=lambda x: -x[0])
        ids = [p["chunk_id"] for _, p in paired[:5]]
        rows.append(_compute_graded_metrics(ids, q["rel"]))
        if paired:
            ans_logits.append(float(paired[0][0]))

    for nq in NO_ANSWER_QUERIES:
        pool = retrieve_chunks(
            query=nq["query"], top_k=20, strategy="hybrid",
            rerank=False, context_optimization=False, db=db,
        )["results"]
        passages = [f"{p.get('chapter_title', '')} — {p.get('section_title', '')}: {p['text']}" for p in pool]
        scores, _ = rr.score_pairs(nq["query"], passages, batch_size=8)
        noans_logits.append(float(max(scores)) if scores else -999.0)

    # Size on disk from HF cache
    from huggingface_hub import hf_hub_download
    fpath = hf_hub_download(repo_id=rr.model_name, filename=onnx_filename, local_files_only=True)
    size_bytes = os.path.getsize(fpath)

    return {
        "available": True,
        "onnx_file": onnx_filename,
        "size_bytes": size_bytes,
        "load_ms": load_ms,
        "test_metrics": _aggregate(rows),
        "median_rerank_ms": round(statistics.median(lat_ms), 2),
        "p95_rerank_ms": _percentile(lat_ms, 95),
        "filter_at_minus_2": _compute_filter_metrics(ans_logits, noans_logits, -2.0),
        "min_ans_logit": round(min(ans_logits), 4) if ans_logits else None,
        "max_noans_logit": round(max(noans_logits), 4) if noans_logits else None,
    }


def main():
    try:
        _seed_corpus()
        db = SessionLocal()
        rng = random.Random(42)

        try:
            configs = [
                ("A_hybrid_rerank", dict(strategy="hybrid", rerank=True, query_optimization=False, multi_query=False, context_optimization=False, mmr=False)),
                ("B_qopt_hybrid_rerank", dict(strategy="hybrid", rerank=True, query_optimization=True, multi_query=False, context_optimization=False, mmr=False)),
                ("C_multiquery_hybrid_rerank", dict(strategy="hybrid", rerank=True, query_optimization=True, multi_query=True, context_optimization=False, mmr=False)),
                ("D_hybrid_rerank_dedup", dict(strategy="hybrid", rerank=True, query_optimization=False, multi_query=False, context_optimization=True, mmr=False)),
                ("E_hybrid_rerank_mmr07_budget", dict(strategy="hybrid", rerank=True, query_optimization=False, multi_query=False, context_optimization=True, mmr=True, mmr_lambda=0.7, context_token_budget=1200)),
                ("F_full_optimized", dict(strategy="hybrid", rerank=True, query_optimization=True, multi_query=True, context_optimization=True, mmr=True, mmr_lambda=0.7, context_token_budget=1200)),
            ]

            ablation_results: Dict[str, Any] = {}
            metrics_map = {name: [] for name, _ in configs}
            mc_cov = {name: [] for name, _ in configs}
            lat_map = {name: [] for name, _ in configs}
            div_map = {name: [] for name, _ in configs}
            tok_map = {name: [] for name, _ in configs}
            budget_viol = {name: 0 for name, _ in configs}

            test_queries = [q for q in ANSWERABLE_QUERIES if q["split"] == "test"]

            # Warmup pass
            retrieve_chunks("TCP congestion warmup", top_k=5, strategy="hybrid", rerank=True, query_optimization=True, multi_query=True, context_optimization=True, mmr=True, db=db)

            # Controlled shuffled pass over held-out test split (n=33 queries)
            for q in test_queries:
                order = list(configs)
                rng.shuffle(order)
                for name, kwargs in order:
                    t0 = time.perf_counter()
                    res = retrieve_chunks(query=q["query"], top_k=5, candidate_k=20, db=db, **kwargs)
                    lat_map[name].append((time.perf_counter() - t0) * 1000)
                    ids = [r["chunk_id"] for r in res["results"]]
                    metrics_map[name].append(_compute_graded_metrics(ids, q["rel"]))
                    mc_cov[name].append(_multi_concept_coverage(ids, q["rel"]))
                    if res.get("avg_pairwise_similarity") is not None:
                        div_map[name].append(res["avg_pairwise_similarity"])
                    if res.get("estimated_context_tokens") is not None:
                        tok_map[name].append(res["estimated_context_tokens"])
                    if res.get("context_budget_tokens") and res.get("estimated_context_tokens"):
                        if res["estimated_context_tokens"] > res["context_budget_tokens"]:
                            budget_viol[name] += 1

            for name, _ in configs:
                ablation_results[name] = {
                    "test_metrics": _aggregate(metrics_map[name]),
                    "multi_concept_coverage": round(sum(mc_cov[name]) / len(mc_cov[name]), 4),
                    "avg_pairwise_similarity": round(sum(div_map[name]) / len(div_map[name]), 4) if div_map[name] else None,
                    "avg_est_context_tokens": round(sum(tok_map[name]) / len(tok_map[name]), 1) if tok_map[name] else None,
                    "budget_violations": budget_viol[name],
                    "samples": len(lat_map[name]),
                    "median_ms": round(statistics.median(lat_map[name]), 2),
                    "p95_ms": _percentile(lat_map[name], 95),
                }

            # Adaptive candidate pool test vs fixed K=5, 10, 20
            pool_cmp = {}
            for label, ck, adapt in [("fixed_5", 5, False), ("fixed_10", 10, False), ("fixed_20", 20, False), ("adaptive", None, True)]:
                p_lat, p_m, used_ks = [], [], []
                for q in test_queries:
                    t0 = time.perf_counter()
                    res = retrieve_chunks(
                        query=q["query"], top_k=5, strategy="hybrid", rerank=True,
                        candidate_k=ck, adaptive_candidate_pool=adapt, context_optimization=False, db=db,
                    )
                    p_lat.append((time.perf_counter() - t0) * 1000)
                    used_ks.append(res["candidate_pool_size_used"])
                    p_m.append(_compute_graded_metrics([r["chunk_id"] for r in res["results"]], q["rel"]))
                pool_cmp[label] = {
                    "avg_pool_k": round(sum(used_ks) / len(used_ks), 1),
                    "test_metrics": _aggregate(p_m),
                    "median_ms": round(statistics.median(p_lat), 2),
                    "p95_ms": _percentile(p_lat, 95),
                }

            # Controlled MMR lambda sweep on dev split
            dev_queries = [q for q in ANSWERABLE_QUERIES if q["split"] == "dev"]
            mmr_sweep = {}
            for lam in (0.5, 0.7, 0.9):
                m_rows, sims, covs = [], [], []
                for q in dev_queries:
                    res = retrieve_chunks(
                        query=q["query"], top_k=5, strategy="hybrid", rerank=True,
                        context_optimization=True, mmr=True, mmr_lambda=lam, db=db,
                    )
                    ids = [r["chunk_id"] for r in res["results"]]
                    m_rows.append(_compute_graded_metrics(ids, q["rel"]))
                    covs.append(_multi_concept_coverage(ids, q["rel"]))
                    if res.get("avg_pairwise_similarity") is not None:
                        sims.append(res["avg_pairwise_similarity"])
                mmr_sweep[str(lam)] = {
                    "lambda": lam,
                    "dev_metrics": _aggregate(m_rows),
                    "multi_concept_coverage": round(sum(covs) / len(covs), 4),
                    "avg_pairwise_similarity": round(sum(sims) / len(sims), 4) if sims else None,
                }

            # Quantized vs Full-Precision ONNX reranker comparison (test split + all 24 no-answer)
            fp32_cmp = _benchmark_reranker_variant("onnx/model.onnx", db, test_queries)
            int8_cmp = _benchmark_reranker_variant("onnx/model_quint8_avx2.onnx", db, test_queries)

            # Synthetic near-duplicate context reduction verification
            dup_stress = select_context_chunks(
                candidates=[
                    {"chunk_id": "c1", "text": "TCP flow control uses receiver advertised window rwnd to prevent buffer overflow.", "reranker_score": 8.0, "page_number": 1},
                    {"chunk_id": "c1", "text": "TCP flow control uses receiver advertised window rwnd to prevent buffer overflow.", "reranker_score": 8.0, "page_number": 1},
                    {"chunk_id": "c2", "text": "TCP flow control uses the receiver advertised window rwnd to prevent buffer overflow.", "reranker_score": 7.5, "page_number": 1},
                    {"chunk_id": "c3", "text": "TCP congestion control protects intermediate routers using congestion window cwnd.", "reranker_score": 6.0, "page_number": 2},
                ],
                query="TCP flow and congestion control",
                max_chunks=4,
                enable_dedup=True,
                near_dup_threshold=0.85,
            )
            dup_summary = {
                "input_chunks": 4,
                "selected_count": dup_stress["selected_count"],
                "duplicate_removed_count": dup_stress["duplicate_removed_count"],
                "kept_ids": [c["chunk_id"] for c in dup_stress["selected_chunks"]],
            }
        finally:
            db.close()

        output = {
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "cpu_count": os.cpu_count(),
                "random_seed": 42,
            },
            "dataset_note": "Synthetic 108-passage academic benchmark (real-textbook PDFs not bundled in repo).",
            "ablations_test_split": ablation_results,
            "candidate_pool_comparison": pool_cmp,
            "mmr_lambda_sweep_dev": mmr_sweep,
            "onnx_quantization_comparison": {
                "full_precision": fp32_cmp,
                "quantized_quint8_avx2": int8_cmp,
            },
            "duplicate_stress_test": dup_summary,
        }

        out_path = Path(__file__).resolve().parent / "results_phase3c.json"
        out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(json.dumps(output, indent=2))
    finally:
        engine.dispose()
        shutil.rmtree(_EVAL_TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
