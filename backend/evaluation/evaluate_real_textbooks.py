"""
Phase 7 Real Open-Licensed Textbook Evaluation.

Evaluates the actual StudyCraft AI ingestion, cleaning, structure detection,
chunking, sparse/dense/hybrid/rerank retrieval, and figure extraction pipelines on
REAL downloaded open-licensed academic textbook PDFs stored in gitignored
`backend/evaluation/real_corpus/`:
  1. Think OS: A Brief Introduction to Operating Systems (Allen B. Downey)
     License: CC BY-NC-SA (free non-commercial academic evaluation)
  2. Computer Networking: Principles, Protocols and Practice (CNP3-2021, Olivier Bonaventure)
     License: CC BY-SA (open textbook)

Uses isolated temporary SQLite DB, storage, and ChromaDB. Never touches user DB or
sends textbook contents to external APIs.
"""

import hashlib
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ["STUDYCRAFT_DISABLE_DOTENV"] = "1"
os.environ["GEMINI_API_KEY"] = ""
os.environ["STUDYCRAFT_DISABLE_MODEL_DOWNLOAD"] = "1"

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import chromadb
import pymupdf
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.services.figure_intelligence_service as fig_svc
import app.services.vector_service as vec_svc
import app.services.visual_retrieval_service as vret_svc
from app.core.database import Base
from app.models.db_models import Document, DocumentChunk
from app.services.chunking_service import chunk_document_pages
from app.services.document_structure_service import detect_document_structure
from app.services.figure_intelligence_service import extract_figures_with_intelligence
from app.services.hybrid_retrieval_service import retrieve_chunks
from app.services.metadata_service import compute_file_sha256, extract_pdf_metadata
from app.services.pdf_service import extract_pages_from_pdf
from app.services.sparse_retrieval_service import sync_document_sparse_index
from app.services.text_cleaning_service import clean_document_pages
from app.services.vector_service import index_chunks
from app.services.visual_retrieval_service import index_document_figures, search_figures
from evaluation.metrics import aggregate_retrieval_metrics, latency_stats
from evaluation.reproducibility import capture_metadata, export_csv, export_json

CORPUS_DIR = Path(__file__).resolve().parent / "real_corpus"

# Verified conceptual keyword queries paired with target real-textbook topic terms
# (passage-level relevance determined by explicit ground-truth term co-occurrence inside
#  the retrieved textbook text — explicitly labelled `programmatically_constructed`.)
REAL_QUERIES = [
    # Think OS (Operating Systems)
    ("thinkos", "virtual memory address space page table", ["virtual", "address", "page"]),
    ("thinkos", "process isolation and fork system call", ["process", "fork"]),
    ("thinkos", "dynamic memory allocation malloc and free", ["malloc", "free"]),
    ("thinkos", "CPU caching spatial and temporal locality", ["cache", "locality"]),
    ("thinkos", "multitasking context switch scheduling", ["context", "schedule"]),
    ("thinkos", "mutex semaphore thread synchronization", ["mutex", "thread"]),
    ("thinkos", "compilation preprocessing linking executable", ["compile", "link"]),
    ("thinkos", "file system blocks metadata disk performance", ["file", "block", "disk"]),
    ("thinkos", "bits bytes two's complement floating point", ["bit", "byte"]),
    ("thinkos", "unanswerable: photosynthesis chloroplast chlorophyll", []),
    # CNP3-2021 (Computer Networks)
    ("cnp3", "TCP three-way handshake SYN ACK connection", ["tcp", "syn", "ack"]),
    ("cnp3", "DNS domain name hierarchy resolver cache", ["dns", "domain", "resolver"]),
    ("cnp3", "HTTP request response header status code", ["http", "request", "response"]),
    ("cnp3", "UDP datagram port checksum best effort", ["udp", "datagram", "port"]),
    ("cnp3", "IPv6 128-bit address header packet forwarding", ["ipv6", "address"]),
    ("cnp3", "BGP autonomous system AS path inter-domain routing", ["bgp", "autonomous"]),
    ("cnp3", "OSPF link state Dijkstra shortest path routing", ["ospf", "dijkstra"]),
    ("cnp3", "TLS encryption certificate handshake security", ["tls", "certificate"]),
    ("cnp3", "congestion control window AIMD packet loss", ["congestion", "window"]),
    ("cnp3", "unanswerable: tectonic magma subduction volcano", []),
]

BOOK_SPECS = [
    {
        "key": "thinkos",
        "filename": "thinkos.pdf",
        "title": "Think OS: A Brief Introduction to Operating Systems",
        "authors": "Allen B. Downey",
        "license": "CC BY-NC-SA 3.0 (non-commercial evaluation)",
        "source_url": "https://greenteapress.com/thinkos/thinkos.pdf",
        "max_pages": 100,
    },
    {
        "key": "cnp3",
        "filename": "CNP3-2021.pdf",
        "title": "Computer Networking: Principles, Protocols and Practice (3rd draft)",
        "authors": "Olivier Bonaventure",
        "license": "CC BY-SA (open textbook)",
        "source_url": "https://github.com/cnp3/ebook/releases/download/draft-3rd/CNP3-2021.pdf",
        "max_pages": 80,  # Representative first 80 pages to bound CPU indexing time
    },
]


def _slice_pdf(src: Path, dst: Path, max_pages: int) -> int:
    d = pymupdf.open(str(src))
    total = len(d)
    take = min(total, max_pages)
    if take < total:
        out = pymupdf.open()
        out.insert_pdf(d, from_page=0, to_page=take - 1)
        out.save(str(dst))
        out.close()
    else:
        dst.write_bytes(src.read_bytes())
    d.close()
    return total


def run_real_textbook_evaluation() -> Dict[str, Any]:
    available = [b for b in BOOK_SPECS if (CORPUS_DIR / b["filename"]).exists()]
    if not available:
        return {"status": "blocked", "reason": f"No open-licensed PDFs found in {CORPUS_DIR}"}

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        storage_dir = tmp_path / "storage"
        images_dir = storage_dir / "images"
        chroma_dir = tmp_path / "chroma"
        for p in (storage_dir, images_dir, chroma_dir):
            p.mkdir(parents=True, exist_ok=True)

        db_path = tmp_path / "real_eval.db"
        engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=engine)
        Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)

        orig_fig_s, orig_fig_i = fig_svc.STORAGE_DIR, fig_svc.IMAGES_DIR
        orig_vc, orig_vr = vec_svc.get_chroma_client, vret_svc.get_chroma_client
        chroma_client = chromadb.PersistentClient(path=str(chroma_dir))
        fig_svc.STORAGE_DIR, fig_svc.IMAGES_DIR = storage_dir, images_dir
        vec_svc.get_chroma_client = lambda: chroma_client
        vret_svc.get_chroma_client = lambda: chroma_client

        books_report: List[Dict[str, Any]] = []
        chunk_lookup: Dict[str, str] = {}
        chunk_doc_map: Dict[str, str] = {}
        doc_ids: Dict[str, str] = {}
        figs_by_doc: Dict[str, List[Dict[str, Any]]] = {}

        try:
            with Session() as db:
                for b in available:
                    full_path = CORPUS_DIR / b["filename"]
                    full_sha = compute_file_sha256(full_path)
                    eval_pdf = tmp_path / f"slice_{b['filename']}"
                    total_pages = _slice_pdf(full_path, eval_pdf, b["max_pages"])

                    t_ext0 = time.perf_counter()
                    meta = extract_pdf_metadata(eval_pdf, b["filename"])
                    raw_pages = extract_pages_from_pdf(eval_pdf)
                    ext_ms = (time.perf_counter() - t_ext0) * 1000

                    t_cln0 = time.perf_counter()
                    cleaned = clean_document_pages(raw_pages)
                    cln_ms = (time.perf_counter() - t_cln0) * 1000

                    t_str0 = time.perf_counter()
                    cleaned_map = {p["page_number"]: p for p in cleaned["pages"]}
                    struct_pages = [
                        {**p, "text_content": cleaned_map.get(p["page_number"], {}).get("cleaned_text") or p["text_content"]}
                        for p in raw_pages
                    ]
                    struct = detect_document_structure(eval_pdf, struct_pages)
                    str_ms = (time.perf_counter() - t_str0) * 1000

                    t_chk0 = time.perf_counter()
                    doc_id = f"real_{b['key']}"
                    doc_ids[b["key"]] = doc_id
                    chunks = chunk_document_pages(
                        pages_data=struct_pages,
                        document_name=b["filename"],
                        doc_id=doc_id,
                        document_title=meta.get("display_title") or b["title"],
                    )
                    chk_ms = (time.perf_counter() - t_chk0) * 1000

                    db.add(Document(
                        id=doc_id,
                        filename=b["filename"],
                        display_title=b["title"],
                        file_size=full_path.stat().st_size,
                        page_count=len(raw_pages),
                        status="ready",
                        indexing_status="indexed",
                        content_hash=full_sha,
                    ))
                    for c in chunks:
                        c["document_id"] = doc_id
                        chunk_lookup[c["chunk_id"]] = c["text"]
                        chunk_doc_map[c["chunk_id"]] = doc_id
                        db.add(DocumentChunk(
                            id=c["chunk_id"],
                            document_id=doc_id,
                            document_name=b["filename"],
                            page_number=c["page_number"],
                            chunk_index=c["chunk_index"],
                            char_count=c["char_count"],
                            word_count=c["word_count"],
                            text_content=c["text"],
                            token_count=c.get("token_count"),
                            chapter_title=c.get("chapter_title"),
                            section_title=c.get("section_title"),
                        ))
                    db.commit()

                    t_den0 = time.perf_counter()
                    index_chunks(chunks, validate_tokens=True)
                    den_ms = (time.perf_counter() - t_den0) * 1000

                    t_sp0 = time.perf_counter()
                    sync_document_sparse_index(db, doc_id)
                    db.commit()
                    sp_ms = (time.perf_counter() - t_sp0) * 1000

                    # Real figure extraction (raster + conservative vector)
                    t_fig0 = time.perf_counter()
                    fig_res = extract_figures_with_intelligence(eval_pdf, doc_id, raw_pages, enable_vector_extraction=True)
                    fig_ms = (time.perf_counter() - t_fig0) * 1000
                    figs_by_doc[b["key"]] = fig_res["figures"]
                    t_fidx0 = time.perf_counter()
                    fidx = index_document_figures(doc_id, fig_res["figures"])
                    fidx_ms = (time.perf_counter() - t_fidx0) * 1000

                    raw_chars = sum(len(p["text_content"]) for p in raw_pages)
                    clean_chars = sum(len(p.get("cleaned_text") or "") for p in cleaned["pages"])
                    books_report.append({
                        "key": b["key"],
                        "title": b["title"],
                        "authors": b["authors"],
                        "license": b["license"],
                        "source_url": b["source_url"],
                        "file_size_bytes": full_path.stat().st_size,
                        "sha256": full_sha,
                        "full_pdf_pages": total_pages,
                        "evaluated_pages": len(raw_pages),
                        "raw_chars": raw_chars,
                        "cleaned_chars": clean_chars,
                        "removed_hf_count": cleaned.get("removed_hf_count", 0),
                        "chapter_count": struct.get("chapter_count", 0),
                        "section_count": struct.get("section_count", 0),
                        "chunk_count": len(chunks),
                        "avg_chunk_tokens": round(statistics.mean(c["token_count"] for c in chunks), 1) if chunks else 0.0,
                        "max_chunk_tokens": max((c["token_count"] for c in chunks), default=0),
                        "figures_extracted": fig_res["stats"]["extracted"],
                        "figures_raster": fig_res["stats"]["raster"],
                        "figures_vector": fig_res["stats"]["vector"],
                        "figures_filtered": fig_res["stats"]["filtered"],
                        "figures_with_captions": fig_res["stats"]["with_captions"],
                        "figures_duplicate_bytes": fig_res["stats"]["exact_duplicates"],
                        "figures_indexed": fidx["indexed"],
                        "timings_ms": {
                            "extract_text": round(ext_ms, 2),
                            "clean_text": round(cln_ms, 2),
                            "structure_detect": round(str_ms, 2),
                            "chunk": round(chk_ms, 2),
                            "dense_index": round(den_ms, 2),
                            "sparse_index": round(sp_ms, 2),
                            "figure_extract": round(fig_ms, 2),
                            "figure_index": round(fidx_ms, 2),
                        },
                    })

                # Retrieval evaluation across real textbook chunks
                modes = [
                    ("dense", {"strategy": "dense", "rerank": False, "query_optimization": False, "context_optimization": False}),
                    ("sparse", {"strategy": "sparse", "rerank": False, "query_optimization": False, "context_optimization": False}),
                    ("hybrid", {"strategy": "hybrid", "rerank": False, "query_optimization": False, "context_optimization": False}),
                    ("hybrid_rerank", {"strategy": "hybrid", "rerank": True, "query_optimization": False, "context_optimization": False}),
                    ("hybrid_rerank_full", {"strategy": "hybrid", "rerank": True, "query_optimization": True, "context_optimization": True}),
                ]
                retrieval_results = []
                for mname, opts in modes:
                    q_recs = []
                    lats = []
                    for bkey, query, req_terms in REAL_QUERIES:
                        if bkey not in doc_ids:
                            continue
                        did = doc_ids[bkey]
                        # Build ground-truth relevant chunk IDs for this query inside this real PDF
                        rel_ids = set()
                        if req_terms:
                            for cid, txt in chunk_lookup.items():
                                if chunk_doc_map.get(cid) != did:
                                    continue
                                low = txt.lower()
                                hits = sum(1 for t in req_terms if t in low)
                                if hits >= min(2, len(req_terms)):
                                    rel_ids.add(cid)

                        t0 = time.perf_counter()
                        res = retrieve_chunks(
                            query=query,
                            top_k=5,
                            document_id=did,
                            db=db,
                            **opts,
                        )
                        lats.append((time.perf_counter() - t0) * 1000)
                        ret_ids = [r["chunk_id"] for r in res["results"]]
                        q_recs.append({"query": query, "retrieved_ids": ret_ids, "relevant_ids": list(rel_ids)})

                    agg = aggregate_retrieval_metrics(q_recs, ks=(1, 3, 5), relevance_unit="chunk")
                    agg["method"] = mname
                    agg["latency"] = latency_stats(lats, cold_first=True)
                    retrieval_results.append(agg)

                # Real figure search smoke check (keyword vs semantic vs combined)
                fig_smoke = {}
                for bkey, figs in figs_by_doc.items():
                    if not figs:
                        fig_smoke[bkey] = {"figures_available": 0}
                        continue
                    q_str = "process virtual memory diagram" if bkey == "thinkos" else "TCP handshake packet sequence diagram"
                    fig_smoke[bkey] = {
                        "figures_available": len(figs),
                        "combined_hits": len(search_figures(q_str, figs, top_k=5, document_id=doc_ids[bkey], method="combined")),
                        "semantic_hits": len(search_figures(q_str, figs, top_k=5, document_id=doc_ids[bkey], method="semantic")),
                        "keyword_hits": len(search_figures(q_str, figs, top_k=5, document_id=doc_ids[bkey], method="keyword")),
                    }
        finally:
            fig_svc.STORAGE_DIR, fig_svc.IMAGES_DIR = orig_fig_s, orig_fig_i
            vec_svc.get_chroma_client, vret_svc.get_chroma_client = orig_vc, orig_vr
            engine.dispose()

    payload = {
        "metadata": capture_metadata(
            experiment_id="phase7_real_textbooks",
            dataset_version="open_licensed_real_v1",
            sample_count=len(REAL_QUERIES),
            retrieval_config={"top_k": 5},
            chunking_config={"strategy": "structure_token_aware", "target_tokens": 180, "max_tokens": 240, "overlap_tokens": 28},
        ),
        "label_source": "programmatically_constructed_term_cooccurrence",
        "books": books_report,
        "retrieval_comparison": retrieval_results,
        "real_figure_search_smoke": fig_smoke,
    }
    export_json(payload, "real_textbooks_phase7.json")
    export_csv(
        [
            {
                "method": r["method"],
                "P@1": r["precision_at_1"],
                "P@3": r["precision_at_3"],
                "P@5": r["precision_at_5"],
                "R@5": r["recall_at_5"],
                "Hit@5": r["hit_rate_at_5"],
                "MRR": r["mrr"],
                "nDCG@5": r["ndcg_at_5"],
                "warm_median_ms": r["latency"]["median_ms"],
                "p95_ms": r["latency"]["p95_ms"],
                "cold_ms": r["latency"]["cold_ms"],
            }
            for r in retrieval_results
        ],
        "real_textbooks_retrieval_phase7.csv",
    )
    return payload


if __name__ == "__main__":
    import json
    print(json.dumps(run_real_textbook_evaluation(), indent=2))
