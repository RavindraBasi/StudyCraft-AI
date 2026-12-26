"""
Phase 6 Reproducible Visual Extraction & Figure Retrieval Benchmark.

Generates synthetic multi-page academic PDFs across 3 domains (Computer Networks,
Operating Systems, Machine Learning) using PyMuPDF + Pillow:
- 30 labelled academic figures (15 embedded raster + 15 vector-drawn)
- 10 decorative/irrelevant images (tiny icons, blank images, repeated logos)
- 3 exact duplicate figure occurrences
- 30 labelled figure retrieval queries (exact, semantic/paraphrase, concept, no-relevant)

Compares retrieval methods:
  page_based | keyword | semantic | combined (RRF)

Optional `--live` flag runs 5 bounded multimodal Gemini explanation smoke tests
using ONLY synthetic in-memory figures (never touches private user textbooks).

Usage:
  python evaluation/evaluate_visual_retrieval.py
  python evaluation/evaluate_visual_retrieval.py --live
"""

import argparse
import io
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import chromadb
import pymupdf
from PIL import Image, ImageDraw

import app.services.figure_intelligence_service as fig_svc
import app.services.visual_retrieval_service as vret_svc
from app.services.figure_intelligence_service import (
    associate_figures_with_chunks,
    extract_figures_with_intelligence,
)
from app.services.visual_retrieval_service import index_document_figures, search_figures

# 30 labelled figures (15 raster, 15 vector) spanning 3 CS/AI domains
SYNTHETIC_FIGURES = [
    # Computer Networks (10)
    ("net", "raster", "1.1", "TCP 3-way handshake SYN SYN-ACK ACK sequence diagram", "above"),
    ("net", "vector", "1.2", "TCP congestion window AIMD sawtooth graph", "below"),
    ("net", "raster", "1.3", "OSI 7-layer reference architecture stack", "below"),
    ("net", "vector", "1.4", "UDP datagram header layout diagram", "below"),
    ("net", "raster", "1.5", "DNS recursive vs iterative resolution flowchart", "above"),
    ("net", "vector", "1.6", "Sliding window Go-Back-N retransmission timeline", "below"),
    ("net", "raster", "1.7", "Star and mesh network topology comparison", "below"),
    ("net", "vector", "1.8", "IPv4 packet fragmentation offset diagram", "below"),
    ("net", "raster", "1.9", "ARP broadcast request and unicast reply diagram", "above"),
    ("net", "vector", "1.10", "Dijkstra shortest path routing graph", "below"),
    # Operating Systems (10)
    ("os", "raster", "2.1", "Process state transition lifecycle diagram", "below"),
    ("os", "vector", "2.2", "Virtual memory paging architecture with TLB lookup", "below"),
    ("os", "raster", "2.3", "Deadlock resource allocation cycle graph", "above"),
    ("os", "vector", "2.4", "Producer-consumer bounded buffer synchronization diagram", "below"),
    ("os", "raster", "2.5", "CPU round-robin scheduling Gantt chart", "below"),
    ("os", "vector", "2.6", "Banker's algorithm safety check flowchart", "below"),
    ("os", "raster", "2.7", "Multi-level feedback queue scheduler architecture", "above"),
    ("os", "vector", "2.8", "Inode direct and indirect block pointer structure", "below"),
    ("os", "raster", "2.9", "Page fault handling interrupt sequence diagram", "below"),
    ("os", "vector", "2.10", "Thrashing working-set CPU utilization curve", "below"),
    # Machine Learning (10)
    ("ml", "raster", "3.1", "Bias-variance tradeoff U-shaped error curve", "below"),
    ("ml", "vector", "3.2", "SVM maximum margin hyperplane and support vectors", "above"),
    ("ml", "raster", "3.3", "Convolutional neural network layer architecture", "below"),
    ("ml", "vector", "3.4", "Gradient descent contour plot learning rate convergence", "below"),
    ("ml", "raster", "3.5", "Decision tree Gini impurity split flowchart", "below"),
    ("ml", "vector", "3.6", "ROC curve and AUC classifier comparison graph", "above"),
    ("ml", "raster", "3.7", "Backpropagation computational chain rule diagram", "below"),
    ("ml", "vector", "3.8", "K-means clustering centroid iteration plot", "below"),
    ("ml", "raster", "3.9", "Transformer scaled dot-product attention architecture", "below"),
    ("ml", "vector", "3.10", "L1 Lasso vs L2 Ridge regularization constraint geometry", "below"),
]

# 30 labelled retrieval queries (25 answerable, 5 no-relevant)
QUERIES = [
    # Exact / keyword (10)
    ("TCP 3-way handshake SYN ACK", "1.1"),
    ("OSI 7-layer reference architecture", "1.3"),
    ("DNS recursive iterative resolution", "1.5"),
    ("ARP broadcast request reply", "1.9"),
    ("Process state transition lifecycle", "2.1"),
    ("CPU round-robin Gantt chart", "2.5"),
    ("Inode indirect block pointer", "2.8"),
    ("Bias-variance tradeoff curve", "3.1"),
    ("SVM maximum margin hyperplane", "3.2"),
    ("ROC curve AUC comparison", "3.6"),
    # Semantic / paraphrase (10)
    ("how a reliable transport connection is established", "1.1"),
    ("additive increase multiplicative decrease congestion plot", "1.2"),
    ("fast address translation cache inside memory paging", "2.2"),
    ("circular wait condition causing system freeze", "2.3"),
    ("disk utilization collapses due to excessive swapping", "2.10"),
    ("deep model using filters and pooling layers for images", "3.3"),
    ("iteratively updating weights downhill on error surface", "3.4"),
    ("propagating gradients backward through network nodes", "3.7"),
    ("self-attention mechanism inside sequence transformer", "3.9"),
    ("diamond versus circular penalty regions for sparse weights", "3.10"),
    # Concept / broader (5)
    ("shortest path routing between routers", "1.10"),
    ("avoiding unsafe resource allocation states", "2.6"),
    ("handling missing memory page interrupt", "2.9"),
    ("grouping unlabeled points around cluster centers", "3.8"),
    ("tree branching criterion using impurity", "3.5"),
    # No-relevant (5)
    ("mitochondria ATP synthesis cellular respiration", None),
    ("photosynthesis light dependent chlorophyll cycle", None),
    ("plate tectonics volcanic magma subduction", None),
    ("macroeconomic inflation monetary interest rates", None),
    ("DNA double helix helicase replication fork", None),
]


def _make_raster_bytes(idx: int, label: str) -> bytes:
    img = Image.new("RGB", (300, 175), (247, 249, 252))
    draw = ImageDraw.Draw(img)
    c1 = (30 + (idx * 17) % 180, 60 + (idx * 23) % 140, 140 + (idx * 13) % 100)
    draw.rectangle([18, 25, 120, 110], outline=c1, width=3, fill=(225, 236, 250))
    draw.rectangle([180, 25, 282, 110], outline=(200, 90, 40), width=3, fill=(255, 238, 224))
    draw.line([120, 68, 180, 68], fill=(35, 35, 35), width=3)
    draw.polygon([(172, 61), (180, 68), (172, 75)], fill=(35, 35, 35))
    draw.text((28, 56), label[:14], fill=(20, 20, 20))
    draw.text((22, 130), f"Synthetic Fig {idx}", fill=(80, 80, 80))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_decorative_bytes(kind: str) -> bytes:
    if kind == "tiny":
        img = Image.new("RGB", (28, 28), (120, 120, 160))
        ImageDraw.Draw(img).line([0, 0, 28, 28], fill=(10, 10, 10), width=2)
    elif kind == "blank":
        img = Image.new("RGB", (160, 110), (255, 255, 255))
    else:
        img = Image.new("RGB", (130, 95), (210, 215, 225))
        ImageDraw.Draw(img).ellipse([20, 15, 110, 80], outline=(60, 60, 80), width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_synthetic_pdf(pdf_path: Path) -> Dict[str, Any]:
    doc = pymupdf.open()
    pages_data: List[Dict[str, Any]] = []
    chunks_data: List[Dict[str, Any]] = []
    logo_stream = _make_decorative_bytes("logo")
    blank_stream = _make_decorative_bytes("blank")
    tiny_stream = _make_decorative_bytes("tiny")

    expected_figs = {}
    dup_bytes_cache = {}
    dup_page_targets = {0, 10, 20}  # 3 exact duplicates placed on extra tail pages

    # 30 content pages (1 figure per page) + 3 duplicate pages + 1 decorative-only page = 34 pages
    for idx, (domain, kind, fig_num, caption_body, pos) in enumerate(SYNTHETIC_FIGURES):
        page = doc.new_page(width=595, height=842)
        pno = idx + 1
        # Repeated header logo on every page (should be filtered!)
        page.insert_image(pymupdf.Rect(475, 18, 555, 65), stream=logo_stream)

        full_caption = f"Figure {fig_num}: {caption_body}."
        if pos == "above":
            page.insert_text((72, 100), full_caption, fontsize=10)
            fig_rect = pymupdf.Rect(80, 125, 380, 300)
        else:
            fig_rect = pymupdf.Rect(80, 105, 380, 280)
            page.insert_text((72, 305), full_caption, fontsize=10)

        if kind == "raster":
            raw_b = _make_raster_bytes(idx + 1, f"{domain.upper()} {fig_num}")
            page.insert_image(fig_rect, stream=raw_b)
            if idx in dup_page_targets:
                dup_bytes_cache[fig_num] = raw_b
        else:
            sh = page.new_shape()
            sh.draw_rect(pymupdf.Rect(fig_rect.x0 + 10, fig_rect.y0 + 15, fig_rect.x0 + 120, fig_rect.y0 + 75))
            sh.draw_rect(pymupdf.Rect(fig_rect.x0 + 160, fig_rect.y0 + 15, fig_rect.x0 + 275, fig_rect.y0 + 75))
            sh.draw_rect(pymupdf.Rect(fig_rect.x0 + 85, fig_rect.y0 + 105, fig_rect.x0 + 195, fig_rect.y0 + 155))
            sh.draw_line((fig_rect.x0 + 120, fig_rect.y0 + 45), (fig_rect.x0 + 160, fig_rect.y0 + 45))
            sh.draw_line((fig_rect.x0 + 65, fig_rect.y0 + 75), (fig_rect.x0 + 120, fig_rect.y0 + 105))
            sh.draw_line((fig_rect.x0 + 215, fig_rect.y0 + 75), (fig_rect.x0 + 160, fig_rect.y0 + 105))
            sh.finish(color=(0.12, 0.28, 0.58), fill=(0.91, 0.95, 1.0), width=1.6)
            sh.commit()

        # Decorative noise on selected pages (total 10 distinct non-logo decorative inserts across doc)
        if idx in (0, 3, 6, 9, 12):
            page.insert_image(pymupdf.Rect(72, 420, 100, 448), stream=tiny_stream)
        if idx in (1, 4, 7, 10, 13):
            page.insert_image(pymupdf.Rect(140, 420, 300, 530), stream=blank_stream)

        body_text = f"Textbook section discussing {caption_body}. Detailed explanation accompanies this concept."
        page.insert_text((72, 360), body_text, fontsize=10)
        pages_data.append({
            "page_number": pno,
            "text_content": body_text,
            "printed_page_label": str(pno + 10),
            "chapter_title": f"{domain.upper()} Chapter",
            "section_title": f"Section {fig_num}",
        })
        chunks_data.append({
            "chunk_id": f"chk_{pno}",
            "document_id": "bench_doc",
            "page_number": pno,
            "source_pages": [pno],
            "text": body_text,
        })
        expected_figs[fig_num] = {"kind": kind, "caption": full_caption, "page": pno}

    # Add 3 cross-page duplicate raster occurrences + cross-page explicit Figure reference chunks
    for offset, (orig_fnum, dbytes) in enumerate(dup_bytes_cache.items(), start=1):
        page = doc.new_page(width=595, height=842)
        pno = len(SYNTHETIC_FIGURES) + offset
        page.insert_image(pymupdf.Rect(475, 18, 555, 65), stream=logo_stream)
        page.insert_image(pymupdf.Rect(80, 105, 380, 280), stream=dbytes)
        cap = f"Figure 9.{offset}: Repeated reference copy of Figure {orig_fnum}."
        page.insert_text((72, 305), cap, fontsize=10)
        txt = f"Review summary referring explicitly back to Figure {orig_fnum}."
        pages_data.append({"page_number": pno, "text_content": txt, "chapter_title": "Summary"})
        chunks_data.append({"chunk_id": f"chk_dup_{offset}", "document_id": "bench_doc", "page_number": pno, "source_pages": [pno], "text": txt})

    doc.save(str(pdf_path))
    doc.close()
    return {
        "pages_data": pages_data,
        "chunks_data": chunks_data,
        "expected_figs": expected_figs,
        "expected_duplicates": len(dup_bytes_cache),
        "expected_decorative_non_logo": 10,
    }


def _evaluate_retrieval(method: str, figures: List[Dict[str, Any]]) -> Dict[str, Any]:
    latencies_ms = []
    p1_hits = 0
    r5_hits = 0
    mrr_sum = 0.0
    ans_count = 0
    rej_hits = 0
    no_ans_count = 0

    for query, target_fnum in QUERIES:
        t0 = time.perf_counter()
        if method == "page_based":
            # Page-based baseline only gets page hint from exact number? No — simulate realistic page-only scan without semantic query matching
            hits = search_figures(query, figures, top_k=5, document_id="bench_doc", cited_pages=None, method="page_based")
        elif method == "combined":
            hits = search_figures(query, figures, top_k=5, document_id="bench_doc", method="combined", min_semantic_similarity=0.35)
        elif method == "semantic":
            hits = search_figures(query, figures, top_k=5, document_id="bench_doc", method="semantic", min_semantic_similarity=0.35)
        else:
            hits = search_figures(query, figures, top_k=5, document_id="bench_doc", method="keyword")
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        fnums = [h.get("figure_number") for h in hits]
        if target_fnum is None:
            no_ans_count += 1
            if not hits:
                rej_hits += 1
        else:
            ans_count += 1
            if fnums and fnums[0] == target_fnum:
                p1_hits += 1
            if target_fnum in fnums[:5]:
                r5_hits += 1
                rank = fnums.index(target_fnum) + 1
                mrr_sum += 1.0 / rank

    lat_sorted = sorted(latencies_ms)
    p95_idx = min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))
    return {
        "method": method,
        "precision_at_1": round(p1_hits / max(1, ans_count), 4),
        "recall_at_5": round(r5_hits / max(1, ans_count), 4),
        "mrr": round(mrr_sum / max(1, ans_count), 4),
        "no_relevant_rejection_rate": round(rej_hits / max(1, no_ans_count), 4),
        "no_relevant_rejected": rej_hits,
        "no_relevant_total": no_ans_count,
        "median_latency_ms": round(statistics.median(latencies_ms), 2),
        "p95_latency_ms": round(lat_sorted[p95_idx], 2),
    }


def _run_live_multimodal_smoke() -> List[Dict[str, Any]]:
    from app.services.visual_explanation_service import explain_textbook_figure

    topics = [
        ("Network Topology", "Figure 1: TCP 3-way handshake SYN SYN-ACK ACK packet exchange"),
        ("Flowchart", "Figure 2: Deadlock prevention decision flowchart"),
        ("Operating System", "Figure 3: Virtual memory paging with TLB cache lookup"),
        ("ML Graph", "Figure 4: Bias-variance tradeoff U-shaped error curve"),
        ("Math Illustration", "Figure 5: L1 Lasso vs L2 Ridge regularization constraint geometry"),
    ]
    results = []
    for i, (label, cap) in enumerate(topics, start=1):
        img_bytes = _make_raster_bytes(i * 5, label)
        try:
            r = explain_textbook_figure(
                image_bytes=img_bytes,
                mime_type="image/png",
                figure_meta={"id": f"live_syn_{i}", "document_id": "synthetic", "page_number": i, "original_caption": cap, "figure_number": str(i)},
                question=f"Explain this synthetic {label} diagram briefly using the 8 sections.",
                context_text=f"Synthetic textbook excerpt describing {cap}.",
                use_cache=False,
            )
            results.append({
                "topic": label,
                "status": "ok",
                "model_used": r["model_used"],
                "duration_ms": r["generation_duration_ms"],
                "token_usage": r["token_usage"],
                "chars": len(r["explanation_markdown"]),
            })
        except Exception as exc:
            results.append({"topic": label, "status": "error", "error": str(exc)})
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Run 5 bounded live multimodal Gemini tests on synthetic figures")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        storage_dir = tmp_path / "storage"
        images_dir = storage_dir / "images"
        chroma_dir = tmp_path / "chroma"
        storage_dir.mkdir()
        images_dir.mkdir()
        chroma_dir.mkdir()

        # Isolate storage and ChromaDB
        orig_fig_storage, orig_fig_images = fig_svc.STORAGE_DIR, fig_svc.IMAGES_DIR
        orig_get_client = vret_svc.get_chroma_client
        fig_svc.STORAGE_DIR = storage_dir
        fig_svc.IMAGES_DIR = images_dir
        chroma_client = chromadb.PersistentClient(path=str(chroma_dir))
        vret_svc.get_chroma_client = lambda: chroma_client

        try:
            pdf_path = tmp_path / "synthetic_visual_corpus.pdf"
            gt = _build_synthetic_pdf(pdf_path)

            t_ext0 = time.perf_counter()
            ext = extract_figures_with_intelligence(pdf_path, "bench_doc", gt["pages_data"], enable_vector_extraction=True)
            ext_ms = round((time.perf_counter() - t_ext0) * 1000, 2)

            figs = ext["figures"]
            expected = gt["expected_figs"]

            # Extraction P/R/F1 (main 30 + 3 valid duplicate refs = 33 expected true figures)
            found_fnums = [f["figure_number"] for f in figs if f["figure_number"]]
            main_tp = sum(1 for fn in expected if fn in found_fnums)
            raster_tp = sum(1 for f in figs if f["figure_number"] in expected and expected[f["figure_number"]]["kind"] == "raster" and f["extraction_method"] == "embedded_raster")
            vector_tp = sum(1 for f in figs if f["figure_number"] in expected and expected[f["figure_number"]]["kind"] == "vector" and f["extraction_method"] == "vector_region")
            cap_acc = sum(1 for f in figs if f["figure_number"] in expected and f["original_caption"]) / max(1, len(expected))
            dup_detected = ext["stats"]["exact_duplicates"]
            dup_prec = min(1.0, dup_detected / max(1, gt["expected_duplicates"]))
            dup_rec = min(1.0, dup_detected / max(1, gt["expected_duplicates"]))

            # Figure-to-chunk association accuracy
            links = associate_figures_with_chunks(figs, gt["chunks_data"])
            chunk_ok = sum(1 for f in figs if links.get(f["id"]))
            chunk_acc = chunk_ok / max(1, len(figs))

            # Filter stats
            reasons_count: Dict[str, int] = {}
            for item in ext["filtered_out"]:
                reasons_count[item["reason"]] = reasons_count.get(item["reason"], 0) + 1

            # Index figures into isolated collection
            t_idx0 = time.perf_counter()
            idx_stats = index_document_figures("bench_doc", figs)
            idx_ms = round((time.perf_counter() - t_idx0) * 1000, 2)

            # Storage overhead
            total_bytes = sum(f["size_bytes"] for f in figs)

            # Retrieval comparisons
            retrieval_results = [
                _evaluate_retrieval(m, figs)
                for m in ("page_based", "keyword", "semantic", "combined")
            ]

            payload: Dict[str, Any] = {
                "corpus": {
                    "type": "synthetic_3_domain_academic_pdfs",
                    "labelled_academic_figures": len(expected),
                    "expected_duplicates": gt["expected_duplicates"],
                    "decorative_non_logo_inserted": gt["expected_decorative_non_logo"],
                    "repeated_logo_pages": len(gt["pages_data"]),
                    "total_queries": len(QUERIES),
                    "answerable_queries": sum(1 for _, t in QUERIES if t is not None),
                    "no_relevant_queries": sum(1 for _, t in QUERIES if t is None),
                },
                "extraction": {
                    "duration_ms": ext_ms,
                    "extracted_total": ext["stats"]["extracted"],
                    "raster_extracted": ext["stats"]["raster"],
                    "vector_extracted": ext["stats"]["vector"],
                    "main_figures_recalled": main_tp,
                    "main_figure_recall": round(main_tp / len(expected), 4),
                    "raster_recall": round(raster_tp / 15, 4),
                    "vector_recall": round(vector_tp / 15, 4),
                    "caption_association_accuracy": round(cap_acc, 4),
                    "figure_number_accuracy": round(main_tp / len(expected), 4),
                    "exact_duplicates_detected": dup_detected,
                    "duplicate_precision": round(dup_prec, 4),
                    "duplicate_recall": round(dup_rec, 4),
                    "figure_to_chunk_accuracy": round(chunk_acc, 4),
                    "filtered_total": ext["stats"]["filtered"],
                    "filtered_reasons": reasons_count,
                },
                "indexing": {
                    "duration_ms": idx_ms,
                    "indexed_count": idx_stats["indexed"],
                    "total_image_bytes": total_bytes,
                    "avg_bytes_per_figure": round(total_bytes / max(1, len(figs)), 1),
                    "embedding_basis": "figure_text_metadata_only",
                },
                "retrieval_comparison": retrieval_results,
            }
        finally:
            fig_svc.STORAGE_DIR = orig_fig_storage
            fig_svc.IMAGES_DIR = orig_fig_images
            vret_svc.get_chroma_client = orig_get_client

    if args.live:
        payload["live_multimodal_smoke"] = _run_live_multimodal_smoke()

    out_path = Path(__file__).resolve().parent / "results_phase6.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
