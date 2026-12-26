"""
Phase 2B Test Suite: Intelligent Text Extraction, Conservative Text Cleaning,
Header/Footer Detection, Textbook Structure Detection, Page Label Traceability,
Raw/Cleaned Preservation, Legacy Migration, Concurrency Fallback Protection,
and Labelled Synthetic Quality/Performance Evaluation.

All tests execute against isolated temporary SQLite databases, uploads, images,
and ChromaDB directories. Real user data is never touched.
"""

import io
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, DictionaryObject, NameObject, NumberObject
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sqlalchemy import create_engine

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

_TMP_ROOT = tempfile.mkdtemp(prefix="studycraft_phase2b_test_")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_TMP_ROOT) / 'test_p2b.db'}"
os.environ["STORAGE_DIR"] = str(Path(_TMP_ROOT) / "storage")
os.environ["CHROMA_DIR"] = str(Path(_TMP_ROOT) / "storage" / "chromadb")
os.environ["UPLOAD_DIR"] = str(Path(_TMP_ROOT) / "storage" / "uploads")
os.environ["IMAGES_DIR"] = str(Path(_TMP_ROOT) / "storage" / "images")
os.environ["GEMINI_API_KEY"] = ""
os.environ["MAX_FILE_SIZE_MB"] = "5"

from fastapi.testclient import TestClient  # noqa: E402
from app.api import documents as documents_api  # noqa: E402
from app.core.database import SessionLocal, engine  # noqa: E402
from app.core.migrations import run_phase2a_migrations  # noqa: E402
from app.main import app  # noqa: E402
from app.models.db_models import Document, DocumentPage  # noqa: E402
from app.services.document_structure_service import detect_document_structure  # noqa: E402
from app.services.pdf_service import PDFProcessingError, extract_pages_from_pdf  # noqa: E402
from app.services.text_cleaning_service import (  # noqa: E402
    clean_document_pages,
    clean_page_text,
    detect_and_remove_headers_footers,
)
from app.services.vector_service import get_chunks_collection  # noqa: E402


def _make_pdf_bytes(pages_lines, title=None, bookmarks=None, page_labels=None, two_col_page=None) -> bytes:
    """Build synthetic PDF with optional bookmarks and PDF /PageLabels."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter, pageCompression=0)
    if title:
        c.setTitle(title)
    for idx, lines in enumerate(pages_lines):
        if two_col_page == idx:
            c.setFont("Helvetica-Bold", 11)
            c.drawString(50, 740, "Left Column Title")
            c.drawString(320, 740, "Right Column Title")
            c.setFont("Helvetica", 10)
            c.drawString(50, 720, "Left column describes TCP slow start.")
            c.drawString(320, 720, "Right column describes UDP datagrams.")
        else:
            y = 750
            for item in lines:
                if isinstance(item, tuple):
                    text, font, size = item
                    c.setFont(font, size)
                else:
                    text = item
                    c.setFont("Helvetica", 10.5)
                c.drawString(50, y, text)
                y -= 17
        c.showPage()
    c.save()
    raw = buf.getvalue()

    if not bookmarks and not page_labels:
        return raw

    reader = PdfReader(io.BytesIO(raw))
    writer = PdfWriter()
    for p in reader.pages:
        writer.add_page(p)

    if bookmarks:
        for bm_title, page_idx in bookmarks:
            writer.add_outline_item(title=bm_title, page_number=page_idx)

    if page_labels:
        # page_labels is list of (start_idx, style_name, start_num)
        nums = ArrayObject()
        for start_idx, style_char, start_num in page_labels:
            nums.append(NumberObject(start_idx))
            d = DictionaryObject()
            d[NameObject("/S")] = NameObject(f"/{style_char}")
            d[NameObject("/St")] = NumberObject(start_num)
            nums.append(d)
        pl_dict = DictionaryObject()
        pl_dict[NameObject("/Nums")] = nums
        writer._root_object[NameObject("/PageLabels")] = pl_dict

    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _cleanup_all_docs(client: TestClient) -> None:
    for d in client.get("/api/documents").json():
        client.delete(f"/api/documents/{d['id']}")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as tc:
        yield tc


@pytest.fixture(scope="session", autouse=True)
def cleanup_tmp():
    yield
    try:
        engine.dispose()
    except Exception:
        pass
    shutil.rmtree(_TMP_ROOT, ignore_errors=True)


# ---------------------------------------------------------------------------
# Scenarios 1–11, 24–25, 30: Conservative cleaning, Unicode, math, code, lists
# ---------------------------------------------------------------------------
def test_cleaning_rules_preservation_and_idempotency():
    raw = (
        "Introductory   prose   explaining  conges-\n"
        "tion control across networks.\x00\u200b\u00ad\n"
        "This sentence continues on\n"
        "the next line safely.\n\n"
        "Legitimate terms: client-\nserver, self-\nattention, real-\ntime, end-\nto-end.\n\n"
        "Unicode & Math: α + β ≤ π, ∑ xᵢ = 1, Física Básica, 中文测试\n\n"
        "def slow_start(cwnd, ssthresh):\n"
        "    return cwnd * 2 if cwnd < ssthresh else cwnd + 1\n\n"
        "Figure 1.1: Congestion window over time.\n"
        "Table 1: Protocol    Port    Mode\n"
        "HTTP        80      TCP\n"
        "DNS         53      UDP\n\n"
        "- First bullet point\n"
        "- Second bullet point\n\n"
        "1. First numbered step\n"
        "2. Second numbered step\n"
    )
    once = clean_page_text(raw)
    twice = clean_page_text(once)

    # Idempotency (Scenario 30)
    assert once == twice

    # Whitespace & control-char cleanup (Scenario 3)
    assert "   prose   " not in once
    assert "\x00" not in once
    assert "\u200b" not in once

    # Broken word reconstruction (Scenario 5)
    assert "congestion control" in once

    # Sentence reconstruction (Scenario 4)
    assert "continues on the next line safely." in once

    # Legitimate hyphenated compounds preserved (Scenario 6)
    assert "client-server" in once
    assert "self-attention" in once
    assert "real-time" in once
    assert "end-to-end" in once

    # Unicode & math preserved (Scenarios 7 & 8)
    assert "α + β ≤ π" in once
    assert "∑ xᵢ = 1" in once
    assert "Física Básica" in once
    assert "中文测试" in once

    # Code indentation preserved (Scenario 9)
    assert "def slow_start(cwnd, ssthresh):\n    return cwnd * 2" in once

    # Captions & table rows preserved (Scenarios 24 & 25)
    assert "Figure 1.1: Congestion window over time." in once
    assert "HTTP        80      TCP" in once

    # Bulleted & numbered lists preserved (Scenarios 10 & 11)
    assert "- First bullet point\n- Second bullet point" in once
    assert "1. First numbered step\n2. Second numbered step" in once


# ---------------------------------------------------------------------------
# Scenarios 12–17: Header/footer detection, odd/even, standalone page nums, safety
# ---------------------------------------------------------------------------
def test_header_footer_detection_parity_and_safety():
    pages = []
    for p in range(1, 7):
        running_hdr = "Distributed Systems Textbook" if p % 2 == 1 else "Chapter 3: Consensus"
        pages.append({
            "page_number": p,
            "text": (
                f"{running_hdr}\n"
                f"Computer Science Series\n"
                f"Body paragraph {p}: A theorem is defined as a proven statement. See page {p + 1} for details.\n"
                f"Figure {p}.1: System diagram illustrating node communication.\n"
                f"α + β = γ\n"
                f"© 2026 Academic Press\n"
                f"{p}"
            ),
        })

    cleaned_pages, removed = detect_and_remove_headers_footers(pages, min_pages=4)
    assert len(removed) > 0

    for cp in cleaned_pages:
        txt = cp["text"]
        # Headers, footers & standalone page numbers removed (Scenarios 12, 13, 14, 16)
        assert "Distributed Systems Textbook" not in txt
        assert "Chapter 3: Consensus" not in txt
        assert "Computer Science Series" not in txt
        assert "© 2026 Academic Press" not in txt
        # Body prose, page ref inside sentence, caption, math preserved (Scenario 15)
        assert "is defined as a proven statement" in txt
        assert f"See page {cp['page_number'] + 1} for details." in txt
        assert f"Figure {cp['page_number']}.1:" in txt
        assert "α + β = γ" in txt

    # Short document safety (Scenario 17): < 4 pages must NOT strip repeated text
    short_pages = pages[:3]
    short_cleaned, short_removed = detect_and_remove_headers_footers(short_pages, min_pages=4)
    assert short_removed == []
    assert short_cleaned[0]["text"] == short_pages[0]["text"]


# ---------------------------------------------------------------------------
# Scenarios 28–29: Excessive cleaning detection & raw-text fallback
# ---------------------------------------------------------------------------
def test_excessive_cleaning_triggers_raw_text_fallback():
    # Construct pages where repeated header/footer dominates > 35% of page length
    pages = [
        {
            "page_number": i,
            "raw_text": (
                "Very Long Repeated University Textbook Header Line For Testing\n\n"
                "Short body.\n\n"
                "Very Long Repeated University Textbook Footer Line For Testing\n"
            ),
        }
        for i in range(1, 6)
    ]
    res = clean_document_pages(pages, min_pages_for_hf=4, max_reduction_ratio=0.35)
    assert res["fallback_pages_count"] >= 1
    assert len(res["warnings"]) >= 1
    for p in res["pages"]:
        assert p["used_raw_fallback"] is True
        assert "Short body." in p["cleaned_text"]
        assert p["cleaned_char_count"] >= len("Short body.")


# ---------------------------------------------------------------------------
# Scenarios 18–23, 27: Bookmarks, headings, nested sections, roman units, labels
# ---------------------------------------------------------------------------
def test_structure_detection_bookmarks_headings_and_malformed_safety():
    # 1. Explicit headings, Roman units, nested sections, appendix, false-positive traps
    pdf_headings = _make_pdf_bytes(
        [
            [
                ("Chapter 1: Foundations of Computing", "Helvetica-Bold", 15),
                "1.1 Turing Machines",
                "A Turing machine manipulates symbols on a strip of tape.",
                "Figure 1.1: Abstract state tape diagram.",
                "1. Start the simulation before measuring latency.",  # numbered sentence (NOT heading)
            ],
            [
                ("UNIT IV: Machine Learning", "Helvetica-Bold", 15),
                "2.1 Supervised Learning",
                "2.1.1 Linear Regression",
                "Supervised learning maps input features to target labels.",
                "Table 2.1: Regression metrics comparison.",
            ],
            [
                ("Appendix A: Mathematical Review", "Helvetica-Bold", 15),
                "References",
                "[1] Knuth, D. The Art of Computer Programming.",
                "2. Smith, J. Journal of Algorithms (2024).",  # bibliography entry (NOT heading)
            ],
        ],
        page_labels=[(0, "r", 1), (1, "D", 1), (2, "D", 2)],
    )
    path_h = Path(_TMP_ROOT) / "struct_headings.pdf"
    path_h.write_bytes(pdf_headings)
    pages_h = extract_pages_from_pdf(path_h)

    # Physical vs printed page label traceability (Scenario 27)
    assert pages_h[0]["page_number"] == 1 and pages_h[0]["printed_page_label"] == "i"
    assert pages_h[1]["page_number"] == 2 and pages_h[1]["printed_page_label"] == "1"
    assert pages_h[2]["page_number"] == 3 and pages_h[2]["printed_page_label"] == "2"

    st = detect_document_structure(path_h, pages_h)
    titles = [h["title"] for h in st["headings"]]
    assert "Foundations of Computing" in titles
    assert "Turing Machines" in titles
    assert "Machine Learning" in titles  # Roman unit (Scenario 21)
    assert "Supervised Learning" in titles  # Nested (Scenario 20)
    assert "Linear Regression" in titles
    assert "Mathematical Review" in titles
    # False positives rejected
    assert not any("Figure 1.1" in t for t in titles)
    assert not any("Table 2.1" in t for t in titles)
    assert not any("Start the simulation" in t for t in titles)
    assert not any("Smith" in t for t in titles)

    # 2. PDF Bookmarks take Priority 1 (Scenario 18)
    pdf_bm = _make_pdf_bytes(
        [["Cover"], ["First chapter body."], ["Second chapter body."]],
        bookmarks=[("Chapter 1: Networking", 1), ("Chapter 2: Security", 2)],
    )
    path_bm = Path(_TMP_ROOT) / "struct_bm.pdf"
    path_bm.write_bytes(pdf_bm)
    pages_bm = extract_pages_from_pdf(path_bm)
    # Without /PageLabels dictionary, printed_page_label MUST remain None (never invented)
    assert all(p["printed_page_label"] is None for p in pages_bm)

    st_bm = detect_document_structure(path_bm, pages_bm)
    assert st_bm["primary_method"] == "pdf_bookmark"
    assert len(st_bm["chapters"]) == 2
    assert st_bm["chapters"][0]["page_number"] == 2

    # 3. Document without chapters returns empty structure safely (Scenario 22)
    pdf_plain = _make_pdf_bytes([["Just a short paragraph of prose with no headings whatsoever."]])
    path_plain = Path(_TMP_ROOT) / "struct_plain.pdf"
    path_plain.write_bytes(pdf_plain)
    pages_plain = extract_pages_from_pdf(path_plain)
    st_plain = detect_document_structure(path_plain, pages_plain)
    assert st_plain["chapter_count"] == 0
    assert st_plain["section_count"] == 0
    assert st_plain["headings"] == []

    # 4. Malformed bookmark outline does not crash (Scenario 23)
    with patch("pypdf.PdfReader.outline", new_callable=lambda: property(lambda self: [{"broken": object()}])):
        st_mal = detect_document_structure(path_plain, pages_plain)
        assert st_mal["headings"] == []


# ---------------------------------------------------------------------------
# Scenario 26: Multi-column extraction behaviour
# ---------------------------------------------------------------------------
def test_multicolumn_extraction_preserves_all_column_content():
    pdf_mc = _make_pdf_bytes([[]], two_col_page=0)
    path_mc = Path(_TMP_ROOT) / "multicolumn.pdf"
    path_mc.write_bytes(pdf_mc)
    pages = extract_pages_from_pdf(path_mc)
    assert len(pages) == 1
    txt = pages[0]["raw_text"]
    assert "TCP slow start" in txt
    assert "UDP datagrams" in txt


# ---------------------------------------------------------------------------
# Scenarios 1–2, 34–39: Full API pipeline, raw vs cleaned storage, recovery,
# search isolation, duplicate compatibility, deletion consistency
# ---------------------------------------------------------------------------
def test_api_pipeline_raw_cleaned_separation_recovery_and_search(client):
    _cleanup_all_docs(client)
    pdf = _make_pdf_bytes(
        [
            [
                "Algorithms Textbook",
                "Chapter 1: Sorting",
                "Merge sort splits arrays into halves and achieves O(n log n) com-",
                "plexity for worst-case inputs. It is a stable divide-and-conquer algorithm.",
                "© 2026 Press",
            ],
            [
                "Algorithms Textbook",
                "1.1 Quick Sort",
                "Quick sort partitions elements around a pivot recursively and achieves",
                "strong average-case performance with in-place swapping.",
                "© 2026 Press",
            ],
            [
                "Algorithms Textbook",
                "1.2 Heap Sort",
                "Heap sort uses a binary heap data structure to extract the maximum",
                "element repeatedly without requiring auxiliary merge arrays.",
                "© 2026 Press",
            ],
            [
                "Algorithms Textbook",
                "1.3 Counting Sort",
                "Counting sort runs in linear time for bounded integer keys by tallying",
                "frequencies and computing prefix sums across the key range.",
                "© 2026 Press",
            ],
        ],
        title="Algorithms Primer",
        page_labels=[(0, "D", 10), (1, "D", 11), (2, "D", 12), (3, "D", 13)],
    )

    r = client.post("/api/documents/upload", files={"file": ("algo.pdf", pdf, "application/pdf")})
    assert r.status_code == 201
    doc = r.json()
    doc_id = doc["id"]
    assert doc["status"] == "ready"
    assert doc["processing_version"] == "phase2b-v1"
    assert doc["removed_hf_count"] >= 4
    assert doc["chapter_count"] >= 1
    assert doc["section_count"] >= 3
    assert doc["raw_char_count"] > doc["cleaned_char_count"]

    # Raw text preserved separately from cleaned text (Scenario 2)
    p1 = doc["pages"][0]
    assert "Algorithms Textbook" in p1["text_content"]
    assert "Algorithms Textbook" not in p1["cleaned_text"]
    assert p1["printed_page_label"] == "10"
    assert p1["chapter_title"] is not None

    # Duplicate detection still works cleanly (Scenario 38)
    r_dup = client.post("/api/documents/upload", files={"file": ("algo_copy.pdf", pdf, "application/pdf")})
    assert r_dup.status_code == 200
    assert r_dup.json()["is_duplicate"] is True

    # Failed reprocessing preserves previous valid searchable content (Scenario 34)
    with patch.object(documents_api, "extract_pages_from_pdf", side_effect=PDFProcessingError("corrupt retry")):
        r_fail = client.post(f"/api/documents/{doc_id}/extract")
    assert r_fail.status_code == 400
    still_ok = client.get(f"/api/documents/{doc_id}").json()
    assert still_ok["status"] == "ready"
    assert len(still_ok["pages"]) == 4

    # Semantic search still works & stays isolated (Scenarios 35, 36, 37)
    other_pdf = _make_pdf_bytes([["Cell biology focuses on mitochondria and cellular ATP synthesis."]])
    other_id = client.post("/api/documents/upload", files={"file": ("bio.pdf", other_pdf, "application/pdf")}).json()["id"]

    s = client.post(
        "/api/documents/search",
        json={"query": "merge sort worst case complexity", "top_k": 3, "document_id": doc_id},
    ).json()
    assert s["total_results"] >= 1
    assert all(hit["document_id"] == doc_id for hit in s["results"])
    assert s["results"][0]["page_number"] == 1

    # Deletion consistency (Scenario 39)
    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    col = get_chunks_collection()
    assert col.get(where={"document_id": doc_id})["ids"] == []
    assert client.get(f"/api/documents/{other_id}").status_code == 200
    client.delete(f"/api/documents/{other_id}")


# ---------------------------------------------------------------------------
# Phase 2A follow-up: Concurrent duplicate protection WITHOUT unique index
# (migrated DB containing historical duplicates)
# ---------------------------------------------------------------------------
def test_concurrent_duplicates_blocked_even_without_unique_index():
    from sqlalchemy import text as sa_text
    # Ensure we test against an isolated temp DB with historical duplicates & NO unique index
    tmp_dir = Path(tempfile.mkdtemp(prefix="studycraft_hist_dup_"))
    try:
        db_path = tmp_dir / "hist.db"
        u_dir = tmp_dir / "uploads"
        u_dir.mkdir(parents=True, exist_ok=True)
        h_engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
        with h_engine.begin() as conn:
            conn.execute(
                sa_text(
                    """CREATE TABLE documents (
                        id TEXT PRIMARY KEY, filename TEXT NOT NULL, file_size INTEGER NOT NULL,
                        page_count INTEGER DEFAULT 0, status TEXT DEFAULT 'extracted',
                        error_message TEXT, created_at DATETIME
                    )"""
                )
            )
            conn.execute(
                sa_text(
                    """CREATE TABLE document_pages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT, document_id TEXT NOT NULL,
                        page_number INTEGER NOT NULL, char_count INTEGER DEFAULT 0,
                        word_count INTEGER DEFAULT 0, text_content TEXT NOT NULL DEFAULT '',
                        is_empty BOOLEAN DEFAULT 0
                    )"""
                )
            )
            conn.execute(
                sa_text(
                    """CREATE TABLE document_chunks (
                        id TEXT PRIMARY KEY, document_id TEXT NOT NULL, document_name TEXT NOT NULL,
                        page_number INTEGER NOT NULL, chunk_index INTEGER NOT NULL,
                        char_count INTEGER DEFAULT 0, word_count INTEGER DEFAULT 0,
                        text_content TEXT NOT NULL
                    )"""
                )
            )
            conn.execute(
                sa_text(
                    """CREATE TABLE document_images (
                        id TEXT PRIMARY KEY, document_id TEXT NOT NULL, page_number INTEGER NOT NULL,
                        image_index INTEGER DEFAULT 1, image_type TEXT DEFAULT 'embedded',
                        file_path TEXT NOT NULL, width INTEGER DEFAULT 0, height INTEGER DEFAULT 0,
                        format TEXT DEFAULT 'png', size_bytes INTEGER DEFAULT 0,
                        caption TEXT, created_at DATETIME
                    )"""
                )
            )
            old_pdf = _make_pdf_bytes([["Historical duplicate textbook."]])
            (u_dir / "h1.pdf").write_bytes(old_pdf)
            (u_dir / "h2.pdf").write_bytes(old_pdf)
            conn.execute(
                sa_text("INSERT INTO documents (id, filename, file_size, page_count, status) VALUES ('h1', 'a.pdf', :s, 1, 'extracted'), ('h2', 'b.pdf', :s, 1, 'extracted')"),
                {"s": len(old_pdf)},
            )
            conn.execute(
                sa_text("INSERT INTO document_pages (document_id, page_number, char_count, word_count, text_content, is_empty) VALUES ('h1', 1, 30, 3, 'Historical duplicate textbook.', 0), ('h2', 1, 30, 3, 'Historical duplicate textbook.', 0)")
            )

        # Migration reports existing duplicates and defers unique index (Scenarios 31–33)
        rep1 = run_phase2a_migrations(h_engine, u_dir)
        assert len(rep1["existing_duplicates"]) == 1
        assert rep1["unique_index_created"] is False
        assert "document_pages.cleaned_text" in rep1["added_columns"]
        assert "chapter_count" in rep1["added_columns"]

        # Repeated migration is idempotent (Scenario 32)
        rep2 = run_phase2a_migrations(h_engine, u_dir)
        assert rep2["added_columns"] == []
        assert rep2["unique_index_created"] is False

        # Verify per-hash concurrency lock serialises competing writers even without unique index
        from sqlalchemy.orm import sessionmaker
        LocalSess = sessionmaker(bind=h_engine)
        fresh_pdf_hash = "deadbeef" * 8
        barrier = threading.Barrier(2)
        outcomes = []

        def _compete(idx: int):
            s = LocalSess()
            try:
                barrier.wait()
                with documents_api._acquire_hash_lock(fresh_pdf_hash):
                    existing = documents_api._find_active_duplicate(s, fresh_pdf_hash)
                    if existing is not None:
                        outcomes.append("duplicate")
                    else:
                        doc = Document(
                            id=f"new-{idx}",
                            filename=f"new_{idx}.pdf",
                            file_size=100,
                            status="ready",
                            content_hash=fresh_pdf_hash,
                        )
                        s.add(doc)
                        s.commit()
                        outcomes.append("created")
            finally:
                s.close()

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_compete, 1)
            f2 = pool.submit(_compete, 2)
            f1.result()
            f2.result()

        assert sorted(outcomes) == ["created", "duplicate"]
        # Historical duplicates remain untouched (never deleted or merged)
        with h_engine.connect() as conn:
            total = conn.execute(sa_text("SELECT COUNT(*) FROM documents")).scalar()
        assert total == 3  # h1, h2, and 1 new doc
        h_engine.dispose()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Quality & Performance Evaluation on Labelled Synthetic Fixture
# ---------------------------------------------------------------------------
def test_labelled_synthetic_quality_and_performance_eval():
    # Ground-truth labels
    hf_lines_per_page = ["Operating Systems Textbook", "© 2026 Academic Press"]
    expected_headings = {
        "Process Management",
        "CPU Scheduling",
        "Memory Management",
        "Virtual Memory",
        "Page Replacement",
    }
    expected_retained_snippets = [
        "A process is a program in execution with its own address space.",
        "Round Robin assigns a fixed time quantum to each ready process.",
        "Virtual memory separates logical addresses from physical frames.",
        "Least Recently Used (LRU) replaces the least recently accessed page.",
        "def schedule(queue, quantum):",
        "T_turnaround = T_completion - T_arrival",
    ]

    pdf_bytes = _make_pdf_bytes([
        [
            "Operating Systems Textbook",
            ("Chapter 1: Process Management", "Helvetica-Bold", 15),
            "A process is a program in execution with its own address space.",
            "The operating system maintains a process control block for scheduling.",
            "Each process transitions between new, ready, running, waiting, and terminated.",
            "© 2026 Academic Press",
            "1",
        ],
        [
            "Operating Systems Textbook",
            "1.1 CPU Scheduling",
            "Round Robin assigns a fixed time quantum to each ready process.",
            "Shortest Job First minimizes average waiting time when burst times are known.",
            "T_turnaround = T_completion - T_arrival",
            "© 2026 Academic Press",
            "2",
        ],
        [
            "Operating Systems Textbook",
            ("Chapter 2: Memory Management", "Helvetica-Bold", 15),
            "Virtual memory separates logical addresses from physical frames.",
            "def schedule(queue, quantum):",
            "    return queue.pop(0)",
            "Paging divides memory into fixed-size frames to prevent external fragmentation.",
            "© 2026 Academic Press",
            "3",
        ],
        [
            "Operating Systems Textbook",
            "2.1 Virtual Memory",
            "2.1.1 Page Replacement",
            "Least Recently Used (LRU) replaces the least recently accessed page.",
            "Belady anomaly can occur under FIFO when increasing allocated frames.",
            "© 2026 Academic Press",
            "4",
        ],
    ])
    pdf_path = Path(_TMP_ROOT) / "eval_labelled.pdf"
    pdf_path.write_bytes(pdf_bytes)

    t0 = time.perf_counter()
    raw_pages = extract_pages_from_pdf(pdf_path)
    extract_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    clean_res = clean_document_pages(raw_pages, min_pages_for_hf=4, max_reduction_ratio=0.50)
    clean_ms = (time.perf_counter() - t1) * 1000

    enriched = [
        {**raw_pages[i], "cleaned_text": clean_res["pages"][i]["cleaned_text"]}
        for i in range(len(raw_pages))
    ]

    t2 = time.perf_counter()
    struct = detect_document_structure(pdf_path, enriched)
    struct_ms = (time.perf_counter() - t2) * 1000

    # Precision / recall: headings
    detected_titles = {h["title"] for h in struct["headings"]}
    tp_h = len(detected_titles & expected_headings)
    prec_h = tp_h / len(detected_titles) if detected_titles else 0.0
    rec_h = tp_h / len(expected_headings) if expected_headings else 0.0

    # Precision / recall: headers/footers (2 running H/F + 1 standalone page num per page = 12 expected)
    expected_hf_total = 4 * 3
    removed_texts = [r["text"] for r in clean_res["removed_headers_footers"]]
    valid_hf = sum(1 for t in removed_texts if t in hf_lines_per_page or t.isdigit())
    incorrect_removed = len(removed_texts) - valid_hf
    prec_hf = valid_hf / len(removed_texts) if removed_texts else 0.0
    rec_hf = valid_hf / expected_hf_total if expected_hf_total else 0.0

    # Expected academic content retention
    all_cleaned = "\n".join(p["cleaned_text"] for p in clean_res["pages"])
    retained = sum(1 for s in expected_retained_snippets if s in all_cleaned)
    retention_pct = (retained / len(expected_retained_snippets)) * 100.0

    print(
        f"\n[EVAL] fixture_bytes={len(pdf_bytes)} pages=4 "
        f"extract_ms={extract_ms:.2f} clean_ms={clean_ms:.2f} struct_ms={struct_ms:.2f} "
        f"total_ms={extract_ms + clean_ms + struct_ms:.2f} "
        f"raw_chars={clean_res['total_raw_chars']} cleaned_chars={clean_res['total_cleaned_chars']} "
        f"heading_prec={prec_h:.2f} heading_rec={rec_h:.2f} "
        f"hf_prec={prec_hf:.2f} hf_rec={rec_hf:.2f} hf_removed={valid_hf} wrong_removed={incorrect_removed} "
        f"retention={retention_pct:.1f}% chapters={struct['chapter_count']} sections={struct['section_count']}"
    )

    assert prec_h == 1.0 and rec_h == 1.0
    assert prec_hf == 1.0 and rec_hf == 1.0
    assert incorrect_removed == 0
    assert retention_pct == 100.0
