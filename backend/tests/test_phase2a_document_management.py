"""
Phase 2A Test Suite: Reliable Document Management, Content-Based Duplicate
Detection, Textbook Metadata Extraction, Lifecycle Tracking, Migrations,
Data Consistency, and Measured Performance Verification.

All tests execute against isolated temporary SQLite databases, upload/image
directories, and ChromaDB persistence directories. Real user data is never
touched.
"""

import hashlib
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
from PIL import Image, ImageDraw
from pypdf import PdfWriter
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from sqlalchemy import create_engine

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

_TMP_ROOT = tempfile.mkdtemp(prefix="studycraft_phase2a_test_")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_TMP_ROOT) / 'test_p2a.db'}"
os.environ["STORAGE_DIR"] = str(Path(_TMP_ROOT) / "storage")
os.environ["CHROMA_DIR"] = str(Path(_TMP_ROOT) / "storage" / "chromadb")
os.environ["UPLOAD_DIR"] = str(Path(_TMP_ROOT) / "storage" / "uploads")
os.environ["IMAGES_DIR"] = str(Path(_TMP_ROOT) / "storage" / "images")
os.environ["GEMINI_API_KEY"] = ""
os.environ["MAX_FILE_SIZE_MB"] = "5"

from fastapi.testclient import TestClient  # noqa: E402
from app.api import documents as documents_api  # noqa: E402
from app.core.config import CHROMA_DIR, IMAGES_DIR, UPLOAD_DIR  # noqa: E402
from app.core.database import SessionLocal, engine  # noqa: E402
from app.core.migrations import run_phase2a_migrations  # noqa: E402
from app.main import app  # noqa: E402
from app.models.db_models import Document, DocumentChunk, DocumentImage, DocumentPage  # noqa: E402
from app.services.metadata_service import (  # noqa: E402
    MAX_AUTHOR_LEN,
    MAX_KEYWORDS_LEN,
    MAX_SUBJECT_LEN,
    MAX_TITLE_LEN,
    clean_display_title_from_filename,
    compute_extraction_quality,
    compute_file_sha256,
    sanitize_metadata_value,
)
from app.services.vector_service import get_chunks_collection, index_chunks  # noqa: E402


def _make_pdf(
    pages_text,
    title=None,
    author=None,
    subject=None,
    keywords=None,
    include_diagram_on_pages=(),
    blank_page_indices=(),
) -> bytes:
    """Create a deterministic synthetic PDF with optional metadata, blank pages, and diagrams."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter, pageCompression=0)
    if title is not None:
        c.setTitle(title)
    if author is not None:
        c.setAuthor(author)
    if subject is not None:
        c.setSubject(subject)
    if keywords is not None:
        c.setKeywords(keywords)

    for idx, text in enumerate(pages_text):
        if idx in blank_page_indices:
            c.showPage()
            continue
        c.setFont("Helvetica-Bold", 13)
        c.drawString(50, 745, f"Synthetic Study Page {idx + 1}")
        c.setFont("Helvetica", 11)
        y = 710
        for line in text.split("\n"):
            c.drawString(50, y, line[:95])
            y -= 18
        if idx in include_diagram_on_pages:
            img = Image.new("RGB", (320, 200), color=(230, 244, 255))
            draw = ImageDraw.Draw(img)
            draw.rectangle([10, 10, 310, 190], outline=(14, 165, 233), width=3)
            draw.text((40, 90), f"Figure {idx + 1}.1: Diagram", fill=(15, 23, 42))
            ibuf = io.BytesIO()
            img.save(ibuf, format="PNG")
            ibuf.seek(0)
            c.drawImage(ImageReader(ibuf), 60, 340, width=320, height=200)
        c.showPage()
    c.save()
    return buf.getvalue()


def _make_blank_pdf(num_pages: int = 2) -> bytes:
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _cleanup_all_docs(client: TestClient) -> None:
    for doc in client.get("/api/documents").json():
        client.delete(f"/api/documents/{doc['id']}")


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


def test_01_valid_upload_ready_state_and_no_temp_leftovers(client):
    _cleanup_all_docs(client)
    pdf = _make_pdf(
        [
            "TCP congestion control uses slow start and additive increase multiplicative decrease AIMD.",
            "Flow control relies on receiver advertised window rwnd to avoid buffer overflow.",
        ],
        title="Computer Networks Fundamentals",
        author="Dr. Ada Lovelace",
        subject="Transport Layer",
        keywords="TCP, AIMD, congestion",
        include_diagram_on_pages=(0,),
    )
    expected_hash = hashlib.sha256(pdf).hexdigest()

    r = client.post("/api/documents/upload", files={"file": ("networks_v1.pdf", pdf, "application/pdf")})
    assert r.status_code == 201
    data = r.json()
    assert data["is_duplicate"] is False
    assert data["status"] == "ready"
    assert data["processing_stage"] == "ready"
    assert data["indexing_status"] == "indexed"
    assert data["content_hash"] == expected_hash
    assert data["display_title"] == "Computer Networks Fundamentals"
    assert data["pdf_title"] == "Computer Networks Fundamentals"
    assert data["author"] == "Dr. Ada Lovelace"
    assert data["subject"] == "Transport Layer"
    assert data["keywords"] == "TCP, AIMD, congestion"
    assert data["page_count"] == 2
    assert data["extracted_pages_count"] == 2
    assert data["empty_pages_count"] == 0
    assert data["total_chars"] > 100
    assert data["avg_chars_per_page"] > 50
    assert data["text_coverage_pct"] == 100.0
    assert data["image_count"] == 1
    assert data["chunk_count"] >= 2
    assert data["last_processed_at"] is not None

    # No orphaned temp files
    assert list(UPLOAD_DIR.glob(".tmp_*.pdf")) == []


def test_02_duplicate_same_filename_and_renamed_duplicate_skip_embeddings(client):
    _cleanup_all_docs(client)
    pdf = _make_pdf(
        ["Eigenvalues and eigenvectors satisfy A v equals lambda v in linear algebra."],
        title="Linear Algebra Notes",
    )
    embed_calls = {"count": 0}
    orig_index = index_chunks

    def _counting_index(chunks, *args, **kwargs):
        embed_calls["count"] += 1
        return orig_index(chunks, *args, **kwargs)

    with patch.object(documents_api, "index_chunks", side_effect=_counting_index):
        t0 = time.perf_counter()
        r1 = client.post("/api/documents/upload", files={"file": ("linalg.pdf", pdf, "application/pdf")})
        first_ms = (time.perf_counter() - t0) * 1000
        assert r1.status_code == 201
        d1 = r1.json()
        assert d1["is_duplicate"] is False

        col = get_chunks_collection()
        vectors_after_first = col.count()
        files_after_first = len(list(UPLOAD_DIR.glob("*.pdf")))
        calls_after_first = embed_calls["count"]

        # Case 1: Same PDF, same filename
        t1 = time.perf_counter()
        r2 = client.post("/api/documents/upload", files={"file": ("linalg.pdf", pdf, "application/pdf")})
        dup_same_ms = (time.perf_counter() - t1) * 1000
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["is_duplicate"] is True
        assert d2["existing_document_id"] == d1["id"]
        assert d2["id"] == d1["id"]
        assert "already in your library" in d2["duplicate_message"].lower()

        # Case 2: Same PDF, renamed filename
        t2 = time.perf_counter()
        r3 = client.post("/api/documents/upload", files={"file": ("renamed_copy_2026.pdf", pdf, "application/pdf")})
        dup_renamed_ms = (time.perf_counter() - t2) * 1000
        assert r3.status_code == 200
        d3 = r3.json()
        assert d3["is_duplicate"] is True
        assert d3["existing_document_id"] == d1["id"]

    # Zero extra embedding calls, vectors, chunks, or permanent files
    assert embed_calls["count"] == calls_after_first == 1
    assert col.count() == vectors_after_first
    assert len(list(UPLOAD_DIR.glob("*.pdf"))) == files_after_first == 1
    assert len(client.get("/api/documents").json()) == 1
    assert list(UPLOAD_DIR.glob(".tmp_*.pdf")) == []

    print(
        f"\n[PERF] fixture_bytes={len(pdf)} first_upload_ms={first_ms:.1f} "
        f"dup_same_ms={dup_same_ms:.1f} dup_renamed_ms={dup_renamed_ms:.1f} "
        f"vectors={vectors_after_first} embed_calls={embed_calls['count']}"
    )


def test_03_different_pdfs_same_filename_both_allowed(client):
    _cleanup_all_docs(client)
    pdf_a = _make_pdf(["Photosynthesis converts light energy into glucose in chloroplasts."])
    pdf_b = _make_pdf(["Cellular respiration breaks down glucose in mitochondria to produce ATP."])
    assert hashlib.sha256(pdf_a).hexdigest() != hashlib.sha256(pdf_b).hexdigest()

    r1 = client.post("/api/documents/upload", files={"file": ("chapter1.pdf", pdf_a, "application/pdf")})
    r2 = client.post("/api/documents/upload", files={"file": ("chapter1.pdf", pdf_b, "application/pdf")})
    assert r1.status_code == 201 and r2.status_code == 201
    assert r1.json()["id"] != r2.json()["id"]
    assert r1.json()["is_duplicate"] is False and r2.json()["is_duplicate"] is False
    assert len(list(UPLOAD_DIR.glob("*.pdf"))) == 2
    assert len(client.get("/api/documents").json()) == 2


def test_04_concurrent_duplicate_uploads_prevent_duplicates(client):
    _cleanup_all_docs(client)
    pdf = _make_pdf(["Concurrency control in databases uses two-phase locking and serializability."])
    barrier = threading.Barrier(2)

    def _upload(name: str):
        barrier.wait()
        return client.post("/api/documents/upload", files={"file": (name, pdf, "application/pdf")})

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_upload, "concurrent_a.pdf")
        f2 = pool.submit(_upload, "concurrent_b.pdf")
        res1, res2 = f1.result(), f2.result()

    statuses = sorted([res1.status_code, res2.status_code])
    assert statuses in ([200, 201], [201, 409], [200, 409])
    docs = client.get("/api/documents").json()
    assert len(docs) == 1
    assert len(list(UPLOAD_DIR.glob("*.pdf"))) == 1
    assert list(UPLOAD_DIR.glob(".tmp_*.pdf")) == []
    # Exactly one set of chunks/vectors for the winning document
    chunks = client.get(f"/api/documents/{docs[0]['id']}/chunks").json()["chunks"]
    assert len(chunks) == docs[0]["chunk_count"]


def test_05_duplicate_after_session_reopen_and_reupload_after_deletion(client):
    _cleanup_all_docs(client)
    pdf = _make_pdf(["Operating system scheduling algorithms include Round Robin and SJF."])
    r1 = client.post("/api/documents/upload", files={"file": ("os_sched.pdf", pdf, "application/pdf")})
    assert r1.status_code == 201
    doc_id = r1.json()["id"]

    # Confirm persisted in fresh DB session
    db = SessionLocal()
    try:
        found = db.query(Document).filter(Document.id == doc_id).first()
        assert found is not None
        assert found.content_hash == hashlib.sha256(pdf).hexdigest()
    finally:
        db.close()

    # Duplicate still detected across fresh request
    r_dup = client.post("/api/documents/upload", files={"file": ("os_sched_copy.pdf", pdf, "application/pdf")})
    assert r_dup.status_code == 200
    assert r_dup.json()["is_duplicate"] is True
    assert r_dup.json()["id"] == doc_id

    # Delete and re-upload cleanly
    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert not (UPLOAD_DIR / f"{doc_id}.pdf").exists()

    r_reup = client.post("/api/documents/upload", files={"file": ("os_sched_reup.pdf", pdf, "application/pdf")})
    assert r_reup.status_code == 201
    assert r_reup.json()["is_duplicate"] is False
    assert r_reup.json()["id"] != doc_id


def test_06_failed_indexing_state_not_ready_excluded_from_search_and_recoverable(client):
    _cleanup_all_docs(client)
    pdf = _make_pdf(["Quantum entanglement links particle states across arbitrary distance."])

    with patch.object(documents_api, "index_chunks", side_effect=RuntimeError("simulated index error")):
        r_fail = client.post("/api/documents/upload", files={"file": ("quantum_fail.pdf", pdf, "application/pdf")})

    assert r_fail.status_code == 201
    failed_doc = r_fail.json()
    failed_id = failed_doc["id"]
    assert failed_doc["status"] == "failed"
    assert failed_doc["indexing_status"] == "failed"
    assert failed_doc["error_message"] is not None

    # Failed document must NOT appear in semantic search results
    s = client.post("/api/documents/search", json={"query": "quantum entanglement", "top_k": 5}).json()
    assert all(r.get("document_id") != failed_id for r in s["results"])

    # Retry processing in place recovers to 'ready' / 'indexed'
    r_retry = client.post(f"/api/documents/{failed_id}/extract")
    assert r_retry.status_code == 200
    retried = r_retry.json()
    assert retried["status"] == "ready"
    assert retried["indexing_status"] == "indexed"
    assert retried["error_message"] is None

    # Now searchable!
    s2 = client.post(
        "/api/documents/search",
        json={"query": "quantum entanglement", "top_k": 3, "document_id": failed_id},
    ).json()
    assert s2["total_results"] >= 1
    assert s2["results"][0]["document_id"] == failed_id

    # Also verify re-uploading same PDF after a DIFFERENT failed record is allowed
    assert client.delete(f"/api/documents/{failed_id}").status_code == 204
    with patch.object(documents_api, "index_chunks", side_effect=RuntimeError("boom")):
        r_f2 = client.post("/api/documents/upload", files={"file": ("q2.pdf", pdf, "application/pdf")})
    assert r_f2.json()["status"] == "failed"

    r_fresh = client.post("/api/documents/upload", files={"file": ("q2_recovered.pdf", pdf, "application/pdf")})
    assert r_fresh.status_code == 201
    assert r_fresh.json()["is_duplicate"] is False
    assert r_fresh.json()["status"] == "ready"


def test_07_metadata_missing_malformed_unicode_and_oversized_values(client):
    _cleanup_all_docs(client)

    # Missing metadata falls back cleanly to cleaned filename, optional fields null
    pdf_no_meta = _make_pdf(["Database indexing with B-trees accelerates range queries."])
    r_none = client.post(
        "/api/documents/upload",
        files={"file": ("my_db-indexing_guide.pdf", pdf_no_meta, "application/pdf")},
    )
    assert r_none.status_code == 201
    d_none = r_none.json()
    assert d_none["display_title"] == "my db indexing guide"
    assert d_none["pdf_title"] is None
    assert d_none["author"] is None
    assert d_none["subject"] is None
    assert d_none["keywords"] is None

    # Unicode filename & metadata + long values safely truncated
    long_title = "T" * (MAX_TITLE_LEN + 120)
    long_author = "A" * (MAX_AUTHOR_LEN + 90)
    pdf_long = _make_pdf(
        ["Compiler design covers lexical analysis and syntax parsing."],
        title=long_title,
        author=long_author,
        subject="S" * (MAX_SUBJECT_LEN + 50),
        keywords="K" * (MAX_KEYWORDS_LEN + 50),
    )
    r_long = client.post(
        "/api/documents/upload",
        files={"file": ("compilers_notes.pdf", pdf_long, "application/pdf")},
    )
    assert r_long.status_code == 201
    d_long = r_long.json()
    assert len(d_long["pdf_title"]) == MAX_TITLE_LEN
    assert len(d_long["display_title"]) == MAX_TITLE_LEN
    assert len(d_long["author"]) == MAX_AUTHOR_LEN
    assert len(d_long["subject"]) == MAX_SUBJECT_LEN
    assert len(d_long["keywords"]) == MAX_KEYWORDS_LEN

    # Unicode filename fallback preserved cleanly
    pdf_uni = _make_pdf(["Thermodynamics studies heat, work, and entropy."])
    r_uni = client.post(
        "/api/documents/upload",
        files={"file": ("Física_Básica_2026.pdf", pdf_uni, "application/pdf")},
    )
    assert r_uni.status_code == 201
    assert "Física" in r_uni.json()["display_title"]

    # Unit checks for malformed/placeholder/control-char metadata
    assert sanitize_metadata_value(None) is None
    assert sanitize_metadata_value("   \x00\x07  ") is None
    assert sanitize_metadata_value("Untitled") is None
    assert sanitize_metadata_value("unknown") is None
    assert sanitize_metadata_value(["unexpected", "list"]) is None
    assert sanitize_metadata_value(b"Caf\xc3\xa9") == "Café"
    assert sanitize_metadata_value("<b>Math</b>\x00 101") == "<b>Math</b> 101"
    assert clean_display_title_from_filename("ch01__intro-notes.pdf") == "ch01 intro notes"


def test_08_mixed_text_and_blank_pages_quality_stats_and_zero_pages(client):
    _cleanup_all_docs(client)
    pdf_mixed = _make_pdf(
        [
            "Page one has valid extractable text about neural networks and backpropagation.",
            "",
            "Page three discusses gradient descent optimization and learning rates.",
            "",
        ],
        blank_page_indices=(1, 3),
        include_diagram_on_pages=(0, 2),
    )
    r = client.post("/api/documents/upload", files={"file": ("mixed_pages.pdf", pdf_mixed, "application/pdf")})
    assert r.status_code == 201
    doc = r.json()
    assert doc["status"] == "ready"
    assert doc["page_count"] == 4
    assert doc["extracted_pages_count"] == 2
    assert doc["empty_pages_count"] == 2
    assert doc["text_coverage_pct"] == 50.0
    assert doc["image_count"] == 2
    assert doc["avg_chars_per_page"] == pytest.approx(doc["total_chars"] / 4, abs=0.2)
    assert any("2 of 4" in w for w in doc["extraction_warnings"])

    # Completely blank/scanned PDF
    r_blank = client.post("/api/documents/upload", files={"file": ("all_scanned.pdf", _make_blank_pdf(2), "application/pdf")})
    assert r_blank.status_code == 201
    blank = r_blank.json()
    assert blank["status"] == "empty"
    assert blank["indexing_status"] == "not_applicable"
    assert blank["text_coverage_pct"] == 0.0
    assert blank["chunk_count"] == 0
    assert any("No selectable text" in w for w in blank["extraction_warnings"])

    # Zero-page calculation must not divide by zero
    zero_q = compute_extraction_quality([])
    assert zero_q["text_coverage_pct"] == 0.0
    assert zero_q["avg_chars_per_page"] == 0.0


def test_09_legacy_sqlite_migration_idempotent_missing_files_and_existing_duplicates():
    mig_dir = Path(tempfile.mkdtemp(prefix="studycraft_mig_test_"))
    try:
        db_path = mig_dir / "legacy.db"
        upload_dir = mig_dir / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)

        # Build authentic Phase 1 schema (without Phase 2A columns)
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            """CREATE TABLE documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                page_count INTEGER DEFAULT 0,
                status TEXT DEFAULT 'processing',
                error_message TEXT,
                created_at DATETIME
            )"""
        )
        conn.execute(
            """CREATE TABLE document_pages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                char_count INTEGER DEFAULT 0,
                word_count INTEGER DEFAULT 0,
                text_content TEXT NOT NULL DEFAULT '',
                is_empty BOOLEAN DEFAULT 0
            )"""
        )
        conn.execute(
            """CREATE TABLE document_chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                document_name TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                char_count INTEGER DEFAULT 0,
                word_count INTEGER DEFAULT 0,
                text_content TEXT NOT NULL
            )"""
        )
        conn.execute(
            """CREATE TABLE document_images (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                image_index INTEGER DEFAULT 1,
                image_type TEXT DEFAULT 'embedded',
                file_path TEXT NOT NULL,
                width INTEGER DEFAULT 0,
                height INTEGER DEFAULT 0,
                format TEXT DEFAULT 'png',
                size_bytes INTEGER DEFAULT 0,
                caption TEXT,
                created_at DATETIME
            )"""
        )

        # Seed: 2 duplicate PDFs (same content) + 1 doc with missing physical PDF
        dup_pdf = _make_pdf(["Legacy duplicate textbook content."], title="Legacy Book", author="Legacy Author")
        (upload_dir / "legacy-1.pdf").write_bytes(dup_pdf)
        (upload_dir / "legacy-2.pdf").write_bytes(dup_pdf)

        for doc_id, fname in [
            ("legacy-1", "legacy_one.pdf"),
            ("legacy-2", "legacy_two.pdf"),
            ("legacy-missing", "missing_file.pdf"),
        ]:
            conn.execute(
                "INSERT INTO documents (id, filename, file_size, page_count, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (doc_id, fname, len(dup_pdf), 1, "extracted", "2026-01-01 00:00:00"),
            )
            conn.execute(
                "INSERT INTO document_pages (document_id, page_number, char_count, word_count, text_content, is_empty) "
                "VALUES (?, 1, 34, 4, 'Legacy duplicate textbook content.', 0)",
                (doc_id,),
            )
        conn.commit()
        conn.close()

        mig_engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
        try:
            # First run detects missing file AND existing duplicate WITHOUT deleting rows
            r1 = run_phase2a_migrations(mig_engine, upload_dir)
            assert "content_hash" in r1["added_columns"]
            assert r1["backfilled_documents"] == 3
            assert any(m["id"] == "legacy-missing" for m in r1["missing_files"])
            assert len(r1["existing_duplicates"]) == 1
            assert set(r1["existing_duplicates"][0]["document_ids"]) == {"legacy-1", "legacy-2"}
            assert r1["unique_index_created"] is False

            # Second run is completely idempotent
            r2 = run_phase2a_migrations(mig_engine, upload_dir)
            assert r2["added_columns"] == []
            assert len(r2["existing_duplicates"]) == 1

            # Verify no records were deleted or merged
            check_conn = sqlite3.connect(str(db_path))
            count = check_conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            missing_hash = check_conn.execute("SELECT content_hash FROM documents WHERE id='legacy-missing'").fetchone()[0]
            legacy1_title = check_conn.execute("SELECT display_title FROM documents WHERE id='legacy-1'").fetchone()[0]
            check_conn.close()
            assert count == 3
            assert missing_hash is None
            assert legacy1_title == "Legacy Book"
        finally:
            mig_engine.dispose()
    finally:
        shutil.rmtree(mig_dir, ignore_errors=True)


def test_10_search_isolation_list_lightweight_and_backward_compat(client):
    _cleanup_all_docs(client)
    id1 = client.post(
        "/api/documents/upload",
        files={"file": ("iso_net.pdf", _make_pdf(["TCP slow start doubles congestion window each RTT."]), "application/pdf")},
    ).json()["id"]
    id2 = client.post(
        "/api/documents/upload",
        files={"file": ("iso_db.pdf", _make_pdf(["BCNF eliminates transitive and partial functional dependencies."]), "application/pdf")},
    ).json()["id"]

    # Lightweight list response does NOT include page bodies
    listing = client.get("/api/documents").json()
    assert len(listing) == 2
    assert all("pages" not in d for d in listing)
    assert all("id" in d and "filename" in d and "status" in d and "text_coverage_pct" in d for d in listing)

    # Search remains isolated by document_id
    s1 = client.post("/api/documents/search", json={"query": "TCP slow start", "top_k": 3, "document_id": id1}).json()
    assert s1["total_results"] >= 1
    assert all(r["document_id"] == id1 for r in s1["results"])

    s2 = client.post("/api/documents/search", json={"query": "BCNF dependencies", "top_k": 3, "document_id": id2}).json()
    assert s2["total_results"] >= 1
    assert all(r["document_id"] == id2 for r in s2["results"])

    # Delete doc 1 leaves doc 2 untouched and removes doc 1 vectors
    assert client.delete(f"/api/documents/{id1}").status_code == 204
    assert client.get(f"/api/documents/{id1}").status_code == 404
    assert client.get(f"/api/documents/{id2}").status_code == 200
    col = get_chunks_collection()
    assert col.get(where={"document_id": id1})["ids"] == []
    assert len(col.get(where={"document_id": id2})["ids"]) >= 1

    # No internal filesystem path leaks in public responses
    detail_json = client.get(f"/api/documents/{id2}").text
    assert str(_TMP_ROOT).replace("\\", "/") not in detail_json.replace("\\", "/")
