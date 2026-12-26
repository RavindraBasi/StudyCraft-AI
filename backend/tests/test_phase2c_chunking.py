"""
Phase 2C Test Suite: Structure-Aware Chunking, Token-Aware Segmentation,
Special-Token Accounting, Deterministic Chunk IDs, Safe Staged Re-Indexing,
Cross-Page Traceability, Legacy Compatibility, and Migrations.

All tests execute against isolated temporary SQLite databases, uploads, images,
and ChromaDB directories. Real user data is never touched.
"""

import io
import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sqlalchemy import create_engine, text as sa_text

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

_TMP_ROOT = tempfile.mkdtemp(prefix="studycraft_phase2c_test_")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_TMP_ROOT) / 'test_p2c.db'}"
os.environ["STORAGE_DIR"] = str(Path(_TMP_ROOT) / "storage")
os.environ["CHROMA_DIR"] = str(Path(_TMP_ROOT) / "storage" / "chromadb")
os.environ["UPLOAD_DIR"] = str(Path(_TMP_ROOT) / "storage" / "uploads")
os.environ["IMAGES_DIR"] = str(Path(_TMP_ROOT) / "storage" / "images")
os.environ["GEMINI_API_KEY"] = ""
os.environ["MAX_FILE_SIZE_MB"] = "5"

from fastapi.testclient import TestClient  # noqa: E402
from app.api import documents as documents_api  # noqa: E402
from app.core.config import EMBEDDING_MAX_SEQ_LENGTH  # noqa: E402
from app.core.database import engine  # noqa: E402
from app.core.migrations import run_phase2a_migrations  # noqa: E402
from app.main import app  # noqa: E402
from app.services import notes_service  # noqa: E402
from app.services.chunking_service import (  # noqa: E402
    chunk_document_pages,
    classify_chunk_content,
)
from app.services.vector_service import (  # noqa: E402
    MODEL_HARD_MAX_SEQ_LENGTH,
    SPECIAL_TOKENS_COUNT,
    count_embedding_tokens,
    get_chunks_collection,
    get_document_vector_count,
    replace_document_vectors,
    validate_texts_for_embedding,
)


def _make_pdf(pages_lines) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter, pageCompression=0)
    for lines in pages_lines:
        y = 750
        for line in lines:
            c.setFont("Helvetica", 10.5)
            c.drawString(50, y, line[:95])
            y -= 16
        c.showPage()
    c.save()
    return buf.getvalue()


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


def test_01_model_token_limit_and_special_token_accounting():
    assert MODEL_HARD_MAX_SEQ_LENGTH == 512
    assert SPECIAL_TOKENS_COUNT == 2
    assert count_embedding_tokens("", include_special_tokens=True) == 2
    assert count_embedding_tokens("", include_special_tokens=False) == 0
    assert count_embedding_tokens("hello", include_special_tokens=True) == count_embedding_tokens("hello", include_special_tokens=False) + 2

    # Oversized single text MUST raise ValueError (no silent truncation)
    huge = "token " * 300
    with pytest.raises(ValueError, match="exceeds embedding token budget"):
        validate_texts_for_embedding([huge], max_seq_length=256)


def test_02_structure_boundaries_no_cross_chapter_or_cross_section_overlap():
    pages = [
        {
            "page_number": 1,
            "printed_page_label": "1",
            "chapter_title": "Chapter 1: Networking",
            "section_title": "1.1 TCP Basics",
            "text_content": (
                "TCP is defined as a connection-oriented transport protocol providing reliable byte delivery.\n\n"
                "It establishes state using a three-way handshake before sending application data. "
                "Sequence numbers track every byte transmitted across the connection."
            ),
        },
        {
            "page_number": 2,
            "printed_page_label": "2",
            "chapter_title": "Chapter 1: Networking",
            "section_title": "1.2 UDP Basics",
            "text_content": (
                "UDP is defined as a connectionless datagram protocol with minimal header overhead.\n\n"
                "Applications requiring low latency often choose UDP instead of TCP."
            ),
        },
        {
            "page_number": 3,
            "printed_page_label": "3",
            "chapter_title": "Chapter 2: Databases",
            "section_title": "2.1 Normalization",
            "text_content": (
                "Database normalization refers to organizing relational schemas to minimize redundancy.\n\n"
                "BCNF ensures every determinant is a candidate key."
            ),
        },
    ]

    chunks = chunk_document_pages(pages, "book.pdf", "doc-boundary-1", overlap_tokens=30)
    assert len(chunks) >= 3

    for c in chunks:
        assert c["text"].strip()
        assert c["token_count"] <= EMBEDDING_MAX_SEQ_LENGTH
        assert len(c["source_pages"]) == 1
        # Chapter 2 content must never leak into Chapter 1 chunk (and vice versa)
        if c["chapter_title"] == "Chapter 1: Networking":
            assert "BCNF" not in c["text"]
        if c["chapter_title"] == "Chapter 2: Databases":
            assert "handshake" not in c["text"]
            assert "datagram" not in c["text"]
        # Section 1.1 overlap must never leak into Section 1.2
        if c["section_title"] == "1.2 UDP Basics":
            assert "three-way handshake" not in c["text"]


def test_03_cross_page_chunk_within_same_section_preserves_all_pages():
    pages = [
        {
            "page_number": 10,
            "printed_page_label": "8",
            "chapter_title": "Chapter 3: Operating Systems",
            "section_title": "3.1 Paging",
            "text_content": "Paging divides logical memory into fixed-size pages and physical memory into frames.",
        },
        {
            "page_number": 11,
            "printed_page_label": "9",
            "chapter_title": "Chapter 3: Operating Systems",
            "section_title": "3.1 Paging",
            "text_content": "The page table maps logical page numbers to physical frame addresses efficiently.",
        },
    ]
    chunks = chunk_document_pages(pages, "os.pdf", "doc-xpage-1", target_tokens=180, max_tokens=240)
    assert len(chunks) == 1
    c = chunks[0]
    assert c["page_number"] == 10
    assert c["page_start"] == 10
    assert c["page_end"] == 11
    assert c["source_pages"] == [10, 11]
    assert c["printed_page_labels"] == ["8", "9"]


def test_04_code_math_lists_captions_tables_unicode_and_oversized_splitting():
    dense_code = "\n".join([
        "def dijkstra(graph, source):",
        "    dist = {node: float('inf') for node in graph}",
        "    dist[source] = 0",
        "    return dist",
    ])
    long_identifier = "superlongidentifier_" * 80  # exceeds 256 tokens in a single word!
    pages = [
        {
            "page_number": 1,
            "chapter_title": "Chapter 1: Mixed Content",
            "section_title": "1.1 Artifacts",
            "text_content": (
                f"{dense_code}\n\n"
                "Figure 1.1: Shortest path relaxation step.\n\n"
                "Algorithm    Time    Space\n"
                "Dijkstra    O(E log V)    O(V)\n"
                "BFS         O(V + E)      O(V)\n\n"
                "- First item explains α + β ≤ π\n"
                "- Second item covers Física Básica and 中文测试\n\n"
                "∑ xᵢ² = σ²\n\n"
                f"{('Long academic sentence explaining distributed consensus protocols and fault tolerance. ' * 25).strip()}\n\n"
                f"{long_identifier}"
            ),
        }
    ]
    chunks = chunk_document_pages(pages, "mixed.pdf", "doc-mixed-1", target_tokens=150, max_tokens=220, overlap_tokens=20)
    assert len(chunks) >= 4
    joined = "\n".join(c["text"] for c in chunks)

    # Every chunk strictly respects max_tokens (no silent truncation, no infinite loops)
    for c in chunks:
        assert c["text"].strip()
        assert c["token_count"] <= 220
        assert c["token_count"] == count_embedding_tokens(c["text"], include_special_tokens=True)

    # Content preservation
    assert "def dijkstra(graph, source):" in joined
    assert "Figure 1.1: Shortest path relaxation step." in joined
    assert "Dijkstra    O(E log V)    O(V)" in joined
    assert "α + β ≤ π" in joined
    assert "Física Básica" in joined
    assert "中文测试" in joined
    assert "∑ xᵢ² = σ²" in joined

    # Deterministic content classification heuristics
    assert classify_chunk_content(dense_code) == "code"
    assert classify_chunk_content("Figure 1.1: Shortest path.") == "figure_caption"
    assert classify_chunk_content("X is defined as a graph without cycles.") == "definition"
    assert classify_chunk_content("- one\n- two\n- three") == "list"
    assert classify_chunk_content("α + β ≤ π\n∑ xᵢ = 1") == "equation"
    assert classify_chunk_content("Plain narrative sentence without special cues.") == "general"


def test_05_missing_headings_and_deterministic_chunk_ids():
    pages = [
        {"page_number": 1, "text_content": "First page without detected chapters. Contains standard academic prose."},
        {"page_number": 2, "text_content": "Second page without detected chapters. Must remain strictly on page 2."},
    ]
    c1 = chunk_document_pages(pages, "plain.pdf", "doc-det-1", target_tokens=180, max_tokens=240, overlap_tokens=25)
    c2 = chunk_document_pages(pages, "plain.pdf", "doc-det-1", target_tokens=180, max_tokens=240, overlap_tokens=25)
    c_diff_cfg = chunk_document_pages(pages, "plain.pdf", "doc-det-1", target_tokens=120, max_tokens=200, overlap_tokens=20)
    c_diff_doc = chunk_document_pages(pages, "plain.pdf", "doc-det-2", target_tokens=180, max_tokens=240, overlap_tokens=25)

    # Identical inputs -> identical deterministic IDs
    assert [c["chunk_id"] for c in c1] == [c["chunk_id"] for c in c2]
    # Different config -> distinguishable IDs
    assert c1[0]["chunk_id"] != c_diff_cfg[0]["chunk_id"]
    # Different document -> distinguishable IDs
    assert c1[0]["chunk_id"] != c_diff_doc[0]["chunk_id"]
    # Without headings, pages stay separate and chapter/section stay None (never invented)
    assert all(c["chapter_title"] is None and c["section_title"] is None for c in c1)
    assert c1[0]["source_pages"] == [1]
    assert c1[1]["source_pages"] == [2]


def test_06_api_upload_staged_reindex_failure_recovery_and_notes_compat(client):
    _cleanup_all_docs(client)
    pdf = _make_pdf([
        [
            "Chapter 1: Transport Layer",
            "1.1 TCP Flow Control",
            "TCP flow control is defined as matching sender transmission rate to receiver buffer size.",
            "The receiver advertises its available window rwnd inside every acknowledgment header.",
        ],
        [
            "Chapter 2: Network Layer",
            "2.1 IP Routing",
            "Routers forward IP packets using longest prefix matching in forwarding tables.",
        ],
    ])

    r = client.post("/api/documents/upload", files={"file": ("net_p2c.pdf", pdf, "application/pdf")})
    assert r.status_code == 201
    doc = r.json()
    doc_id = doc["id"]
    assert doc["status"] == "ready"
    assert doc["chunking_strategy"] == "structure_token_aware"
    assert doc["chunking_version"] == "phase2c-v1"
    assert doc["vector_count"] == doc["chunk_count"] >= 2
    assert doc["max_chunk_tokens"] <= EMBEDDING_MAX_SEQ_LENGTH

    # GET /chunks returns document-level stats + Phase 2C metadata
    ch_resp = client.get(f"/api/documents/{doc_id}/chunks").json()
    assert ch_resp["chunking_strategy"] == "structure_token_aware"
    assert ch_resp["vector_count"] == ch_resp["total_chunks"]
    assert all(c["token_count"] is not None for c in ch_resp["chunks"])
    assert all(c["page_start"] is not None and c["page_end"] is not None for c in ch_resp["chunks"])

    # Repeated indexing with same config produces same IDs and exact vector count
    orig_ids = [c["chunk_id"] for c in ch_resp["chunks"]]
    r_rechunk = client.post(f"/api/documents/{doc_id}/chunk")
    assert r_rechunk.status_code == 200
    assert [c["chunk_id"] for c in r_rechunk.json()["chunks"]] == orig_ids
    assert get_document_vector_count(doc_id) == len(orig_ids)

    # Duplicate upload remains compatible
    r_dup = client.post("/api/documents/upload", files={"file": ("net_p2c_dup.pdf", pdf, "application/pdf")})
    assert r_dup.status_code == 200 and r_dup.json()["is_duplicate"] is True

    # Failed staged re-indexing MUST preserve previous searchable chunks & vectors
    with patch.object(documents_api, "replace_document_vectors", side_effect=RuntimeError("simulated chroma failure")):
        r_bad = client.post(f"/api/documents/{doc_id}/chunk?strategy=structure_token_aware&target_tokens=120")
    assert r_bad.status_code == 500
    assert get_document_vector_count(doc_id) == len(orig_ids)
    after_fail_chunks = client.get(f"/api/documents/{doc_id}/chunks").json()
    assert [c["chunk_id"] for c in after_fail_chunks["chunks"]] == orig_ids

    # Cross-page chunk source_pages propagated into notes API (mocked Gemini)
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="## 1. Definition\nPaging maps logical pages to frames.\n## 8. Source Pages\nPages 1, 2."
    )
    fake_cross_page = [{
        "chunk_id": "xp_1",
        "document_name": "net_p2c.pdf",
        "document_id": doc_id,
        "page_number": 1,
        "page_start": 1,
        "page_end": 2,
        "source_pages": [1, 2],
        "chunk_index": 0,
        "text": "Cross-page excerpt.",
        "char_count": 19,
        "word_count": 2,
        "distance": 0.1,
        "similarity_score": 0.9,
        "relevance_percentage": "90.0%",
    }]
    with (
        patch.object(notes_service, "search_similar_chunks", return_value=fake_cross_page),
        patch.object(notes_service, "_build_gemini_client", return_value=mock_client),
        patch("app.services.image_service.get_document_images_from_db", return_value=[]),
        patch("app.services.image_service.fetch_web_educational_images", return_value=[]),
    ):
        notes_res = notes_service.generate_exam_notes("Paging", document_id=doc_id, api_key="fake-key")
        assert notes_res["source_pages"] == [1, 2]

    # Search isolation + deletion consistency
    other_id = client.post(
        "/api/documents/upload",
        files={"file": ("bio_iso.pdf", _make_pdf([["Chloroplasts execute photosynthesis in plants."]]), "application/pdf")},
    ).json()["id"]
    s1 = client.post("/api/documents/search", json={"query": "TCP flow control rwnd", "top_k": 3, "document_id": doc_id}).json()
    assert s1["total_results"] >= 1
    assert all(hit["document_id"] == doc_id for hit in s1["results"])
    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert get_document_vector_count(doc_id) == 0
    assert get_document_vector_count(other_id) >= 1
    client.delete(f"/api/documents/{other_id}")


def test_07_staged_replace_vectors_cleans_partial_on_error_and_removes_stale():
    doc_id = "doc-staged-unit"
    old_chunk = [{
        "chunk_id": f"{doc_id}_old_0",
        "document_id": doc_id,
        "document_name": "s.pdf",
        "page_number": 1,
        "chunk_index": 0,
        "text": "Original valid vector content about algorithms.",
    }]
    new_chunk = [{
        "chunk_id": f"{doc_id}_new_0",
        "document_id": doc_id,
        "document_name": "s.pdf",
        "page_number": 1,
        "chunk_index": 0,
        "text": "Replacement valid vector content about data structures.",
    }]
    try:
        r1 = replace_document_vectors(doc_id, old_chunk)
        assert r1["verified_total"] == 1
        assert get_document_vector_count(doc_id) == 1

        # Token-overflow replacement fails BEFORE touching old valid vectors
        bad_chunk = [{
            "chunk_id": f"{doc_id}_bad_0",
            "document_id": doc_id,
            "document_name": "s.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "text": "overflow " * 300,
        }]
        with pytest.raises(ValueError):
            replace_document_vectors(doc_id, bad_chunk, validate_tokens=True)
        col = get_chunks_collection()
        assert col.get(where={"document_id": doc_id}, include=[])["ids"] == [f"{doc_id}_old_0"]

        # Valid replacement verifies new ID and removes stale old ID
        r2 = replace_document_vectors(doc_id, new_chunk)
        assert r2["indexed"] == 1
        assert r2["deleted_stale"] == 1
        assert r2["verified_total"] == 1
        assert col.get(where={"document_id": doc_id}, include=[])["ids"] == [f"{doc_id}_new_0"]
    finally:
        col = get_chunks_collection()
        ids = col.get(where={"document_id": doc_id}, include=[])["ids"]
        if ids:
            col.delete(ids=ids)


def test_08_legacy_phase1_phase2a_phase2b_migration_idempotent():
    tmp_dir = Path(tempfile.mkdtemp(prefix="studycraft_p2c_mig_"))
    try:
        db_path = tmp_dir / "legacy.db"
        u_dir = tmp_dir / "uploads"
        u_dir.mkdir(parents=True, exist_ok=True)
        m_engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
        with m_engine.begin() as conn:
            conn.execute(sa_text(
                "CREATE TABLE documents (id TEXT PRIMARY KEY, filename TEXT NOT NULL, "
                "file_size INTEGER NOT NULL, page_count INTEGER DEFAULT 0, status TEXT DEFAULT 'extracted', "
                "error_message TEXT, created_at DATETIME)"
            ))
            conn.execute(sa_text(
                "CREATE TABLE document_pages (id INTEGER PRIMARY KEY AUTOINCREMENT, document_id TEXT NOT NULL, "
                "page_number INTEGER NOT NULL, char_count INTEGER DEFAULT 0, word_count INTEGER DEFAULT 0, "
                "text_content TEXT NOT NULL DEFAULT '', is_empty BOOLEAN DEFAULT 0)"
            ))
            conn.execute(sa_text(
                "CREATE TABLE document_chunks (id TEXT PRIMARY KEY, document_id TEXT NOT NULL, "
                "document_name TEXT NOT NULL, page_number INTEGER NOT NULL, chunk_index INTEGER NOT NULL, "
                "char_count INTEGER DEFAULT 0, word_count INTEGER DEFAULT 0, text_content TEXT NOT NULL)"
            ))
            conn.execute(sa_text(
                "INSERT INTO documents (id, filename, file_size, page_count, status) "
                "VALUES ('leg-1', 'old.pdf', 100, 2, 'extracted')"
            ))
            conn.execute(sa_text(
                "INSERT INTO document_chunks (id, document_id, document_name, page_number, chunk_index, char_count, word_count, text_content) "
                "VALUES ('leg_p2_c0', 'leg-1', 'old.pdf', 2, 0, 20, 3, 'Legacy chunk content')"
            ))

        r1 = run_phase2a_migrations(m_engine, u_dir)
        assert "chunking_strategy" in r1["added_columns"]
        assert "document_chunks.token_count" in r1["added_columns"]
        assert "document_chunks.chapter_title" in r1["added_columns"]

        # Historical chunk page_start/page_end backfilled accurately, content untouched
        with m_engine.connect() as conn:
            row = conn.execute(
                sa_text("SELECT page_start, page_end, text_content, token_count FROM document_chunks WHERE id='leg_p2_c0'")
            ).fetchone()
        assert row == (2, 2, "Legacy chunk content", None)

        # Repeated migration is idempotent
        r2 = run_phase2a_migrations(m_engine, u_dir)
        assert r2["added_columns"] == []
        m_engine.dispose()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
