"""
Phase 9.1 — Release Validation, Security Gap Coverage & Quiesced Backup Consistency Tests.

Covers gaps identified during Phase 9.1 review:
1. Symlink/junction escape defense in `resolve_contained_path`.
2. Strict `IMAGES_DIR` containment in `/api/images` (`_resolve_secure_image_path`).
3. Backend consent enforcement on `POST /api/images/{id}/explain`.
4. Concurrent duplicate upload protection (thread race returns 1 active record).
5. Pinned immutable Hugging Face revision SHAs for active runtime models.
6. Stale/deleted document exclusion from dense, sparse, and hybrid search.
7. Quiesced multi-store backup & isolated restore consistency across SQLite tables,
   ChromaDB dense vectors, figure index, FTS5 sparse index, and live search.
"""

import io
import os
import re
import sqlite3
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("STUDYCRAFT_DISABLE_DOTENV", "1")
os.environ["GEMINI_API_KEY"] = ""

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import fitz  # PyMuPDF
from fastapi.testclient import TestClient

from app.core.backup import create_backup, restore_backup_isolated
from app.core.config import HF_PINNED_REVISIONS, IMAGES_DIR, STORAGE_DIR, UPLOAD_DIR
from app.core.database import SessionLocal
from app.core.security import resolve_contained_path
from app.api.images import _resolve_secure_image_path
from app.main import app
from app.models.db_models import Document, DocumentChunk, DocumentImage, DocumentPage
from app.services.sparse_retrieval_service import get_sparse_index_count
from app.services.vector_service import get_document_vector_count


def _build_synthetic_pdf_bytes(title: str = "Phase 9.1 Test Textbook") -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 90), "Chapter 1: Transport Layer Security Basics", fontsize=14)
    page.insert_text(
        (72, 130),
        "TCP uses a three-way handshake (SYN, SYN-ACK, ACK) to establish reliable ordered delivery.\n"
        "Flow control prevents fast senders from overwhelming slow receivers using a sliding window.\n"
        "Figure 1.1: Reliable client-server handshake timeline.",
        fontsize=11,
    )
    # Draw a simple vector box diagram so figure extraction finds a real figure
    page.draw_rect(fitz.Rect(90, 220, 210, 290), color=(0.1, 0.3, 0.7), width=2)
    page.draw_rect(fitz.Rect(310, 220, 430, 290), color=(0.7, 0.3, 0.1), width=2)
    page.draw_line(fitz.Point(210, 255), fitz.Point(310, 255), color=(0.1, 0.1, 0.1), width=2)
    page.insert_text((120, 260), "CLIENT", fontsize=11)
    page.insert_text((340, 260), "SERVER", fontsize=11)
    page.insert_text((90, 315), "Figure 1.1: Client-server transport diagram", fontsize=10)
    doc.set_metadata({"title": title, "author": "StudyCraft Test"})
    data = doc.tobytes()
    doc.close()
    return data


def test_01_symlink_escape_blocked_in_resolve_contained_path(tmp_path):
    base = tmp_path / "base"
    outside = tmp_path / "outside"
    base.mkdir()
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("sensitive", encoding="utf-8")

    # Test real symlink if OS permits, otherwise verify canonical resolve escape via mock
    link = base / "escape_link.txt"
    try:
        os.symlink(secret, link)
        assert resolve_contained_path(base, "escape_link.txt") is None
    except (OSError, NotImplementedError):
        orig_resolve = Path.resolve

        def fake_resolve(self, *args, **kwargs):
            if self.name == "escape_link.txt":
                return secret
            return orig_resolve(self, *args, **kwargs)

        with patch.object(Path, "resolve", fake_resolve):
            assert resolve_contained_path(base, "escape_link.txt") is None


def test_02_image_path_resolver_strictly_confines_to_images_dir():
    # Ensure files in uploads/ or chromadb/ cannot be served via /api/images/{id}/file
    dummy_upload = UPLOAD_DIR / "phase9_1_forbidden.pdf"
    dummy_upload.write_bytes(b"%PDF-1.4\n%test\n")
    try:
        assert _resolve_secure_image_path("uploads/phase9_1_forbidden.pdf") is None
        assert _resolve_secure_image_path("chromadb/chroma.sqlite3") is None
        assert _resolve_secure_image_path("../sqlite.db") is None
        assert _resolve_secure_image_path("images/../../sqlite.db") is None
        assert _resolve_secure_image_path("/etc/passwd") is None
    finally:
        if dummy_upload.exists():
            dummy_upload.unlink()

    # Valid file strictly inside IMAGES_DIR is allowed
    valid_dir = IMAGES_DIR / "phase9_1_ok"
    valid_dir.mkdir(parents=True, exist_ok=True)
    valid_img = valid_dir / "fig.png"
    valid_img.write_bytes(b"\x89PNG\r\n\x1a\n")
    try:
        rel = valid_img.relative_to(STORAGE_DIR).as_posix()
        resolved = _resolve_secure_image_path(rel)
        assert resolved == valid_img.resolve()
    finally:
        valid_img.unlink(missing_ok=True)
        valid_dir.rmdir()


def test_03_backend_image_explain_requires_explicit_consent():
    client = TestClient(app)
    with patch("app.api.images.explain_textbook_figure") as mock_explain:
        r = client.post(
            "/api/images/nonexistent-id/explain",
            json={"consent_external_transfer": False, "question": "What is this?"},
        )
    assert r.status_code == 400
    assert "consent" in r.json()["detail"].lower()
    mock_explain.assert_not_called()


def test_04_pinned_hf_revisions_are_immutable_40_hex_shas():
    required_repos = {
        "Xenova/all-MiniLM-L6-v2",
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        "cross-encoder/nli-deberta-v3-xsmall",
    }
    sha_re = re.compile(r"^[0-9a-f]{40}$")
    for repo in required_repos:
        assert repo in HF_PINNED_REVISIONS, f"Missing pinned revision for {repo}"
        assert sha_re.match(HF_PINNED_REVISIONS[repo]), f"Invalid SHA for {repo}"


def test_05_concurrent_duplicate_uploads_and_deleted_doc_exclusion():
    client = TestClient(app)
    pdf_bytes = _build_synthetic_pdf_bytes("Concurrent Dedup 9.1")

    def _upload():
        return client.post(
            "/api/documents/upload",
            files={"file": ("concurrent_91.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: _upload(), range(2)))

    assert all(r.status_code in (200, 201) for r in results)
    doc_ids = {r.json()["id"] for r in results}
    assert len(doc_ids) == 1
    doc_id = next(iter(doc_ids))
    dup_flags = sorted(bool(r.json().get("is_duplicate")) for r in results)
    assert dup_flags == [False, True]

    # Verify search finds it while active, then excludes it completely after deletion
    s_before = client.post("/api/documents/search", json={"query": "three-way handshake", "strategy": "hybrid"})
    assert s_before.status_code == 200
    assert any(res["document_id"] == doc_id for res in s_before.json()["results"])

    del_resp = client.delete(f"/api/documents/{doc_id}")
    assert del_resp.status_code == 204

    for strat in ("dense", "sparse", "hybrid"):
        s_after = client.post("/api/documents/search", json={"query": "three-way handshake", "strategy": strat})
        assert s_after.status_code == 200
        assert not any(res["document_id"] == doc_id for res in s_after.json()["results"])


def test_06_quiesced_backup_and_isolated_restore_consistency(tmp_path):
    """Verify full cross-store counts and live search after restoring to isolated storage."""
    client = TestClient(app)
    pdf_bytes = _build_synthetic_pdf_bytes("Backup Consistency Textbook 9.1")
    up = client.post(
        "/api/documents/upload",
        files={"file": ("backup_consistency_91.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["id"]

    try:
        db = SessionLocal()
        try:
            doc_count = db.query(Document).filter(Document.id == doc_id).count()
            page_count = db.query(DocumentPage).filter(DocumentPage.document_id == doc_id).count()
            chunk_count = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).count()
            figure_count = db.query(DocumentImage).filter(DocumentImage.document_id == doc_id).count()
            sparse_count = get_sparse_index_count(db, document_id=doc_id)
        finally:
            db.close()

        dense_count = get_document_vector_count(doc_id)
        assert doc_count == 1
        assert page_count >= 1
        assert chunk_count >= 1
        assert dense_count == chunk_count
        assert sparse_count == chunk_count

        # Locate active SQLite DB path from app database URL
        from app.core.config import DATABASE_URL

        assert DATABASE_URL.startswith("sqlite:///")
        live_db_path = Path(DATABASE_URL.replace("sqlite:///", "", 1))

        backup_dir = tmp_path / "backup_snap"
        restore_dir = tmp_path / "restore_isolated"
        manifest = create_backup(live_db_path, STORAGE_DIR, backup_dir, quiesced=True)
        assert manifest["consistency_mode"] == "quiesced"
        assert manifest["sqlite_integrity"].get("sqlite.db") == "ok"

        res = restore_backup_isolated(backup_dir, restore_dir)
        assert res["restored"] is True

        # Inspect restored SQLite DB directly (never touching live data)
        restored_db = restore_dir / "sqlite.db"
        conn = sqlite3.connect(str(restored_db))
        try:
            assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            r_docs = conn.execute("SELECT COUNT(*) FROM documents WHERE id = ?", (doc_id,)).fetchone()[0]
            r_pages = conn.execute("SELECT COUNT(*) FROM document_pages WHERE document_id = ?", (doc_id,)).fetchone()[0]
            r_chunks = conn.execute("SELECT COUNT(*) FROM document_chunks WHERE document_id = ?", (doc_id,)).fetchone()[0]
            r_figs = conn.execute("SELECT COUNT(*) FROM document_images WHERE document_id = ?", (doc_id,)).fetchone()[0]
            r_fts = conn.execute(
                "SELECT COUNT(*) FROM chunks_fts WHERE document_id = ?", (doc_id,)
            ).fetchone()[0]
            r_fts_hits = conn.execute(
                "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH ? AND document_id = ?",
                ('"handshake"', doc_id),
            ).fetchone()[0]
            assert (r_docs, r_pages, r_chunks, r_figs, r_fts) == (
                doc_count,
                page_count,
                chunk_count,
                figure_count,
                sparse_count,
            )
            assert r_fts_hits >= 1
        finally:
            conn.close()

        # Verify restored ChromaDB PersistentClient matches dense vector count & live search works
        restored_chroma = restore_dir / "storage" / "chromadb"
        assert restored_chroma.exists()
        import chromadb
        from chromadb.config import Settings
        from app.services.vector_service import get_embedding_function

        rc = chromadb.PersistentClient(
            path=str(restored_chroma),
            settings=Settings(anonymized_telemetry=False),
        )
        col = rc.get_collection("textbook_chunks", embedding_function=get_embedding_function())
        r_vecs = len(col.get(where={"document_id": doc_id})["ids"])
        assert r_vecs == dense_count
        qres = col.query(query_texts=["three-way handshake"], n_results=3, where={"document_id": doc_id})
        assert len(qres["ids"][0]) >= 1
        if figure_count > 0:
            fcol = rc.get_collection("textbook_figures", embedding_function=get_embedding_function())
            r_fvecs = len(fcol.get(where={"document_id": doc_id})["ids"])
            assert r_fvecs >= 1
    finally:
        client.delete(f"/api/documents/{doc_id}")
