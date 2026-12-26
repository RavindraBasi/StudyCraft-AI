"""
Phase 3A Test Suite: SQLite FTS5 BM25 Sparse Retrieval, Reciprocal Rank Fusion
(RRF), Hybrid Search, Fallback Handling, Sparse Index Lifecycle, Cross-Page
Compatibility, API Validation, and Notes Generation Integration.

All tests run against isolated temporary SQLite databases, FTS5 tables,
uploads, images, and ChromaDB persistence directories.
"""

import io
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sqlalchemy import text as sa_text

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

_TMP_ROOT = tempfile.mkdtemp(prefix="studycraft_phase3a_test_")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_TMP_ROOT) / 'test_p3a.db'}"
os.environ["STORAGE_DIR"] = str(Path(_TMP_ROOT) / "storage")
os.environ["CHROMA_DIR"] = str(Path(_TMP_ROOT) / "storage" / "chromadb")
os.environ["UPLOAD_DIR"] = str(Path(_TMP_ROOT) / "storage" / "uploads")
os.environ["IMAGES_DIR"] = str(Path(_TMP_ROOT) / "storage" / "images")
os.environ["GEMINI_API_KEY"] = ""
os.environ["MAX_FILE_SIZE_MB"] = "5"

from fastapi.testclient import TestClient  # noqa: E402
from app.core.database import SessionLocal, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.models.db_models import Document, DocumentChunk  # noqa: E402
from app.services import hybrid_retrieval_service, notes_service  # noqa: E402
from app.services.hybrid_retrieval_service import (  # noqa: E402
    RetrievalServiceError,
    compute_rrf_fusion,
    retrieve_chunks,
)
from app.services.sparse_retrieval_service import (  # noqa: E402
    backfill_sparse_index,
    build_fts5_query,
    get_sparse_index_count,
    search_sparse_chunks,
    sync_document_sparse_index,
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


def test_01_rrf_formula_dedup_single_list_unequal_and_deterministic():
    dense = [
        {"chunk_id": "c1", "text": "a", "page_number": 1, "similarity_score": 0.9},
        {"chunk_id": "c2", "text": "b", "page_number": 2, "similarity_score": 0.8},
        {"chunk_id": "c3", "text": "c", "page_number": 3, "similarity_score": 0.7},
    ]
    sparse = [
        {"chunk_id": "c2", "text": "b", "page_number": 2, "sparse_score": 4.2},
        {"chunk_id": "c4", "text": "d", "page_number": 4, "sparse_score": 3.1},
    ]

    fused = compute_rrf_fusion(dense, sparse, rrf_k=60, top_k=5)
    ids = [r["chunk_id"] for r in fused]
    # c2 appears in both lists (dense #2, sparse #1) -> strictly highest RRF
    assert ids[0] == "c2"
    expected_c2 = round(1 / 62 + 1 / 61, 6)
    assert fused[0]["rrf_score"] == expected_c2
    assert set(fused[0]["retrieval_sources"]) == {"dense", "sparse"}
    # Deduplicated: 4 unique candidates despite 5 total input items
    assert len(fused) == 4
    # Dense-only (c1, c3) and sparse-only (c4) preserved
    assert {"c1", "c3", "c4"} == set(ids[1:])
    # c1 (dense #1) ties c4 (sparse #1) -> deterministic tie-break by chunk_id
    assert ids[1] == "c1" and ids[2] == "c4"
    # Top-K enforcement
    assert len(compute_rrf_fusion(dense, sparse, rrf_k=60, top_k=2)) == 2
    # Empty candidate lists
    assert compute_rrf_fusion([], [], rrf_k=60, top_k=5) == []
    assert [r["chunk_id"] for r in compute_rrf_fusion(dense, [], rrf_k=60, top_k=2)] == ["c1", "c2"]
    assert [r["chunk_id"] for r in compute_rrf_fusion([], sparse, rrf_k=60, top_k=2)] == ["c2", "c4"]


def test_02_fts5_query_escaping_acronyms_unicode_and_empty():
    assert build_fts5_query("") == ""
    assert build_fts5_query("   \t\n  ") == ""
    q_special = build_fts5_query("SHA-256 slow_start (AIMD)* NOT test:value")
    assert "sha 256" in q_special.lower()
    assert "slow start" in q_special.lower()
    assert "aimd" in q_special.lower()
    # Must never emit unquoted FTS5 operators
    assert "*" not in q_special
    q_uni = build_fts5_query("Física Básica α β")
    assert "Física" in q_uni


def test_03_dense_sparse_hybrid_retrieval_isolation_and_lifecycle(client):
    _cleanup_all_docs(client)
    net_pdf = _make_pdf([
        [
            "Chapter 1: Transport Layer",
            "TCP congestion control uses AIMD and ssthresh with slow_start_window.",
            "SHA-256 ensures integrity of RFC 1918 packets across port 179.",
        ]
    ])
    db_pdf = _make_pdf([
        [
            "Chapter 1: Databases",
            "BCNF normalization eliminates transitive functional dependencies.",
            "B-Tree index accelerates sorted range scans.",
        ]
    ])
    net_id = client.post("/api/documents/upload", files={"file": ("net.pdf", net_pdf, "application/pdf")}).json()["id"]
    db_id = client.post("/api/documents/upload", files={"file": ("db.pdf", db_pdf, "application/pdf")}).json()["id"]

    db = SessionLocal()
    try:
        assert get_sparse_index_count(db, net_id) >= 1
        assert get_sparse_index_count(db, db_id) >= 1
    finally:
        db.close()

    # Exact acronym / identifier sparse search
    r_sp = client.post("/api/documents/search", json={"query": "SHA-256 slow_start_window", "top_k": 3, "strategy": "sparse"}).json()
    assert r_sp["requested_strategy"] == "sparse"
    assert r_sp["actual_strategy"] == "sparse"
    assert r_sp["degraded"] is False
    assert r_sp["total_results"] >= 1
    assert r_sp["results"][0]["document_id"] == net_id
    assert r_sp["results"][0]["sparse_score"] > 0

    # No matching sparse terms -> clean empty list (never fabricated)
    r_none = client.post("/api/documents/search", json={"query": "xylophone_quasar_unmatched", "top_k": 3, "strategy": "sparse"}).json()
    assert r_none["total_results"] == 0 and r_none["results"] == []

    # Dense compatibility
    r_de = client.post("/api/documents/search", json={"query": "relational table redundancy", "top_k": 3, "strategy": "dense"}).json()
    assert r_de["actual_strategy"] == "dense"
    assert r_de["results"][0]["document_id"] == db_id
    assert r_de["results"][0]["dense_similarity"] is not None

    # Hybrid RRF + document isolation
    r_hy = client.post(
        "/api/documents/search",
        json={"query": "AIMD slow start", "top_k": 5, "document_id": net_id, "strategy": "hybrid"},
    ).json()
    assert r_hy["actual_strategy"] == "hybrid"
    assert r_hy["rrf_k"] == 60
    assert r_hy["total_results"] >= 1
    assert all(hit["document_id"] == net_id for hit in r_hy["results"])
    assert r_hy["results"][0]["rrf_score"] > 0

    # Invalid strategy rejected (422)
    assert client.post("/api/documents/search", json={"query": "AIMD", "strategy": "invalid"}).status_code == 422
    assert client.get("/api/documents/search", params={"query": "AIMD", "strategy": "invalid"}).status_code == 422

    # Duplicate upload preserves sparse index count without duplicating entries
    db = SessionLocal()
    before_cnt = get_sparse_index_count(db, net_id)
    db.close()
    r_dup = client.post("/api/documents/upload", files={"file": ("net_copy.pdf", net_pdf, "application/pdf")})
    assert r_dup.status_code == 200 and r_dup.json()["is_duplicate"] is True
    db = SessionLocal()
    assert get_sparse_index_count(db, net_id) == before_cnt
    db.close()

    # Rechunking synchronises sparse index without stale chunks
    r_rc = client.post(f"/api/documents/{net_id}/chunk?target_tokens=120&max_tokens=200")
    assert r_rc.status_code == 200
    expected_cnt = r_rc.json()["total_chunks"]
    db = SessionLocal()
    assert get_sparse_index_count(db, net_id) == expected_cnt
    db.close()

    # Deletion cleans sparse index completely while leaving other doc intact
    assert client.delete(f"/api/documents/{net_id}").status_code == 204
    db = SessionLocal()
    assert get_sparse_index_count(db, net_id) == 0
    assert get_sparse_index_count(db, db_id) >= 1
    db.close()
    client.delete(f"/api/documents/{db_id}")


def test_04_backfill_idempotent_failed_and_stale_excluded(client):
    _cleanup_all_docs(client)
    doc_id = client.post(
        "/api/documents/upload",
        files={"file": ("bf.pdf", _make_pdf([["UniqueBackfillToken99 explanation text."]]), "application/pdf")},
    ).json()["id"]

    # Wipe FTS5 row for doc_id to simulate legacy pre-Phase-3A document
    with engine.begin() as conn:
        conn.execute(sa_text("DELETE FROM chunks_fts WHERE document_id = :d"), {"d": doc_id})
        # Insert an orphaned stale FTS5 row pointing to a non-existent chunk/doc
        conn.execute(
            sa_text(
                "INSERT INTO chunks_fts (chunk_id, document_id, text_content, chapter_title, section_title, document_name) "
                "VALUES ('ghost_c0', 'ghost_doc', 'UniqueBackfillToken99 ghost stale', '', '', 'ghost.pdf')"
            )
        )

    rep1 = backfill_sparse_index(engine)
    assert rep1["synced_documents"] >= 1
    assert rep1["purged_orphans"] >= 1

    # Repeated backfill is idempotent (no rebuild)
    rep2 = backfill_sparse_index(engine)
    assert rep2["synced_documents"] == 0
    assert rep2["purged_orphans"] == 0

    # Mark doc as failed -> excluded from sparse search
    db = SessionLocal()
    try:
        doc = db.query(Document).filter(Document.id == doc_id).first()
        doc.status = "failed"
        db.commit()
        hits = search_sparse_chunks("UniqueBackfillToken99", top_k=5, db=db)
        assert hits == []
        # Restore & verify searchable
        doc.status = "ready"
        db.commit()
        hits_ok = search_sparse_chunks("UniqueBackfillToken99", top_k=5, db=db)
        assert len(hits_ok) == 1 and hits_ok[0]["document_id"] == doc_id
    finally:
        db.close()

    client.delete(f"/api/documents/{doc_id}")


def test_05_fallback_when_dense_or_sparse_fails_and_both_fail(client):
    _cleanup_all_docs(client)
    doc_id = client.post(
        "/api/documents/upload",
        files={"file": ("fb.pdf", _make_pdf([["FallbackToken42 congestion control algorithm."]]), "application/pdf")},
    ).json()["id"]

    # Dense fails -> hybrid falls back to sparse cleanly with degraded=True
    with patch.object(hybrid_retrieval_service, "search_similar_chunks", side_effect=RuntimeError("chroma down")):
        res_d_fail = retrieve_chunks("FallbackToken42", top_k=3, strategy="hybrid", document_id=doc_id)
    assert res_d_fail["requested_strategy"] == "hybrid"
    assert res_d_fail["actual_strategy"] == "sparse"
    assert res_d_fail["degraded"] is True
    assert res_d_fail["total_results"] >= 1

    # Sparse fails -> hybrid falls back to dense cleanly with degraded=True
    with patch.object(hybrid_retrieval_service, "search_sparse_chunks", side_effect=RuntimeError("fts5 down")):
        res_s_fail = retrieve_chunks("FallbackToken42", top_k=3, strategy="hybrid", document_id=doc_id)
    assert res_s_fail["requested_strategy"] == "hybrid"
    assert res_s_fail["actual_strategy"] == "dense"
    assert res_s_fail["degraded"] is True
    assert res_s_fail["total_results"] >= 1

    # Both fail -> raises RetrievalServiceError(503), no fabricated results
    with (
        patch.object(hybrid_retrieval_service, "search_similar_chunks", side_effect=RuntimeError("chroma down")),
        patch.object(hybrid_retrieval_service, "search_sparse_chunks", side_effect=RuntimeError("fts5 down")),
    ):
        with pytest.raises(RetrievalServiceError) as exc:
            retrieve_chunks("FallbackToken42", top_k=3, strategy="hybrid")
        assert exc.value.status_code == 503

    client.delete(f"/api/documents/{doc_id}")


def test_06_notes_generation_with_hybrid_strategy_mocked(client):
    _cleanup_all_docs(client)
    doc_id = client.post(
        "/api/documents/upload",
        files={"file": ("notes_hy.pdf", _make_pdf([["TCP congestion control AIMD slow start window."]]), "application/pdf")},
    ).json()["id"]

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="## 1. Definition\nTCP uses AIMD.\n## 8. Source Pages\nPage 1."
    )
    with (
        patch.object(notes_service, "_build_gemini_client", return_value=mock_client),
        patch("app.services.image_service.get_document_images_from_db", return_value=[]),
        patch("app.services.image_service.fetch_web_educational_images", return_value=[]),
    ):
        res = notes_service.generate_exam_notes(
            topic="TCP AIMD",
            document_id=doc_id,
            top_k=3,
            api_key="fake-key",
            strategy="hybrid",
        )
    assert res["retrieval_strategy"] == "hybrid"
    assert res["source_pages"] == [1]
    assert len({c["chunk_id"] for c in res["retrieved_chunks"]}) == len(res["retrieved_chunks"])
    client.delete(f"/api/documents/{doc_id}")


def test_07_evaluation_metric_math_correctness():
    from evaluation.evaluate_retrieval import _compute_metrics_for_query

    m = _compute_metrics_for_query(["x", "rel1", "y", "rel2", "z"], {"rel1", "rel2"})
    assert m["p1"] == 0.0
    assert m["p3"] == pytest.approx(1 / 3)
    assert m["p5"] == pytest.approx(2 / 5)
    assert m["r1"] == 0.0
    assert m["r3"] == 0.5
    assert m["r5"] == 1.0
    assert m["hr1"] == 0.0 and m["hr3"] == 1.0 and m["hr5"] == 1.0
    assert m["mrr"] == 0.5
    assert 0.0 < m["ndcg5"] < 1.0
