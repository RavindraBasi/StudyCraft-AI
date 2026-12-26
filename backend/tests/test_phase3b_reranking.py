"""
Phase 3B Test Suite: Local ONNX Cross-Encoder Reranking, Token Limit & Truncation
Handling, Relevance Filtering, Insufficient Evidence Detection, Failure Fallback,
Notes Integration (No Gemini Call on Rejected Evidence), Offline QA Isolation, and
Evaluation Metric Correctness.

Tests real local ONNX inference (`cross-encoder/ms-marco-MiniLM-L6-v2`) when cached
AND uses deterministic mocks for failure/timeout/Gemini-suppression paths.
All tests run against isolated temporary SQLite, FTS5, uploads, and ChromaDB storage.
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

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

_TMP_ROOT = tempfile.mkdtemp(prefix="studycraft_phase3b_test_")
os.environ["STUDYCRAFT_DISABLE_DOTENV"] = "1"
os.environ["STUDYCRAFT_DISABLE_MODEL_DOWNLOAD"] = "1"
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_TMP_ROOT) / 'test_p3b.db'}"
os.environ["STORAGE_DIR"] = str(Path(_TMP_ROOT) / "storage")
os.environ["CHROMA_DIR"] = str(Path(_TMP_ROOT) / "storage" / "chromadb")
os.environ["UPLOAD_DIR"] = str(Path(_TMP_ROOT) / "storage" / "uploads")
os.environ["IMAGES_DIR"] = str(Path(_TMP_ROOT) / "storage" / "images")
os.environ["GEMINI_API_KEY"] = ""
os.environ["MAX_FILE_SIZE_MB"] = "5"

from fastapi.testclient import TestClient  # noqa: E402
from app.core.database import engine  # noqa: E402
from app.main import app  # noqa: E402
from app.services import hybrid_retrieval_service, notes_service, reranking_service  # noqa: E402
from app.services.hybrid_retrieval_service import (  # noqa: E402
    INSUFFICIENT_EVIDENCE_MESSAGE,
    apply_relevance_filter,
    retrieve_chunks,
)
from app.services.reranking_service import get_reranker, rerank_candidates  # noqa: E402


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


def test_01_real_onnx_reranker_lazy_load_token_limits_and_truncation():
    rr1 = get_reranker()
    rr2 = get_reranker()
    assert rr1 is rr2  # Lazy singleton reused
    assert rr1.max_seq_length <= 512

    # Normal pair encoding: [CLS] q [SEP] p [SEP]
    ids, mask, ttypes, trunc = rr1.encode_pair("TCP flow control", "Uses rwnd receiver window.")
    assert not trunc
    assert len(ids) == len(mask) == len(ttypes)
    assert ids[0] == rr1._cls_id and ids[-1] == rr1._sep_id
    assert ttypes[0] == 0 and ttypes[-1] == 1

    # Oversized passage + Unicode + long query explicitly truncated without exceeding limit
    long_q = " ".join(["congestion_window_cwnd"] * 120)
    long_p = " ".join(["TCP AIMD slow_start α β ∑ λ ssthresh"] * 120)
    ids_l, mask_l, ttypes_l, trunc_l = rr1.encode_pair(long_q, long_p, max_seq_length=256)
    assert trunc_l is True
    assert len(ids_l) <= 256
    assert len(ids_l) == len(mask_l) == len(ttypes_l)
    assert ids_l[0] == rr1._cls_id and ids_l[-1] == rr1._sep_id

    # Batch inference & hard-negative discrimination on real local ONNX weights
    scores, flags = rr1.score_pairs(
        "How does TCP prevent overflowing a slow receiver buffer?",
        [
            "TCP flow control prevents sender overrun using receiver advertised window rwnd.",
            "Ancient Egyptian pyramid limestone quarrying ramps in Giza.",
        ],
        batch_size=2,
    )
    assert len(scores) == 2 and len(flags) == 2
    assert scores[0] > scores[1]  # Relevant passage scores strictly higher than unrelated


def test_02_rerank_candidates_dedup_single_empty_metadata_and_deterministic():
    # Empty candidate list
    empty_res = rerank_candidates("test query", [])
    assert empty_res["results"] == [] and empty_res["reranking_applied"] is False

    # Single candidate preserves all metadata
    single = [{
        "chunk_id": "c1", "document_id": "d1", "text": "TCP rwnd flow control buffer.",
        "page_number": 2, "source_pages": [2, 3], "printed_page_labels": ["12", "13"],
        "chapter_title": "Ch 3", "section_title": "3.2 Flow Control",
        "dense_rank": 1, "sparse_rank": 2, "rrf_score": 0.032,
    }]
    res_s = rerank_candidates("TCP flow control", single)
    assert res_s["reranking_applied"] is True
    item = res_s["results"][0]
    assert item["chunk_id"] == "c1"
    assert item["source_pages"] == [2, 3]
    assert item["printed_page_labels"] == ["12", "13"]
    assert item["dense_rank"] == 1 and item["sparse_rank"] == 2
    assert item["reranker_rank"] == 1 and item["pre_rerank_rank"] == 1
    assert isinstance(item["reranker_score"], float)

    # Deduplication & deterministic tie-breaking on equal scores
    mock_rr = MagicMock()
    mock_rr.model_name = "mock-ce"
    mock_rr.score_pairs.return_value = ([2.5, 2.5], [False, False])
    cands = [
        {"chunk_id": "b", "text": "passage b"},
        {"chunk_id": "a", "text": "passage a"},
        {"chunk_id": "a", "text": "duplicate a"},
    ]
    with patch.object(reranking_service, "get_reranker", return_value=mock_rr):
        res_tie = rerank_candidates("q", cands)
    assert len(res_tie["results"]) == 2
    # Equal score -> tie-break by pre_rerank_rank (b=1 before a=2)
    assert [r["chunk_id"] for r in res_tie["results"]] == ["b", "a"]


def test_03_rerank_failure_and_timeout_fallbacks_never_claim_insufficient_evidence(client):
    _cleanup_all_docs(client)
    doc_id = client.post(
        "/api/documents/upload",
        files={"file": ("rr_fb.pdf", _make_pdf([["TCP congestion control AIMD slow start window."]]), "application/pdf")},
    ).json()["id"]

    # Reranker unavailable -> falls back to original ordering, status=retrieval_degraded
    with patch.object(reranking_service, "get_reranker", side_effect=RuntimeError("model missing")):
        res = retrieve_chunks("TCP congestion", top_k=3, strategy="hybrid", rerank=True, document_id=doc_id)
    assert res["reranking_requested"] is True
    assert res["reranking_applied"] is False
    assert res["reranking_degraded"] is True
    assert res["evidence_status"] == "retrieval_degraded"
    assert res["total_results"] >= 1

    # Reranker timeout -> graceful fallback, status=retrieval_degraded
    mock_rr = MagicMock()
    mock_rr.score_pairs.side_effect = TimeoutError("exceeded timeout")
    with patch.object(reranking_service, "get_reranker", return_value=mock_rr):
        res_to = retrieve_chunks("TCP congestion", top_k=3, strategy="hybrid", rerank=True, document_id=doc_id)
    assert res_to["reranking_degraded"] is True
    assert res_to["evidence_status"] == "retrieval_degraded"
    assert "timed out" in (res_to["reranking_reason"] or "").lower()

    # Reranker disabled via flag -> skips cross-encoder cleanly
    res_off = retrieve_chunks("TCP congestion", top_k=3, strategy="hybrid", rerank=False, document_id=doc_id)
    assert res_off["reranking_requested"] is False
    assert res_off["reranking_applied"] is False
    assert res_off["evidence_status"] == "sufficient_evidence"

    # Existing hybrid single-engine fallback remains compatible with reranking enabled
    with patch.object(hybrid_retrieval_service, "search_sparse_chunks", side_effect=RuntimeError("fts down")):
        res_sp_fail = retrieve_chunks("TCP congestion", top_k=3, strategy="hybrid", rerank=True, document_id=doc_id)
    assert res_sp_fail["degraded"] is True
    assert res_sp_fail["actual_strategy"] == "dense"
    assert res_sp_fail["reranking_applied"] is True
    assert res_sp_fail["evidence_status"] == "retrieval_degraded"

    client.delete(f"/api/documents/{doc_id}")


def test_04_relevance_filtering_and_api_search_diagnostics(client):
    _cleanup_all_docs(client)
    doc_a = client.post(
        "/api/documents/upload",
        files={"file": ("net.pdf", _make_pdf([
            ["TCP flow control uses receiver advertised window rwnd to prevent buffer overflow."],
        ]), "application/pdf")},
    ).json()["id"]
    doc_b = client.post(
        "/api/documents/upload",
        files={"file": ("bio.pdf", _make_pdf([
            ["Mitosis divides somatic cell nuclei into two genetically identical daughter cells."],
        ]), "application/pdf")},
    ).json()["id"]

    # Direct filter helper unit check
    accepted, rej = apply_relevance_filter(
        [
            {"chunk_id": "1", "reranker_score": 3.2},
            {"chunk_id": "2", "reranker_score": -1.5},
            {"chunk_id": "3", "reranker_score": None},  # Never reject unscored
        ],
        threshold=0.0,
    )
    assert [c["chunk_id"] for c in accepted] == ["1", "3"]
    assert rej == 1

    # Single-doc search with real reranking & filter enabled
    r_ok = client.post("/api/documents/search", json={
        "query": "How does TCP flow control prevent buffer overflow?",
        "top_k": 5, "document_id": doc_a, "strategy": "hybrid",
        "rerank": True, "relevance_filter": True, "relevance_threshold": 0.0,
    }).json()
    assert r_ok["reranking_applied"] is True
    assert r_ok["evidence_status"] == "sufficient_evidence"
    assert r_ok["results"][0]["document_id"] == doc_a
    assert r_ok["results"][0]["reranker_score"] is not None

    # No-answer out-of-domain query rejected cleanly -> insufficient_evidence
    r_no = client.post("/api/documents/search", json={
        "query": "Ancient Egyptian pyramid limestone quarrying ramps",
        "top_k": 5, "strategy": "hybrid",
        "rerank": True, "relevance_filter": True, "relevance_threshold": 0.0,
    }).json()
    assert r_no["evidence_status"] == "insufficient_evidence"
    assert r_no["total_results"] == 0
    assert r_no["filtered_out_count"] >= 1
    assert r_no["evidence_message"] == INSUFFICIENT_EVIDENCE_MESSAGE

    # All-doc search preserves isolation & GET endpoint accepts rerank flags
    r_get = client.get("/api/documents/search", params={
        "query": "mitosis daughter cells", "top_k": 2, "strategy": "hybrid", "rerank": "true"
    }).json()
    assert r_get["reranking_applied"] is True
    assert r_get["results"][0]["document_id"] == doc_b

    # Invalid strategy rejected (422)
    assert client.post("/api/documents/search", json={"query": "x", "strategy": "bad"}).status_code == 422

    client.delete(f"/api/documents/{doc_a}")
    client.delete(f"/api/documents/{doc_b}")


def test_05_notes_insufficient_evidence_never_calls_gemini_and_success_works(client):
    _cleanup_all_docs(client)
    doc_id = client.post(
        "/api/documents/upload",
        files={"file": ("notes_p3b.pdf", _make_pdf([
            ["TCP congestion control adjusts cwnd using slow start and AIMD."],
        ]), "application/pdf")},
    ).json()["id"]

    # Case 1: Rejected evidence MUST return structured insufficient_evidence WITHOUT calling Gemini
    mock_client = MagicMock()
    with patch.object(notes_service, "_build_gemini_client", return_value=mock_client):
        res_insuff = notes_service.generate_exam_notes(
            topic="Baroque oil painting chiaroscuro glazing",
            document_id=doc_id,
            top_k=3,
            api_key="fake-key",
            strategy="hybrid",
            rerank=True,
            relevance_filter=True,
            relevance_threshold=0.0,
        )
    assert res_insuff["evidence_status"] == "insufficient_evidence"
    assert res_insuff["notes_markdown"] == ""
    assert res_insuff["retrieved_chunks_count"] == 0
    assert res_insuff["filtered_out_count"] >= 1
    mock_client.models.generate_content.assert_not_called()

    # Case 2: Sufficient evidence calls Gemini normally and preserves 8 sections & citations
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="## 1. Definition\nTCP uses AIMD.\n## 8. Source Pages\nPage 1."
    )
    with (
        patch.object(notes_service, "_build_gemini_client", return_value=mock_client),
        patch("app.services.image_service.get_document_images_from_db", return_value=[]),
        patch("app.services.image_service.fetch_web_educational_images", return_value=[]),
    ):
        res_ok = notes_service.generate_exam_notes(
            topic="TCP congestion control AIMD",
            document_id=doc_id,
            top_k=3,
            api_key="fake-key",
            strategy="hybrid",
            rerank=True,
            relevance_filter=True,
            relevance_threshold=0.0,
        )
    assert res_ok["evidence_status"] == "sufficient_evidence"
    assert res_ok["reranking_applied"] is True
    assert res_ok["source_pages"] == [1]
    mock_client.models.generate_content.assert_called_once()

    client.delete(f"/api/documents/{doc_id}")


def test_06_offline_qa_isolation_flag_blocks_dotenv_loading():
    assert os.environ.get("STUDYCRAFT_DISABLE_DOTENV") == "1"
    with pytest.raises(notes_service.GeminiServiceError) as exc:
        notes_service.generate_exam_notes(topic="TCP", strategy="hybrid", rerank=False)
    assert exc.value.status_code == 503
    assert "missing" in str(exc.value).lower()


def test_07_evaluation_metric_math_correctness():
    from evaluation.evaluate_reranking import _compute_filter_metrics, _compute_graded_metrics

    gm = _compute_graded_metrics(["x", "p1", "p2", "y", "z"], {"p1": 2, "p2": 1})
    assert gm["p1"] == 0.0 and gm["p3"] == pytest.approx(2 / 3)
    assert gm["r3"] == 1.0 and gm["mrr"] == 0.5
    assert 0.0 < gm["ndcg5"] < 1.0

    fm = _compute_filter_metrics([3.0, 1.0, -2.0], [-4.0, -1.0, 2.0], threshold=0.0)
    assert fm["tp"] == 2 and fm["fn"] == 1 and fm["tn"] == 2 and fm["fp"] == 1
    assert fm["no_answer_rejection_rate"] == pytest.approx(2 / 3, abs=1e-3)
    assert fm["false_rejection_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert fm["evidence_acceptance_precision"] == pytest.approx(2 / 3, abs=1e-3)
    assert fm["evidence_acceptance_recall"] == pytest.approx(2 / 3, abs=1e-3)
    assert fm["coverage"] == pytest.approx(3 / 6, abs=1e-3)
