"""
Phase 3C Test Suite: Query Processing, Acronym Expansion & Ambiguity Handling,
Multi-Concept Decomposition, Multi-Query Rank Fusion, Context Deduplication,
MMR Diversity Selection, Token Budgeting, Adaptive Candidate Pooling,
API Integration, and Backward Compatibility.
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

_TMP_ROOT = tempfile.mkdtemp(prefix="studycraft_phase3c_test_")
os.environ["STUDYCRAFT_DISABLE_DOTENV"] = "1"
os.environ["STUDYCRAFT_DISABLE_MODEL_DOWNLOAD"] = "1"
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_TMP_ROOT) / 'test_p3c.db'}"
os.environ["STORAGE_DIR"] = str(Path(_TMP_ROOT) / "storage")
os.environ["CHROMA_DIR"] = str(Path(_TMP_ROOT) / "storage" / "chromadb")
os.environ["UPLOAD_DIR"] = str(Path(_TMP_ROOT) / "storage" / "uploads")
os.environ["IMAGES_DIR"] = str(Path(_TMP_ROOT) / "storage" / "images")
os.environ["GEMINI_API_KEY"] = ""
os.environ["MAX_FILE_SIZE_MB"] = "5"

from fastapi.testclient import TestClient  # noqa: E402
from app.core.database import engine  # noqa: E402
from app.main import app  # noqa: E402
from app.services import notes_service  # noqa: E402
from app.services.context_selection_service import (  # noqa: E402
    estimate_context_tokens,
    select_context_chunks,
)
from app.services.hybrid_retrieval_service import _fuse_variant_lists_rrf, retrieve_chunks  # noqa: E402
from app.services.query_processing_service import (  # noqa: E402
    decompose_multi_concept_query,
    expand_acronyms,
    normalize_query,
    process_query,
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


def test_01_query_normalization_preserves_math_code_identifiers_and_negations():
    assert normalize_query("  Explain   TCP  ") == "Explain TCP"
    assert normalize_query("TCP/IP\tand  O(n log n)  in C++") == "TCP/IP and O(n log n) in C++"
    assert normalize_query("a != b   not   equal  α + β") == "a != b not equal α + β"
    assert normalize_query("real-time  self-attention") == "real-time self-attention"

    pq = process_query("  Explain   back propagation  ")
    assert pq["original_query"] == "  Explain   back propagation  "
    assert pq["variants"][0] == "  Explain   back propagation  "
    assert any("backpropagation" in v.lower() for v in pq["variants"])


def test_02_acronym_expansion_ambiguous_and_unknown():
    # Unambiguous acronym expanded while preserving original
    e1 = expand_acronyms("How does TLB speed up paging?")
    assert "TLB" in e1["expanded_query"]
    assert "Translation Lookaside Buffer" in e1["expanded_query"]
    assert any(x["acronym"] == "TLB" for x in e1["applied_expansions"])

    # Ambiguous acronym WITHOUT context stays unexpanded
    e_amb = expand_acronyms("Explain ML")
    assert e_amb["applied_expansions"] == []
    assert "ML" in e_amb["ambiguous_skipped"]

    # Ambiguous acronym WITH contextual domain cue expands accurately
    e_ml = expand_acronyms("Explain ML", document_hint="machine_learning_classifier_dataset.pdf")
    assert any(x["acronym"] == "ML" and x["expansion"] == "Machine Learning" for x in e_ml["applied_expansions"])

    e_mle = expand_acronyms("Explain ML estimator with gaussian likelihood")
    assert any(x["acronym"] == "ML" and x["expansion"] == "Maximum Likelihood" for x in e_mle["applied_expansions"])

    # Unknown capitalized word not expanded
    e_unk = expand_acronyms("Explain XYZZY algorithm")
    assert e_unk["applied_expansions"] == []


def test_03_decomposition_variant_dedup_and_cap():
    d1 = decompose_multi_concept_query("Compare TCP and UDP")
    assert d1["decomposition_applied"] is True
    assert d1["subqueries"] == ["TCP", "UDP"]

    d2 = decompose_multi_concept_query("Difference between Ridge and Lasso regression")
    assert d2["decomposition_applied"] is True
    assert d2["subqueries"] == ["Ridge regression", "Lasso regression"]

    d3 = decompose_multi_concept_query("Explain deadlock prevention and avoidance")
    assert d3["decomposition_applied"] is True
    assert d3["subqueries"] == ["deadlock prevention", "deadlock avoidance"]

    # Negation blocks unsafe decomposition
    d_neg = decompose_multi_concept_query("Compare TCP not UDP and without headers")
    assert d_neg["decomposition_applied"] is False

    # Variant dedup & max cap enforced
    pq = process_query("Compare TCP and UDP", max_variants=3)
    assert len(pq["variants"]) <= 3
    assert pq["variants"][0] == "Compare TCP and UDP"


def test_04_multi_query_variant_rrf_deduplicates_and_prevents_inflation():
    v1 = [{"chunk_id": "c1", "text": "a"}, {"chunk_id": "c2", "text": "b"}]
    # Duplicate c1 inside same variant must NOT double-count inside v2
    v2 = [{"chunk_id": "c1", "text": "a"}, {"chunk_id": "c1", "text": "a"}, {"chunk_id": "c3", "text": "c"}]
    fused = _fuse_variant_lists_rrf([v1, v2], rrf_k=60, top_k=5)
    ids = [r["chunk_id"] for r in fused]
    assert len(ids) == 3 and ids[0] == "c1"
    assert fused[0]["variant_match_count"] == 2
    assert fused[0]["variant_rrf_score"] == round(2 / 61, 6)


def test_05_context_dedup_mmr_diversity_and_token_budget():
    cands = [
        {"chunk_id": "c1", "text": "TCP flow control uses receiver advertised window rwnd to prevent buffer overflow.", "reranker_score": 8.0, "page_number": 1, "document_name": "net.pdf"},
        {"chunk_id": "c1", "text": "TCP flow control uses receiver advertised window rwnd to prevent buffer overflow.", "reranker_score": 8.0, "page_number": 1, "document_name": "net.pdf"},
        {"chunk_id": "c2", "text": "TCP flow control uses the receiver advertised window rwnd to prevent buffer overflow.", "reranker_score": 7.8, "page_number": 1, "document_name": "net.pdf"},
        {"chunk_id": "c3", "text": "TCP congestion control protects intermediate routers using dynamic congestion window cwnd.", "reranker_score": 6.5, "page_number": 2, "document_name": "net.pdf"},
        {"chunk_id": "c4", "text": "def compute_f1(tp, fp, fn): return 2*tp / (2*tp + fp + fn)", "reranker_score": 6.0, "page_number": 3, "document_name": "ml.pdf"},
    ]

    res = select_context_chunks(
        cands, query="TCP flow and congestion control", max_chunks=5,
        enable_dedup=True, near_dup_threshold=0.85, enable_mmr=True, mmr_lambda=0.6,
    )
    ids = [c["chunk_id"] for c in res["selected_chunks"]]
    assert res["duplicate_removed_count"] == 2
    assert "c1" in ids and "c3" in ids and "c4" in ids
    assert res["mmr_applied"] is True
    assert res["token_count_method"] == "estimated_chars_div_4"

    # Very small token budget excludes chunks cleanly without slicing code/equations or violating budget
    small = select_context_chunks(
        cands, query="TCP", max_chunks=5, context_token_budget=480,
        system_reserve_tokens=280, prompt_overhead_tokens=160,
    )
    assert small["budget_violated"] is False
    assert small["excluded_count"] >= 1


def test_06_api_end_to_end_query_opt_context_opt_adaptive_pool_and_notes(client):
    _cleanup_all_docs(client)
    net_id = client.post(
        "/api/documents/upload",
        files={"file": ("net_p3c.pdf", _make_pdf([
            ["TCP flow control uses receiver advertised window rwnd to prevent buffer overflow."],
            ["UDP is a connectionless transport protocol with an 8-byte header offering best-effort delivery."],
        ]), "application/pdf")},
    ).json()["id"]

    # Multi-query + query optimization + adaptive pool + context optimization
    r = client.post("/api/documents/search", json={
        "query": "  Compare   TCP   and   UDP  ",
        "top_k": 5,
        "document_id": net_id,
        "strategy": "hybrid",
        "rerank": True,
        "query_optimization": True,
        "multi_query": True,
        "context_optimization": True,
        "adaptive_candidate_pool": True,
    }).json()
    assert r["original_query"] == "  Compare   TCP   and   UDP  "
    assert r["decomposition_applied"] is True
    assert len(r["query_variants"]) >= 2
    assert r["context_optimization_enabled"] is True
    assert r["evidence_status"] == "sufficient_evidence"
    assert all(hit["document_id"] == net_id for hit in r["results"])

    # Flags disabled preserve baseline behavior
    r_off = client.post("/api/documents/search", json={
        "query": "Compare TCP and UDP",
        "top_k": 2,
        "document_id": net_id,
        "strategy": "hybrid",
        "rerank": False,
        "query_optimization": False,
        "multi_query": False,
        "context_optimization": False,
    }).json()
    assert r_off["query_optimization_enabled"] is False
    assert r_off["context_optimization_enabled"] is False
    assert len(r_off["query_variants"]) == 1

    # Notes API compatibility with Phase 3C options (mocked Gemini)
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="## 1. Definition\nTCP vs UDP.\n## 8. Source Pages\nPages 1, 2."
    )
    with (
        patch.object(notes_service, "_build_gemini_client", return_value=mock_client),
        patch("app.services.image_service.get_document_images_from_db", return_value=[]),
        patch("app.services.image_service.fetch_web_educational_images", return_value=[]),
    ):
        notes_res = notes_service.generate_exam_notes(
            topic="Compare TCP and UDP",
            document_id=net_id,
            top_k=4,
            api_key="fake-key",
            strategy="hybrid",
            rerank=True,
            query_optimization=True,
            multi_query=True,
            context_optimization=True,
            context_token_budget=2500,
        )
    assert notes_res["evidence_status"] == "sufficient_evidence"
    assert notes_res["decomposition_applied"] is True
    assert notes_res["context_budget_tokens"] == 2500
    assert notes_res["estimated_context_tokens"] is not None
    assert mock_client.models.generate_content.called

    client.delete(f"/api/documents/{net_id}")


def test_07_estimate_tokens_and_evaluation_metric_math():
    assert estimate_context_tokens("") == 0
    assert estimate_context_tokens("12345678") == 2
    assert estimate_context_tokens("123456789") == 3

    from evaluation.evaluate_context_optimization import _multi_concept_coverage
    assert _multi_concept_coverage(["a", "b"], {"a": 2, "c": 2}) == 0.5
    assert _multi_concept_coverage(["a", "c"], {"a": 2, "c": 2}) == 1.0
    assert _multi_concept_coverage(["x"], {"a": 2}) == 0.0
