"""
Phase 5 Test Suite: Claim Extraction, Canonical Citations, Real Local ONNX NLI
Verification (`cross-encoder/nli-deberta-v3-xsmall`), Multi-Source & Conflict
Handling, Fallbacks, Timeouts, Secure PDF Serving, Path Traversal Protection,
PyMuPDF Highlighting, Offline Isolation, and Evaluation Metric Math.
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

_TMP_ROOT = tempfile.mkdtemp(prefix="studycraft_phase5_test_")
os.environ["STUDYCRAFT_DISABLE_DOTENV"] = "1"
os.environ["STUDYCRAFT_DISABLE_MODEL_DOWNLOAD"] = "1"
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_TMP_ROOT) / 'test_p5.db'}"
os.environ["STORAGE_DIR"] = str(Path(_TMP_ROOT) / "storage")
os.environ["CHROMA_DIR"] = str(Path(_TMP_ROOT) / "storage" / "chromadb")
os.environ["UPLOAD_DIR"] = str(Path(_TMP_ROOT) / "storage" / "uploads")
os.environ["IMAGES_DIR"] = str(Path(_TMP_ROOT) / "storage" / "images")
os.environ["GEMINI_API_KEY"] = ""
os.environ["MAX_FILE_SIZE_MB"] = "5"

from fastapi.testclient import TestClient  # noqa: E402
from app.core.database import engine  # noqa: E402
from app.main import app  # noqa: E402
from app.services import citation_verification_service, notes_service  # noqa: E402
from app.services.citation_verification_service import get_nli_verifier, verify_generated_answer  # noqa: E402
from app.services.claim_extraction_service import extract_claims  # noqa: E402
from app.services.pdf_highlight_service import locate_evidence_on_pdf_page, resolve_secure_pdf_path  # noqa: E402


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


def test_01_claim_extraction_bullets_tables_headings_analogies_code_math():
    md = (
        "## 1. Definition\n"
        "TCP flow control prevents receiver buffer overflow using rwnd [net_12]. It never sends more than rwnd.\n\n"
        "## 2. Details\n"
        "- [Analogy] Think of rwnd like a bucket size limiting how fast water pours in.\n"
        "- [Derived Example] If rwnd is 4 KB, sender pauses after 4 KB of unacked bytes.\n"
        "- Missing citation statement that has enough words to check.\n"
        "```python\n"
        "def foo():\n    return 42\n"
        "```\n"
        "$$\n"
        "L(w) = \\frac{1}{n} \\sum (y_i - \\hat{y}_i)^2\n"
        "$$\n\n"
        "## 3. Comparison Table\n"
        "| Criterion | TCP | UDP |\n"
        "| --- | --- | --- |\n"
        "| Header | Reliable stream [net_12] | 8-byte header [net_17] |\n\n"
        "## 8. Source Pages\n"
        "Page 12, Page 17\n"
    )
    res = extract_claims(md, known_source_ids={"net_12", "net_17"})
    assert res["skipped_counts"]["headings"] == 4
    assert res["skipped_counts"]["code_blocks"] >= 1
    assert res["skipped_counts"]["display_math"] >= 1
    assert res["skipped_counts"]["analogies"] == 1
    assert res["skipped_counts"]["derived_examples"] == 1
    # Table rows extracted as factual claims
    assert any(c["origin"] == "table" and "net_17" in c["cited_source_ids"] for c in res["claims"])
    # Missing citation claim still extracted & marked verifiable
    assert any("missing citation statement" in c["text"].lower() and c["verifiable"] for c in res["claims"])


def test_02_real_onnx_nli_label_mapping_entailment_neutral_contradiction_truncation():
    v = get_nli_verifier()
    # Verified label mapping from official config.json
    assert v.id2label == {0: "contradiction", 1: "entailment", 2: "neutral"}
    assert v.max_seq_length <= 512

    preds = v.predict_pairs([
        ("UDP adds an 8-byte header for connectionless, unordered delivery.", "UDP is connectionless and uses an 8-byte header."),
        ("UDP adds an 8-byte header for connectionless, unordered delivery.", "UDP was standardized in RFC 768 in 1980."),
        ("UDP adds an 8-byte header for connectionless, unordered delivery.", "UDP establishes a three-way handshake guaranteeing ordered delivery."),
    ])
    assert preds[0]["label"] == "entailment"
    assert preds[1]["label"] == "neutral"
    assert preds[2]["label"] == "contradiction"

    # Truncation flag set accurately on oversized premise
    long_prem = " ".join(["TCP congestion window cwnd"] * 220)
    _, _, trunc = v.encode_pair(long_prem, "TCP uses cwnd.", max_seq_length=256)
    assert trunc is True


def test_03_multi_source_conflict_invalid_missing_limit_and_fallbacks():
    chunks = [
        {"chunk_id": "src_a", "text": "UDP is connectionless and has no handshake.", "page_number": 1},
        {"chunk_id": "src_b", "text": "UDP always performs a three-way handshake before sending packets.", "page_number": 2},
    ]
    md = (
        "UDP establishes a three-way handshake before sending packets [src_a, src_b].\n"
        "This claim cites a fake excluded chunk [ghost_99].\n"
        "This factual claim has no citation attached anywhere inside.\n"
    )
    res = verify_generated_answer(md, chunks, enabled=True)
    assert res["verification_applied"] is True
    statuses = [c["verification_status"] for c in res["claims"] if c["verifiable"]]
    assert "contradicted" in statuses
    assert "invalid_citation" in statuses
    assert "missing_citation" in statuses
    assert res["summary"]["invalid_citation_ids_count"] == 1
    assert res["summary"]["claims_without_citations"] == 1

    # Disabled cleanly
    res_off = verify_generated_answer(md, chunks, enabled=False)
    assert res_off["verification_status"] == "disabled"
    assert res_off["verification_applied"] is False

    # Claim limit enforced
    many_md = "\n".join(f"UDP is connectionless and uses an 8-byte header {i} [src_a]." for i in range(6))
    res_lim = verify_generated_answer(many_md, chunks, enabled=True, max_claims=2)
    assert res_lim["verification_status"] == "completed_partial"
    assert res_lim["summary"]["skipped_due_to_limit"] == 4

    # Unavailable model / timeout NEVER misreports claim as unsupported
    with patch.object(citation_verification_service, "get_nli_verifier", side_effect=RuntimeError("missing")):
        res_err = verify_generated_answer("UDP is connectionless [src_a].", chunks, enabled=True)
    assert res_err["verification_status"] == "unavailable"
    assert res_err["claims"][0]["verification_status"] == "verification_unavailable"

    with patch.object(citation_verification_service, "get_nli_verifier", side_effect=TimeoutError("slow")):
        res_to = verify_generated_answer("UDP is connectionless [src_a].", chunks, enabled=True)
    assert res_to["verification_status"] == "timeout"
    assert res_to["claims"][0]["verification_status"] == "verification_unavailable"


def test_04_secure_pdf_serving_path_traversal_and_pymupdf_highlighting(client):
    _cleanup_all_docs(client)
    doc_id = client.post(
        "/api/documents/upload",
        files={"file": ("hl_p5.pdf", _make_pdf([
            ["TCP flow control prevents receiver buffer overflow using the rwnd header field."],
            ["UDP uses an 8-byte header for connectionless best-effort packet delivery."],
        ]), "application/pdf")},
    ).json()["id"]

    # Path traversal rejected safely
    assert resolve_secure_pdf_path("../../etc/passwd") is None
    assert resolve_secure_pdf_path("..\\sqlite") is None
    assert client.get("/api/documents/..%2Fsqlite/pdf").status_code in (400, 404)
    assert client.get("/api/documents/nonexistent-id-xyz/pdf").status_code == 404

    # Valid PDF served inline with proper media type
    r_pdf = client.get(f"/api/documents/{doc_id}/pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.headers["content-type"].startswith("application/pdf")
    assert r_pdf.content.startswith(b"%PDF")

    # Exact highlight match on page 1
    hl_exact = client.get(
        f"/api/documents/{doc_id}/pages/1/highlight",
        params={"text": "TCP flow control prevents receiver buffer overflow"},
    ).json()
    assert hl_exact["highlight_status"] == "exact_match"
    assert len(hl_exact["rects"]) >= 1

    # Approximate match labeled honestly (never exact_match)
    hl_approx = locate_evidence_on_pdf_page(
        doc_id, 1, "TCP flow control prevents receiver buffer overflow and completely unrelated trailing words here"
    )
    assert hl_approx["highlight_status"] == "approximate_match"

    # Unavailable when text absent from page
    hl_none = locate_evidence_on_pdf_page(doc_id, 2, "Ancient Egyptian limestone pyramids")
    assert hl_none["highlight_status"] == "unavailable"

    # Out-of-range page handled safely
    hl_oob = locate_evidence_on_pdf_page(doc_id, 99, "TCP flow control")
    assert hl_oob["highlight_status"] == "unavailable"

    client.delete(f"/api/documents/{doc_id}")


def test_05_notes_pipeline_integration_with_real_nli_verification(client):
    _cleanup_all_docs(client)
    doc_id = client.post(
        "/api/documents/upload",
        files={"file": ("e2e_p5.pdf", _make_pdf([
            ["UDP adds an 8-byte header for connectionless, unordered, best-effort delivery."],
        ]), "application/pdf")},
    ).json()["id"]

    # Retrieve chunk ID so mocked Gemini cites the real chunk ID
    chunks_resp = client.get(f"/api/documents/{doc_id}/chunks").json()
    real_cid = chunks_resp["chunks"][0]["chunk_id"]

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=(
            "## 1. Definition\n"
            f"UDP is a connectionless protocol with an 8-byte header [{real_cid}].\n"
            "## 8. Source Pages\nPage 1."
        )
    )
    with (
        patch.object(notes_service, "_build_gemini_client", return_value=mock_client),
        patch("app.services.image_service.get_document_images_from_db", return_value=[]),
        patch("app.services.image_service.fetch_web_educational_images", return_value=[]),
    ):
        resp = client.post(
            "/api/notes/generate",
            json={
                "topic": "UDP protocol",
                "document_id": doc_id,
                "answer_mode": "standard",
                "verify_citations": True,
                "api_key": "fake-key",
            },
        )
    assert resp.status_code == 200
    data = resp.json()
    ver = data["citation_verification"]
    assert ver is not None and ver["verification_applied"] is True
    assert ver["summary"]["supported_claims"] >= 1
    assert ver["summary"]["invalid_citation_ids_count"] == 0

    client.delete(f"/api/documents/{doc_id}")


def test_06_evaluation_metrics_math_correctness():
    from evaluation.evaluate_citation_verification import _classification_metrics

    m = _classification_metrics(
        ["supported", "supported", "unsupported", "contradicted"],
        ["supported", "unsupported", "unsupported", "contradicted"],
    )
    assert m["accuracy"] == 0.75
    assert m["false_supported_rate"] == 0.0
    assert m["false_unsupported_rate"] == 0.5
    assert m["confusion_matrix"]["supported"]["unsupported"] == 1
