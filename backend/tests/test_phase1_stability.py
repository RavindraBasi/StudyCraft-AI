"""
Phase 1 Stability & Regression Test Suite for StudyCraft AI.

All tests run against isolated temporary SQLite databases, upload directories,
image directories, and ChromaDB storage so real user data is never modified.
Gemini API interactions are tested with mocks (no live API calls).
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
from PIL import Image, ImageDraw
from pypdf import PdfWriter
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

# Configure isolated temporary environment BEFORE importing app modules
_TMP_ROOT = tempfile.mkdtemp(prefix="studycraft_phase1_test_")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_TMP_ROOT) / 'test.db'}"
os.environ["STORAGE_DIR"] = str(Path(_TMP_ROOT) / "storage")
os.environ["CHROMA_DIR"] = str(Path(_TMP_ROOT) / "storage" / "chromadb")
os.environ["UPLOAD_DIR"] = str(Path(_TMP_ROOT) / "storage" / "uploads")
os.environ["IMAGES_DIR"] = str(Path(_TMP_ROOT) / "storage" / "images")
os.environ["GEMINI_API_KEY"] = ""
os.environ["MAX_FILE_SIZE_MB"] = "1"
os.environ["CORS_ORIGINS"] = "http://localhost:5173,http://127.0.0.1:5173"

from fastapi.testclient import TestClient  # noqa: E402
from app.core.config import CHROMA_DIR, IMAGES_DIR, UPLOAD_DIR  # noqa: E402
from app.core.database import Base, SessionLocal, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.models.db_models import Document, DocumentChunk, DocumentImage  # noqa: E402
from app.services import notes_service  # noqa: E402
from app.services.notes_service import (  # noqa: E402
    GeminiServiceError,
    _classify_gemini_error,
    _extract_response_text,
    parse_markdown_sections,
)


SAMPLE_8_SECTION_MD = """## 1. Definition
TCP congestion control regulates packet transmission rate to prevent network collapse.

### Formal Notation
Congestion window is denoted `cwnd`.

## 2. Explanation
TCP uses feedback signals such as packet loss and duplicate ACKs to adjust `cwnd`.

## 3. Important Concepts
- Slow Start
- Congestion Avoidance
- AIMD (Additive Increase, Multiplicative Decrease)

## 4. Working / Process
1. Start `cwnd` at 1 MSS.
2. Double each RTT until `ssthresh`.
3. Increase linearly above `ssthresh`.

## 5. Example
If `ssthresh` is 16 MSS, `cwnd` grows 1, 2, 4, 8, 16, 17, 18.

## 6. Important Exam Points
- Distinguish flow control (`rwnd`) from congestion control (`cwnd`).

## 7. Short Revision Summary
TCP prevents congestion via slow start, congestion avoidance, and AIMD backoff.

## 8. Source Pages
- Page 1
"""


def _make_text_pdf_bytes(pages_text, title="Synthetic Textbook") -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    for text in pages_text:
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, 750, title)
        c.setFont("Helvetica", 11)
        y = 715
        for line in text.split("\n"):
            c.drawString(50, y, line)
            y -= 18
        c.showPage()
    c.save()
    return buf.getvalue()


def _make_diagram_pdf_bytes() -> bytes:
    img = Image.new("RGB", (420, 260), color=(235, 245, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([15, 15, 405, 245], outline=(0, 120, 215), width=3)
    draw.text((100, 120), "Figure 1.1: Test Diagram", fill=(10, 20, 40))
    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")
    img_buf.seek(0)

    pdf_buf = io.BytesIO()
    c = canvas.Canvas(pdf_buf, pagesize=letter)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 740, "Chapter 1: Photosynthesis Diagram Test")
    c.setFont("Helvetica", 11)
    c.drawString(50, 710, "Figure 1.1 illustrates light reactions inside chloroplasts.")
    c.drawImage(ImageReader(img_buf), 60, 380, width=380, height=230)
    c.showPage()
    c.save()
    return pdf_buf.getvalue()


def _make_blank_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_encrypted_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt("secret_test_password")
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _has_real_vector_engine() -> bool:
    """Check whether HuggingFace MiniLM ONNX model is reachable or cached locally."""
    try:
        from app.services.vector_service import get_embedding_function
        ef = get_embedding_function()
        emb = ef(["health probe"])
        return len(emb) == 1 and len(emb[0]) == 384
    except Exception:
        return False


VECTOR_ENGINE_READY = None


def _ensure_vector_flag() -> bool:
    global VECTOR_ENGINE_READY
    if VECTOR_ENGINE_READY is None:
        VECTOR_ENGINE_READY = _has_real_vector_engine()
    return VECTOR_ENGINE_READY


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as tc:
        yield tc


@pytest.fixture(scope="session", autouse=True)
def cleanup_tmp_root():
    yield
    try:
        engine.dispose()
    except Exception:
        pass
    shutil.rmtree(_TMP_ROOT, ignore_errors=True)


def test_01_health_and_root_endpoints(client):
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert r_root.json()["status"] == "online"

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "online"


def test_02_cors_configuration_no_wildcard_with_credentials(client):
    r = client.options(
        "/api/documents",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert r.headers.get("access-control-allow-credentials") == "true"

    r_blocked = client.options(
        "/api/documents",
        headers={
            "Origin": "https://untrusted.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert r_blocked.headers.get("access-control-allow-origin") is None


def test_03_invalid_and_oversized_upload_rejections_leave_no_orphan_records(client, monkeypatch):
    from app.api import documents as documents_api
    monkeypatch.setattr(documents_api, "MAX_FILE_SIZE_MB", 1)
    initial_count = len(client.get("/api/documents").json())

    # Invalid extension
    r_ext = client.post("/api/documents/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r_ext.status_code == 400

    # Empty 0-byte PDF
    r_empty = client.post("/api/documents/upload", files={"file": ("empty.pdf", b"", "application/pdf")})
    assert r_empty.status_code == 400

    # Fake/corrupted PDF header
    r_corrupt = client.post("/api/documents/upload", files={"file": ("corrupt.pdf", b"NOT_A_PDF", "application/pdf")})
    assert r_corrupt.status_code == 400

    # Encrypted PDF
    r_enc = client.post(
        "/api/documents/upload",
        files={"file": ("encrypted.pdf", _make_encrypted_pdf_bytes(), "application/pdf")},
    )
    assert r_enc.status_code == 400
    assert "encrypted" in r_enc.json()["detail"].lower() or "password" in r_enc.json()["detail"].lower()

    # Oversized PDF (> 1MB configured for test environment)
    oversized = b"%PDF-1.4\n" + (b"0" * (1024 * 1024 + 512))
    r_big = client.post("/api/documents/upload", files={"file": ("huge.pdf", oversized, "application/pdf")})
    assert r_big.status_code == 413

    after_count = len(client.get("/api/documents").json())
    assert after_count == initial_count


def test_04_scanned_blank_pdf_marked_empty(client):
    r = client.post(
        "/api/documents/upload",
        files={"file": ("scanned_blank.pdf", _make_blank_pdf_bytes(), "application/pdf")},
    )
    assert r.status_code == 201
    doc = r.json()
    assert doc["status"] == "empty"
    assert doc["page_count"] == 1
    assert len(doc["pages"]) == 1
    assert doc["pages"][0]["is_empty"] is True
    # Cleanup
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 204


def test_05_upload_extract_chunk_images_reextract_and_delete(client):
    pdf_bytes = _make_diagram_pdf_bytes()
    r = client.post(
        "/api/documents/upload",
        files={"file": ("biology_diagram_test.pdf", pdf_bytes, "application/pdf")},
    )
    assert r.status_code == 201
    doc = r.json()
    doc_id = doc["id"]
    assert doc["status"] == "ready"
    assert doc["indexing_status"] == "indexed"
    assert doc["page_count"] == 1
    assert len(doc["images"]) == 1

    img = doc["images"][0]
    img_id = img["id"]
    # Verify image file endpoint streams correctly
    r_img = client.get(f"/api/images/{img_id}/file")
    assert r_img.status_code == 200
    assert r_img.headers["content-type"].startswith("image/")

    # Re-extract must not duplicate pages, chunks, or image files
    r_re = client.post(f"/api/documents/{doc_id}/extract")
    assert r_re.status_code == 200
    re_data = r_re.json()
    assert re_data["total_pages"] == 1
    assert re_data["total_images_count"] == 1

    # Verify old image directory only has 1 file on disk
    img_dir = IMAGES_DIR / doc_id
    assert len(list(img_dir.glob("*"))) == 1

    # Verify chunk endpoint & parameter validation
    r_bad_chunk = client.post(f"/api/documents/{doc_id}/chunk?target_chunk_size=10")
    assert r_bad_chunk.status_code == 422

    r_chunks = client.get(f"/api/documents/{doc_id}/chunks")
    assert r_chunks.status_code == 200
    assert r_chunks.json()["total_chunks"] >= 1

    # Delete removes DB rows, PDF file, and extracted images directory
    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert client.get(f"/api/documents/{doc_id}").status_code == 404
    assert not (UPLOAD_DIR / f"{doc_id}.pdf").exists()
    assert not (IMAGES_DIR / doc_id).exists()


def test_06_get_and_post_search_routes_registered_and_isolated(client):
    # Regression check: GET /api/documents/search previously failed at import due to missing Optional
    doc1_id = client.post(
        "/api/documents/upload",
        files={"file": ("networks.pdf", _make_text_pdf_bytes([
            "TCP congestion control uses slow start and additive increase multiplicative decrease AIMD.",
        ]), "application/pdf")},
    ).json()["id"]
    doc2_id = client.post(
        "/api/documents/upload",
        files={"file": ("databases.pdf", _make_text_pdf_bytes([
            "Database normalization transforms relations into BCNF and third normal form to reduce redundancy.",
        ]), "application/pdf")},
    ).json()["id"]

    try:
        if not _ensure_vector_flag():
            pytest.skip("Local ONNX MiniLM model unavailable/uncached in this environment")

        r_get = client.get("/api/documents/search", params={"query": "TCP AIMD congestion", "top_k": 3, "document_id": doc1_id})
        assert r_get.status_code == 200
        get_data = r_get.json()
        assert get_data["total_results"] >= 1
        assert all(r["document_id"] == doc1_id for r in get_data["results"])

        r_post = client.post("/api/documents/search", json={"query": "BCNF normalization", "top_k": 3, "document_id": doc2_id})
        assert r_post.status_code == 200
        post_data = r_post.json()
        assert post_data["total_results"] >= 1
        assert all(r["document_id"] == doc2_id for r in post_data["results"])
    finally:
        client.delete(f"/api/documents/{doc1_id}")
        client.delete(f"/api/documents/{doc2_id}")


def test_07_persistence_across_db_session_reopen(client):
    r = client.post(
        "/api/documents/upload",
        files={"file": ("persist_test.pdf", _make_text_pdf_bytes(["Persistence check content."]), "application/pdf")},
    )
    assert r.status_code == 201
    doc_id = r.json()["id"]

    # Open a completely fresh SQLAlchemy session to confirm durable persistence
    db = SessionLocal()
    try:
        persisted = db.query(Document).filter(Document.id == doc_id).first()
        assert persisted is not None
        assert persisted.filename == "persist_test.pdf"
        assert len(persisted.pages) == 1
        assert len(persisted.chunks) >= 1
    finally:
        db.close()

    client.delete(f"/api/documents/{doc_id}")


def test_08_missing_gemini_api_key_returns_clear_503(client):
    r = client.post("/api/notes/generate", json={"topic": "TCP Congestion Control", "top_k": 3})
    assert r.status_code == 503
    assert "GEMINI_API_KEY" in r.json()["detail"]


def test_09_eight_section_markdown_parser_preserves_subsections():
    parsed = parse_markdown_sections(SAMPLE_8_SECTION_MD)
    assert "### Formal Notation" in parsed["definition"]
    assert "cwnd" in parsed["definition"]
    assert "feedback signals" in parsed["explanation"]
    assert "Slow Start" in parsed["important_concepts"]
    assert "Double each RTT" in parsed["working_process"]
    assert "ssthresh" in parsed["example"]
    assert "rwnd" in parsed["exam_points"]
    assert "AIMD backoff" in parsed["quick_revision"]
    assert "Page 1" in parsed["sources"]


def test_10_gemini_error_classification_and_mocked_responses():
    assert _classify_gemini_error(Exception("401 API_KEY_INVALID"))[2] == 401
    assert _classify_gemini_error(Exception("429 RESOURCE_EXHAUSTED quota"))[2] == 429
    assert _classify_gemini_error(Exception("404 model not found"))[2] == 503
    assert _classify_gemini_error(Exception("request timed out deadline_exceeded"))[2] == 504
    assert _classify_gemini_error(Exception("503 service unavailable"))[2] == 503
    assert _classify_gemini_error(Exception("400 INVALID_ARGUMENT"))[2] == 400

    # Empty / unexpected responses must raise clear GeminiServiceError
    with pytest.raises(GeminiServiceError):
        _extract_response_text(None)
    with pytest.raises(GeminiServiceError):
        _extract_response_text(SimpleNamespace(text="   "))
    with pytest.raises(GeminiServiceError):
        _extract_response_text(SimpleNamespace(text=None))
    with pytest.raises(GeminiServiceError):
        _extract_response_text(SimpleNamespace(text=12345))

    fake_chunks = [
        {
            "chunk_id": "abc_p1_c0",
            "document_name": "synthetic.pdf",
            "document_id": "doc-synth-1",
            "page_number": 1,
            "chunk_index": 0,
            "text": "TCP congestion control regulates packet flow using AIMD.",
            "char_count": 56,
            "word_count": 8,
            "distance": 0.1,
            "similarity_score": 0.9,
            "relevance_percentage": "90.0%",
        }
    ]

    # Mocked permanent auth error must NOT retry across models
    mock_client_auth = MagicMock()
    mock_client_auth.models.generate_content.side_effect = Exception("401 API_KEY_INVALID")
    with (
        patch.object(notes_service, "search_similar_chunks", return_value=fake_chunks),
        patch.object(notes_service, "_build_gemini_client", return_value=mock_client_auth),
    ):
        with pytest.raises(GeminiServiceError) as exc_info:
            notes_service.generate_exam_notes("TCP", api_key="fake-test-key")
        assert exc_info.value.status_code == 401
        assert mock_client_auth.models.generate_content.call_count == 1

    # Mocked successful generation produces parsed 8-section response
    mock_client_ok = MagicMock()
    mock_client_ok.models.generate_content.return_value = SimpleNamespace(text=SAMPLE_8_SECTION_MD)
    with (
        patch.object(notes_service, "search_similar_chunks", return_value=fake_chunks),
        patch.object(notes_service, "_build_gemini_client", return_value=mock_client_ok),
        patch("app.services.image_service.get_document_images_from_db", return_value=[]),
        patch("app.services.image_service.fetch_web_educational_images", return_value=[]),
    ):
        res = notes_service.generate_exam_notes("TCP Congestion Control", api_key="fake-test-key")
        assert res["source_pages"] == [1]
        assert res["document_name"] == "synthetic.pdf"
        assert "cwnd" in res["sections"]["definition"]
        assert "### Formal Notation" in res["sections"]["definition"]
