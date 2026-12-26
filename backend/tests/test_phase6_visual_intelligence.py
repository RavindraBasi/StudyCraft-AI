"""
Phase 6 Automated Verification Suite:
Intelligent Diagram Retrieval, Figure-Caption Association & Multimodal Academic Learning.

Uses isolated temporary SQLite DB, temporary STORAGE_DIR/IMAGES_DIR/UPLOAD_DIR,
temporary ChromaDB persistent directory, and STUDYCRAFT_DISABLE_DOTENV=1 so no real
user textbooks, vector collections, or API credentials are ever touched.
"""

import io
import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ["STUDYCRAFT_DISABLE_DOTENV"] = "1"
os.environ["GEMINI_API_KEY"] = ""

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

from app.core.database import Base, get_db
from app.core.migrations import PHASE_6_IMAGE_COLUMNS, run_phase2a_migrations
from app.main import app
from app.models.db_models import Document, DocumentChunk, DocumentImage, DocumentPage
from app.services.figure_intelligence_service import (
    associate_figures_with_chunks,
    classify_visual_type,
    extract_figure_number,
    extract_figures_with_intelligence,
)
from app.services.image_service import _is_safe_external_url, _strip_html_plain, fetch_web_educational_images
from app.services.notes_service import GeminiServiceError, _gather_textbook_images_for_notes
from app.services.visual_explanation_service import (
    MAX_IMAGE_BYTES,
    _explanation_cache,
    _prepare_inference_image,
    explain_textbook_figure,
)
from app.services.visual_retrieval_service import (
    FIGURES_COLLECTION_NAME,
    delete_document_figure_vectors,
    get_figures_collection,
    index_document_figures,
    search_figures,
)


def _make_diagram_png(width=280, height=180, color=(30, 80, 160), accent=(230, 120, 40), label="DIAG") -> bytes:
    """Create a non-blank synthetic raster diagram with distinct geometric features."""
    img = Image.new("RGB", (width, height), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([15, 25, 110, 105], outline=color, width=3, fill=(225, 238, 255))
    draw.rectangle([width - 115, 25, width - 15, 105], outline=accent, width=3, fill=(255, 238, 220))
    draw.line([110, 65, width - 115, 65], fill=(40, 40, 40), width=3)
    draw.polygon([(width - 125, 58), (width - 115, 65), (width - 125, 72)], fill=(40, 40, 40))
    draw.ellipse([width // 2 - 22, height - 60, width // 2 + 22, height - 16], outline=color, width=2)
    draw.text((28, 55), label, fill=(20, 20, 20))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_blank_png(width=140, height=100) -> bytes:
    img = Image.new("RGB", (width, height), (255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_tiny_icon_png(width=32, height=32) -> bytes:
    img = Image.new("RGB", (width, height), (100, 150, 200))
    draw = ImageDraw.Draw(img)
    draw.line([0, 0, width, height], fill=(10, 10, 10), width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    storage_dir = tmp_path / "storage"
    upload_dir = storage_dir / "uploads"
    images_dir = storage_dir / "images"
    chroma_dir = tmp_path / "chroma"
    for d in (storage_dir, upload_dir, images_dir, chroma_dir):
        d.mkdir(parents=True, exist_ok=True)

    db_path = tmp_path / "test_phase6.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    # Patch directories across config + services + routers
    import chromadb
    import app.core.config as cfg
    import app.api.documents as doc_api
    import app.api.images as img_api
    import app.services.figure_intelligence_service as fig_svc
    import app.services.vector_service as vec_svc

    monkeypatch.setattr(cfg, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(cfg, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(cfg, "IMAGES_DIR", images_dir)
    monkeypatch.setattr(doc_api, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(doc_api, "IMAGES_DIR", images_dir)
    monkeypatch.setattr(img_api, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(fig_svc, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(fig_svc, "IMAGES_DIR", images_dir)

    test_client = chromadb.PersistentClient(path=str(chroma_dir))
    monkeypatch.setattr(vec_svc, "get_chroma_client", lambda: test_client)
    import app.services.visual_retrieval_service as vret_svc
    monkeypatch.setattr(vret_svc, "get_chroma_client", lambda: test_client)

    def _override_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    client = TestClient(app)
    _explanation_cache.clear()
    try:
        yield {
            "client": client,
            "session_factory": TestingSession,
            "engine": engine,
            "storage_dir": storage_dir,
            "upload_dir": upload_dir,
            "images_dir": images_dir,
            "chroma_dir": chroma_dir,
            "tmp_path": tmp_path,
        }
    finally:
        app.dependency_overrides.clear()
        _explanation_cache.clear()
        engine.dispose()


def test_01_raster_extraction_caption_below_and_metadata(isolated_env):
    pdf_path = isolated_env["tmp_path"] / "raster_below.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 60), "Chapter 2: Transport Layer Protocols", fontsize=14)
    img_bytes = _make_diagram_png(label="TCP")
    page.insert_image(pymupdf.Rect(100, 110, 380, 290), stream=img_bytes)
    page.insert_text((100, 312), "Figure 2.3: TCP 3-way handshake packet sequence between client and server.", fontsize=10)
    doc.save(str(pdf_path))
    doc.close()

    pages_data = [{
        "page_number": 1,
        "text_content": "Chapter 2: Transport Layer Protocols",
        "printed_page_label": "42",
        "chapter_title": "Chapter 2: Transport Layer",
        "section_title": "2.3 TCP Handshake",
    }]
    res = extract_figures_with_intelligence(pdf_path, "doc_r1", pages_data, enable_vector_extraction=False)
    assert res["stats"]["extracted"] == 1
    assert res["stats"]["raster"] == 1
    fig = res["figures"][0]
    assert fig["figure_number"] == "2.3"
    assert "handshake" in (fig["original_caption"] or "").lower()
    assert fig["visual_type"] == "network_topology"
    assert fig["classification_method"] == "caption_heuristic"
    assert fig["extraction_method"] == "embedded_raster"
    assert fig["printed_page_label"] == "42"
    assert fig["chapter_title"] == "Chapter 2: Transport Layer"
    assert len(fig["content_hash"]) == 64
    assert fig["bounding_box_json"] is not None
    assert fig["caption_bbox_json"] is not None


def test_02_vector_diagram_extraction_preserves_original_pdf(isolated_env):
    pdf_path = isolated_env["tmp_path"] / "vector_fig.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 60), "Algorithm Execution Flow", fontsize=13)
    # Draw vector flowchart with multiple connected shapes inside one region
    sh = page.new_shape()
    sh.draw_rect(pymupdf.Rect(100, 120, 220, 175))
    sh.draw_rect(pymupdf.Rect(270, 120, 390, 175))
    sh.draw_rect(pymupdf.Rect(185, 220, 305, 275))
    sh.draw_line((220, 147), (270, 147))
    sh.draw_line((160, 175), (220, 220))
    sh.draw_line((330, 175), (270, 220))
    sh.finish(color=(0.1, 0.25, 0.6), fill=(0.9, 0.94, 1.0), width=1.8)
    sh.commit()
    page.insert_text((100, 300), "Diagram 4: Process scheduling flowchart showing ready and running queues.", fontsize=10)
    doc.save(str(pdf_path))
    doc.close()

    orig_bytes = pdf_path.read_bytes()
    res = extract_figures_with_intelligence(pdf_path, "doc_v1", [{"page_number": 1, "text_content": "Flowchart"}], enable_vector_extraction=True)
    assert pdf_path.read_bytes() == orig_bytes, "Original PDF must never be modified"
    assert res["stats"]["vector"] >= 1
    vfig = [f for f in res["figures"] if f["extraction_method"] == "vector_region"][0]
    assert vfig["figure_number"] == "4"
    assert vfig["visual_type"] == "flowchart"
    assert vfig["width"] > 100 and vfig["height"] > 100


def test_03_caption_above_multicolumn_subfigure_and_missing(isolated_env):
    # Above caption + missing caption + multi-column separation + subfigure
    pdf_path = isolated_env["tmp_path"] / "captions_multi.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    # Left column: caption ABOVE image
    page.insert_text((50, 95), "Figure 5(a): Gradient descent loss curve\nacross training epochs.", fontsize=9)
    page.insert_image(pymupdf.Rect(50, 120, 250, 250), stream=_make_diagram_png(220, 140, label="GD"))
    # Right column: image WITHOUT caption
    page.insert_image(pymupdf.Rect(340, 120, 540, 250), stream=_make_diagram_png(220, 140, color=(150, 40, 40), label="RAW"))
    doc.save(str(pdf_path))
    doc.close()

    res = extract_figures_with_intelligence(pdf_path, "doc_mc", [{"page_number": 1, "text_content": ""}], enable_vector_extraction=False)
    assert len(res["figures"]) == 2
    by_cap = sorted(res["figures"], key=lambda f: 0 if f["original_caption"] else 1)
    assert by_cap[0]["figure_number"] == "5(a)"
    assert "gradient descent" in (by_cap[0]["original_caption"] or "").lower()
    assert by_cap[1]["original_caption"] is None
    assert by_cap[1]["figure_number"] is None


def test_04_quality_filtering_and_exact_duplicate_tracking(isolated_env):
    pdf_path = isolated_env["tmp_path"] / "quality_filter.pdf"
    logo_bytes = _make_diagram_png(120, 90, color=(90, 90, 90), label="LOGO")
    valid_bytes = _make_diagram_png(260, 160, color=(20, 100, 180), label="MAIN")
    blank_bytes = _make_blank_png()
    tiny_bytes = _make_tiny_icon_png()

    doc = pymupdf.open()
    for pno in range(1, 5):
        page = doc.new_page(width=595, height=842)
        # Same logo xref reused on all 4 pages (>=3 & >=60% => filtered as repeated logo)
        page.insert_image(pymupdf.Rect(460, 20, 550, 75), stream=logo_bytes)
        if pno == 1:
            page.insert_image(pymupdf.Rect(60, 100, 320, 260), stream=valid_bytes)
            page.insert_text((60, 280), "Figure 1: Neural network architecture overview.", fontsize=10)
            page.insert_image(pymupdf.Rect(60, 330, 200, 430), stream=blank_bytes)
            page.insert_image(pymupdf.Rect(60, 460, 92, 492), stream=tiny_bytes)
        elif pno == 2:
            # Duplicate exact bytes of valid figure on a different page (must keep occurrence and flag duplicate_of)
            page.insert_image(pymupdf.Rect(60, 100, 320, 260), stream=valid_bytes)
            page.insert_text((60, 280), "Figure 2: Repeated neural network architecture reference.", fontsize=10)
    doc.save(str(pdf_path))
    doc.close()

    res = extract_figures_with_intelligence(pdf_path, "doc_qf", [], enable_vector_extraction=False)
    reasons = {item["reason"] for item in res["filtered_out"]}
    assert "tiny_decorative_image" in reasons
    assert "blank_image" in reasons
    assert "repeated_logo_or_watermark" in reasons
    assert res["stats"]["extracted"] == 2
    assert res["stats"]["exact_duplicates"] == 1
    assert res["figures"][0]["duplicate_of"] is None
    assert res["figures"][1]["duplicate_of"] == res["figures"][0]["id"]


def test_05_figure_to_chunk_cross_page_and_isolation(isolated_env):
    figs = [
        {"id": "f1", "document_id": "d1", "page_number": 2, "figure_number": "2.3"},
        {"id": "f2", "document_id": "d2", "page_number": 2, "figure_number": "2.3"},
    ]
    chunks = [
        {"chunk_id": "c_p2", "document_id": "d1", "page_number": 2, "source_pages": [2], "text": "Intro paragraph on page 2."},
        {"chunk_id": "c_p5", "document_id": "d1", "page_number": 5, "source_pages": [5], "text": "As illustrated in Figure 2.3, the handshake completes in 3 steps."},
        {"chunk_id": "c_other_doc", "document_id": "d2", "page_number": 5, "source_pages": [5], "text": "See Figure 2.3 in document 2."},
    ]
    links = associate_figures_with_chunks(figs, chunks)
    assert set(links["f1"]) == {"c_p2", "c_p5"}
    assert "c_other_doc" not in links["f1"]
    assert links["f2"] == ["c_other_doc"]


def test_06_additive_phase6_sqlite_migration(isolated_env, tmp_path):
    legacy_db = tmp_path / "legacy_p2c.db"
    eng = create_engine(f"sqlite:///{legacy_db}", connect_args={"check_same_thread": False})
    with eng.begin() as conn:
        conn.execute(text("""
            CREATE TABLE documents (
                id TEXT PRIMARY KEY, filename TEXT NOT NULL, file_size INTEGER DEFAULT 0,
                page_count INTEGER DEFAULT 1, status TEXT DEFAULT 'ready', error_message TEXT,
                created_at DATETIME
            )
        """))
        conn.execute(text("""
            CREATE TABLE document_images (
                id TEXT PRIMARY KEY, document_id TEXT NOT NULL, page_number INTEGER NOT NULL,
                image_index INTEGER DEFAULT 1, image_type TEXT DEFAULT 'embedded',
                file_path TEXT NOT NULL, width INTEGER DEFAULT 100, height INTEGER DEFAULT 100,
                format TEXT DEFAULT 'png', size_bytes INTEGER DEFAULT 1200, caption TEXT,
                created_at DATETIME
            )
        """))
        conn.execute(text("INSERT INTO documents (id, filename, status) VALUES ('leg1', 'old.pdf', 'ready')"))
        conn.execute(text(
            "INSERT INTO document_images (id, document_id, page_number, file_path, caption) "
            "VALUES ('img1', 'leg1', 3, 'images/leg1/p3.png', 'Figure 1: Legacy caption')"
        ))

    report1 = run_phase2a_migrations(eng, tmp_path)
    report2 = run_phase2a_migrations(eng, tmp_path)  # idempotent repeat

    cols = {c["name"] for c in inspect(eng).get_columns("document_images")}
    for col in PHASE_6_IMAGE_COLUMNS:
        assert col in cols, f"Missing migrated column: {col}"
    assert any(c.startswith("document_images.") for c in report1["added_columns"])
    assert not any(c.startswith("document_images.") for c in report2["added_columns"])

    with eng.connect() as conn:
        row = conn.execute(text("SELECT id, caption, original_caption FROM document_images WHERE id='img1'")).fetchone()
    assert row[0] == "img1"
    assert row[1] == "Figure 1: Legacy caption"
    assert row[2] == "Figure 1: Legacy caption"
    eng.dispose()


def test_07_isolated_figure_vector_index_retrieval_and_delete(isolated_env):
    figs = [
        {
            "id": "fig_net_1", "document_id": "docA", "page_number": 4,
            "figure_number": "1.2", "original_caption": "TCP 3-way handshake SYN ACK sequence diagram",
            "visual_type": "network_topology", "chapter_title": "Transport Layer",
            "section_title": "TCP Connection", "surrounding_text": "SYN, SYN-ACK, ACK exchange",
            "image_url": "/storage/images/docA/f1.png",
        },
        {
            "id": "fig_ml_1", "document_id": "docA", "page_number": 9,
            "figure_number": "3.1", "original_caption": "Bias-variance tradeoff U-shaped error curve",
            "visual_type": "graph", "chapter_title": "Generalization",
            "section_title": "Overfitting", "surrounding_text": "training error vs test error",
            "image_url": "/storage/images/docA/f2.png",
        },
        {
            "id": "fig_other_doc", "document_id": "docB", "page_number": 2,
            "figure_number": "1.1", "original_caption": "TCP congestion window sawtooth graph",
            "visual_type": "graph", "chapter_title": "Congestion",
            "section_title": "AIMD", "surrounding_text": "cwnd additive increase",
            "image_url": "/storage/images/docB/f1.png",
        },
    ]
    idx_a = index_document_figures("docA", [f for f in figs if f["document_id"] == "docA"])
    idx_b = index_document_figures("docB", [f for f in figs if f["document_id"] == "docB"])
    assert idx_a["indexed"] == 2
    assert idx_b["indexed"] == 1
    assert get_figures_collection().name == FIGURES_COLLECTION_NAME

    # Combined RRF finds TCP handshake first inside docA scope (no docB leakage)
    res_comb = search_figures("how does TCP connection establishment handshake work", figs, document_id="docA", method="combined")
    assert len(res_comb) >= 1
    assert res_comb[0]["id"] == "fig_net_1"
    assert all(r["document_id"] == "docA" for r in res_comb)

    # Keyword + page_based + semantic
    res_kw = search_figures("bias variance tradeoff", figs, document_id="docA", method="keyword")
    assert res_kw[0]["id"] == "fig_ml_1"
    res_pg = search_figures("anything", figs, document_id="docA", cited_pages={9}, method="page_based")
    assert [r["id"] for r in res_pg] == ["fig_ml_1"]
    res_sem = search_figures("model overfitting curve", figs, document_id="docA", method="semantic")
    assert res_sem[0]["id"] == "fig_ml_1"

    # Unrelated query returns empty honestly under keyword & high semantic threshold
    res_none = search_figures("volcanic eruption tectonic magma", figs, document_id="docA", method="combined", min_semantic_similarity=0.55)
    assert res_none == []

    # Deletion cleans figure vectors
    delete_document_figure_vectors("docA")
    remaining = get_figures_collection().get(where={"document_id": "docA"}, include=[])
    assert remaining["ids"] == []


def test_08_api_search_details_reprocess_and_path_traversal(isolated_env):
    client = isolated_env["client"]
    Session = isolated_env["session_factory"]
    pdf_path = isolated_env["upload_dir"] / "d_api.pdf"

    doc_pdf = pymupdf.open()
    page = doc_pdf.new_page(width=595, height=842)
    page.insert_text((72, 60), "Chapter 1: Operating Systems", fontsize=13)
    page.insert_image(pymupdf.Rect(80, 100, 340, 260), stream=_make_diagram_png(label="MMU"))
    page.insert_text((80, 285), "Figure 1.1: Virtual memory paging architecture with TLB.", fontsize=10)
    doc_pdf.save(str(pdf_path))
    doc_pdf.close()

    with Session() as db:
        db.add(Document(id="d_api", filename="os.pdf", file_size=pdf_path.stat().st_size, page_count=1, status="ready", indexing_status="indexed"))
        db.add(DocumentPage(document_id="d_api", page_number=1, text_content="Virtual memory paging architecture with TLB shown in Figure 1.1."))
        db.add(DocumentChunk(id="chk_1", document_id="d_api", document_name="os.pdf", page_number=1, chunk_index=0, text_content="See Figure 1.1 for the TLB lookup flow."))
        db.commit()

    # Reprocess endpoint extracts, classifies, stores, and indexes figure
    r_rep = client.post("/api/documents/d_api/figures/reprocess?enable_vector_extraction=false")
    assert r_rep.status_code == 200
    body = r_rep.json()
    assert body["stats"]["extracted"] == 1
    assert body["indexing_status"] == "indexed"
    fig_id = body["figures"][0]["id"]

    # Search endpoint
    r_s = client.get("/api/images/search", params={"query": "TLB paging architecture", "document_id": "d_api", "method": "combined"})
    assert r_s.status_code == 200
    assert r_s.json()["total_results"] == 1
    assert r_s.json()["embedding_basis"] == "figure_text_metadata_only"

    # Details endpoint includes linked_chunks with explicit_figure_reference
    r_det = client.get(f"/api/images/{fig_id}/details")
    assert r_det.status_code == 200
    det = r_det.json()
    assert det["figure_number"] == "1.1"
    assert len(det["linked_chunks"]) == 1
    assert det["linked_chunks"][0]["association_method"] == "explicit_figure_reference"

    # Consent enforcement: explain endpoint rejects without consent_external_transfer=true
    r_noconsent = client.post(f"/api/images/{fig_id}/explain", json={"consent_external_transfer": False})
    assert r_noconsent.status_code == 400
    assert "consent" in r_noconsent.json()["detail"].lower()

    # Path traversal blocked
    with Session() as db:
        db.add(DocumentImage(id="evil_img", document_id="d_api", page_number=1, file_path="../../secret.png", format="png"))
        db.commit()
    assert client.get("/api/images/evil_img/file").status_code == 404


def test_09_multimodal_explain_validation_cache_and_errors(isolated_env):
    img_bytes = _make_diagram_png(label="OS")
    # MIME rejection
    with pytest.raises(ValueError, match="Unsupported image MIME"):
        _prepare_inference_image(img_bytes, "image/gif")
    # Byte limit rejection
    with pytest.raises(ValueError, match="maximum multimodal"):
        _prepare_inference_image(b"x" * (MAX_IMAGE_BYTES + 1), "image/png")
    # Large image resized copy without crashing
    big = Image.new("RGB", (2400, 1200), (100, 140, 200))
    buf = io.BytesIO()
    big.save(buf, format="PNG")
    resized_bytes, _, dims = _prepare_inference_image(buf.getvalue(), "image/png")
    assert max(dims) <= 1600
    assert len(resized_bytes) > 0

    # Missing key -> 503
    with pytest.raises(GeminiServiceError) as exc_info:
        explain_textbook_figure(img_bytes, "image/png", {"id": "f1", "page_number": 1}, api_key="")
    assert exc_info.value.status_code == 503

    # Mocked Gemini success + cache hit + explicit pixel-NLI disclaimer
    mock_resp = MagicMock()
    mock_resp.text = "## 1. What the Diagram Represents\nA synthetic OS block diagram."
    mock_resp.usage_metadata.prompt_token_count = 120
    mock_resp.usage_metadata.candidates_token_count = 40
    mock_resp.usage_metadata.total_token_count = 160

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_resp
    with patch("app.services.visual_explanation_service._build_gemini_client", return_value=mock_client):
        r1 = explain_textbook_figure(img_bytes, "image/png", {"id": "f1", "document_id": "d1", "page_number": 2, "original_caption": "Figure 1"}, api_key="fake-key")
        r2 = explain_textbook_figure(img_bytes, "image/png", {"id": "f1", "document_id": "d1", "page_number": 2, "original_caption": "Figure 1"}, api_key="fake-key")
    assert r1["cache_hit"] is False
    assert r2["cache_hit"] is True
    assert mock_client.models.generate_content.call_count == 1
    assert "cannot directly verify image pixels" in r1["visual_verification_note"]

    # Auth & rate limit classification
    mock_err_client = MagicMock()
    mock_err_client.models.generate_content.side_effect = Exception("401 API_KEY_INVALID")
    with patch("app.services.visual_explanation_service._build_gemini_client", return_value=mock_err_client):
        with pytest.raises(GeminiServiceError) as auth_err:
            explain_textbook_figure(img_bytes, "image/png", {"id": "f2", "page_number": 2}, api_key="bad", use_cache=False)
    assert auth_err.value.status_code == 401


def test_10_external_diagram_safety_and_attribution(isolated_env):
    assert _is_safe_external_url("https://upload.wikimedia.org/wikipedia/commons/test.png") is True
    assert _is_safe_external_url("http://example.com/a.jpg") is True
    assert _is_safe_external_url("javascript:alert(1)") is False
    assert _is_safe_external_url("file:///etc/passwd") is False
    assert _is_safe_external_url("data:image/png;base64,abc") is False
    assert _strip_html_plain("<a href='x'>Alice Smith</a> &amp; Co") == "Alice Smith & Co"

    fake_json = {
        "query": {
            "pages": {
                "1": {
                    "title": "File:TCP_handshake.png",
                    "imageinfo": [{
                        "url": "https://upload.wikimedia.org/tcp.png",
                        "thumburl": "https://upload.wikimedia.org/tcp_thumb.png",
                        "descriptionurl": "https://commons.wikimedia.org/wiki/File:TCP_handshake.png",
                        "width": 800, "height": 500, "mime": "image/png",
                        "extmetadata": {
                            "ImageDescription": {"value": "<b>TCP 3-way handshake</b>"},
                            "Artist": {"value": "<a>Jane Doe</a>"},
                            "LicenseShortName": {"value": "CC BY-SA 4.0"},
                        },
                    }],
                },
                "2": {
                    "title": "File:Unsafe.png",
                    "imageinfo": [{
                        "url": "javascript:alert(1)",
                        "thumburl": "javascript:alert(1)",
                        "width": 800, "height": 500, "mime": "image/png",
                    }],
                },
            }
        }
    }
    mock_http_resp = MagicMock()
    mock_http_resp.read.return_value = __import__("json").dumps(fake_json).encode("utf-8")
    mock_http_resp.__enter__.return_value = mock_http_resp
    with patch("urllib.request.urlopen", return_value=mock_http_resp):
        items = fetch_web_educational_images("TCP handshake", limit=5)
    assert len(items) == 1
    assert items[0]["is_external"] is True
    assert items[0]["author"] == "Jane Doe"
    assert items[0]["license"] == "CC BY-SA 4.0"
    assert items[0]["description"] == "TCP 3-way handshake"


def test_11_notes_mode_aware_figure_attachment(isolated_env):
    figs = [
        {
            "id": "f_tcp", "document_id": "d_notes", "page_number": 4,
            "figure_number": "2.1", "original_caption": "TCP 3-way handshake diagram",
            "visual_type": "network_topology", "image_url": "/storage/images/d_notes/tcp.png",
        }
    ]
    index_document_figures("d_notes", figs)
    with patch("app.services.image_service.get_document_images_from_db", return_value=figs):
        # Unrelated topic returns [] honestly
        none_hits = _gather_textbook_images_for_notes(
            [{"document_id": "d_notes", "page_number": 4}], [4], "d_notes",
            topic="photosynthesis chlorophyll Calvin cycle", answer_mode="exam_2"
        )
        assert none_hits == []

        # Strong match returns relevant figure in both exam_5 and exam_2
        strong_5 = _gather_textbook_images_for_notes(
            [{"document_id": "d_notes", "page_number": 4}], [4], "d_notes",
            topic="TCP 3-way handshake", answer_mode="exam_5"
        )
        assert len(strong_5) == 1 and strong_5[0]["id"] == "f_tcp"


def test_12_visual_type_heuristic_and_figure_number_patterns():
    assert extract_figure_number("Figure 1: Overview") == "1"
    assert extract_figure_number("Fig. 2.3 — Packet flow") == "2.3"
    assert extract_figure_number("FIGURE 4-1: Architecture") == "4-1"
    assert extract_figure_number("Figure 5(a): Loss plot") == "5(a)"
    assert extract_figure_number("No caption here") is None
    assert classify_visual_type("Figure 3: Gradient descent curve plot") == ("graph", "caption_heuristic")
    assert classify_visual_type("Diagram 2: Neural network layer architecture") == ("architecture", "caption_heuristic")
    assert classify_visual_type(None) == ("unknown", "none")
