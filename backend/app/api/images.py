import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.config import IMAGES_DIR, RATE_LIMIT_NOTES_PER_MIN, RATE_LIMIT_WEB_IMAGES_PER_MIN, STORAGE_DIR
from app.core.database import get_db
from app.core.security import enforce_rate_limit, redact_secrets
from app.models.db_models import Document, DocumentChunk, DocumentImage
from app.models.schemas import (
    DocumentImageSchema,
    ExplainFigureRequestSchema,
    WebImageSearchResponseSchema,
)
from app.services.figure_intelligence_service import associate_figures_with_chunks
from app.services.image_service import fetch_web_educational_images, get_document_images_from_db
from app.services.notes_service import GeminiServiceError
from app.services.visual_explanation_service import explain_textbook_figure
from app.services.visual_retrieval_service import search_figures

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/images", tags=["images"])

_MEDIA_TYPE_MAP = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
    "gif": "image/gif",
    "bmp": "image/bmp",
}


def _resolve_secure_image_path(rel_path: str) -> Optional[Path]:
    if not rel_path or not isinstance(rel_path, str) or "\x00" in rel_path:
        return None
    raw = Path(rel_path)
    if raw.is_absolute():
        return None
    storage_root = STORAGE_DIR.resolve()
    images_root = IMAGES_DIR.resolve()
    file_path = (storage_root / raw).resolve()
    try:
        file_path.relative_to(images_root)
    except ValueError:
        return None
    return file_path if file_path.exists() and file_path.is_file() else None


def _parse_json_field(raw: Optional[str]) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def _serialize_image_row(img: DocumentImage) -> Dict[str, Any]:
    return {
        "id": img.id,
        "document_id": img.document_id,
        "page_number": img.page_number,
        "image_index": img.image_index,
        "image_type": img.image_type,
        "file_path": img.file_path,
        "image_url": f"/storage/{img.file_path}",
        "width": img.width,
        "height": img.height,
        "format": img.format,
        "size_bytes": img.size_bytes,
        "caption": img.caption,
        "figure_number": img.figure_number,
        "original_caption": img.original_caption,
        "printed_page_label": img.printed_page_label,
        "chapter_title": img.chapter_title,
        "section_title": img.section_title,
        "visual_type": img.visual_type,
        "classification_method": img.classification_method,
        "extraction_method": img.extraction_method,
        "content_hash": img.content_hash,
        "caption_association_method": img.caption_association_method,
        "caption_confidence": img.caption_confidence,
        "processing_version": img.processing_version,
        "indexing_status": img.indexing_status,
        "duplicate_of": img.duplicate_of,
    }


@router.get("/web", response_model=WebImageSearchResponseSchema)
def search_web_images_endpoint(
    request: Request,
    query: str = Query(..., min_length=1, max_length=250, description="Concept or topic to find educational diagrams for"),
    limit: int = Query(8, ge=1, le=20, description="Max number of images to return")
):
    """
    Searches Wikimedia Commons and Wikipedia for high-resolution educational diagrams,
    scientific figures, flowcharts, and illustrations.
    """
    enforce_rate_limit(request, "web_images", RATE_LIMIT_WEB_IMAGES_PER_MIN)
    try:
        results = fetch_web_educational_images(query=query, limit=limit)
        return {
            "query": query,
            "total_results": len(results),
            "results": results
        }
    except Exception:
        logger.exception("Failed to fetch web educational diagrams")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fetch web educational diagrams. Please try again later."
        )


@router.get("/search")
def search_textbook_figures_endpoint(
    query: str = Query(..., min_length=1, description="Topic or figure description to search"),
    document_id: Optional[str] = Query(None, description="Optional document scope"),
    visual_type: Optional[str] = Query(None, description="Optional visual type filter"),
    method: str = Query("combined", pattern="^(combined|semantic|keyword|page_based)$"),
    top_k: int = Query(10, ge=1, le=30),
    db: Session = Depends(get_db),
):
    """
    Search extracted textbook figures by metadata/caption embeddings (textbook_figures
    collection), keyword matching, page proximity, or combined RRF.
    """
    q = db.query(DocumentImage)
    if document_id:
        doc = db.query(Document).filter(Document.id == document_id).first()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found.")
        q = q.filter(DocumentImage.document_id == document_id)
    if visual_type:
        q = q.filter(DocumentImage.visual_type == visual_type)

    rows = q.all()
    figures = [_serialize_image_row(r) for r in rows]
    results = search_figures(
        query=query.strip(),
        figures=figures,
        top_k=top_k,
        document_id=document_id,
        visual_type=visual_type,
        method=method,
    )
    return {
        "query": query.strip(),
        "method": method,
        "document_id": document_id,
        "visual_type": visual_type,
        "total_results": len(results),
        "embedding_basis": "figure_text_metadata_only",
        "results": results,
    }


@router.get("/document/{doc_id}", response_model=List[DocumentImageSchema])
def get_document_images_endpoint(
    doc_id: str,
    page_number: Optional[int] = Query(None, ge=1, description="Optional page number filter"),
    visual_type: Optional[str] = Query(None, description="Optional visual type filter"),
    db: Session = Depends(get_db)
):
    """
    Retrieves all extracted textbook figures and diagrams for a given document.
    """
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    images = get_document_images_from_db(doc_id=doc_id, page_number=page_number, db=db)
    if visual_type:
        images = [img for img in images if (img.get("visual_type") or "unknown") == visual_type]
    return images


@router.get("/{image_id}/details")
def get_image_details_endpoint(
    image_id: str,
    db: Session = Depends(get_db),
):
    """
    Retrieve detailed figure metadata including layout boxes, caption confidence,
    and linked textbook chunks (explicit Figure N references and same-page proximity).
    """
    img = db.query(DocumentImage).filter(DocumentImage.id == image_id).first()
    if not img:
        raise HTTPException(status_code=404, detail="Image record not found.")

    doc = db.query(Document).filter(Document.id == img.document_id).first()
    chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == img.document_id)
        .order_by(DocumentChunk.chunk_index.asc())
        .all()
    )
    fig_dict = _serialize_image_row(img)
    chunk_dicts = [
        {
            "chunk_id": c.id,
            "document_id": c.document_id,
            "page_number": c.page_number,
            "source_pages": _parse_json_field(c.source_pages_json) or [c.page_number],
            "chapter_title": c.chapter_title,
            "section_title": c.section_title,
            "text": c.text_content,
        }
        for c in chunks
    ]
    matched_ids = associate_figures_with_chunks([fig_dict], chunk_dicts).get(img.id, [])
    chunk_by_id = {c["chunk_id"]: c for c in chunk_dicts}
    fnum_low = (img.figure_number or "").strip().lower()
    linked_chunks = []
    for cid in matched_ids:
        c = chunk_by_id.get(cid)
        if not c:
            continue
        method = "same_page_overlap"
        if fnum_low and fnum_low in (c["text"] or "").lower():
            method = "explicit_figure_reference"
        linked_chunks.append(
            {
                "chunk_id": cid,
                "page_number": c["page_number"],
                "association_method": method,
                "excerpt": c["text"][:260],
            }
        )

    return {
        **fig_dict,
        "document_name": doc.filename if doc else None,
        "bounding_box": _parse_json_field(img.bounding_box_json),
        "caption_bbox": _parse_json_field(img.caption_bbox_json),
        "page_dimensions": _parse_json_field(img.page_dimensions_json),
        "surrounding_text": img.surrounding_text,
        "linked_chunks": linked_chunks,
    }


@router.post("/{image_id}/explain")
def explain_image_endpoint(
    image_id: str,
    req: ExplainFigureRequestSchema,
    request: Request,
    db: Session = Depends(get_db),
):
    """
    User-triggered multimodal Gemini explanation for a single textbook figure.
    Requires explicit `consent_external_transfer=true` before transmitting image bytes.
    """
    enforce_rate_limit(request, "diagram_explain", RATE_LIMIT_NOTES_PER_MIN)
    if not req.consent_external_transfer:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Explicit user consent is required before sending a textbook figure to Gemini "
                "(set consent_external_transfer=true)."
            ),
        )

    img = db.query(DocumentImage).filter(DocumentImage.id == image_id).first()
    if not img:
        raise HTTPException(status_code=404, detail="Image record not found.")

    file_path = _resolve_secure_image_path(img.file_path)
    if file_path is None:
        logger.warning("Blocked invalid or missing image path for explain image_id=%s", image_id)
        raise HTTPException(status_code=404, detail="Image file not found.")

    doc = db.query(Document).filter(Document.id == img.document_id).first()
    # Pull concise linked chunk context from the figure's page for grounding
    nearby_chunks = (
        db.query(DocumentChunk)
        .filter(
            DocumentChunk.document_id == img.document_id,
            DocumentChunk.page_number == img.page_number,
        )
        .order_by(DocumentChunk.chunk_index.asc())
        .limit(3)
        .all()
    )
    context_text = "\n\n".join(c.text_content for c in nearby_chunks) or (img.surrounding_text or "")

    ext = (img.format or file_path.suffix.lstrip(".")).lower()
    mime_type = _MEDIA_TYPE_MAP.get(ext, f"image/{ext}")
    image_bytes = file_path.read_bytes()

    fig_meta = {
        **_serialize_image_row(img),
        "document_name": doc.filename if doc else "Textbook",
    }

    try:
        return explain_textbook_figure(
            image_bytes=image_bytes,
            mime_type=mime_type,
            figure_meta=fig_meta,
            question=req.question,
            context_text=context_text,
            api_key=req.api_key,
            use_cache=req.use_cache,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=redact_secrets(str(exc)))
    except GeminiServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=redact_secrets(str(exc)))


@router.get("/{image_id}/file")
def get_image_file_endpoint(
    image_id: str,
    db: Session = Depends(get_db)
):
    """
    Streams a stored textbook image file with proper cache headers.
    """
    img_record = db.query(DocumentImage).filter(DocumentImage.id == image_id).first()
    if not img_record:
        raise HTTPException(status_code=404, detail="Image record not found.")

    file_path = _resolve_secure_image_path(img_record.file_path)
    if file_path is None:
        logger.warning("Blocked invalid image path traversal attempt for image_id=%s", image_id)
        raise HTTPException(status_code=404, detail="Image file not found.")

    ext = (img_record.format or file_path.suffix.lstrip(".")).lower()
    media_type = _MEDIA_TYPE_MAP.get(ext, "application/octet-stream")
    return FileResponse(
        path=str(file_path),
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=86400"}
    )
