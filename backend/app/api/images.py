import logging
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.config import STORAGE_DIR
from app.core.database import get_db
from app.models.db_models import Document, DocumentImage
from app.models.schemas import DocumentImageSchema, WebImageSearchResponseSchema
from app.services.image_service import fetch_web_educational_images, get_document_images_from_db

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


@router.get("/web", response_model=WebImageSearchResponseSchema)
def search_web_images_endpoint(
    query: str = Query(..., min_length=1, description="Concept or topic to find educational diagrams for"),
    limit: int = Query(8, ge=1, le=20, description="Max number of images to return")
):
    """
    Searches Wikimedia Commons and Wikipedia for high-resolution educational diagrams,
    scientific figures, flowcharts, and illustrations.
    """
    try:
        results = fetch_web_educational_images(query=query, limit=limit)
        return {
            "query": query,
            "total_results": len(results),
            "results": results
        }
    except Exception:
        logger.exception("Failed to fetch web educational diagrams for query=%r", query)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fetch web educational diagrams. Please try again later."
        )


@router.get("/document/{doc_id}", response_model=List[DocumentImageSchema])
def get_document_images_endpoint(
    doc_id: str,
    page_number: Optional[int] = Query(None, ge=1, description="Optional page number filter"),
    db: Session = Depends(get_db)
):
    """
    Retrieves all extracted textbook figures and diagrams for a given document.
    """
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    images = get_document_images_from_db(doc_id=doc_id, page_number=page_number, db=db)
    return images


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

    storage_root = STORAGE_DIR.resolve()
    file_path = (storage_root / img_record.file_path).resolve()
    try:
        file_path.relative_to(storage_root)
    except ValueError:
        logger.warning("Blocked invalid image path traversal attempt for image_id=%s", image_id)
        raise HTTPException(status_code=404, detail="Image file not found.")

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Image file not found.")

    ext = (img_record.format or file_path.suffix.lstrip(".")).lower()
    media_type = _MEDIA_TYPE_MAP.get(ext, "application/octet-stream")
    return FileResponse(
        path=str(file_path),
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=86400"}
    )
