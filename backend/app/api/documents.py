import hashlib
import logging
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import ALLOWED_EXTENSIONS, IMAGES_DIR, MAX_FILE_SIZE_MB, UPLOAD_DIR
from app.core.database import get_db
from app.models.db_models import (
    ACTIVE_DOCUMENT_STATUSES,
    Document,
    DocumentChunk,
    DocumentImage,
    DocumentPage,
)
from app.models.schemas import (
    ChunkingResponseSchema,
    DocumentDetailSchema,
    DocumentSchema,
    DocumentUploadResponseSchema,
    ExtractionResultSchema,
    SearchRequestSchema,
    SearchResponseSchema,
)
from app.services.chunking_service import chunk_document_pages
from app.services.image_service import extract_images_from_pdf, get_document_images_from_db
from app.services.metadata_service import (
    clean_display_title_from_filename,
    compute_extraction_quality,
    compute_file_sha256,
    extract_pdf_metadata,
)
from app.services.pdf_service import (
    PDFProcessingError,
    create_text_previews,
    extract_pages_from_pdf,
    validate_pdf_file,
)
from app.services.vector_service import (
    delete_document_vectors,
    index_chunks,
    search_similar_chunks,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])

DUPLICATE_DOCUMENT_MESSAGE = (
    "This textbook is already in your library. You can open the existing document."
)
ELIGIBLE_SEARCH_STATUSES = ("ready", "extracted")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _apply_quality_stats(
    doc: Document,
    pages_data: List[dict],
    image_count: int,
    chunk_count: int,
) -> dict:
    """Compute and persist factual extraction quality statistics on a Document row."""
    quality = compute_extraction_quality(
        pages_data=pages_data,
        image_count=image_count,
        chunk_count=chunk_count,
        status=doc.status or "",
        indexing_status=doc.indexing_status or "",
    )
    doc.page_count = quality["total_pages"]
    doc.extracted_pages_count = quality["extracted_pages_count"]
    doc.empty_pages_count = quality["empty_pages_count"]
    doc.total_chars = quality["total_chars"]
    doc.image_count = quality["image_count"]
    doc.chunk_count = quality["chunk_count"]
    doc.text_coverage_pct = quality["text_coverage_pct"]
    return quality


def _build_duplicate_response(existing_doc: Document) -> dict:
    """Construct a backward-compatible upload response flagging an existing duplicate."""
    return {
        "id": existing_doc.id,
        "filename": existing_doc.filename,
        "file_size": existing_doc.file_size,
        "page_count": existing_doc.page_count,
        "status": existing_doc.status,
        "processing_stage": existing_doc.processing_stage,
        "indexing_status": existing_doc.indexing_status or "pending",
        "error_message": existing_doc.error_message,
        "created_at": existing_doc.created_at,
        "last_processed_at": existing_doc.last_processed_at,
        "content_hash": existing_doc.content_hash,
        "display_title": existing_doc.display_title,
        "pdf_title": existing_doc.pdf_title,
        "author": existing_doc.author,
        "subject": existing_doc.subject,
        "keywords": existing_doc.keywords,
        "total_chars": existing_doc.total_chars or 0,
        "extracted_pages_count": existing_doc.extracted_pages_count or 0,
        "empty_pages_count": existing_doc.empty_pages_count or 0,
        "image_count": existing_doc.image_count or 0,
        "chunk_count": existing_doc.chunk_count or 0,
        "text_coverage_pct": existing_doc.text_coverage_pct or 0.0,
        "pages": list(existing_doc.pages or []),
        "images": list(existing_doc.images or []),
        "is_duplicate": True,
        "duplicate_message": DUPLICATE_DOCUMENT_MESSAGE,
        "existing_document_id": existing_doc.id,
    }


def _find_active_duplicate(db: Session, content_hash: str) -> Optional[Document]:
    return (
        db.query(Document)
        .filter(
            Document.content_hash == content_hash,
            Document.status.in_(ACTIVE_DOCUMENT_STATUSES),
        )
        .order_by(Document.created_at.asc())
        .first()
    )


def _filter_eligible_results(
    results: List[dict],
    db: Session,
) -> List[dict]:
    """Filter semantic search hits to eligible indexed documents only."""
    if not results:
        return []
    doc_ids = {r.get("document_id") for r in results if r.get("document_id")}
    if not doc_ids:
        return results
    eligible_ids = {
        row[0]
        for row in db.query(Document.id)
        .filter(
            Document.id.in_(doc_ids),
            Document.status.in_(ELIGIBLE_SEARCH_STATUSES),
            Document.indexing_status != "failed",
        )
        .all()
    }
    return [r for r in results if not r.get("document_id") or r.get("document_id") in eligible_ids]


def _gather_images_for_results(
    results: List[dict],
    fallback_doc_id: Optional[str],
    db: Session,
) -> List[dict]:
    """Collect textbook images residing on the pages returned by semantic search."""
    matched_pages_by_doc: Dict[str, Set[int]] = {}
    for r in results:
        d_id = r.get("document_id") or fallback_doc_id
        if d_id:
            matched_pages_by_doc.setdefault(d_id, set()).add(r["page_number"])

    textbook_images: List[dict] = []
    for d_id, pages in matched_pages_by_doc.items():
        for p in sorted(pages):
            imgs = get_document_images_from_db(doc_id=d_id, page_number=p, db=db)
            textbook_images.extend(imgs)
    return textbook_images


def _safe_cleanup_doc_record(db: Session, doc_id: str) -> None:
    """Remove an incomplete document record after a rejected or unrecoverable upload."""
    try:
        db.rollback()
        orphan = db.query(Document).filter(Document.id == doc_id).first()
        if orphan:
            db.delete(orphan)
            db.commit()
    except Exception:
        logger.exception("Failed to clean up orphaned document record doc_id=%s", doc_id)
        db.rollback()


@router.post("/upload", response_model=DocumentUploadResponseSchema, status_code=status.HTTP_201_CREATED)
async def upload_pdf(
    response: Response,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    raw_filename = (file.filename or "").strip()
    safe_filename = Path(raw_filename).name
    if not safe_filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is missing a valid filename.",
        )

    # 1. Extension check
    file_ext = Path(safe_filename).suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file type '{file_ext}'. Only PDF files (.pdf) are allowed.",
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = UPLOAD_DIR / f".tmp_{uuid.uuid4().hex}.pdf"
    reserved_doc_id: Optional[str] = None
    saved_path: Optional[Path] = None
    doc_images_dir: Optional[Path] = None
    keep_failed_record = False

    try:
        # 2. Stream to temporary staging file while enforcing size limit & computing SHA-256
        hasher = hashlib.sha256()
        bytes_written = 0
        max_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
        with open(temp_path, "wb") as out_file:
            while chunk := await file.read(1024 * 1024):  # 1MB chunks
                bytes_written += len(chunk)
                if bytes_written > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_MB}MB.",
                    )
                hasher.update(chunk)
                out_file.write(chunk)

        content_hash = hasher.hexdigest()

        # 3. Validate PDF structure BEFORE duplicate check or creating any DB record
        is_valid, error_msg = validate_pdf_file(temp_path)
        if not is_valid:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"PDF Validation Error: {error_msg}",
            )

        # 4. Content-based duplicate check BEFORE extraction/embedding/indexing
        existing_doc = _find_active_duplicate(db, content_hash)
        if existing_doc is not None:
            temp_path.unlink(missing_ok=True)
            response.status_code = status.HTTP_200_OK
            return _build_duplicate_response(existing_doc)

        # 5. Reserve active Document row (enforced by partial unique index for concurrency safety)
        doc_record = Document(
            filename=safe_filename,
            display_title=clean_display_title_from_filename(safe_filename),
            file_size=bytes_written,
            content_hash=content_hash,
            status="validating",
            processing_stage="validating",
            indexing_status="pending",
        )
        db.add(doc_record)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            temp_path.unlink(missing_ok=True)
            winner = _find_active_duplicate(db, content_hash)
            if winner is not None:
                response.status_code = status.HTTP_200_OK
                return _build_duplicate_response(winner)
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This textbook is currently being processed by another upload request. Please refresh shortly.",
            )

        db.refresh(doc_record)
        reserved_doc_id = doc_record.id
        saved_path = UPLOAD_DIR / f"{reserved_doc_id}.pdf"
        doc_images_dir = IMAGES_DIR / reserved_doc_id

        # Atomically move staged file to its UUID-based permanent location (never keyed by filename)
        shutil.move(str(temp_path), str(saved_path))

        # 6. Extract metadata & page text
        doc_record.status = "extracting"
        doc_record.processing_stage = "extracting"
        db.commit()

        meta = extract_pdf_metadata(saved_path, safe_filename)
        doc_record.display_title = meta["display_title"]
        doc_record.pdf_title = meta["pdf_title"]
        doc_record.author = meta["author"]
        doc_record.subject = meta["subject"]
        doc_record.keywords = meta["keywords"]

        pages_data = extract_pages_from_pdf(saved_path)

        for p in pages_data:
            db.add(
                DocumentPage(
                    document_id=reserved_doc_id,
                    page_number=p["page_number"],
                    char_count=p["char_count"],
                    word_count=p["word_count"],
                    text_content=p["text_content"],
                    is_empty=p["is_empty"],
                )
            )

        # Extract embedded figures/diagrams
        extracted_images_count = 0
        try:
            images_data = extract_images_from_pdf(saved_path, reserved_doc_id, pages_data)
            for img in images_data:
                db.add(
                    DocumentImage(
                        id=img["id"],
                        document_id=reserved_doc_id,
                        page_number=img["page_number"],
                        image_index=img["image_index"],
                        image_type=img["image_type"],
                        file_path=img["file_path"],
                        width=img["width"],
                        height=img["height"],
                        format=img["format"],
                        size_bytes=img["size_bytes"],
                        caption=img["caption"],
                    )
                )
            extracted_images_count = len(images_data)
        except Exception:
            logger.exception("Image extraction failed during upload for doc_id=%s", reserved_doc_id)

        all_empty = all(p["is_empty"] for p in pages_data)
        if all_empty:
            doc_record.status = "empty"
            doc_record.processing_stage = "empty"
            doc_record.indexing_status = "not_applicable"
            doc_record.error_message = (
                "No selectable text found. This document may contain scanned or image-only pages."
            )
            doc_record.last_processed_at = _utcnow()
            _apply_quality_stats(doc_record, pages_data, extracted_images_count, chunk_count=0)
            db.commit()
            db.refresh(doc_record)
            return doc_record

        # 7. Chunk extracted text
        doc_record.status = "chunking"
        doc_record.processing_stage = "chunking"
        db.commit()

        chunks_data = chunk_document_pages(
            pages_data=pages_data,
            document_name=doc_record.filename,
            doc_id=reserved_doc_id,
            target_chunk_size=500,
            chunk_overlap=60,
        )

        for c in chunks_data:
            c["document_id"] = reserved_doc_id
            db.add(
                DocumentChunk(
                    id=c["chunk_id"],
                    document_id=reserved_doc_id,
                    document_name=c["document_name"],
                    page_number=c["page_number"],
                    chunk_index=c["chunk_index"],
                    char_count=c["char_count"],
                    word_count=c["word_count"],
                    text_content=c["text"],
                )
            )

        # 8. Index vectors in ChromaDB; document becomes 'ready' ONLY after successful indexing
        doc_record.status = "indexing"
        doc_record.processing_stage = "indexing"
        doc_record.indexing_status = "indexing"
        db.commit()

        try:
            index_chunks(chunks_data)
            doc_record.indexing_status = "indexed"
            doc_record.status = "ready"
            doc_record.processing_stage = "ready"
            doc_record.error_message = None
            doc_record.last_processed_at = _utcnow()
        except Exception:
            logger.exception("Chroma vector indexing failed during upload for doc_id=%s", reserved_doc_id)
            keep_failed_record = True
            try:
                delete_document_vectors(reserved_doc_id)
            except Exception:
                logger.warning("Could not clean partial vectors for doc_id=%s", reserved_doc_id)
            doc_record.indexing_status = "failed"
            doc_record.status = "failed"
            doc_record.processing_stage = "failed"
            doc_record.error_message = (
                "Text extraction succeeded, but search indexing failed. "
                "Please retry processing this document."
            )

        _apply_quality_stats(
            doc_record,
            pages_data,
            extracted_images_count,
            chunk_count=len(chunks_data),
        )
        db.commit()
        db.refresh(doc_record)
        return doc_record

    except HTTPException:
        temp_path.unlink(missing_ok=True)
        if reserved_doc_id and not keep_failed_record:
            if saved_path and saved_path.exists():
                saved_path.unlink(missing_ok=True)
            if doc_images_dir and doc_images_dir.exists():
                shutil.rmtree(doc_images_dir, ignore_errors=True)
            _safe_cleanup_doc_record(db, reserved_doc_id)
        raise
    except PDFProcessingError as e:
        temp_path.unlink(missing_ok=True)
        if reserved_doc_id:
            if saved_path and saved_path.exists():
                saved_path.unlink(missing_ok=True)
            if doc_images_dir and doc_images_dir.exists():
                shutil.rmtree(doc_images_dir, ignore_errors=True)
            _safe_cleanup_doc_record(db, reserved_doc_id)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"PDF Processing Error: {str(e)}",
        )
    except Exception:
        logger.exception("Unhandled error while processing uploaded PDF")
        temp_path.unlink(missing_ok=True)
        if reserved_doc_id and not keep_failed_record:
            if saved_path and saved_path.exists():
                saved_path.unlink(missing_ok=True)
            if doc_images_dir and doc_images_dir.exists():
                shutil.rmtree(doc_images_dir, ignore_errors=True)
            _safe_cleanup_doc_record(db, reserved_doc_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing the PDF. Please try again.",
        )


@router.post("/{doc_id}/extract", response_model=ExtractionResultSchema)
def extract_document_text_endpoint(doc_id: str, db: Session = Depends(get_db)):
    """
    Re-process / retry full extraction, metadata, image extraction, chunking,
    and vector indexing for an uploaded PDF.
    Validates and extracts before clearing previous valid data.
    """
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    saved_path = UPLOAD_DIR / f"{doc.id}.pdf"
    if not saved_path.exists():
        raise HTTPException(status_code=404, detail="PDF source file missing from storage.")

    # Guard against reviving a failed document that now duplicates an active document
    content_hash = doc.content_hash or compute_file_sha256(saved_path)
    if doc.status == "failed":
        other_active = (
            db.query(Document)
            .filter(
                Document.content_hash == content_hash,
                Document.id != doc.id,
                Document.status.in_(ACTIVE_DOCUMENT_STATUSES),
            )
            .first()
        )
        if other_active is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=DUPLICATE_DOCUMENT_MESSAGE,
            )

    try:
        # 1. Validate & extract BEFORE deleting previous valid pages/chunks/images
        pages_data = extract_pages_from_pdf(saved_path)
        meta = extract_pdf_metadata(saved_path, doc.filename)

        # 2. Refresh metadata & digest
        doc.content_hash = content_hash
        doc.display_title = meta["display_title"]
        doc.pdf_title = meta["pdf_title"]
        doc.author = meta["author"]
        doc.subject = meta["subject"]
        doc.keywords = meta["keywords"]
        doc.status = "extracting"
        doc.processing_stage = "extracting"

        # 3. Clear existing page, image, and chunk rows cleanly
        db.query(DocumentPage).filter(DocumentPage.document_id == doc.id).delete()
        db.query(DocumentImage).filter(DocumentImage.document_id == doc.id).delete()
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).delete()

        # Clear old extracted image files on disk before re-extraction
        doc_images_dir = IMAGES_DIR / doc.id
        if doc_images_dir.exists():
            shutil.rmtree(doc_images_dir, ignore_errors=True)

        db_pages = []
        for p in pages_data:
            page_rec = DocumentPage(
                document_id=doc.id,
                page_number=p["page_number"],
                char_count=p["char_count"],
                word_count=p["word_count"],
                text_content=p["text_content"],
                is_empty=p["is_empty"],
            )
            db.add(page_rec)
            db_pages.append(page_rec)

        db_images = []
        try:
            images_data = extract_images_from_pdf(saved_path, doc.id, pages_data)
            for img in images_data:
                img_rec = DocumentImage(
                    id=img["id"],
                    document_id=doc.id,
                    page_number=img["page_number"],
                    image_index=img["image_index"],
                    image_type=img["image_type"],
                    file_path=img["file_path"],
                    width=img["width"],
                    height=img["height"],
                    format=img["format"],
                    size_bytes=img["size_bytes"],
                    caption=img["caption"],
                )
                db.add(img_rec)
                db_images.append(img_rec)
        except Exception:
            logger.exception("Image extraction failed during re-extract for doc_id=%s", doc.id)

        all_empty = all(p["is_empty"] for p in pages_data)
        chunk_count = 0

        try:
            delete_document_vectors(doc.id)
        except Exception:
            logger.exception("Failed to clear old vectors during re-extract for doc_id=%s", doc.id)

        if all_empty:
            doc.status = "empty"
            doc.processing_stage = "empty"
            doc.indexing_status = "not_applicable"
            doc.error_message = (
                "No selectable text found. This document may contain scanned or image-only pages."
            )
            doc.last_processed_at = _utcnow()
        else:
            chunks_data = chunk_document_pages(
                pages_data=pages_data,
                document_name=doc.filename,
                doc_id=doc.id,
                target_chunk_size=500,
                chunk_overlap=60,
            )
            chunk_count = len(chunks_data)
            for c in chunks_data:
                c["document_id"] = doc.id
                db.add(
                    DocumentChunk(
                        id=c["chunk_id"],
                        document_id=doc.id,
                        document_name=c["document_name"],
                        page_number=c["page_number"],
                        chunk_index=c["chunk_index"],
                        char_count=c["char_count"],
                        word_count=c["word_count"],
                        text_content=c["text"],
                    )
                )
            try:
                index_chunks(chunks_data)
                doc.status = "ready"
                doc.processing_stage = "ready"
                doc.indexing_status = "indexed"
                doc.error_message = None
                doc.last_processed_at = _utcnow()
            except Exception:
                logger.exception("Chroma indexing failed during re-extract for doc_id=%s", doc.id)
                try:
                    delete_document_vectors(doc.id)
                except Exception:
                    pass
                doc.status = "failed"
                doc.processing_stage = "failed"
                doc.indexing_status = "failed"
                doc.error_message = (
                    "Text extraction succeeded, but search indexing failed. "
                    "Please retry processing this document."
                )

        quality = _apply_quality_stats(doc, pages_data, len(db_images), chunk_count=chunk_count)
        db.commit()
        db.refresh(doc)

        previews = create_text_previews(pages_data)

        return {
            "document_id": doc.id,
            "filename": doc.filename,
            "display_title": doc.display_title,
            "total_pages": quality["total_pages"],
            "extracted_pages_count": quality["extracted_pages_count"],
            "empty_pages_count": quality["empty_pages_count"],
            "total_chars": quality["total_chars"],
            "avg_chars_per_page": quality["avg_chars_per_page"],
            "text_coverage_pct": quality["text_coverage_pct"],
            "total_images_count": len(db_images),
            "chunk_count": chunk_count,
            "status": doc.status,
            "indexing_status": doc.indexing_status,
            "error_message": doc.error_message,
            "extraction_warnings": quality["extraction_warnings"],
            "pages": db_pages,
            "preview": previews,
            "images": db_images,
        }

    except PDFProcessingError as e:
        db.rollback()
        doc.status = "failed"
        doc.processing_stage = "failed"
        doc.indexing_status = "failed"
        doc.error_message = str(e)
        db.commit()
        raise HTTPException(status_code=400, detail=str(e))
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=DUPLICATE_DOCUMENT_MESSAGE)
    except Exception:
        logger.exception("Text extraction failed for doc_id=%s", doc.id)
        db.rollback()
        doc.status = "failed"
        doc.processing_stage = "failed"
        doc.indexing_status = "failed"
        doc.error_message = "Text extraction failed due to an internal processing error."
        db.commit()
        raise HTTPException(status_code=500, detail="Text extraction failed. Please try again.")


@router.post("/{doc_id}/chunk", response_model=ChunkingResponseSchema)
def chunk_document_endpoint(
    doc_id: str,
    target_chunk_size: int = Query(500, ge=100, le=5000),
    chunk_overlap: int = Query(50, ge=0, le=1000),
    db: Session = Depends(get_db),
):
    """
    Re-split extracted PDF text into semantic sentence-aware chunks and refresh ChromaDB vectors.
    """
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    safe_overlap = min(chunk_overlap, max(0, target_chunk_size - 1))

    pages = (
        db.query(DocumentPage)
        .filter(DocumentPage.document_id == doc.id)
        .order_by(DocumentPage.page_number.asc())
        .all()
    )

    if not pages:
        saved_path = UPLOAD_DIR / f"{doc.id}.pdf"
        if not saved_path.exists():
            raise HTTPException(status_code=404, detail="Document source file missing.")
        pages_data = extract_pages_from_pdf(saved_path)
    else:
        pages_data = [
            {
                "page_number": p.page_number,
                "text_content": p.text_content,
                "is_empty": p.is_empty,
                "char_count": p.char_count,
            }
            for p in pages
        ]

    chunks_data = chunk_document_pages(
        pages_data=pages_data,
        document_name=doc.filename,
        doc_id=doc.id,
        target_chunk_size=target_chunk_size,
        chunk_overlap=safe_overlap,
    )

    db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).delete()

    db_chunks = []
    for c in chunks_data:
        c["document_id"] = doc.id
        chunk_rec = DocumentChunk(
            id=c["chunk_id"],
            document_id=doc.id,
            document_name=c["document_name"],
            page_number=c["page_number"],
            chunk_index=c["chunk_index"],
            char_count=c["char_count"],
            word_count=c["word_count"],
            text_content=c["text"],
        )
        db.add(chunk_rec)
        db_chunks.append(chunk_rec)

    doc.chunk_count = len(db_chunks)
    if all(p.get("is_empty") for p in pages_data):
        doc.status = "empty"
        doc.processing_stage = "empty"
        doc.indexing_status = "not_applicable"
        doc.last_processed_at = _utcnow()
        try:
            delete_document_vectors(doc.id)
        except Exception:
            logger.warning("Failed to clear vectors for empty doc_id=%s", doc.id)
    else:
        try:
            delete_document_vectors(doc.id)
            if chunks_data:
                index_chunks(chunks_data)
            doc.status = "ready"
            doc.processing_stage = "ready"
            doc.indexing_status = "indexed"
            doc.error_message = None
            doc.last_processed_at = _utcnow()
        except Exception:
            logger.exception("ChromaDB re-indexing failed for doc_id=%s", doc.id)
            try:
                delete_document_vectors(doc.id)
            except Exception:
                pass
            doc.status = "failed"
            doc.processing_stage = "failed"
            doc.indexing_status = "failed"
            doc.error_message = "Chunking completed, but search indexing failed. Please retry."

    db.commit()

    return {
        "document_id": doc.id,
        "document_name": doc.filename,
        "total_chunks": len(db_chunks),
        "chunks": db_chunks,
    }


@router.get("/{doc_id}/chunks", response_model=ChunkingResponseSchema)
def get_document_chunks(doc_id: str, db: Session = Depends(get_db)):
    """Retrieve all stored semantic chunks for a given document."""
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == doc.id)
        .order_by(DocumentChunk.chunk_index.asc())
        .all()
    )
    return {
        "document_id": doc.id,
        "document_name": doc.filename,
        "total_chunks": len(chunks),
        "chunks": chunks,
    }


@router.post("/search", response_model=SearchResponseSchema)
def search_textbook_chunks_post(
    req: SearchRequestSchema,
    db: Session = Depends(get_db),
):
    """Semantic search over indexed textbook chunks in ChromaDB."""
    raw_results = search_similar_chunks(
        query=req.query,
        top_k=req.top_k,
        document_id=req.document_id,
    )
    results = _filter_eligible_results(raw_results, db)
    textbook_images = _gather_images_for_results(results, req.document_id, db)

    return {
        "query": req.query,
        "total_results": len(results),
        "results": results,
        "textbook_images": textbook_images,
    }


@router.get("/search", response_model=SearchResponseSchema)
def search_textbook_chunks_get(
    query: str = Query(..., min_length=1),
    top_k: int = Query(5, ge=1, le=20),
    document_id: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """Semantic search endpoint with GET query parameter support."""
    raw_results = search_similar_chunks(
        query=query,
        top_k=top_k,
        document_id=document_id,
    )
    results = _filter_eligible_results(raw_results, db)
    textbook_images = _gather_images_for_results(results, document_id, db)

    return {
        "query": query,
        "total_results": len(results),
        "results": results,
        "textbook_images": textbook_images,
    }


@router.get("", response_model=List[DocumentSchema])
def list_documents(db: Session = Depends(get_db)):
    """Retrieve all uploaded documents with lightweight metadata and quality stats (no page bodies)."""
    return db.query(Document).order_by(Document.created_at.desc()).all()


@router.get("/{doc_id}", response_model=DocumentDetailSchema)
def get_document(doc_id: str, db: Session = Depends(get_db)):
    """Retrieve a specific document with metadata, page text contents, and extracted images."""
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return doc


@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(doc_id: str, db: Session = Depends(get_db)):
    """Delete a document, its stored pages, extracted images, PDF file, and vector embeddings."""
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    saved_path = UPLOAD_DIR / f"{doc.id}.pdf"
    if saved_path.exists():
        saved_path.unlink(missing_ok=True)

    doc_images_dir = IMAGES_DIR / doc.id
    if doc_images_dir.exists():
        shutil.rmtree(doc_images_dir, ignore_errors=True)

    try:
        delete_document_vectors(doc.id)
    except Exception:
        logger.exception("Chroma vector delete failed for doc_id=%s", doc.id)

    db.delete(doc)
    db.commit()
    return None
