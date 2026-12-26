import logging
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Set
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import ALLOWED_EXTENSIONS, IMAGES_DIR, MAX_FILE_SIZE_MB, UPLOAD_DIR
from app.core.database import get_db
from app.models.db_models import Document, DocumentChunk, DocumentImage, DocumentPage
from app.models.schemas import (
    ChunkingResponseSchema,
    DocumentDetailSchema,
    DocumentSchema,
    ExtractionResultSchema,
    SearchRequestSchema,
    SearchResponseSchema,
)
from app.services.chunking_service import chunk_document_pages
from app.services.image_service import extract_images_from_pdf, get_document_images_from_db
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
    """Remove an incomplete document record after a rejected or failed upload."""
    try:
        db.rollback()
        orphan = db.query(Document).filter(Document.id == doc_id).first()
        if orphan:
            db.delete(orphan)
            db.commit()
    except Exception:
        logger.exception("Failed to clean up orphaned document record doc_id=%s", doc_id)
        db.rollback()


@router.post("/upload", response_model=DocumentDetailSchema, status_code=status.HTTP_201_CREATED)
async def upload_pdf(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    raw_filename = (file.filename or "").strip()
    safe_filename = Path(raw_filename).name
    if not safe_filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is missing a valid filename."
        )

    # 1. Extension check
    file_ext = Path(safe_filename).suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file type '{file_ext}'. Only PDF files (.pdf) are allowed."
        )

    # 2. Prepare DB record
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    doc_record = Document(
        filename=safe_filename,
        file_size=0,
        status="processing"
    )
    db.add(doc_record)
    db.commit()
    db.refresh(doc_record)

    doc_id = doc_record.id
    saved_path = UPLOAD_DIR / f"{doc_id}.pdf"
    doc_images_dir = IMAGES_DIR / doc_id

    try:
        # Save file to disk while counting size
        bytes_written = 0
        max_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
        with open(saved_path, "wb") as out_file:
            while chunk := await file.read(1024 * 1024):  # 1MB chunks
                bytes_written += len(chunk)
                if bytes_written > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_MB}MB."
                    )
                out_file.write(chunk)

        doc_record.file_size = bytes_written

        # 3. Validate & Extract Pages
        is_valid, error_msg = validate_pdf_file(saved_path)
        if not is_valid:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"PDF Validation Error: {error_msg}"
            )

        pages_data = extract_pages_from_pdf(saved_path)
        doc_record.page_count = len(pages_data)

        # Check if all pages are empty
        all_empty = all(p["is_empty"] for p in pages_data)
        if all_empty:
            doc_record.status = "empty"
            doc_record.error_message = "PDF uploaded successfully, but contains no selectable text (scanned image or empty pages)."
        else:
            doc_record.status = "extracted"
            doc_record.error_message = None

        # Create DocumentPage DB records
        for p in pages_data:
            page_rec = DocumentPage(
                document_id=doc_id,
                page_number=p["page_number"],
                char_count=p["char_count"],
                word_count=p["word_count"],
                text_content=p["text_content"],
                is_empty=p["is_empty"]
            )
            db.add(page_rec)

        # Extract figures and diagrams from PDF
        try:
            images_data = extract_images_from_pdf(saved_path, doc_id, pages_data)
            for img in images_data:
                img_rec = DocumentImage(
                    id=img["id"],
                    document_id=doc_id,
                    page_number=img["page_number"],
                    image_index=img["image_index"],
                    image_type=img["image_type"],
                    file_path=img["file_path"],
                    width=img["width"],
                    height=img["height"],
                    format=img["format"],
                    size_bytes=img["size_bytes"],
                    caption=img["caption"]
                )
                db.add(img_rec)
        except Exception:
            logger.exception("Image extraction failed during upload for doc_id=%s", doc_id)

        # Auto-chunk and index in ChromaDB vector store if text was extracted
        if not all_empty:
            chunks_data = chunk_document_pages(
                pages_data=pages_data,
                document_name=doc_record.filename,
                doc_id=doc_id,
                target_chunk_size=500,
                chunk_overlap=60
            )

            for c in chunks_data:
                c["document_id"] = doc_id
                chunk_rec = DocumentChunk(
                    id=c["chunk_id"],
                    document_id=doc_id,
                    document_name=c["document_name"],
                    page_number=c["page_number"],
                    chunk_index=c["chunk_index"],
                    char_count=c["char_count"],
                    word_count=c["word_count"],
                    text_content=c["text"]
                )
                db.add(chunk_rec)

            try:
                index_chunks(chunks_data)
            except Exception:
                logger.exception("Chroma vector indexing failed during upload for doc_id=%s", doc_id)

        db.commit()
        db.refresh(doc_record)
        return doc_record

    except HTTPException:
        if saved_path.exists():
            saved_path.unlink(missing_ok=True)
        if doc_images_dir.exists():
            shutil.rmtree(doc_images_dir, ignore_errors=True)
        _safe_cleanup_doc_record(db, doc_id)
        raise
    except PDFProcessingError as e:
        if saved_path.exists():
            saved_path.unlink(missing_ok=True)
        if doc_images_dir.exists():
            shutil.rmtree(doc_images_dir, ignore_errors=True)
        _safe_cleanup_doc_record(db, doc_id)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"PDF Processing Error: {str(e)}"
        )
    except Exception:
        logger.exception("Unhandled error while processing uploaded PDF doc_id=%s", doc_id)
        if saved_path.exists():
            saved_path.unlink(missing_ok=True)
        if doc_images_dir.exists():
            shutil.rmtree(doc_images_dir, ignore_errors=True)
        _safe_cleanup_doc_record(db, doc_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing the PDF. Please try again."
        )


@router.post("/{doc_id}/extract", response_model=ExtractionResultSchema)
def extract_document_text_endpoint(doc_id: str, db: Session = Depends(get_db)):
    """
    Explicitly process/re-process page-by-page text extraction for an uploaded PDF.
    Preserves page boundaries, detects empty pages, and returns structured page list + preview.
    """
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    saved_path = UPLOAD_DIR / f"{doc.id}.pdf"
    if not saved_path.exists():
        raise HTTPException(status_code=404, detail="PDF source file missing from storage.")

    try:
        pages_data = extract_pages_from_pdf(saved_path)
        doc.page_count = len(pages_data)

        # Clear existing page, image, and chunk records to avoid stale/duplicate entries
        db.query(DocumentPage).filter(DocumentPage.document_id == doc.id).delete()
        db.query(DocumentImage).filter(DocumentImage.document_id == doc.id).delete()
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).delete()

        # Clear old extracted image files on disk before re-extraction
        doc_images_dir = IMAGES_DIR / doc.id
        if doc_images_dir.exists():
            shutil.rmtree(doc_images_dir, ignore_errors=True)

        empty_count = sum(1 for p in pages_data if p["is_empty"])
        extracted_count = len(pages_data) - empty_count

        if empty_count == len(pages_data):
            doc.status = "empty"
            doc.error_message = "PDF contains no selectable text (scanned image or empty pages)."
        else:
            doc.status = "extracted"
            doc.error_message = None

        db_pages = []
        for p in pages_data:
            page_rec = DocumentPage(
                document_id=doc.id,
                page_number=p["page_number"],
                char_count=p["char_count"],
                word_count=p["word_count"],
                text_content=p["text_content"],
                is_empty=p["is_empty"]
            )
            db.add(page_rec)
            db_pages.append(page_rec)

        # Extract images and figures from PDF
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
                    caption=img["caption"]
                )
                db.add(img_rec)
                db_images.append(img_rec)
        except Exception:
            logger.exception("Image extraction failed during re-extract for doc_id=%s", doc.id)

        # Re-chunk and refresh vector index cleanly
        try:
            delete_document_vectors(doc.id)
        except Exception:
            logger.exception("Failed to clear old vectors during re-extract for doc_id=%s", doc.id)

        if extracted_count > 0:
            chunks_data = chunk_document_pages(
                pages_data=pages_data,
                document_name=doc.filename,
                doc_id=doc.id,
                target_chunk_size=500,
                chunk_overlap=60
            )
            for c in chunks_data:
                c["document_id"] = doc.id
                db.add(DocumentChunk(
                    id=c["chunk_id"],
                    document_id=doc.id,
                    document_name=c["document_name"],
                    page_number=c["page_number"],
                    chunk_index=c["chunk_index"],
                    char_count=c["char_count"],
                    word_count=c["word_count"],
                    text_content=c["text"]
                ))
            try:
                index_chunks(chunks_data)
            except Exception:
                logger.exception("Chroma indexing failed during re-extract for doc_id=%s", doc.id)

        db.commit()
        db.refresh(doc)

        previews = create_text_previews(pages_data)

        return {
            "document_id": doc.id,
            "filename": doc.filename,
            "total_pages": doc.page_count,
            "extracted_pages_count": extracted_count,
            "empty_pages_count": empty_count,
            "total_images_count": len(db_images),
            "status": doc.status,
            "error_message": doc.error_message,
            "pages": db_pages,
            "preview": previews,
            "images": db_images
        }

    except PDFProcessingError as e:
        db.rollback()
        doc.status = "failed"
        doc.error_message = str(e)
        db.commit()
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception("Text extraction failed for doc_id=%s", doc.id)
        db.rollback()
        doc.status = "failed"
        doc.error_message = "Text extraction failed due to an internal processing error."
        db.commit()
        raise HTTPException(status_code=500, detail="Text extraction failed. Please try again.")


@router.post("/{doc_id}/chunk", response_model=ChunkingResponseSchema)
def chunk_document_endpoint(
    doc_id: str,
    target_chunk_size: int = Query(500, ge=100, le=5000),
    chunk_overlap: int = Query(50, ge=0, le=1000),
    db: Session = Depends(get_db)
):
    """
    Splits extracted PDF text into semantic sentence-aware chunks suitable for RAG / vector search.
    Preserves document name, page number, and chunk ID metadata per chunk.
    Stores chunks in database and refreshes ChromaDB vectors without stale entries.
    """
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    safe_overlap = min(chunk_overlap, max(0, target_chunk_size - 1))

    pages = db.query(DocumentPage).filter(DocumentPage.document_id == doc.id).order_by(DocumentPage.page_number.asc()).all()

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
                "is_empty": p.is_empty
            }
            for p in pages
        ]

    chunks_data = chunk_document_pages(
        pages_data=pages_data,
        document_name=doc.filename,
        doc_id=doc.id,
        target_chunk_size=target_chunk_size,
        chunk_overlap=safe_overlap
    )

    # Replace chunks in database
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
            text_content=c["text"]
        )
        db.add(chunk_rec)
        db_chunks.append(chunk_rec)

    db.commit()

    # Clear old vectors before re-indexing so changed chunk counts don't leave stale entries
    try:
        delete_document_vectors(doc.id)
        if chunks_data:
            index_chunks(chunks_data)
    except Exception:
        logger.exception("ChromaDB re-indexing failed for doc_id=%s", doc.id)

    return {
        "document_id": doc.id,
        "document_name": doc.filename,
        "total_chunks": len(db_chunks),
        "chunks": db_chunks
    }


@router.get("/{doc_id}/chunks", response_model=ChunkingResponseSchema)
def get_document_chunks(doc_id: str, db: Session = Depends(get_db)):
    """
    Retrieves all stored semantic chunks for a given document.
    """
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    chunks = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).order_by(DocumentChunk.chunk_index.asc()).all()
    return {
        "document_id": doc.id,
        "document_name": doc.filename,
        "total_chunks": len(chunks),
        "chunks": chunks
    }


@router.post("/search", response_model=SearchResponseSchema)
def search_textbook_chunks_post(
    req: SearchRequestSchema,
    db: Session = Depends(get_db)
):
    """
    Semantic search over textbook chunks in ChromaDB vector database.
    Given a topic (e.g., 'TCP congestion control'), returns the most relevant chunks with:
      - relevant text
      - page number
      - document name & chunk ID
      - similarity score & relevance percentage
      - matching textbook figures and diagrams
    """
    results = search_similar_chunks(
        query=req.query,
        top_k=req.top_k,
        document_id=req.document_id
    )
    textbook_images = _gather_images_for_results(results, req.document_id, db)

    return {
        "query": req.query,
        "total_results": len(results),
        "results": results,
        "textbook_images": textbook_images
    }


@router.get("/search", response_model=SearchResponseSchema)
def search_textbook_chunks_get(
    query: str = Query(..., min_length=1),
    top_k: int = Query(5, ge=1, le=20),
    document_id: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """
    Semantic search endpoint with GET query parameter support.
    """
    results = search_similar_chunks(
        query=query,
        top_k=top_k,
        document_id=document_id
    )
    textbook_images = _gather_images_for_results(results, document_id, db)

    return {
        "query": query,
        "total_results": len(results),
        "results": results,
        "textbook_images": textbook_images
    }


@router.get("", response_model=List[DocumentSchema])
def list_documents(db: Session = Depends(get_db)):
    """Retrieve all uploaded documents and their extraction status."""
    return db.query(Document).order_by(Document.created_at.desc()).all()


@router.get("/{doc_id}", response_model=DocumentDetailSchema)
def get_document(doc_id: str, db: Session = Depends(get_db)):
    """Retrieve a specific document with all page text contents and extracted images."""
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return doc


@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(doc_id: str, db: Session = Depends(get_db)):
    """Delete a document, its stored pages, extracted images, and vector embeddings."""
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    saved_path = UPLOAD_DIR / f"{doc.id}.pdf"
    if saved_path.exists():
        saved_path.unlink(missing_ok=True)

    # Delete extracted images directory
    doc_images_dir = IMAGES_DIR / doc.id
    if doc_images_dir.exists():
        shutil.rmtree(doc_images_dir, ignore_errors=True)

    # Delete vectors from ChromaDB
    try:
        delete_document_vectors(doc.id)
    except Exception:
        logger.exception("Chroma vector delete failed for doc_id=%s", doc.id)

    db.delete(doc)
    db.commit()
    return None

