import hashlib
import json
import logging
import shutil
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import (
    ALLOWED_EXTENSIONS,
    IMAGES_DIR,
    MAX_FILE_SIZE_MB,
    RATE_LIMIT_SEARCH_PER_MIN,
    RATE_LIMIT_UPLOAD_PER_MIN,
    UPLOAD_DIR,
)
from app.core.database import get_db
from app.core.security import enforce_rate_limit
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
from app.services.document_structure_service import detect_document_structure
from app.services.figure_intelligence_service import extract_figures_with_intelligence
from app.services.hybrid_retrieval_service import RetrievalServiceError, retrieve_chunks
from app.services.image_service import extract_images_from_pdf, get_document_images_from_db
from app.services.visual_retrieval_service import index_document_figures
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
from app.services.sparse_retrieval_service import (
    delete_document_sparse_index,
    sync_document_sparse_index,
)
from app.services.text_cleaning_service import PROCESSING_VERSION, clean_document_pages
from app.services.vector_service import (
    delete_document_vectors,
    get_document_vector_count,
    index_chunks,
    replace_document_vectors,
    search_similar_chunks,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])

DUPLICATE_DOCUMENT_MESSAGE = (
    "This textbook is already in your library. You can open the existing document."
)
ELIGIBLE_SEARCH_STATUSES = ("ready", "extracted")

# Reference-counted per-hash locks protect concurrent duplicate uploads in-process
# even on migrated DBs where historical duplicates forced deferral of the unique index.
_hash_locks_guard = threading.Lock()
_hash_locks: Dict[str, Tuple[threading.Lock, int]] = {}


@contextmanager
def _acquire_hash_lock(content_hash: str):
    with _hash_locks_guard:
        lock, count = _hash_locks.get(content_hash, (threading.Lock(), 0))
        _hash_locks[content_hash] = (lock, count + 1)
    lock.acquire()
    try:
        yield
    finally:
        lock.release()
        with _hash_locks_guard:
            cur_lock, cur_count = _hash_locks[content_hash]
            if cur_count <= 1:
                _hash_locks.pop(content_hash, None)
            else:
                _hash_locks[content_hash] = (cur_lock, cur_count - 1)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _build_image_record(doc_id: str, img: dict) -> DocumentImage:
    return DocumentImage(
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
        caption=img.get("caption"),
        figure_number=img.get("figure_number"),
        original_caption=img.get("original_caption"),
        printed_page_label=img.get("printed_page_label"),
        chapter_title=img.get("chapter_title"),
        section_title=img.get("section_title"),
        visual_type=img.get("visual_type"),
        classification_method=img.get("classification_method"),
        extraction_method=img.get("extraction_method"),
        bounding_box_json=img.get("bounding_box_json"),
        caption_bbox_json=img.get("caption_bbox_json"),
        page_dimensions_json=img.get("page_dimensions_json"),
        content_hash=img.get("content_hash"),
        surrounding_text=img.get("surrounding_text"),
        caption_association_method=img.get("caption_association_method"),
        caption_confidence=img.get("caption_confidence"),
        processing_version=img.get("processing_version"),
        indexing_status=img.get("indexing_status", "pending"),
        duplicate_of=img.get("duplicate_of"),
    )


def _summarize_extraction_method(pages_data: List[dict]) -> str:
    methods = sorted({p.get("extraction_method") or "pypdf" for p in pages_data})
    return "+".join(methods) if methods else "pypdf"


def _run_text_and_structure_pipeline(
    pdf_path: Path,
    pages_data: List[dict],
) -> Dict:
    """
    Execute Phase 2B conservative cleaning + structure detection over raw extracted
    pages without modifying original raw text. Returns enriched pages, chunking input
    pages, structure metadata, and timing/quality metrics.
    """
    t0 = time.perf_counter()
    clean_result = clean_document_pages(pages_data)
    clean_ms = (time.perf_counter() - t0) * 1000

    cleaned_by_page = {p["page_number"]: p for p in clean_result["pages"]}

    merged_pages: List[dict] = []
    chunking_pages: List[dict] = []
    for p in pages_data:
        pnum = p["page_number"]
        c_info = cleaned_by_page.get(pnum, {})
        cleaned_t = c_info.get("cleaned_text", p.get("text_content", ""))
        raw_t = p.get("text_content", "")
        use_text = cleaned_t if cleaned_t.strip() else raw_t
        merged = dict(p)
        merged.update({
            "cleaned_text": cleaned_t,
            "cleaned_char_count": int(c_info.get("cleaned_char_count", len(cleaned_t))),
            "cleaning_warnings": list(c_info.get("cleaning_warnings", [])),
            "used_raw_fallback": bool(c_info.get("used_raw_fallback", False)),
        })
        merged_pages.append(merged)
        chunking_pages.append({
            "page_number": pnum,
            "printed_page_label": p.get("printed_page_label"),
            "text_content": use_text,
            "is_empty": bool(p.get("is_empty")),
        })

    t1 = time.perf_counter()
    structure = detect_document_structure(pdf_path, merged_pages)
    struct_ms = (time.perf_counter() - t1) * 1000

    page_ctx = structure.get("page_context", {})
    for mp, cp in zip(merged_pages, chunking_pages):
        ctx = page_ctx.get(mp["page_number"], {})
        mp["chapter_title"] = ctx.get("chapter_title")
        mp["section_title"] = ctx.get("section_title")
        cp["chapter_title"] = ctx.get("chapter_title")
        cp["section_title"] = ctx.get("section_title")

    return {
        "pages": merged_pages,
        "chunking_pages": chunking_pages,
        "structure": structure,
        "removed_hf_count": int(clean_result["removed_hf_count"]),
        "total_raw_chars": int(clean_result["total_raw_chars"]),
        "total_cleaned_chars": int(clean_result["total_cleaned_chars"]),
        "text_reduction_pct": float(clean_result["text_reduction_pct"]),
        "cleaning_warnings": list(clean_result["warnings"]),
        "extraction_method": _summarize_extraction_method(pages_data),
        "cleaning_duration_ms": round(clean_ms, 2),
        "structure_duration_ms": round(struct_ms, 2),
        "processing_version": PROCESSING_VERSION,
    }


def _build_chunk_record(doc_id: str, c: dict) -> DocumentChunk:
    src_pages = c.get("source_pages") or [c["page_number"]]
    printed_labels = c.get("printed_page_labels") or []
    return DocumentChunk(
        id=c["chunk_id"],
        document_id=doc_id,
        document_name=c["document_name"],
        page_number=c["page_number"],
        chunk_index=c["chunk_index"],
        char_count=c["char_count"],
        word_count=c["word_count"],
        text_content=c["text"],
        page_start=c.get("page_start", c["page_number"]),
        page_end=c.get("page_end", c["page_number"]),
        source_pages_json=json.dumps(src_pages),
        printed_page_labels_json=json.dumps(printed_labels, ensure_ascii=False),
        token_count=c.get("token_count"),
        overlap_tokens=int(c.get("overlap_tokens") or 0),
        chapter_title=c.get("chapter_title"),
        section_title=c.get("section_title"),
        content_type=c.get("content_type"),
        chunking_strategy=c.get("chunking_strategy"),
        chunking_version=c.get("chunking_version"),
    )


def _apply_chunk_stats(doc: Document, chunks_data: List[dict], vector_count: int) -> None:
    doc.vector_count = int(vector_count)
    if not chunks_data:
        doc.avg_chunk_tokens = None
        doc.min_chunk_tokens = None
        doc.max_chunk_tokens = None
        return
    tok_counts = [int(c["token_count"]) for c in chunks_data if c.get("token_count") is not None]
    if tok_counts:
        doc.avg_chunk_tokens = round(sum(tok_counts) / len(tok_counts), 1)
        doc.min_chunk_tokens = min(tok_counts)
        doc.max_chunk_tokens = max(tok_counts)
    doc.chunking_strategy = chunks_data[0].get("chunking_strategy")
    doc.chunking_version = chunks_data[0].get("chunking_version")


def _apply_phase2b_summary(doc: Document, pipeline: Dict, total_duration_ms: int) -> None:
    doc.raw_char_count = pipeline["total_raw_chars"]
    doc.cleaned_char_count = pipeline["total_cleaned_chars"]
    doc.removed_hf_count = pipeline["removed_hf_count"]
    doc.chapter_count = pipeline["structure"]["chapter_count"]
    doc.section_count = pipeline["structure"]["section_count"]
    doc.extraction_method = pipeline["extraction_method"]
    doc.structure_detection_method = pipeline["structure"]["primary_method"]
    doc.processing_version = pipeline["processing_version"]
    doc.processing_duration_ms = total_duration_ms
    doc.structure_json = json.dumps(pipeline["structure"]["headings"], ensure_ascii=False)
    doc.cleaning_warnings_json = json.dumps(pipeline["cleaning_warnings"], ensure_ascii=False)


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
        "raw_char_count": existing_doc.raw_char_count or 0,
        "cleaned_char_count": existing_doc.cleaned_char_count or 0,
        "removed_hf_count": existing_doc.removed_hf_count or 0,
        "chapter_count": existing_doc.chapter_count or 0,
        "section_count": existing_doc.section_count or 0,
        "extraction_method": existing_doc.extraction_method,
        "structure_detection_method": existing_doc.structure_detection_method,
        "processing_version": existing_doc.processing_version,
        "processing_duration_ms": existing_doc.processing_duration_ms,
        "cleaning_warnings_json": existing_doc.cleaning_warnings_json,
        "structure_json": existing_doc.structure_json,
        "chunking_strategy": existing_doc.chunking_strategy,
        "chunking_version": existing_doc.chunking_version,
        "avg_chunk_tokens": existing_doc.avg_chunk_tokens,
        "min_chunk_tokens": existing_doc.min_chunk_tokens,
        "max_chunk_tokens": existing_doc.max_chunk_tokens,
        "vector_count": existing_doc.vector_count or 0,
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
            src_pages = r.get("source_pages") or [r["page_number"]]
            matched_pages_by_doc.setdefault(d_id, set()).update(src_pages)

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
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    enforce_rate_limit(request, "upload", RATE_LIMIT_UPLOAD_PER_MIN)
    total_t0 = time.perf_counter()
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

        # 4 & 5. Serialise duplicate check + DB reservation per content_hash
        # (protects even migrated DBs where historical duplicates deferred the unique index)
        with _acquire_hash_lock(content_hash):
            existing_doc = _find_active_duplicate(db, content_hash)
            if existing_doc is not None:
                temp_path.unlink(missing_ok=True)
                response.status_code = status.HTTP_200_OK
                return _build_duplicate_response(existing_doc)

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

        # Atomically move staged file to its UUID-based permanent location
        shutil.move(str(temp_path), str(saved_path))

        # 6. Extract metadata, raw page text, conservative cleaned text & structure
        doc_record.status = "extracting"
        doc_record.processing_stage = "extracting"
        db.commit()

        meta = extract_pdf_metadata(saved_path, safe_filename)
        doc_record.display_title = meta["display_title"]
        doc_record.pdf_title = meta["pdf_title"]
        doc_record.author = meta["author"]
        doc_record.subject = meta["subject"]
        doc_record.keywords = meta["keywords"]

        raw_pages_data = extract_pages_from_pdf(saved_path)
        pipeline = _run_text_and_structure_pipeline(saved_path, raw_pages_data)
        enriched_pages = pipeline["pages"]

        for p in enriched_pages:
            db.add(
                DocumentPage(
                    document_id=reserved_doc_id,
                    page_number=p["page_number"],
                    char_count=p["char_count"],
                    word_count=p["word_count"],
                    text_content=p["text_content"],
                    is_empty=p["is_empty"],
                    cleaned_text=p["cleaned_text"],
                    cleaned_char_count=p["cleaned_char_count"],
                    printed_page_label=p.get("printed_page_label"),
                    extraction_method=p.get("extraction_method"),
                    processing_version=pipeline["processing_version"],
                    cleaning_warnings_json=json.dumps(p["cleaning_warnings"], ensure_ascii=False),
                    chapter_title=p.get("chapter_title"),
                    section_title=p.get("section_title"),
                )
            )

        # Extract embedded & vector textbook figures with Phase 6 intelligence
        extracted_images_count = 0
        extracted_figs_data: List[dict] = []
        try:
            fig_res = extract_figures_with_intelligence(saved_path, reserved_doc_id, enriched_pages)
            extracted_figs_data = fig_res["figures"]
            if extracted_figs_data:
                try:
                    index_document_figures(reserved_doc_id, extracted_figs_data)
                    for img in extracted_figs_data:
                        img["indexing_status"] = "indexed"
                except Exception:
                    for img in extracted_figs_data:
                        img["indexing_status"] = "failed"
                    logger.warning("Figure vector indexing failed during upload for doc_id=%s", reserved_doc_id)
            for img in extracted_figs_data:
                db.add(_build_image_record(reserved_doc_id, img))
            extracted_images_count = len(extracted_figs_data)
        except Exception:
            logger.exception("Image extraction failed during upload for doc_id=%s", reserved_doc_id)

        all_empty = all(p["is_empty"] for p in enriched_pages)
        if all_empty:
            doc_record.status = "empty"
            doc_record.processing_stage = "empty"
            doc_record.indexing_status = "not_applicable"
            doc_record.error_message = (
                "No selectable text found. This document may contain scanned or image-only pages."
            )
            doc_record.last_processed_at = _utcnow()
            _apply_quality_stats(doc_record, enriched_pages, extracted_images_count, chunk_count=0)
            _apply_phase2b_summary(doc_record, pipeline, int((time.perf_counter() - total_t0) * 1000))
            db.commit()
            db.refresh(doc_record)
            return doc_record

        # 7. Chunk cleaned text (with raw-text fallback already applied per page)
        doc_record.status = "chunking"
        doc_record.processing_stage = "chunking"
        db.commit()

        chunks_data = chunk_document_pages(
            pages_data=pipeline["chunking_pages"],
            document_name=doc_record.filename,
            doc_id=reserved_doc_id,
            target_chunk_size=500,
            chunk_overlap=60,
            document_title=doc_record.display_title,
        )

        for c in chunks_data:
            c["document_id"] = reserved_doc_id
            db.add(_build_chunk_record(reserved_doc_id, c))

        # 8. Index vectors in ChromaDB; document becomes 'ready' ONLY after successful indexing
        doc_record.status = "indexing"
        doc_record.processing_stage = "indexing"
        doc_record.indexing_status = "indexing"
        db.commit()

        verified_vectors = 0
        try:
            index_chunks(chunks_data, validate_tokens=True)
            verified_vectors = get_document_vector_count(reserved_doc_id)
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
            enriched_pages,
            extracted_images_count,
            chunk_count=len(chunks_data),
        )
        _apply_chunk_stats(doc_record, chunks_data, vector_count=verified_vectors)
        _apply_phase2b_summary(doc_record, pipeline, int((time.perf_counter() - total_t0) * 1000))
        db.commit()
        try:
            sync_document_sparse_index(db, reserved_doc_id)
            db.commit()
        except Exception:
            logger.exception("Sparse FTS5 sync failed during upload for doc_id=%s", reserved_doc_id)
            db.rollback()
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
    Re-process / retry full Phase 2B extraction, cleaning, structure detection,
    metadata extraction, image extraction, chunking, and vector indexing.
    Preserves previously valid data if extraction fails before commit.
    """
    total_t0 = time.perf_counter()
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    saved_path = UPLOAD_DIR / f"{doc.id}.pdf"
    if not saved_path.exists():
        raise HTTPException(status_code=404, detail="PDF source file missing from storage.")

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
        # 1. Validate, extract, clean, and detect structure BEFORE deleting any old valid rows
        raw_pages_data = extract_pages_from_pdf(saved_path)
        meta = extract_pdf_metadata(saved_path, doc.filename)
        pipeline = _run_text_and_structure_pipeline(saved_path, raw_pages_data)
        enriched_pages = pipeline["pages"]

        # 2. Refresh metadata & digest
        doc.content_hash = content_hash
        doc.display_title = meta["display_title"]
        doc.pdf_title = meta["pdf_title"]
        doc.author = meta["author"]
        doc.subject = meta["subject"]
        doc.keywords = meta["keywords"]
        doc.status = "extracting"
        doc.processing_stage = "extracting"

        # 3. Replace previous pages, images, and chunks atomically within this DB transaction
        db.query(DocumentPage).filter(DocumentPage.document_id == doc.id).delete()
        db.query(DocumentImage).filter(DocumentImage.document_id == doc.id).delete()
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).delete()

        doc_images_dir = IMAGES_DIR / doc.id
        if doc_images_dir.exists():
            shutil.rmtree(doc_images_dir, ignore_errors=True)

        db_pages = []
        for p in enriched_pages:
            page_rec = DocumentPage(
                document_id=doc.id,
                page_number=p["page_number"],
                char_count=p["char_count"],
                word_count=p["word_count"],
                text_content=p["text_content"],
                is_empty=p["is_empty"],
                cleaned_text=p["cleaned_text"],
                cleaned_char_count=p["cleaned_char_count"],
                printed_page_label=p.get("printed_page_label"),
                extraction_method=p.get("extraction_method"),
                processing_version=pipeline["processing_version"],
                cleaning_warnings_json=json.dumps(p["cleaning_warnings"], ensure_ascii=False),
                chapter_title=p.get("chapter_title"),
                section_title=p.get("section_title"),
            )
            db.add(page_rec)
            db_pages.append(page_rec)

        db_images = []
        try:
            fig_res = extract_figures_with_intelligence(saved_path, doc.id, enriched_pages)
            extracted_figs_data = fig_res["figures"]
            if extracted_figs_data:
                try:
                    index_document_figures(doc.id, extracted_figs_data)
                    for img in extracted_figs_data:
                        img["indexing_status"] = "indexed"
                except Exception:
                    logger.warning("Figure vector indexing failed during re-extract for doc_id=%s", doc.id)
            for img in extracted_figs_data:
                img_rec = _build_image_record(doc.id, img)
                db.add(img_rec)
                db_images.append(img_rec)
        except Exception:
            logger.exception("Image extraction failed during re-extract for doc_id=%s", doc.id)

        all_empty = all(p["is_empty"] for p in enriched_pages)
        chunk_count = 0
        verified_vectors = 0
        chunks_data: List[dict] = []

        if all_empty:
            try:
                delete_document_vectors(doc.id)
            except Exception:
                logger.exception("Failed to clear old vectors during re-extract for doc_id=%s", doc.id)
            doc.status = "empty"
            doc.processing_stage = "empty"
            doc.indexing_status = "not_applicable"
            doc.error_message = (
                "No selectable text found. This document may contain scanned or image-only pages."
            )
            doc.last_processed_at = _utcnow()
        else:
            chunks_data = chunk_document_pages(
                pages_data=pipeline["chunking_pages"],
                document_name=doc.filename,
                doc_id=doc.id,
                target_chunk_size=500,
                chunk_overlap=60,
                document_title=doc.display_title,
            )
            chunk_count = len(chunks_data)
            for c in chunks_data:
                c["document_id"] = doc.id
                db.add(_build_chunk_record(doc.id, c))
            try:
                # Staged re-indexing: old valid vectors stay intact until new vectors are verified
                rep = replace_document_vectors(doc.id, chunks_data, validate_tokens=True)
                verified_vectors = rep["verified_total"]
                doc.status = "ready"
                doc.processing_stage = "ready"
                doc.indexing_status = "indexed"
                doc.error_message = None
                doc.last_processed_at = _utcnow()
            except Exception:
                logger.exception("Staged Chroma re-indexing failed during re-extract for doc_id=%s", doc.id)
                db.rollback()
                raise HTTPException(
                    status_code=500,
                    detail="Search re-indexing failed. Previous searchable content was preserved.",
                )

        quality = _apply_quality_stats(doc, enriched_pages, len(db_images), chunk_count=chunk_count)
        _apply_chunk_stats(doc, chunks_data, vector_count=verified_vectors)
        _apply_phase2b_summary(doc, pipeline, int((time.perf_counter() - total_t0) * 1000))
        db.commit()
        try:
            sync_document_sparse_index(db, doc.id)
            db.commit()
        except Exception:
            logger.exception("Sparse FTS5 sync failed during re-extract for doc_id=%s", doc.id)
            db.rollback()
        db.refresh(doc)

        previews = create_text_previews(enriched_pages)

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
            "raw_char_count": pipeline["total_raw_chars"],
            "cleaned_char_count": pipeline["total_cleaned_chars"],
            "text_reduction_pct": pipeline["text_reduction_pct"],
            "removed_hf_count": pipeline["removed_hf_count"],
            "chapter_count": pipeline["structure"]["chapter_count"],
            "section_count": pipeline["structure"]["section_count"],
            "extraction_method": pipeline["extraction_method"],
            "structure_detection_method": pipeline["structure"]["primary_method"],
            "processing_version": pipeline["processing_version"],
            "processing_duration_ms": doc.processing_duration_ms,
            "cleaning_warnings": pipeline["cleaning_warnings"],
            "structure": pipeline["structure"]["headings"],
            "pages": db_pages,
            "preview": previews,
            "images": db_images,
        }

    except PDFProcessingError as e:
        db.rollback()
        # Preserve previous valid searchable content on failed reprocessing
        raise HTTPException(status_code=400, detail=str(e))
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=DUPLICATE_DOCUMENT_MESSAGE)
    except Exception:
        logger.exception("Text extraction failed for doc_id=%s", doc.id)
        db.rollback()
        raise HTTPException(status_code=500, detail="Text extraction failed. Previous valid data was preserved.")


@router.post("/{doc_id}/chunk", response_model=ChunkingResponseSchema)
def chunk_document_endpoint(
    doc_id: str,
    target_chunk_size: int = Query(500, ge=100, le=5000),
    chunk_overlap: int = Query(50, ge=0, le=1000),
    strategy: Optional[str] = Query(None, pattern="^(structure_token_aware|char_sentence)$"),
    target_tokens: Optional[int] = Query(None, ge=32, le=254),
    max_tokens: Optional[int] = Query(None, ge=32, le=256),
    overlap_tokens: Optional[int] = Query(None, ge=0, le=80),
    db: Session = Depends(get_db),
):
    """
    Re-segment extracted PDF text (using cleaned text and detected structure when
    available) and safely refresh ChromaDB vectors using staged verification.
    """
    from app.core.config import (
        CHUNKING_MAX_TOKENS,
        CHUNKING_OVERLAP_TOKENS,
        CHUNKING_STRATEGY,
        CHUNKING_TARGET_TOKENS,
    )

    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    eff_strategy = strategy or CHUNKING_STRATEGY
    eff_target_tok = target_tokens if target_tokens is not None else CHUNKING_TARGET_TOKENS
    eff_max_tok = max_tokens if max_tokens is not None else CHUNKING_MAX_TOKENS
    eff_overlap_tok = overlap_tokens if overlap_tokens is not None else CHUNKING_OVERLAP_TOKENS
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
                "printed_page_label": p.printed_page_label,
                "text_content": (p.cleaned_text if p.cleaned_text and p.cleaned_text.strip() else p.text_content),
                "is_empty": p.is_empty,
                "char_count": p.char_count,
                "chapter_title": p.chapter_title,
                "section_title": p.section_title,
            }
            for p in pages
        ]

    chunks_data = chunk_document_pages(
        pages_data=pages_data,
        document_name=doc.filename,
        doc_id=doc.id,
        target_chunk_size=target_chunk_size,
        chunk_overlap=safe_overlap,
        strategy=eff_strategy,
        target_tokens=eff_target_tok,
        max_tokens=eff_max_tok,
        overlap_tokens=eff_overlap_tok,
        document_title=doc.display_title,
    )

    for c in chunks_data:
        c["document_id"] = doc.id

    verified_vectors = 0
    if all(p.get("is_empty") for p in pages_data):
        try:
            delete_document_vectors(doc.id)
        except Exception:
            logger.warning("Failed to clear vectors for empty doc_id=%s", doc.id)
        doc.status = "empty"
        doc.processing_stage = "empty"
        doc.indexing_status = "not_applicable"
        doc.last_processed_at = _utcnow()
    else:
        # Staged vector swap FIRST so failure leaves previous DB chunks & vectors intact
        try:
            rep = replace_document_vectors(doc.id, chunks_data, validate_tokens=True)
            verified_vectors = rep["verified_total"]
        except Exception:
            logger.exception("Staged ChromaDB re-indexing failed for doc_id=%s", doc.id)
            raise HTTPException(
                status_code=500,
                detail="Re-indexing failed. Previous chunks and searchable vectors were preserved.",
            )
        doc.status = "ready"
        doc.processing_stage = "ready"
        doc.indexing_status = "indexed"
        doc.error_message = None
        doc.last_processed_at = _utcnow()

    db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).delete()
    db_chunks = []
    for c in chunks_data:
        chunk_rec = _build_chunk_record(doc.id, c)
        db.add(chunk_rec)
        db_chunks.append(chunk_rec)

    doc.chunk_count = len(db_chunks)
    _apply_chunk_stats(doc, chunks_data, vector_count=verified_vectors)
    db.commit()
    try:
        sync_document_sparse_index(db, doc.id)
        db.commit()
    except Exception:
        logger.exception("Sparse FTS5 sync failed during re-chunk for doc_id=%s", doc.id)
        db.rollback()

    return {
        "document_id": doc.id,
        "document_name": doc.filename,
        "total_chunks": len(db_chunks),
        "chunking_strategy": doc.chunking_strategy,
        "chunking_version": doc.chunking_version,
        "avg_chunk_tokens": doc.avg_chunk_tokens,
        "min_chunk_tokens": doc.min_chunk_tokens,
        "max_chunk_tokens": doc.max_chunk_tokens,
        "vector_count": doc.vector_count,
        "chunks": db_chunks,
    }


@router.get("/{doc_id}/chunks", response_model=ChunkingResponseSchema)
def get_document_chunks(doc_id: str, db: Session = Depends(get_db)):
    """Retrieve all stored semantic chunks with token, structure, and strategy stats."""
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
        "chunking_strategy": doc.chunking_strategy,
        "chunking_version": doc.chunking_version,
        "avg_chunk_tokens": doc.avg_chunk_tokens,
        "min_chunk_tokens": doc.min_chunk_tokens,
        "max_chunk_tokens": doc.max_chunk_tokens,
        "vector_count": doc.vector_count,
        "chunks": chunks,
    }


@router.post("/search", response_model=SearchResponseSchema)
def search_textbook_chunks_post(
    req: SearchRequestSchema,
    request: Request,
    db: Session = Depends(get_db),
):
    """Search textbook chunks using dense, sparse (BM25), or hybrid (RRF) + optional reranking & Phase 3C optimizations."""
    enforce_rate_limit(request, "search", RATE_LIMIT_SEARCH_PER_MIN)
    try:
        retrieval = retrieve_chunks(
            query=req.query,
            top_k=req.top_k,
            document_id=req.document_id,
            strategy=req.strategy,
            rerank=req.rerank,
            relevance_filter=req.relevance_filter,
            relevance_threshold=req.relevance_threshold,
            query_optimization=req.query_optimization,
            multi_query=req.multi_query,
            context_optimization=req.context_optimization,
            mmr=req.mmr,
            mmr_lambda=req.mmr_lambda,
            context_token_budget=req.context_token_budget,
            candidate_k=req.candidate_k,
            adaptive_candidate_pool=req.adaptive_candidate_pool,
            db=db,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RetrievalServiceError as e:
        raise HTTPException(status_code=e.status_code, detail=str(e))

    results = retrieval["results"]
    textbook_images = _gather_images_for_results(results, req.document_id, db)

    return {
        **retrieval,
        "query": req.query,
        "total_results": len(results),
        "results": results,
        "textbook_images": textbook_images,
    }


@router.get("/search", response_model=SearchResponseSchema)
def search_textbook_chunks_get(
    request: Request,
    query: str = Query(..., min_length=1, max_length=1000),
    top_k: int = Query(5, ge=1, le=20),
    document_id: Optional[str] = None,
    strategy: Optional[str] = Query(None, pattern="^(dense|sparse|hybrid)$"),
    rerank: Optional[bool] = None,
    relevance_filter: Optional[bool] = None,
    relevance_threshold: Optional[float] = None,
    query_optimization: Optional[bool] = None,
    multi_query: Optional[bool] = None,
    context_optimization: Optional[bool] = None,
    mmr: Optional[bool] = None,
    candidate_k: Optional[int] = Query(None, ge=1, le=50),
    db: Session = Depends(get_db),
):
    """Search endpoint with GET query parameter support."""
    enforce_rate_limit(request, "search", RATE_LIMIT_SEARCH_PER_MIN)
    try:
        retrieval = retrieve_chunks(
            query=query,
            top_k=top_k,
            document_id=document_id,
            strategy=strategy,
            rerank=rerank,
            relevance_filter=relevance_filter,
            relevance_threshold=relevance_threshold,
            query_optimization=query_optimization,
            multi_query=multi_query,
            context_optimization=context_optimization,
            mmr=mmr,
            candidate_k=candidate_k,
            db=db,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RetrievalServiceError as e:
        raise HTTPException(status_code=e.status_code, detail=str(e))

    results = retrieval["results"]
    textbook_images = _gather_images_for_results(results, document_id, db)

    return {
        **retrieval,
        "query": query,
        "total_results": len(results),
        "results": results,
        "textbook_images": textbook_images,
    }


@router.get("", response_model=List[DocumentSchema])
def list_documents(db: Session = Depends(get_db)):
    """Retrieve all uploaded documents with lightweight metadata and quality stats (no page bodies)."""
    return db.query(Document).order_by(Document.created_at.desc()).all()


from app.services.pdf_highlight_service import locate_evidence_on_pdf_page, resolve_secure_pdf_path


@router.get("/{doc_id}/pdf")
def serve_document_pdf(doc_id: str, db: Session = Depends(get_db)):
    """Securely serve a stored textbook PDF strictly within configured UPLOAD_DIR."""
    pdf_path = resolve_secure_pdf_path(doc_id, upload_dir=UPLOAD_DIR)
    if pdf_path is None:
        raise HTTPException(status_code=404, detail="PDF file not found.")
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    safe_name = Path(doc.filename).name.replace('"', "")
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{safe_name}"'},
    )


@router.get("/{doc_id}/pages/{page_number}/highlight")
def highlight_document_page_evidence(
    doc_id: str,
    page_number: int,
    text: str = Query(..., min_length=1, max_length=600),
    db: Session = Depends(get_db),
):
    """Locate cited passage coordinates on a physical 1-indexed PDF page using PyMuPDF."""
    if resolve_secure_pdf_path(doc_id, upload_dir=UPLOAD_DIR) is None:
        raise HTTPException(status_code=404, detail="PDF file not found.")
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return locate_evidence_on_pdf_page(
        doc_id=doc_id,
        page_number=page_number,
        evidence_text=text,
        upload_dir=UPLOAD_DIR,
    )


@router.post("/{doc_id}/figures/reprocess")
def reprocess_document_figures(
    doc_id: str,
    enable_vector_extraction: bool = Query(True, description="Enable conservative vector diagram extraction"),
    db: Session = Depends(get_db),
):
    """
    Explicitly reprocess textbook figures (embedded raster + optional vector regions,
    quality filtering, spatial caption association, heuristic visual type classification,
    and isolated `textbook_figures` ChromaDB indexing).
    Never modifies the original PDF or chunk/text indices.
    """
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    saved_path = UPLOAD_DIR / f"{doc.id}.pdf"
    if not saved_path.exists():
        raise HTTPException(status_code=404, detail="PDF source file missing from storage.")

    pages = (
        db.query(DocumentPage)
        .filter(DocumentPage.document_id == doc.id)
        .order_by(DocumentPage.page_number.asc())
        .all()
    )
    pages_data = [
        {
            "page_number": p.page_number,
            "text_content": p.text_content,
            "printed_page_label": p.printed_page_label,
            "chapter_title": p.chapter_title,
            "section_title": p.section_title,
        }
        for p in pages
    ]

    t0 = time.perf_counter()
    fig_res = extract_figures_with_intelligence(
        file_path=saved_path,
        doc_id=doc.id,
        pages_data=pages_data,
        enable_vector_extraction=enable_vector_extraction,
    )
    figures = fig_res["figures"]

    # Staged figure vector swap FIRST so failure keeps previous searchable figure metadata
    indexed_stats = {"indexed": 0, "deleted_stale": 0}
    indexing_status = "indexed"
    try:
        indexed_stats = index_document_figures(doc.id, figures)
    except Exception:
        logger.exception("Figure vector indexing failed during reprocess for doc_id=%s", doc.id)
        indexing_status = "failed"

    for f in figures:
        f["indexing_status"] = indexing_status if indexing_status == "indexed" else "failed"

    db.query(DocumentImage).filter(DocumentImage.document_id == doc.id).delete()
    for f in figures:
        db.add(_build_image_record(doc.id, f))
    doc.image_count = len(figures)
    db.commit()

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "document_id": doc.id,
        "document_name": doc.filename,
        "processing_duration_ms": elapsed_ms,
        "indexing_status": indexing_status,
        "stats": fig_res["stats"],
        "vector_index": indexed_stats,
        "filtered_out_count": len(fig_res["filtered_out"]),
        "filtered_out_sample": fig_res["filtered_out"][:20],
        "figures": get_document_images_from_db(doc.id, db=db),
    }


@router.get("/{doc_id}", response_model=DocumentDetailSchema)
def get_document(doc_id: str, db: Session = Depends(get_db)):
    """Retrieve a specific document with metadata, structure, page texts, and extracted images."""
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

    try:
        delete_document_sparse_index(db, doc.id)
    except Exception:
        logger.exception("Sparse FTS5 delete failed for doc_id=%s", doc.id)

    try:
        from app.services.visual_retrieval_service import delete_document_figure_vectors
        delete_document_figure_vectors(doc.id)
    except Exception:
        logger.exception("Figure vector delete failed for doc_id=%s", doc.id)

    db.delete(doc)
    db.commit()
    return None
