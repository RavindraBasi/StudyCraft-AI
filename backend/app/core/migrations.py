"""
Safe, idempotent SQLite schema migration and metadata backfill for Phase 2A.

Rules enforced:
- Never drops or recreates tables.
- Never deletes or merges existing duplicate user records.
- Safe to execute repeatedly on fresh or pre-existing databases.
- Missing physical files are logged/reported without fabricating metadata.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from app.models.db_models import ACTIVE_DOCUMENT_STATUSES
from app.services.metadata_service import (
    clean_display_title_from_filename,
    compute_file_sha256,
    extract_pdf_metadata,
)

logger = logging.getLogger(__name__)

# Additive columns introduced in Phase 2A (SQLite-compatible definitions)
PHASE_2A_DOCUMENT_COLUMNS: Dict[str, str] = {
    "processing_stage": "TEXT",
    "indexing_status": "TEXT DEFAULT 'pending'",
    "last_processed_at": "DATETIME",
    "content_hash": "VARCHAR(64)",
    "display_title": "TEXT",
    "pdf_title": "TEXT",
    "author": "TEXT",
    "subject": "TEXT",
    "keywords": "TEXT",
    "total_chars": "INTEGER DEFAULT 0",
    "extracted_pages_count": "INTEGER DEFAULT 0",
    "empty_pages_count": "INTEGER DEFAULT 0",
    "image_count": "INTEGER DEFAULT 0",
    "chunk_count": "INTEGER DEFAULT 0",
    "text_coverage_pct": "FLOAT DEFAULT 0.0",
}

PHASE_2B_DOCUMENT_COLUMNS: Dict[str, str] = {
    "raw_char_count": "INTEGER DEFAULT 0",
    "cleaned_char_count": "INTEGER DEFAULT 0",
    "removed_hf_count": "INTEGER DEFAULT 0",
    "chapter_count": "INTEGER DEFAULT 0",
    "section_count": "INTEGER DEFAULT 0",
    "extraction_method": "TEXT",
    "structure_detection_method": "TEXT",
    "processing_version": "TEXT",
    "processing_duration_ms": "INTEGER",
    "structure_json": "TEXT",
    "cleaning_warnings_json": "TEXT",
}

PHASE_2B_PAGE_COLUMNS: Dict[str, str] = {
    "cleaned_text": "TEXT",
    "cleaned_char_count": "INTEGER",
    "printed_page_label": "TEXT",
    "extraction_method": "TEXT",
    "processing_version": "TEXT",
    "cleaning_warnings_json": "TEXT",
    "chapter_title": "TEXT",
    "section_title": "TEXT",
}

PHASE_2C_DOCUMENT_COLUMNS: Dict[str, str] = {
    "chunking_strategy": "TEXT",
    "chunking_version": "TEXT",
    "avg_chunk_tokens": "FLOAT",
    "min_chunk_tokens": "INTEGER",
    "max_chunk_tokens": "INTEGER",
    "vector_count": "INTEGER DEFAULT 0",
}

PHASE_2C_CHUNK_COLUMNS: Dict[str, str] = {
    "page_start": "INTEGER",
    "page_end": "INTEGER",
    "source_pages_json": "TEXT",
    "printed_page_labels_json": "TEXT",
    "token_count": "INTEGER",
    "overlap_tokens": "INTEGER DEFAULT 0",
    "chapter_title": "TEXT",
    "section_title": "TEXT",
    "content_type": "TEXT",
    "chunking_strategy": "TEXT",
    "chunking_version": "TEXT",
}

PHASE_6_IMAGE_COLUMNS: Dict[str, str] = {
    "figure_number": "TEXT",
    "original_caption": "TEXT",
    "printed_page_label": "TEXT",
    "chapter_title": "TEXT",
    "section_title": "TEXT",
    "visual_type": "TEXT",
    "classification_method": "TEXT",
    "extraction_method": "TEXT",
    "bounding_box_json": "TEXT",
    "caption_bbox_json": "TEXT",
    "page_dimensions_json": "TEXT",
    "content_hash": "VARCHAR(64)",
    "surrounding_text": "TEXT",
    "caption_association_method": "TEXT",
    "caption_confidence": "FLOAT",
    "processing_version": "TEXT",
    "indexing_status": "TEXT DEFAULT 'pending'",
    "duplicate_of": "TEXT",
}

_ACTIVE_STATUS_SQL = ", ".join(f"'{s}'" for s in ACTIVE_DOCUMENT_STATUSES)


def run_phase2a_migrations(engine: Engine, upload_dir: Path) -> Dict[str, Any]:
    """
    Apply additive Phase 2A schema migrations and backfill metadata/digests/stats
    for existing documents. Returns a structured execution report.
    """
    report: Dict[str, Any] = {
        "added_columns": [],
        "backfilled_documents": 0,
        "missing_files": [],
        "existing_duplicates": [],
        "unique_index_created": False,
        "lookup_index_created": False,
    }

    inspector = inspect(engine)
    if "documents" not in inspector.get_table_names():
        logger.info("Phase 2A migration skipped: documents table does not exist yet.")
        return report

    existing_cols = {col["name"] for col in inspector.get_columns("documents")}

    with engine.begin() as conn:
        # 1. Add missing columns idempotently (Phase 2A + Phase 2B + Phase 2C)
        for col_name, col_type in {
            **PHASE_2A_DOCUMENT_COLUMNS,
            **PHASE_2B_DOCUMENT_COLUMNS,
            **PHASE_2C_DOCUMENT_COLUMNS,
        }.items():
            if col_name not in existing_cols:
                conn.execute(text(f"ALTER TABLE documents ADD COLUMN {col_name} {col_type}"))
                report["added_columns"].append(col_name)

        if "document_pages" in inspector.get_table_names():
            existing_page_cols = {col["name"] for col in inspector.get_columns("document_pages")}
            for col_name, col_type in PHASE_2B_PAGE_COLUMNS.items():
                if col_name not in existing_page_cols:
                    conn.execute(text(f"ALTER TABLE document_pages ADD COLUMN {col_name} {col_type}"))
                    report["added_columns"].append(f"document_pages.{col_name}")

        if "document_chunks" in inspector.get_table_names():
            existing_chunk_cols = {col["name"] for col in inspector.get_columns("document_chunks")}
            for col_name, col_type in PHASE_2C_CHUNK_COLUMNS.items():
                if col_name not in existing_chunk_cols:
                    conn.execute(text(f"ALTER TABLE document_chunks ADD COLUMN {col_name} {col_type}"))
                    report["added_columns"].append(f"document_chunks.{col_name}")
            # Backfill page_start/page_end on historical chunks without inventing metadata
            conn.execute(
                text(
                    "UPDATE document_chunks "
                    "SET page_start = page_number, page_end = page_number "
                    "WHERE page_start IS NULL OR page_end IS NULL"
                )
            )

        if "document_images" in inspector.get_table_names():
            existing_img_cols = {col["name"] for col in inspector.get_columns("document_images")}
            for col_name, col_type in PHASE_6_IMAGE_COLUMNS.items():
                if col_name not in existing_img_cols:
                    conn.execute(text(f"ALTER TABLE document_images ADD COLUMN {col_name} {col_type}"))
                    report["added_columns"].append(f"document_images.{col_name}")
            # Preserve existing captions as original_caption without reprocessing PDFs
            conn.execute(
                text(
                    "UPDATE document_images "
                    "SET original_caption = caption "
                    "WHERE original_caption IS NULL AND caption IS NOT NULL AND caption != ''"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_document_images_content_hash ON document_images (content_hash)"
                )
            )

        # Keep raw_char_count synced for legacy rows without overwriting text
        conn.execute(
            text(
                "UPDATE documents SET raw_char_count = total_chars "
                "WHERE (raw_char_count IS NULL OR raw_char_count = 0) AND total_chars > 0"
            )
        )

        # 2. Ensure non-unique lookup index always exists
        conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_documents_content_hash ON documents (content_hash)")
        )
        report["lookup_index_created"] = True

        # 3. Backfill stats and missing metadata for existing rows
        rows = conn.execute(
            text(
                "SELECT id, filename, page_count, status, content_hash, display_title, "
                "pdf_title, author, subject, keywords, indexing_status, created_at, "
                "last_processed_at, total_chars, extracted_pages_count, empty_pages_count, "
                "image_count, chunk_count "
                "FROM documents"
            )
        ).mappings().all()

        table_names = set(inspector.get_table_names())
        has_pages = "document_pages" in table_names
        has_images = "document_images" in table_names
        has_chunks = "document_chunks" in table_names

        for row in rows:
            doc_id = row["id"]
            filename = row["filename"] or ""
            updates: Dict[str, Any] = {}

            # Aggregate stats from child tables only if present
            if has_pages:
                p_stats = conn.execute(
                    text(
                        "SELECT COUNT(*) AS total, "
                        "COALESCE(SUM(CASE WHEN is_empty = 0 THEN 1 ELSE 0 END), 0) AS non_empty, "
                        "COALESCE(SUM(CASE WHEN is_empty = 1 THEN 1 ELSE 0 END), 0) AS empty_cnt, "
                        "COALESCE(SUM(char_count), 0) AS chars "
                        "FROM document_pages WHERE document_id = :doc_id"
                    ),
                    {"doc_id": doc_id},
                ).mappings().first()
                total_p = int(p_stats["total"] or 0)
                non_empty_p = int(p_stats["non_empty"] or 0)
                empty_p = int(p_stats["empty_cnt"] or 0)
                chars = int(p_stats["chars"] or 0)
                coverage = round((non_empty_p / total_p) * 100.0, 1) if total_p > 0 else 0.0

                if total_p > 0 and (
                    row["page_count"] != total_p
                    or row["extracted_pages_count"] != non_empty_p
                    or row["empty_pages_count"] != empty_p
                    or row["total_chars"] != chars
                ):
                    updates["page_count"] = total_p
                    updates["extracted_pages_count"] = non_empty_p
                    updates["empty_pages_count"] = empty_p
                    updates["total_chars"] = chars
                    updates["text_coverage_pct"] = coverage

            if has_images:
                img_cnt = int(
                    conn.execute(
                        text("SELECT COUNT(*) FROM document_images WHERE document_id = :doc_id"),
                        {"doc_id": doc_id},
                    ).scalar()
                    or 0
                )
                if row["image_count"] != img_cnt:
                    updates["image_count"] = img_cnt

            if has_chunks:
                chk_cnt = int(
                    conn.execute(
                        text("SELECT COUNT(*) FROM document_chunks WHERE document_id = :doc_id"),
                        {"doc_id": doc_id},
                    ).scalar()
                    or 0
                )
                if row["chunk_count"] != chk_cnt:
                    updates["chunk_count"] = chk_cnt

            # Derive display_title fallback if absent
            if not row["display_title"]:
                updates["display_title"] = clean_display_title_from_filename(filename)

            # Set reasonable indexing_status default for legacy records
            if not row["indexing_status"] or row["indexing_status"] == "pending":
                if row["status"] == "empty":
                    updates["indexing_status"] = "not_applicable"
                elif row["status"] == "failed":
                    updates["indexing_status"] = "failed"
                elif row["status"] == "ready":
                    updates["indexing_status"] = "indexed"
                elif row["status"] == "extracted":
                    chk_val = updates.get("chunk_count", row["chunk_count"] or 0)
                    updates["indexing_status"] = "indexed" if chk_val > 0 else "pending"

            if not row["last_processed_at"] and row["status"] in ("ready", "extracted", "empty"):
                updates["last_processed_at"] = row["created_at"]

            # Backfill SHA-256 digest and embedded PDF metadata if physical file exists
            pdf_path = upload_dir / f"{doc_id}.pdf"
            needs_hash = not row["content_hash"]
            needs_meta = (
                row["pdf_title"] is None
                and row["author"] is None
                and row["subject"] is None
                and row["keywords"] is None
                and not row["display_title"]
            )
            if needs_hash or needs_meta:
                if pdf_path.exists():
                    try:
                        if needs_hash:
                            updates["content_hash"] = compute_file_sha256(pdf_path)
                        if needs_meta:
                            meta = extract_pdf_metadata(pdf_path, filename)
                            updates["display_title"] = meta["display_title"]
                            updates["pdf_title"] = meta["pdf_title"]
                            updates["author"] = meta["author"]
                            updates["subject"] = meta["subject"]
                            updates["keywords"] = meta["keywords"]
                    except Exception as exc:
                        logger.warning("Backfill failed for doc_id=%s: %s", doc_id, type(exc).__name__)
                else:
                    report["missing_files"].append({"id": doc_id, "filename": filename})

            if updates:
                set_clause = ", ".join(f"{k} = :{k}" for k in updates.keys())
                updates["_doc_id"] = doc_id
                conn.execute(text(f"UPDATE documents SET {set_clause} WHERE id = :_doc_id"), updates)
                report["backfilled_documents"] += 1

        # 4. Detect pre-existing active duplicates BEFORE attempting unique index creation
        dup_rows = conn.execute(
            text(
                f"SELECT content_hash, COUNT(*) AS cnt "
                f"FROM documents "
                f"WHERE content_hash IS NOT NULL AND status IN ({_ACTIVE_STATUS_SQL}) "
                f"GROUP BY content_hash HAVING COUNT(*) > 1"
            )
        ).mappings().all()

        for dup in dup_rows:
            doc_ids: List[str] = [
                r[0]
                for r in conn.execute(
                    text(
                        f"SELECT id FROM documents "
                        f"WHERE content_hash = :h AND status IN ({_ACTIVE_STATUS_SQL}) "
                        f"ORDER BY created_at ASC"
                    ),
                    {"h": dup["content_hash"]},
                ).all()
            ]
            report["existing_duplicates"].append(
                {
                    "content_hash": dup["content_hash"],
                    "count": int(dup["cnt"]),
                    "document_ids": doc_ids,
                }
            )

        if report["existing_duplicates"]:
            logger.warning(
                "Detected %d pre-existing duplicate content_hash group(s); "
                "records preserved without merging and unique index creation deferred.",
                len(report["existing_duplicates"]),
            )
        else:
            conn.execute(
                text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_active_content_hash "
                    f"ON documents (content_hash) "
                    f"WHERE content_hash IS NOT NULL AND status IN ({_ACTIVE_STATUS_SQL})"
                )
            )
            report["unique_index_created"] = True

    # 5. Ensure SQLite FTS5 sparse index exists and backfill missing eligible documents
    try:
        from app.services.sparse_retrieval_service import backfill_sparse_index

        report["sparse_backfill"] = backfill_sparse_index(engine)
    except Exception as exc:
        logger.warning("FTS5 sparse index backfill skipped: %s", type(exc).__name__)
        report["sparse_backfill"] = {"error": type(exc).__name__}

    return report


if __name__ == "__main__":
    from app.core.config import UPLOAD_DIR
    from app.core.database import engine as app_engine

    result = run_phase2a_migrations(app_engine, UPLOAD_DIR)
    print(json.dumps(result, indent=2, default=str))
