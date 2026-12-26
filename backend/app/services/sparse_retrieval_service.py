"""
BM25 Sparse Retrieval Service using built-in SQLite FTS5 (Phase 3A).

Selection rationale:
- SQLite 3.50.4 ships with ENABLE_FTS5 in this environment (zero new dependencies).
- Persists directly inside the existing SQLite database across restarts.
- Supports incremental per-document sync/delete without rebuilding the corpus.
- Supports native Unicode tokenization ('unicode61') and BM25 scoring.
- Integrates natively with existing document eligibility & filtering joins.

Note: FTS5 bm25() returns negative scores (more negative = stronger match).
This service exposes positive scores (-bm25()) so higher = stronger lexical match.
BM25 scores are unbounded and must NOT be interpreted as calibrated probabilities
or directly added to cosine similarity scores.
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional, Set

from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

FTS_TABLE_NAME = "chunks_fts"
ELIGIBLE_DOC_STATUSES = ("ready", "extracted")

# Extracts Unicode word tokens, technical acronyms, numbers, hyphen/underscore terms
_QUERY_TOKEN_RE = re.compile(r"[^\W_]+(?:[-_][^\W_]+)*", re.UNICODE)
# Minimal harmless syntactic noise only — never removes technical terms/acronyms
_MINIMAL_STOP_WORDS: Set[str] = {
    "a", "an", "the", "is", "are", "was", "were", "of", "to", "in", "on", "for",
    "and", "or", "with", "what", "how", "why", "does", "do", "tell", "me", "about",
}


def ensure_fts_schema(target: Engine | Session) -> None:
    """Create the FTS5 virtual table idempotently if it does not already exist."""
    ddl = (
        f"CREATE VIRTUAL TABLE IF NOT EXISTS {FTS_TABLE_NAME} USING fts5("
        "chunk_id UNINDEXED, "
        "document_id UNINDEXED, "
        "text_content, "
        "chapter_title, "
        "section_title, "
        "document_name, "
        "tokenize = 'unicode61'"
        ")"
    )
    if isinstance(target, Engine):
        with target.begin() as conn:
            conn.execute(text(ddl))
    else:
        target.execute(text(ddl))
        target.commit()


def build_fts5_query(raw_query: str) -> str:
    """
    Convert a raw user query into a safe, escaped FTS5 MATCH expression.
    Protects against FTS5 syntax errors while preserving Unicode, numbers,
    acronyms, programming identifiers, and hyphenated technical terms.
    """
    if not raw_query or not raw_query.strip():
        return ""

    raw_tokens = _QUERY_TOKEN_RE.findall(raw_query.strip())
    if not raw_tokens:
        return ""

    # Drop minimal filler words only when content tokens remain
    filtered = [t for t in raw_tokens if t.lower() not in _MINIMAL_STOP_WORDS]
    tokens = filtered if filtered else raw_tokens

    terms: List[str] = []
    seen: Set[str] = set()
    for tok in tokens[:32]:  # bounded query clause count for safety
        low = tok.lower()
        if low in seen:
            continue
        seen.add(low)
        # Escape any internal quotes and wrap in double quotes so FTS5 treats it literally
        escaped = tok.replace('"', '""')
        # For hyphenated/underscored technical terms (e.g. SHA-256, slow_start),
        # keep the phrase intact; unicode61 splits '-' / '_' inside quotes as adjacent phrase tokens.
        if "-" in tok or "_" in tok:
            norm_phrase = re.sub(r"[-_]+", " ", escaped).strip()
            if norm_phrase:
                terms.append(f'"{norm_phrase}"')
            for sub in re.split(r"[-_]+", escaped):
                if len(sub) >= 2 and sub.lower() not in seen:
                    seen.add(sub.lower())
                    terms.append(f'"{sub}"')
        else:
            terms.append(f'"{escaped}"')

    return " OR ".join(terms)


def delete_document_sparse_index(db: Session, document_id: str) -> int:
    """Remove all FTS5 rows belonging to document_id (does not commit)."""
    ensure_fts_schema_in_session(db)
    res = db.execute(
        text(f"DELETE FROM {FTS_TABLE_NAME} WHERE document_id = :doc_id"),
        {"doc_id": document_id},
    )
    return int(res.rowcount or 0)


def ensure_fts_schema_in_session(db: Session) -> None:
    """Ensure chunks_fts exists inside the current transaction without early commit."""
    db.execute(
        text(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS {FTS_TABLE_NAME} USING fts5("
            "chunk_id UNINDEXED, "
            "document_id UNINDEXED, "
            "text_content, "
            "chapter_title, "
            "section_title, "
            "document_name, "
            "tokenize = 'unicode61'"
            ")"
        )
    )


def sync_document_sparse_index(db: Session, document_id: str) -> int:
    """
    Idempotently synchronise the FTS5 index for a single document from SQLite.
    - Eligible documents ('ready'/'extracted', indexing_status != 'failed'):
      replaces all FTS5 rows for that document with its current document_chunks.
    - Ineligible/deleted/failed documents: ensures zero FTS5 rows remain.
    Caller controls transaction commit.
    """
    ensure_fts_schema_in_session(db)
    db.execute(
        text(f"DELETE FROM {FTS_TABLE_NAME} WHERE document_id = :doc_id"),
        {"doc_id": document_id},
    )

    doc_row = db.execute(
        text("SELECT id, filename, status, indexing_status FROM documents WHERE id = :doc_id"),
        {"doc_id": document_id},
    ).mappings().first()

    if (
        not doc_row
        or doc_row["status"] not in ELIGIBLE_DOC_STATUSES
        or doc_row["indexing_status"] == "failed"
    ):
        return 0

    chunk_rows = db.execute(
        text(
            "SELECT id, document_id, text_content, chapter_title, section_title, document_name "
            "FROM document_chunks WHERE document_id = :doc_id ORDER BY chunk_index ASC"
        ),
        {"doc_id": document_id},
    ).mappings().all()

    if not chunk_rows:
        return 0

    params = [
        {
            "chunk_id": r["id"],
            "document_id": r["document_id"],
            "text_content": r["text_content"] or "",
            "chapter_title": r["chapter_title"] or "",
            "section_title": r["section_title"] or "",
            "document_name": r["document_name"] or doc_row["filename"] or "",
        }
        for r in chunk_rows
    ]
    db.execute(
        text(
            f"INSERT INTO {FTS_TABLE_NAME} "
            "(chunk_id, document_id, text_content, chapter_title, section_title, document_name) "
            "VALUES (:chunk_id, :document_id, :text_content, :chapter_title, :section_title, :document_name)"
        ),
        params,
    )
    return len(params)


def backfill_sparse_index(engine: Engine) -> Dict[str, int]:
    """
    Idempotently backfill missing eligible documents into chunks_fts and purge
    orphaned/failed entries without rebuilding already-synced documents.
    """
    ensure_fts_schema(engine)
    stats = {"synced_documents": 0, "indexed_chunks": 0, "purged_orphans": 0}

    with engine.begin() as conn:
        # Remove orphaned/ineligible document entries in FTS5
        del_res = conn.execute(
            text(
                f"DELETE FROM {FTS_TABLE_NAME} WHERE document_id NOT IN ("
                "SELECT id FROM documents WHERE status IN ('ready', 'extracted') "
                "AND (indexing_status IS NULL OR indexing_status != 'failed')"
                ")"
            )
        )
        stats["purged_orphans"] = int(del_res.rowcount or 0)

        # Find eligible documents whose chunk count differs from FTS5 count
        doc_rows = conn.execute(
            text(
                "SELECT d.id, d.filename, "
                "(SELECT COUNT(*) FROM document_chunks c WHERE c.document_id = d.id) AS c_cnt, "
                f"(SELECT COUNT(*) FROM {FTS_TABLE_NAME} f WHERE f.document_id = d.id) AS f_cnt "
                "FROM documents d "
                "WHERE d.status IN ('ready', 'extracted') "
                "AND (d.indexing_status IS NULL OR d.indexing_status != 'failed')"
            )
        ).mappings().all()

        for d in doc_rows:
            if int(d["c_cnt"] or 0) == int(d["f_cnt"] or 0):
                continue
            doc_id = d["id"]
            conn.execute(
                text(f"DELETE FROM {FTS_TABLE_NAME} WHERE document_id = :doc_id"),
                {"doc_id": doc_id},
            )
            chunk_rows = conn.execute(
                text(
                    "SELECT id, document_id, text_content, chapter_title, section_title, document_name "
                    "FROM document_chunks WHERE document_id = :doc_id ORDER BY chunk_index ASC"
                ),
                {"doc_id": doc_id},
            ).mappings().all()
            if chunk_rows:
                conn.execute(
                    text(
                        f"INSERT INTO {FTS_TABLE_NAME} "
                        "(chunk_id, document_id, text_content, chapter_title, section_title, document_name) "
                        "VALUES (:chunk_id, :document_id, :text_content, :chapter_title, :section_title, :document_name)"
                    ),
                    [
                        {
                            "chunk_id": r["id"],
                            "document_id": r["document_id"],
                            "text_content": r["text_content"] or "",
                            "chapter_title": r["chapter_title"] or "",
                            "section_title": r["section_title"] or "",
                            "document_name": r["document_name"] or d["filename"] or "",
                        }
                        for r in chunk_rows
                    ],
                )
                stats["indexed_chunks"] += len(chunk_rows)
            stats["synced_documents"] += 1

    return stats


def get_sparse_index_count(db: Session, document_id: Optional[str] = None) -> int:
    """Return number of chunks currently stored in the FTS5 sparse index."""
    ensure_fts_schema_in_session(db)
    if document_id:
        val = db.execute(
            text(f"SELECT COUNT(*) FROM {FTS_TABLE_NAME} WHERE document_id = :doc_id"),
            {"doc_id": document_id},
        ).scalar()
    else:
        val = db.execute(text(f"SELECT COUNT(*) FROM {FTS_TABLE_NAME}")).scalar()
    return int(val or 0)


def _safe_json_list(raw: Optional[str]) -> List[Any]:
    if not raw:
        return []
    try:
        val = json.loads(raw)
        return val if isinstance(val, list) else []
    except Exception:
        return []


def search_sparse_chunks(
    query: str,
    top_k: int = 20,
    document_id: Optional[str] = None,
    db: Optional[Session] = None,
) -> List[Dict[str, Any]]:
    """
    Execute BM25 keyword search over eligible textbook chunks in SQLite FTS5.
    Returns ranked candidates with positive `sparse_score` (= -bm25()) and
    1-based `sparse_rank`.
    """
    fts_query = build_fts5_query(query)
    if not fts_query or top_k <= 0:
        return []

    own_db = False
    if db is None:
        from app.core.database import SessionLocal
        db = SessionLocal()
        own_db = True

    try:
        ensure_fts_schema_in_session(db)
        params: Dict[str, Any] = {"q": fts_query, "k": int(top_k)}
        doc_filter_sql = ""
        if document_id:
            doc_filter_sql = "AND f.document_id = :doc_id"
            params["doc_id"] = document_id

        # Join documents + document_chunks so stale/failed/deleted rows are never returned
        sql = text(
            f"SELECT "
            f"  f.chunk_id, f.document_id, "
            f"  bm25({FTS_TABLE_NAME}, 0.0, 0.0, 1.0, 0.4, 0.4, 0.2) AS raw_bm25, "
            f"  c.document_name, c.page_number, c.page_start, c.page_end, "
            f"  c.source_pages_json, c.printed_page_labels_json, "
            f"  c.chunk_index, c.text_content, c.char_count, c.word_count, "
            f"  c.token_count, c.chapter_title, c.section_title, "
            f"  c.content_type, c.chunking_strategy, c.chunking_version, "
            f"  d.display_title "
            f"FROM {FTS_TABLE_NAME} f "
            f"JOIN document_chunks c ON c.id = f.chunk_id "
            f"JOIN documents d ON d.id = f.document_id "
            f"WHERE {FTS_TABLE_NAME} MATCH :q "
            f"AND d.status IN ('ready', 'extracted') "
            f"AND (d.indexing_status IS NULL OR d.indexing_status != 'failed') "
            f"{doc_filter_sql} "
            f"ORDER BY raw_bm25 ASC, f.chunk_id ASC "
            f"LIMIT :k"
        )
        rows = db.execute(sql, params).mappings().all()

        results: List[Dict[str, Any]] = []
        for rank, r in enumerate(rows, start=1):
            raw_bm25 = float(r["raw_bm25"] or 0.0)
            positive_score = round(max(0.0, -raw_bm25), 6)
            page_num = int(r["page_number"] or 1)
            page_start = int(r["page_start"] or page_num)
            page_end = int(r["page_end"] or page_num)
            src_pages_raw = _safe_json_list(r["source_pages_json"])
            src_pages = sorted({int(p) for p in src_pages_raw if isinstance(p, (int, float))}) or [page_num]
            printed_labels = [str(lbl) for lbl in _safe_json_list(r["printed_page_labels_json"]) if lbl]
            text_body = r["text_content"] or ""

            results.append({
                "chunk_id": r["chunk_id"],
                "document_name": r["document_name"] or "Unknown Document",
                "document_title": r["display_title"] or None,
                "document_id": r["document_id"],
                "page_number": page_num,
                "page_start": page_start,
                "page_end": page_end,
                "source_pages": src_pages,
                "printed_page_labels": printed_labels,
                "chunk_index": int(r["chunk_index"] or 0),
                "text": text_body,
                "char_count": int(r["char_count"] or len(text_body)),
                "word_count": int(r["word_count"] or len(text_body.split())),
                "token_count": int(r["token_count"]) if r["token_count"] is not None else None,
                "chapter_title": r["chapter_title"] or None,
                "section_title": r["section_title"] or None,
                "content_type": r["content_type"] or None,
                "chunking_strategy": r["chunking_strategy"] or None,
                "chunking_version": r["chunking_version"] or None,
                "distance": 0.0,
                "similarity_score": 0.0,
                "relevance_percentage": "",
                "dense_rank": None,
                "dense_similarity": None,
                "sparse_rank": rank,
                "sparse_score": positive_score,
                "rrf_score": None,
                "retrieval_strategy": "sparse",
                "retrieval_sources": ["sparse"],
            })

        return results
    finally:
        if own_db:
            db.close()
