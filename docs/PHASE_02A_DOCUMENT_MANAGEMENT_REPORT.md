# StudyCraft AI — Phase 2A Report: Reliable Document Management, Duplicate Detection & Metadata Extraction

**Date:** 2026-12-26  
**Scope:** Phase 2A only — Content-based duplicate detection, textbook metadata extraction, safe SQLite migration/backfill, lifecycle status tracking, extraction quality statistics, Textbook Library UI upgrades, and Phase 1 follow-up checks. No Phase 2B+ features (OCR, advanced cleaning, chapter detection, chunking redesign, hybrid search, BM25, reranking, new prompts, quizzes, auth, notes history, deployment) were implemented.

---

## 1. Baseline & Phase 1 Follow-Up Verification

### Baseline Tests
* `backend/tests/test_phase1_stability.py`: **10/10 passed** in `8.08s` (isolated temporary storage).
* `backend/.env` present: **No**. `GEMINI_API_KEY` set in process env: **No**.

### npm Security Audit Follow-Up
Initial `npm audit --json` reported **4 vulnerabilities** (`3 high`, `1 critical`), with `2 high` in production dependencies:

| Package | Severity | Direct / Transitive | Scope | Fix Applied |
| --- | --- | --- | --- | --- |
| `axios` | high | Direct (unused in source) | prod | `1.19.0` → `1.23.0` |
| `follow-redirects` | high | Transitive (via `axios`) | prod | `1.16.0` → `1.16.3` |
| `source-map-js` | high | Transitive (via `vite`/`postcss`) | dev | `1.2.1` → `1.3.0` |
| `vite` | critical | Direct | dev | `8.2.1` → `8.4.6` |

* Executed `npm audit fix` (**without `--force`**): `added 1 package, removed 1 package, changed 10 packages`.
* Post-fix `npm audit --omit=dev` and `npm audit`: **0 vulnerabilities**.
* Verified frontend `oxlint` (**0 errors, 28 warnings**) and `vite build` (**passed in 861ms** on Vite `8.4.6`).

### Live External Checks
* **Live Gemini generation / model-list API:** **Blocked** — no `GEMINI_API_KEY` configured in `backend/.env` or environment. No user textbooks sent externally.
* **Browser end-to-end automation:** **Not run** — browser subagent was not invoked in this session; backend HTTP, SQLite, ChromaDB, lint, and production build were verified directly.

---

## 2. Existing Implementation Analysis & Confirmed Issues Fixed

1. **No duplicate detection:** Uploading the same or renamed PDF created duplicate DB records, PDF files, extracted images, chunks, and ChromaDB vectors.
2. **No textbook metadata or quality summary:** `documents` lacked embedded PDF metadata (`title`, `author`, `subject`, `keywords`), `content_hash`, and persisted page/char/image/chunk/coverage stats.
3. **Coarse lifecycle status:** Documents were marked `extracted` even if ChromaDB indexing failed silently during upload.
4. **Placeholder PDF author leakage (caught by Phase 2A test `test_07`):** ReportLab-generated PDFs without an author store `/Author = 'anonymous'`. Added `anonymous` and `unspecified` to placeholder filtering in `metadata_service.py` so missing authors remain `null`.
5. **Cross-test env pollution (caught when running Phase 1 & Phase 2A suites together):** `test_phase1_stability.py::test_03` assumed `MAX_FILE_SIZE_MB=1` from import time; updated via `monkeypatch.setattr(documents_api, "MAX_FILE_SIZE_MB", 1)` so tests pass reliably in any order.
6. **Re-extraction order:** Previously cleared old DB page/image/chunk rows before parsing the PDF; now validates and parses the PDF first before replacing previous valid rows.

---

## 3. Architecture & New Functionality

### A. Content-Based Duplicate Detection (SHA-256)
* Streams uploaded bytes into a unique temporary staging file (`UPLOAD_DIR/.tmp_<uuid>.pdf`) while enforcing `MAX_FILE_SIZE_MB` and computing the **SHA-256 digest incrementally** (never loads entire PDF into memory solely to hash).
* Validates PDF structure (`validate_pdf_file`) **before** duplicate lookup or DB writes.
* Queries active rows (`uploading`, `validating`, `extracting`, `chunking`, `indexing`, `ready`, `extracted`, `empty`, `processing`) by `content_hash` **before** text extraction, image extraction, chunking, embedding generation, or ChromaDB indexing.
* Enforces concurrency safety via SQLite partial unique index `uq_documents_active_content_hash`:
  * Same PDF, same filename → returns `200 OK` with `is_duplicate: true`, `existing_document_id`, and message `"This textbook is already in your library. You can open the existing document."`
  * Same PDF, renamed → detected by SHA-256 digest; returns existing document.
  * Different PDFs, same filename → allowed independently; files stored by UUID (`<doc_id>.pdf`).
  * Simultaneous identical uploads → partial unique index rejects second writer with `IntegrityError`; loser rolls back, removes only its temp file, and returns winner (`200 OK`, `is_duplicate: true`) or `409 Conflict`.
  * Previous upload failed (`status = 'failed'`) → excluded from partial unique index, so recovery/re-upload succeeds cleanly.
  * Previously deleted PDF re-uploaded → allowed as a fresh upload.

### B. Textbook Metadata Extraction (`backend/app/services/metadata_service.py`)
* Pure `pypdf` + stdlib implementation (no Gemini calls).
* Extracts and sanitises `pdf_title`, `display_title` (cleaned filename fallback), `author`, `subject`, `keywords`.
* Treats PDF metadata as untrusted input: unwraps `IndirectObject`/bytes safely, strips control characters, normalises whitespace, filters placeholders (`untitled`, `unknown`, `anonymous`, `unspecified`, `n/a`, `none`, `null`), preserves Unicode, truncates oversized values (`title <= 300`, `author <= 250`, `subject <= 400`, `keywords <= 600`), and returns `null` for missing optional fields.

### C. Processing Lifecycle & Data Consistency
* Lifecycle states: `uploading`, `validating`, `extracting`, `chunking`, `indexing`, `ready`, `empty`, `failed` (legacy `extracted` / `processing` remain readable).
* `status` becomes `ready` **only** after ChromaDB `index_chunks()` succeeds (`indexing_status = 'indexed'`).
* On indexing failure, partial vectors are deleted via `delete_document_vectors()`, document is marked `status = 'failed'` and `indexing_status = 'failed'` with a clear user-facing message, and search/notes retrieval defensively excludes failed documents.
* Upload transfer uses honest stage copy (`Uploading & processing PDF...`) without fabricated progress percentages.

### D. Extraction Quality Statistics
Persisted on `documents` (and exposed in both list and detail responses without N+1 queries):
* `page_count` (total pages)
* `extracted_pages_count`
* `empty_pages_count`
* `total_chars`
* `avg_chars_per_page` (computed)
* `image_count`
* `chunk_count`
* `text_coverage_pct = round((extracted_pages_count / total_pages) * 100, 1)` (`0.0` when `total_pages == 0`)
* `extraction_warnings` (factual messages — never describes coverage as accuracy and never assumes every empty page is scanned)

### E. Textbook Library UI Upgrades
Preserved existing dark/light glassmorphic theme, palette, and typography:
* [PdfUploader.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/components/PdfUploader.jsx): Duplicate detection banner with **Open Existing Document** action, empty/partial-coverage warning banner, honest upload status text, keyboard-accessible drop zone.
* [DocumentList.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/components/DocumentList.jsx): Shows `display_title`, file size, page count, lifecycle status badge; expandable keyboard-accessible details panel (original filename, author/subject when available, upload date, text coverage, image count, chunk count, indexing status, warnings, **Retry Processing / Reprocess** button); inline two-step delete confirmation (`Delete` / `Cancel`).
* [StudyPanel.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/components/StudyPanel.jsx): Uses `display_title || filename` in scope selector.

---

## 4. Database Changes & Safe Migration

Additive columns added to `documents` (existing tables and relationships untouched):
`processing_stage`, `indexing_status`, `last_processed_at`, `content_hash`, `display_title`, `pdf_title`, `author`, `subject`, `keywords`, `total_chars`, `extracted_pages_count`, `empty_pages_count`, `image_count`, `chunk_count`, `text_coverage_pct`.

**Migration module:** [migrations.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/core/migrations.py)
* Runs idempotently at FastAPI startup and standalone via `python -m app.core.migrations` (prints JSON report).
* Never drops/recreates tables and never deletes/merges existing duplicate user records.
* Backfills stats from `document_pages`, `document_images`, and `document_chunks`, plus `content_hash` and PDF metadata from disk when present.
* Missing physical files are preserved in DB and listed in `missing_files` without fabricating metadata.
* Pre-existing duplicate `content_hash` groups are listed in `existing_duplicates`; when detected, creation of the unique index is deferred safely while the non-unique lookup index is still created.

**Rollback / Recovery:**
1. Back up `backend/sqlite.db` before running migrations in production.
2. Because all Phase 2A schema changes are additive nullable/defaulted columns and an index, Phase 1 code continues to operate against a migrated database; to fully revert, stop the backend and restore the pre-migration `sqlite.db` backup.

---

## 5. Updated API Contracts

| Endpoint | Change |
| --- | --- |
| `POST /api/documents/upload` | Returns `DocumentUploadResponseSchema` (superset of `DocumentDetailSchema` adding `is_duplicate`, `duplicate_message`, `existing_document_id`). Returns `200 OK` on duplicate, `201 Created` on new document (including recoverable `status='failed'` indexing state). |
| `GET /api/documents` | Lightweight single-query list (no `pages` payload, no N+1 queries) returning metadata, lifecycle status, indexing status, quality stats, and `extraction_warnings`. |
| `GET /api/documents/{doc_id}` | Extended `DocumentDetailSchema` with metadata, lifecycle, and quality stats alongside `pages` and `images`. |
| `POST /api/documents/{doc_id}/extract` | Validates before replacing old rows; refreshes metadata, hash, images, chunks, and vectors; recovers failed docs (or returns `409` if duplicate of an active doc). |
| `POST /api/documents/{doc_id}/chunk` | Updates `chunk_count`, `status`, `indexing_status`, and `last_processed_at`; clears stale vectors on indexing failure. |
| `POST` / `GET /api/documents/search` | Defensively filters results to eligible (`ready` / `extracted`, non-failed indexing) documents. |
| `POST /api/notes/generate` | Defensively filters retrieved chunks against eligible document states. |

---

## 6. Test Results

| Test Suite / Check | Execution Type | Status | Actual Result |
| --- | --- | --- | --- |
| `backend/tests/test_phase2a_document_management.py` (10 test functions covering scenarios 1–32) | Automated (`pytest`, isolated temp DB/storage) | **Passed (10/10)** | Valid upload & metadata, duplicate same/renamed skipping embeddings, same filename different content, concurrent duplicates, reopen + delete/re-upload, failed indexing recovery, missing/malformed/Unicode/long metadata, mixed & blank PDFs + zero-page safety, legacy migration + idempotency + missing files + existing duplicates, search isolation & lightweight list. |
| `backend/tests/test_phase1_stability.py` (10 tests) | Automated (`pytest`, isolated temp DB/storage) | **Passed (10/10)** | Combined run: `20 passed, 108 warnings in 13.26s`. |
| `backend/comprehensive_qa_suite.py` (15 steps) | Automated (isolated temp DB/storage) | **Passed (15/15)** | All 15 steps passed (`67.7%` TCP match, `0.07` unrelated score, clean delete). |
| Frontend `oxlint` | Static analysis | **Passed (0 errors, 28 warnings)** | 13 files checked. |
| Frontend `vite build` | Build | **Passed** | Built `dist/` in `861ms` (`vite v8.4.6`). |
| Frontend `npm audit` (prod & all) | Security audit | **Passed (0 vulnerabilities)** | Fixed 4 advisories via `npm audit fix` (no `--force`). |
| Live Gemini generation | External API | **Blocked / Unverified** | No `GEMINI_API_KEY` configured. |
| Live browser E2E automation | Browser | **Not run** | Browser subagent not invoked in this session. |

---

## 7. Measured Performance (Synthetic Fixtures)

* **Environment:** Windows, Python `3.14.7`, local SQLite + ChromaDB + cached ONNX `Xenova/all-MiniLM-L6-v2` (CPU).
* **Duplicate detection test (`test_02`, fixture size `1,608` bytes, 1 page):**
  * First upload (extract + embed + index): **`114.5 ms`**
  * Duplicate upload (same filename): **`13.2 ms`**
  * Duplicate upload (renamed filename): **`13.2 ms`**
  * Embedding calls after 3 uploads (1 fresh + 2 duplicates): **`1`**
  * ChromaDB vector count before/after duplicates: **`1` / `1`**
  * Stored PDF files before/after duplicates: **`1` / `1`**
* **Metadata & hashing micro-probe (fixture size `3,381` bytes, 5 pages):**
  * Incremental SHA-256 hash: **`1.52 ms`**
  * `pypdf` metadata extraction & sanitisation: **`25.25 ms`**

*(These measurements reflect small synthetic fixtures and local SSD/CPU execution only — not production-scale textbook benchmarks.)*

---

## 8. Remaining Limitations & Phase 2B Recommendations

1. **Live Gemini generation & web diagram retrieval** remain unverified without `GEMINI_API_KEY` and outbound network checks.
2. **Browser E2E click-through** not yet executed via automation.
3. **No background queue:** Uploads remain synchronous (appropriate for single-user local usage).
4. **Cross-store atomicity:** SQLite, local filesystem, and ChromaDB do not share distributed transactions; consistency is enforced via staging files, partial unique index, and compensating cleanup.
5. **Minor remaining P3 warnings:** 28 `oxlint` warnings, ChromaDB `EmbeddingFunction.name()` deprecation warnings, and Starlette `HTTP_413_REQUEST_ENTITY_TOO_LARGE` deprecation warning. (Pydantic v2 `ConfigDict` warnings were eliminated in Phase 2A.)

**Phase 2B recommendations:** Complete a live browser + Gemini smoke test once `GEMINI_API_KEY` is configured, then proceed with Phase 2B (text cleaning, header/footer removal, chapter detection, and chunking refinements).
