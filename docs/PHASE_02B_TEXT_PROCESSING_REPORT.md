# StudyCraft AI — Phase 2B Report: Intelligent Text Extraction, Text Cleaning & Textbook Structure Detection

**Date:** 2026-12-26  
**Scope:** Phase 2B only — Raw vs processed text separation, conservative deterministic text cleaning, repeated header/footer detection, 4-tier chapter/section structure detection, physical vs printed PDF page-label traceability, Phase 2A historical-duplicate concurrency fix, additive SQLite migrations, RAG pipeline integration, and Raw Textbook viewer UI enhancements. No Phase 2C+ features (structure-aware chunking, semantic chunking, hybrid retrieval, BM25, reranking, new embeddings, new prompts, OCR, quizzes, flashcards, auth, notes history, deployment) were implemented.

---

## 1. Baseline & Phase 2A Follow-Up Findings

### Baseline Results
* `backend/tests/test_phase1_stability.py` + `backend/tests/test_phase2a_document_management.py`: **20/20 passed** in `21.21s`.
* `backend/comprehensive_qa_suite.py` (isolated): **15/15 passed** (`67.7%` TCP match, `0.07` unrelated score).
* `backend/.env` / `GEMINI_API_KEY`: **Absent** (live Gemini generation remains blocked/unverified).
* Browser E2E automation: **Not run** in this session.

### Phase 2A Historical-Duplicate Concurrency Gap (Fixed)
* **Issue found:** When a migrated legacy SQLite database contains historical duplicate `content_hash` rows, `migrations.py` correctly preserves user records without merging and defers creating `uq_documents_active_content_hash`. Without an additional guard, two concurrent uploads of a *new* identical PDF could both pass `_find_active_duplicate()` and insert duplicates.
* **Fix:** Added reference-counted per-hash in-process locks (`_acquire_hash_lock(content_hash)`) around the duplicate lookup and reservation `db.commit()` in `backend/app/api/documents.py`. Historical duplicates remain untouched while new concurrent uploads are serialised safely in-process. *(Cross-process enforcement across multiple OS workers still relies on the SQLite partial unique index once historical duplicates are resolved.)*
* **Verified by:** `test_concurrent_duplicates_blocked_even_without_unique_index` (outcomes strictly `['created', 'duplicate']`, total rows `3`: `h1`, `h2`, plus 1 new record).

---

## 2. Extraction Analysis & `pypdf` vs `PyMuPDF` Evaluation

Measured on a synthetic 2-page PDF with multi-column headers/bodies, tabular spacing, and indented Python code:

| Extractor | Duration | Multi-column handling | Table & code preservation |
| --- | --- | --- | --- |
| `pypdf` (existing primary) | `13.68 ms` | Merged column headers onto 1 line; bodies separated cleanly | Preserved table column gaps and code indentation |
| `PyMuPDF` (`pymupdf`) | `9.45 ms` | Separated both column headers and bodies cleanly | Preserved table column gaps and code indentation + provides font/style spans |

**Design decision:** Retained `pypdf` as the default extractor (`extraction_method="pypdf"`) to preserve backward compatibility, added a selective `pymupdf_fallback` **only** when `pypdf` fails or returns empty text on a page where PyMuPDF finds selectable text, and used PyMuPDF layout spans for Priority 3 heading detection.

---

## 3. Confirmed Issues Fixed During Phase 2B Implementation

1. **False-positive table classification on spaced prose** (`text_cleaning_service.py`): Initial single-gap rule prevented collapsing extra spaces in prose lines. Fixed to require `>= 2` 3-space gaps and exclude sentence-ending lines.
2. **Soft-hyphen newline after sentence-end punctuation** (`text_cleaning_service.py`): Tightened `\u00ad\n` merging to `([A-Za-z])\u00ad[ \t]*\n[ \t]*([a-z])` so adjacent sentences are never glued together.
3. **Standalone page numbers merged into copyright footers** (`text_cleaning_service.py`): Prevented `clean_page_text()` from joining standalone page numbers onto adjacent lines.
4. **Digit-normalised heading collision** (`text_cleaning_service.py`): Kept explicit `Chapter N` / `Unit N` / `Section N` / `Appendix X` headers verbatim during H/F signature matching so distinct chapter headings are never conflated as running headers.
5. **Word-boundary bug in `_CAPTION_RE`** (`text_cleaning_service.py`): `"Algorithms Textbook"` matched `algorithm` without `\b`, preventing running header detection. Added `\b` after caption keywords.
6. **Backward-compat column naming in `migrations.py`:** Preserved unqualified `documents` column names in `report["added_columns"]` (e.g., `"content_hash"`) while prefixing page columns (`"document_pages.cleaned_text"`).
7. **Reprocessing safety (`documents.py`):** Failed reprocessing (`POST /{doc_id}/extract`) now rolls back cleanly without destroying previous valid searchable content.

---

## 4. Architecture & Algorithms

### Raw vs Processed Text Separation
* `DocumentPage.text_content` continues storing **original unmodified raw extracted text** (100% backward compatible).
* `DocumentPage.cleaned_text` stores conservatively cleaned text used for chunking (with per-page raw-text fallback when cleaning removes `> 35%` of text on pages with `>= 50` chars).

### Conservative Text Cleaning ([text_cleaning_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/text_cleaning_service.py))
1. Control-character & zero-width/BOM stripping (preserving Unicode, Greek, math symbols, non-English scripts).
2. Conservative hyphenated line-break reconstruction (`conges-\ntion` → `congestion`) with compound prefix/suffix allowlists preserving `client-server`, `self-attention`, `real-time`, `end-to-end`.
3. Whitespace normalisation preserving code indentation, aligned table spacing, and list hierarchy.
4. Plain-prose-only sentence reconstruction (never merges headings, list items, captions, equations, code, table rows, or standalone page numbers).
5. Idempotency verified: `clean_page_text(clean_page_text(x)) == clean_page_text(x)`.

### Header/Footer Detection
* Runs only on documents with `>= 4` non-empty pages (`min_pages=4`).
* Scans only non-overlapping edge lines (`top`/`bottom`, shrinking safely to `1` on short 3–4 line pages).
* Detects global repeated lines (`>= max(3, ceil(0.5 * N))`), odd/even alternating headers (`>= max(2, ceil(0.6 * half_N))`), and standalone edge page numbers.
* Excludes figure/table/theorem captions, academic definitions, prose page references (`"See page 12"`), math expressions, and code lines.
* Logs every removed occurrence with `page_number`, `region`, `text`, and `reason`.
* Excessive-removal guardrail (`> 35%` reduction on pages with `>= 50` chars) preserves original text and emits a warning.

### 4-Tier Chapter & Section Detection ([document_structure_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/document_structure_service.py))
1. **Priority 1:** Embedded PDF bookmarks/outlines (`pypdf`), tolerating malformed/broken nodes.
2. **Priority 2:** Explicit headings (`Chapter 1`, `CHAPTER 2`, `Unit III`, `Appendix A`, `2.1 ...`, `2.1.1 ...`).
3. **Priority 3:** PyMuPDF layout-aware font-size (`>= 1.18×` median body size) & bold styling.
4. **Priority 4:** Conservative standalone pattern-based fallback.
* Rejects figure/table captions, bibliography entries (and content after `References`/`Bibliography`), and numbered full sentences.
* No LLM calls; unknown chapters/sections remain `null`.
* Confidence values (`high`, `medium`, `low`) are heuristic signal-strength labels, **not** measured classification accuracy.

### Physical vs Printed Page Label Traceability
* `page_number`: 1-based physical PDF page index (preserved for all existing API/citation compatibility).
* `printed_page_label`: extracted **only** when `/PageLabels` is explicitly present in the PDF root catalog (otherwise `null` — never invented).

---

## 5. Database Changes, Migration & Recovery

**Additive columns on `documents`:** `raw_char_count`, `cleaned_char_count`, `removed_hf_count`, `chapter_count`, `section_count`, `extraction_method`, `structure_detection_method`, `processing_version`, `processing_duration_ms`, `structure_json`, `cleaning_warnings_json`.

**Additive columns on `document_pages`:** `cleaned_text`, `cleaned_char_count`, `printed_page_label`, `extraction_method`, `processing_version`, `cleaning_warnings_json`, `chapter_title`, `section_title`.

**Compatibility & Migration ([migrations.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/core/migrations.py)):**
* Supports fresh installs, Phase 1 DBs, and Phase 2A DBs.
* Idempotent on repeated execution; preserves existing records without automatically reprocessing historical PDFs at startup.
* Legacy pages have `cleaned_text = NULL` until explicitly reprocessed via `POST /api/documents/{doc_id}/extract` (or the UI **Reprocess Textbook** button).

**Backup & Recovery Procedure:**
1. Stop the backend server.
2. Back up all 4 stores together: `backend/sqlite.db`, `backend/storage/uploads/`, `backend/storage/images/`, and `backend/storage/chromadb/`.
3. To roll back, restore those backed-up copies together before restarting the backend.

---

## 6. Updated API & Frontend Changes

### Backend API
* `POST /api/documents/upload`, `GET /api/documents`, `GET /api/documents/{doc_id}`, `POST /api/documents/{doc_id}/extract`: expose `raw_char_count`, `cleaned_char_count`, `text_reduction_pct`, `removed_hf_count`, `chapter_count`, `section_count`, `extraction_method`, `structure_detection_method`, `processing_version`, `processing_duration_ms`, `cleaning_warnings`, and `structure` (detail/extract).
* Page objects expose `raw_text`, `cleaned_text`, `raw_char_count`, `cleaned_char_count`, `printed_page_label`, `extraction_method`, `processing_version`, `cleaning_warnings`, `chapter_title`, and `section_title`.
* `POST /api/documents/{doc_id}/chunk`: uses `cleaned_text` when available, falling back to `text_content` (chunk size `500`, overlap `60`, embedding model, and retrieval algorithm unchanged).

### Frontend UI
* [ExtractedTextViewer.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/components/ExtractedTextViewer.jsx): Defaults to `pages` tab and **Original Text** view; adds **Original Text / Cleaned Text** toggle (disabled with guidance for legacy docs), extraction info strip, clickable **Detected Structure** navigation panel (scrolling directly to physical PDF page card with printed page label when available), chapter/section context pills, and per-page cleaning warnings.
* [DocumentList.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/components/DocumentList.jsx): Shows chapter/section counts and raw/cleaned char counts in the expandable details panel when available.
* [index.css](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/index.css): Added cohesive dark/light-compatible styles for `.p2b-*` components.

---

## 7. Test Coverage Matrix & Actual Results

| Scenario(s) | Test Function | Status |
| --- | --- | --- |
| 1, 2, 34, 35, 36, 37, 38, 39 | `test_api_pipeline_raw_cleaned_separation_recovery_and_search` | **Passed** |
| 3, 4, 5, 6, 7, 8, 9, 10, 11, 24, 25, 30 | `test_cleaning_rules_preservation_and_idempotency` | **Passed** |
| 12, 13, 14, 15, 16, 17 | `test_header_footer_detection_parity_and_safety` | **Passed** |
| 28, 29 | `test_excessive_cleaning_triggers_raw_text_fallback` | **Passed** |
| 18, 19, 20, 21, 22, 23, 27 | `test_structure_detection_bookmarks_headings_and_malformed_safety` | **Passed** |
| 26 | `test_multicolumn_extraction_preserves_all_column_content` | **Passed** |
| 31, 32, 33 + Phase 2A historical-dup concurrency | `test_concurrent_duplicates_blocked_even_without_unique_index` | **Passed** |
| Labelled precision/recall/retention & timing | `test_labelled_synthetic_quality_and_performance_eval` | **Passed** |
| Phase 1 (10) & Phase 2A (10) regressions | `test_phase1_stability.py` + `test_phase2a_document_management.py` | **Passed (20/20)** |
| Comprehensive QA suite | `comprehensive_qa_suite.py` (isolated temp env) | **Passed (15/15)** |
| 40 (Frontend lint & build) | `oxlint` & `vite build` | **Passed** (`0 errors, 28 warnings`; built in `460ms`) |
| Live Gemini generation | External API | **Blocked / Unverified** (no `GEMINI_API_KEY`) |
| Browser E2E click-through | Browser automation | **Not run** |

**Combined pytest result:** `28 passed, 122 warnings in 6.35s`.

---

## 8. Measured Quality & Performance (Synthetic Labelled Fixture)

* **Fixture:** `5,144`-byte 4-page synthetic OS textbook PDF containing 2 chapters (`Process Management`, `Memory Management`), 3 sections (`CPU Scheduling`, `Virtual Memory`, `Page Replacement`), 1 repeated running header (`Operating Systems Textbook`), 1 repeated footer (`© 2026 Academic Press`), 4 standalone printed page numbers (`1`–`4`), Python code (`def schedule(...)`), and an equation (`T_turnaround = T_completion - T_arrival`).
* **Timing:**
  * Raw extraction (`pypdf`): **`6.65 ms`**
  * Text cleaning + H/F removal: **`0.81 ms`**
  * Structure detection: **`0.48 ms`**
  * Total text-processing pipeline: **`7.95 ms`**
* **Counts & Quality Metrics:**
  * Raw chars: **`1,054`** → Cleaned chars: **`850`**
  * Heading detection: Precision **`1.00`**, Recall **`1.00`** (`2` chapters, `3` sections)
  * Header/footer removal: Precision **`1.00`**, Recall **`1.00`** (`12` removed, `0` incorrectly removed)
  * Expected academic content retention: **`100.0%`** (`6/6` snippets retained)
* **Phase 2A duplicate check benchmark (unchanged, `1,608`-byte PDF):** `first_upload_ms=65.5 ms`, `dup_same_ms=8.1 ms`, `dup_renamed_ms=7.4 ms`, `embed_calls=1`, `vectors=1`.

*(Small synthetic fixtures only — does not claim production-scale performance or retrieval accuracy improvement.)*

---

## 9. Before-and-After Extraction Examples

**Before (Raw text):**
```text
Introductory   prose   explaining  conges-
tion control across networks.
This sentence continues on
the next line safely.
Legitimate terms: client-
server, self-
attention, real-
time, end-
to-end.
```
**After (Cleaned text):**
```text
Introductory prose explaining congestion control across networks.
This sentence continues on the next line safely.
Legitimate terms: client-server, self-attention, real-time, end-to-end.
```

---

## 10. Known Limitations & Phase 2C Recommendations

1. **No OCR** for scanned/image-only pages (flagged safely as `empty`).
2. **Heuristic structure detection:** Non-standard textbooks without bookmarks, explicit headings, or clear font-size contrast may return `0` chapters/sections (by design — unknown stays unknown).
3. **In-process concurrency lock:** Protects single-process servers even when historical duplicates defer the SQLite unique index; multi-worker deployments require resolving historical duplicates so the unique index is active.
4. **Complex multi-column/table PDFs:** `pypdf` preserves content but can occasionally interleave column headers on the same line; full layout-aware extraction remains a future option.
5. **Unverified external checks:** Live Gemini generation (`GEMINI_API_KEY` absent) and automated browser E2E remain pending.

**Phase 2C recommendations:** Proceed to structure-aware chunking (leveraging Phase 2B's persisted `cleaned_text`, `chapter_title`, `section_title`, and `printed_page_label` metadata), plus run live Gemini + browser smoke tests once credentials are provided.
