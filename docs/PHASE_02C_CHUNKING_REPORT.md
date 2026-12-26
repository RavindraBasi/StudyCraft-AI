# StudyCraft AI — Phase 2C Report: Structure-Aware Chunking, Token-Aware Segmentation & Reliable Indexing

**Date:** 2026-12-26  
**Scope:** Phase 2C only — Structure-aware and token-aware chunking using the real `Xenova/all-MiniLM-L6-v2` tokenizer, special-token accounting, bounded within-section overlap, deterministic chunk IDs, lightweight academic content classification, cross-page traceability, staged safe re-indexing, additive SQLite migrations, Chunk Inspector UI upgrades, and reproducible baseline-vs-new evaluation. No BM25, hybrid retrieval, reranking, query expansion, new embedding models, LLM-based chunking, new prompts, OCR, quizzes, flashcards, auth, notes history, or deployment were implemented.

---

## 1. Baseline Verification & Empirical Model Inspection

### Baseline Test Results
* `pytest` (`test_phase1_stability.py` + `test_phase2a_document_management.py` + `test_phase2b_text_processing.py`): **28/28 passed** in `6.23s`.
* `comprehensive_qa_suite.py` (isolated temp DB/storage): **15/15 passed**.
* Working tree: clean.
* `GEMINI_API_KEY`: not configured (live Gemini generation remains blocked/unverified).
* Browser E2E automation: not run in this session.

### Verified Embedding Model Limits (`Xenova/all-MiniLM-L6-v2`)
Inspected directly from the cached `tokenizer.json` and ONNX runtime session:
* **ONNX positional embedding hard limit:** **`512` tokens** (`seq_len=512` → `(1, 512, 384)` OK; `seq_len=513` → `ONNXRuntimeError` broadcast failure `512 by 513`).
* **Output embedding dimension:** **`384`** (`float32`).
* **`tokenizer.json` default truncation:** **`128` tokens** (`Fixed: 128`), overridden at runtime in `vector_service.py` to **`256` tokens**.
* **Special tokens:** **`2`** (`[CLS]=101`, `[SEP]=102`), verified empirically (`""` → `2` tokens, `"hello"` → `3` tokens).

---

## 2. Existing Chunking Limitations Identified

1. **Character-only sizing (`500 chars / 60 overlap`)** had no token-budget awareness; dense code, math, Unicode, or long identifiers could exceed `256` tokens and be **silently truncated** during embedding.
2. **Page-isolated splitting** could not group multi-page continuations within the same section.
3. **No structure-boundary awareness:** Chunks did not record `chapter_title`, `section_title`, `content_type`, `page_start`/`page_end`, `source_pages`, `printed_page_labels`, `token_count`, `chunking_strategy`, or `chunking_version`.
4. **Non-content-hashed chunk IDs** (`<doc[:8]>_p<page>_c<idx>`) could not distinguish changed chunking configurations or content versions.
5. **Non-staged re-indexing:** Old ChromaDB vectors were deleted before replacement indexing completed, risking loss of searchable content on mid-flight failures.

---

## 3. Architecture & Implemented Configuration

### Defaults (Grounded in Verified Model Window)
| Setting | Env Variable | Default | Rationale |
| --- | --- | --- | --- |
| Runtime embedding window | `EMBEDDING_MAX_SEQ_LENGTH` | `256` | Matches MiniLM-L6-v2 runtime window (`<= 512` hard ONNX limit) |
| Strategy | `CHUNKING_STRATEGY` | `structure_token_aware` | Legacy `char_sentence` preserved for compat & eval |
| Target tokens | `CHUNKING_TARGET_TOKENS` | `180` | Leaves natural boundary headroom inside `256` |
| Max tokens | `CHUNKING_MAX_TOKENS` | `240` | Hard cap strictly `< 256` including `[CLS]` + `[SEP]` |
| Min preferred tokens | `CHUNKING_MIN_TOKENS` | `24` | Merges tiny orphan fragments inside the same section |
| Overlap tokens | `CHUNKING_OVERLAP_TOKENS` | `28` | Complete-atom within-section overlap only |
| Version | `CHUNKING_VERSION` | `phase2c-v1` | Recorded on chunks, vectors, and document summary |

### Key Capabilities
* **Segmentation hierarchy ([chunking_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/chunking_service.py)):** Chapter → Section → Subsection → Paragraph/atomic block (code, table, list, caption, equation, prose) → Sentence → exact MiniLM tokenizer fallback (`_split_by_token_budget`, binary-search split for single oversized identifiers). Zero empty chunks, guaranteed forward progress, no infinite loops.
* **No cross-chapter / cross-section merging or overlap:** Consecutive pages merge only when sharing identical non-null `(chapter_title, section_title)`; documents without detected headings remain strictly page-local with `chapter_title=None`, `section_title=None`.
* **Token validation ([vector_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/vector_service.py)):** `validate_texts_for_embedding()` checks every chunk against `EMBEDDING_MAX_SEQ_LENGTH` (including special tokens) before embedding — no silent truncation.
* **Deterministic chunk IDs:** `f"{doc_id[:8]}_p{page_start}_c{idx}_{sha256[:10]}"` over doc ID, version, strategy, config tag, index, page range, and text.
* **Lightweight deterministic content classification:** `definition`, `example`, `algorithm`, `code`, `equation`, `list`, `table`, `figure_caption`, `explanation`, `general`, `mixed` (no LLM calls; never discards content).
* **Staged safe re-indexing (`replace_document_vectors`):** Validates new chunks → records existing vector IDs → upserts new chunks first → verifies every new ID exists in ChromaDB → deletes stale old IDs **only** after verification. On error, removes only newly inserted partial IDs and preserves previously searchable vectors and DB rows.

---

## 4. Database, Vector Metadata & Migration

* **Additive columns on `documents`:** `chunking_strategy`, `chunking_version`, `avg_chunk_tokens`, `min_chunk_tokens`, `max_chunk_tokens`, `vector_count`.
* **Additive columns on `document_chunks`:** `page_start`, `page_end`, `source_pages_json`, `printed_page_labels_json`, `token_count`, `overlap_tokens`, `chapter_title`, `section_title`, `content_type`, `chunking_strategy`, `chunking_version`.
* **ChromaDB flat scalar metadata:** `chunk_id`, `document_id`, `document_name`, `document_title`, `page_number`, `page_start`, `page_end`, `source_pages` (CSV), `printed_page_labels` (CSV), `chunk_index`, `char_count`, `word_count`, `token_count`, `overlap_tokens`, `chapter_title`, `section_title`, `content_type`, `chunking_strategy`, `chunking_version`.
* **Migration ([migrations.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/core/migrations.py)):** Supports fresh, Phase 1, Phase 2A, and Phase 2B SQLite DBs idempotently; backfills `page_start = page_end = page_number` for historical chunks; does **not** automatically re-index historical documents on startup.
* **Backup/recovery:** Stop backend, back up `backend/sqlite.db`, `backend/storage/uploads/`, `backend/storage/images/`, and `backend/storage/chromadb/` together; restore together to roll back.

---

## 5. API & Frontend Changes

* **`GET` / `POST /api/documents/{doc_id}/chunks`:** Response adds `chunking_strategy`, `chunking_version`, `avg_chunk_tokens`, `min_chunk_tokens`, `max_chunk_tokens`, `vector_count`, plus per-chunk `page_start`, `page_end`, `source_pages`, `printed_page_labels`, `token_count`, `overlap_tokens`, `chapter_title`, `section_title`, `content_type`, `chunking_strategy`, `chunking_version`. `POST /chunk` supports optional `strategy`, `target_tokens`, `max_tokens`, and `overlap_tokens` query params.
* **Cross-page citations:** `notes_service.py` and `_gather_images_for_results()` now expand `source_pages` so multi-page chunks cite every contributing page and surface diagrams from all contributing pages.
* **Frontend ([ExtractedTextViewer.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/components/ExtractedTextViewer.jsx), [SearchResultsView.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/components/SearchResultsView.jsx)):** Chunk Inspector displays total chunks, avg/min/max tokens, strategy, version, vector count, legacy upgrade notice, per-chunk token/char counts, chapter/section tags, content type badge, and page range (`Pages X–Y` + printed labels when available).

---

## 6. Test Coverage & Actual Results

| Scenario(s) | Test Function / Check | Status |
| --- | --- | --- |
| 15, 16, 17 | `test_phase2c_chunking.py::test_01_model_token_limit_and_special_token_accounting` | **Passed** |
| 2, 3, 4, 18, 19 | `test_phase2c_chunking.py::test_02_structure_boundaries_no_cross_chapter_or_cross_section_overlap` | **Passed** |
| 28, 29 | `test_phase2c_chunking.py::test_03_cross_page_chunk_within_same_section_preserves_all_pages` | **Passed** |
| 1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 20, 21, 22 | `test_phase2c_chunking.py::test_04_code_math_lists_captions_tables_unicode_and_oversized_splitting` | **Passed** |
| 23, 24, 25 | `test_phase2c_chunking.py::test_05_missing_headings_and_deterministic_chunk_ids` | **Passed** |
| 26, 27, 33, 34, 35, 36, 37 | `test_phase2c_chunking.py::test_06_api_upload_staged_reindex_failure_recovery_and_notes_compat` | **Passed** *(notes step mock-tested)* |
| 27, 33 | `test_phase2c_chunking.py::test_07_staged_replace_vectors_cleans_partial_on_error_and_removes_stale` | **Passed** |
| 30, 31, 32 | `test_phase2c_chunking.py::test_08_legacy_phase1_phase2a_phase2b_migration_idempotent` | **Passed** |
| 40 | `test_phase1_stability.py` (10) + `test_phase2a_document_management.py` (10) + `test_phase2b_text_processing.py` (8) | **Passed (28/28)** |
| Combined pytest | All 4 suites | **Passed (`36 passed in 7.19s`)** |
| Comprehensive QA suite | `comprehensive_qa_suite.py` (isolated temp env) | **Passed (`15/15`)** |
| 38, 39 | Frontend `oxlint` & `vite build` | **Passed** (`0 errors, 29 warnings`; built in `488ms`) |
| Live Gemini generation | External API | **Blocked / Unverified** (no `GEMINI_API_KEY`) |
| Browser E2E click-through | Browser automation | **Not run** |

---

## 7. Baseline vs New Chunking Evaluation

Reproducible harness: [evaluate_chunking.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/evaluation/evaluate_chunking.py)  
Saved JSON output: [results_phase2c.json](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/evaluation/results_phase2c.json)

Dataset: 8 synthetic textbook pages (3 chapters, 6 sections, 1 unheaded appendix page, definitions, Python code, list, algorithm, equations, Unicode) and 8 labelled queries evaluated at page level (`top_k=3`).

| Metric | Baseline (`char_sentence`) | New (`structure_token_aware`) |
| --- | --- | --- |
| Total chunks | `8` | `8` |
| Avg / Min / Max tokens | `76.5` / `38` / `122` | `76.5` / `38` / `138` |
| Token-budget violations (`>256`) | `0` | `0` |
| Empty chunks | `0` | `0` |
| Cross-chapter / cross-section violations | `0` / `0` | `0` / `0` |
| Duplicate overlap tokens / % | `0` / `0.0%` | `0` / `0.0%` |
| Definitions preserved | `4/4` | `4/4` |
| Source page traceability | `100.0%` | `100.0%` |
| Chunking time (`ms`)* | `76.01` | `1.80` |
| Embedding + indexing time (`ms`)* | `486.78` | `150.22` |
| Recall@1 / Recall@3 / MRR | `1.00` / `1.00` / `1.00` | `1.00` / `1.00` / `1.00` |

*\*Timing note: `char_sentence` ran first in the process, so its chunking (`76.01 ms`) and indexing (`486.78 ms`) timings include one-time cold loading of the tokenizer and ONNX Runtime session. On this small 8-page fixture both strategies tied on Recall@1, Recall@3, and MRR (`1.00`). No retrieval-accuracy improvement is claimed from this small synthetic dataset; the verified functional advantages of `structure_token_aware` are hard token-budget validation (preventing silent truncation on dense inputs), strict chapter/section boundary enforcement, cross-page source traceability, deterministic content-hashed IDs, content-type metadata, and staged safe re-indexing.*

---

## 8. Remaining Limitations & Phase 3 Recommendations

1. **Evaluation scale:** Synthetic 8-page dataset achieved `1.00` ceiling metrics for both strategies; larger multi-chapter real textbooks are needed to meaningfully differentiate retrieval quality (Recall@K/MRR).
2. **No BM25 / hybrid search / reranking yet** (reserved for Phase 3).
3. **Minor frontend cleanup:** 2 unused state setters (`setTargetChunkSize`, `setChunkOverlap`) remain in `ExtractedTextViewer.jsx` (`29` total `oxlint` warnings, `0` errors).
4. **Live Gemini & browser E2E checks** remain unverified without `GEMINI_API_KEY` and browser automation.
5. **Phase 3 recommendations:** Implement hybrid retrieval (dense ChromaDB + BM25 lexical fusion) using Phase 2C's clean structure/content metadata and build a larger real-textbook evaluation set to measure actual retrieval gains objectively.
