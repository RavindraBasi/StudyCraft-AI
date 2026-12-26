# StudyCraft AI — Phase 3A Report: BM25 Sparse Retrieval, Hybrid Search & Reciprocal Rank Fusion

**Date:** 2026-12-26  
**Scope:** Phase 3A only — SQLite FTS5 BM25 sparse retrieval, dense + sparse hybrid retrieval using Reciprocal Rank Fusion (RRF), sparse index lifecycle synchronization & idempotent backfill, graceful degradation on single-engine failure, search & notes API/UI integration, controlled 3-domain evaluation benchmark, and automated regression testing. No reranking, query expansion, HyDE, new embedding models, new Gemini prompts, OCR, quizzes, flashcards, auth, notes history, deployment, or UI redesign were implemented.

---

## 1. Baseline Verification & Existing Retrieval Analysis

### Baseline Status (Before Phase 3A Edits)
* Existing pytest suites (`test_phase1_stability.py`, `test_phase2a_document_management.py`, `test_phase2b_text_processing.py`, `test_phase2c_chunking.py`): **36/36 passed** prior to Phase 3A changes.
* SQLite FTS5 probe on the project runtime (`backend\venv\Scripts\python.exe`, Python `3.14.7`): **`sqlite_version 3.50.4`**, **`ENABLE_FTS5: True`** (`ENABLE_FTS3`, `ENABLE_FTS4`, `ENABLE_FTS5` compiled in).
* `comprehensive_qa_suite.py`: Reported `13/15` inside the sandbox when `backend/.env` is present because PowerShell `$env:GEMINI_API_KEY = ""` removes the variable instead of passing an empty string, causing the lazy `.env` loader to load the real key and attempt an external Gemini call without sandbox network access (Steps 8 & 9 returned HTTP `502`). All 13 local checks passed.
* Live Gemini verification (performed previously with user-supplied key stored only in gitignored `backend/.env`): `gemini-3.5-flash-lite` (primary) and `gemini-3.1-flash-lite` (fallback) succeeded (`POST /api/notes/generate` returned `200 OK`, `8/8` sections, `2,485` chars; `GET /api/images/web` returned `200 OK`, `3` results).
* Browser E2E click-through: Not run in this session.

### Existing Retrieval Limitations Identified
1. **Dense-only retrieval** (`Xenova/all-MiniLM-L6-v2` + ChromaDB cosine similarity) had no lexical BM25 counterpart for exact acronyms, RFC numbers, technical identifiers, or out-of-vocabulary terms.
2. **No zero-match lexical signal:** Cosine search always returned `top_k` nearest chunks even for completely unrelated queries.
3. **No fallback engine:** If ChromaDB was unavailable, search and notes generation had no secondary retrieval path.
4. **Limited diagnostics:** Search results exposed only a single `similarity_score` without distinguishing cosine similarity, BM25 score, or fusion rank scores.

---

## 2. BM25 Implementation Choice & Rationale

| Criterion | SQLite FTS5 (`bm25()`) — **Selected** | `rank_bm25` (in-memory) | Custom Python BM25 |
| --- | --- | --- | --- |
| Persistence | Native inside existing `sqlite.db` | None (rebuild/pickle required) | None (custom serialization) |
| Incremental updates | Row-level delete/insert per `document_id` | Full rebuild on update/delete | Manual inverted-index updates |
| Memory usage | Disk-backed by SQLite | Entire corpus in RAM | Entire corpus in RAM |
| Dependencies | Zero new packages (`ENABLE_FTS5=True` in SQLite `3.50.4`) | New package required | Zero new packages |
| Windows compatibility | Verified built into Python `3.14.7` SQLite | Pure Python | Pure Python |
| Document filtering | Native SQL `JOIN` against `documents` + `document_chunks` | Post-filter or per-doc index | Custom posting-list filter |

**Decision:** SQLite FTS5 virtual table `chunks_fts` with `tokenize = 'unicode61'` and native weighted BM25 ranking:

```sql
bm25(chunks_fts, 0.0, 0.0, 1.0, 0.4, 0.4, 0.2)
```

Weights: `chunk_id` (`0.0`), `document_id` (`0.0`), `text_content` (`1.0`), `chapter_title` (`0.4`), `section_title` (`0.4`), `document_name` (`0.2`). Because SQLite FTS5 returns negative scores (more negative = better match), `sparse_score` negates the raw value so higher positive values indicate stronger lexical match.

---

## 3. Architecture & Implemented Services

### Retrieval Modes
1. **Dense (`dense`):** Existing `Xenova/all-MiniLM-L6-v2` (384-dim, 256-token runtime limit, token-validated) + ChromaDB cosine similarity.
2. **Sparse (`sparse`):** [sparse_retrieval_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/sparse_retrieval_service.py) — `build_fts5_query()` safely quotes/escapes tokens, preserving Unicode, acronyms, numbers, and splitting hyphen/underscore technical tokens (`SHA-256`, `slow_start`) without emitting unquoted FTS5 operators (`*`, `NOT`, `:` etc.) or applying destructive stemming/stop-word stripping.
3. **Hybrid (`hybrid`):** [hybrid_retrieval_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/hybrid_retrieval_service.py) — executes dense (`DENSE_CANDIDATE_K=20`) and sparse (`SPARSE_CANDIDATE_K=20`) retrieval and combines ranked lists using standard **Reciprocal Rank Fusion (RRF)**:

   $$\text{RRF}(d) = \sum_{i \in \{\text{dense}, \text{sparse}\}} \frac{1}{k + \text{rank}_i(d)}$$

   * Default `k = 60` (`RRF_K`).
   * Deduplicates by deterministic `chunk_id`.
   * Preserves candidates appearing in only one list.
   * Deterministic tie-breaking: `(-rrf_score, best_single_rank, chunk_id)`.
   * Never adds raw BM25 scores to cosine similarity scores.

### Sparse Index Lifecycle & Consistency
* `ensure_fts_schema` / `ensure_fts_schema_in_session`: Idempotently creates `chunks_fts`.
* `sync_document_sparse_index`: Removes old rows for `document_id` and inserts current chunks. Wired into upload, re-extract, and re-chunk routes in [documents.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/api/documents.py).
* `delete_document_sparse_index`: Deletes rows for `document_id` during document deletion.
* `backfill_sparse_index(engine)`: Idempotently called during startup/migration in [migrations.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/core/migrations.py); backfills missing eligible documents and purges orphaned FTS5 rows without unnecessary dense re-embedding.
* `search_sparse_chunks`: Joins `chunks_fts` against `documents` and `document_chunks`, excluding failed, deleted, and stale chunks at query time.

### Configuration ([config.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/core/config.py))
| Variable | Default | Purpose |
| --- | --- | --- |
| `RETRIEVAL_STRATEGY` | `hybrid` | Default strategy (`dense`, `sparse`, or `hybrid`) |
| `DENSE_CANDIDATE_K` | `20` | Candidate pool size from ChromaDB |
| `SPARSE_CANDIDATE_K` | `20` | Candidate pool size from FTS5 BM25 |
| `RRF_K` | `60` | RRF smoothing constant |
| `RETRIEVAL_TOP_K` | `5` | Default final results returned |

### Failure Handling & Degradation
* If **dense** fails during `hybrid`: falls back to `sparse` with `actual_strategy="sparse"`, `degraded=True`, and a safe `degraded_reason`.
* If **sparse** fails during `hybrid`: falls back to `dense` with `actual_strategy="dense"`, `degraded=True`, and a safe `degraded_reason`.
* If **both** fail (or the requested single engine fails): raises `RetrievalServiceError(status_code=503)` with no fabricated results.
* Invalid `strategy` values are rejected with HTTP `422`.

---

## 4. API, Notes & Frontend Changes

* **Schemas ([schemas.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/models/schemas.py)):** Extended `SearchRequestSchema`, `SearchResponseSchema`, `SearchResultChunkSchema`, `GenerateNotesRequestSchema`, and `GenerateNotesResponseSchema` with optional `strategy` (`^(dense|sparse|hybrid)$`) and diagnostics (`dense_rank`, `dense_similarity`, `sparse_rank`, `sparse_score`, `rrf_score`, `retrieval_strategy`, `retrieval_sources`, `requested_strategy`, `actual_strategy`, `degraded`, `degraded_reason`, `rrf_k`, `search_duration_ms`). Existing fields remain backward compatible.
* **Search routes ([documents.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/api/documents.py)):** Both `POST` and `GET /api/documents/search` route through `retrieve_chunks(...)`.
* **Notes generation ([notes_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/notes_service.py), [notes.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/api/notes.py)):** Accepts optional `strategy`, calls `retrieve_chunks(...)`, preserves existing Gemini prompt format, 8 sections, source page citations, textbook images, and single-/multi-document scope.
* **Frontend ([api.js](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/services/api.js), [StudyPanel.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/components/StudyPanel.jsx), [SearchResultsView.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/components/SearchResultsView.jsx)):** Added strategy radio selector (`Hybrid Search`, `Semantic Search`, `Keyword Search`) with brief descriptions, degraded-mode warning banner, and clearly separated scores (`RRF`, `Cosine`, `BM25` — never displayed as confidence percentages).

---

## 5. Controlled 3-Domain Retrieval Evaluation

Reproducible harness: [evaluate_retrieval.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/evaluation/evaluate_retrieval.py)  
Saved output: [results_phase3a.json](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/evaluation/results_phase3a.json)

### Dataset & Methodology
* **Domains:** Computer Networks (`18`), Operating Systems (`18`), Machine Learning (`18`) → **54 distinct synthetic passages**.
* **Queries:** **30 answerable** (`14` dev / `16` test) across 9 categories + **6 no-answer** queries evaluated separately.
* **Latency controls:** ONNX MiniLM model pre-warmed before timing; index build separated from query latency; **3 repeated passes** (`n=90` samples per strategy) with reproducible seeded shuffled strategy order (`seed=42`); `dense_k=20`, `sparse_k=20`, `rrf_k=60`, `top_k=5`.

### Index Build & Storage Overhead
* Sparse FTS5 backfill (`3` docs, `54` chunks): **`8.53 ms`**
* Dense embedding + ChromaDB indexing (`54` chunks, warm model): **`1044.57 ms`**
* SQLite database size including FTS5 tables: **`126,976 bytes`** (`~124 KB`)

### Aggregate, Split & Latency Metrics
| Strategy | P@1 | P@3 | P@5 | R@1 | R@3 | R@5 | HR@1 | HR@3 | HR@5 | MRR | nDCG@5 | Test MRR | Test R@1 | Median Latency | P95 Latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Dense** | `1.0000` | `0.3778` | `0.2333` | `0.9167` | `0.9833` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.9950` | `1.0000` | `0.9062` | `22.64 ms` | `23.41 ms` |
| **Sparse (BM25)** | `0.9667` | `0.3667` | `0.2333` | `0.8833` | `0.9500` | `1.0000` | `0.9667` | `0.9667` | `1.0000` | `0.9750` | `0.9769` | `0.9531` | `0.8438` | `1.05 ms` | `1.28 ms` |
| **Hybrid (RRF k=60)** | `1.0000` | `0.3778` | `0.2333` | `0.9167` | `0.9833` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.9950` | `1.0000` | `0.9062` | `25.73 ms` | `26.88 ms` |

### Category Highlights (Where Strategies Differed)
| Category | Dense (MRR / nDCG@5) | Sparse (MRR / nDCG@5) | Hybrid (MRR / nDCG@5) |
| --- | --- | --- | --- |
| `comparison` | `1.0000` / `0.9252` | `1.0000` / `0.9386` | `1.0000` / `0.9252` |
| `semantic_paraphrase` | `1.0000` / `1.0000` | `0.8125` / `0.8577` | `1.0000` / `1.0000` |
| Other 7 categories (`acronym`, `algorithm`, `ambiguous`, `definition`, `exact_keyword`, `identifier`, `multi_concept`) | `1.0000` / `1.0000` | `1.0000` / `1.0000` | `1.0000` / `1.0000` |

### No-Answer Queries (`6` Out-of-Domain Queries)
| Strategy | Avg Results Returned | Zero-Result Queries | Avg Top Cosine | Avg Top BM25 |
| --- | --- | --- | --- | --- |
| **Dense** | `5.0` | `0 / 6` | `0.1529` | — |
| **Sparse (BM25)** | `0.0` | `6 / 6` | — | — |
| **Hybrid (RRF k=60)** | `5.0` | `0 / 6` | `0.1529` | — |

### Honest Interpretation & Benchmark Limitations
* **No claimed accuracy win for hybrid over dense on this fixture:** On the 54-passage synthetic corpus, Dense and Hybrid achieved identical aggregate and test-split retrieval metrics (`MRR = 1.0000`, `R@1 = 0.9167`, `nDCG@5 = 0.9950`). Both outperformed Sparse on `semantic_paraphrase` (`1.0000` vs `0.8125` MRR).
* **Observed operational trade-offs:** Sparse BM25 was **~21.5× faster** (`1.05 ms` vs `22.64 ms` median) and cleanly returned `0` results on all `6/6` out-of-domain queries. Hybrid adds **~3.1 ms** overhead over dense (`25.73 ms` vs `22.64 ms` median) while preserving both exact lexical matching and fallback resilience.
* **Limitations:** Small synthetic corpus (`54` clean 1-sentence passages); real textbooks with hundreds of noisy pages, OCR artefacts, and overlapping terminology are needed to meaningfully separate dense vs hybrid recall.

---

## 6. Test Coverage Matrix & Verification Results

### Combined Regression Suites (`43 passed, 232 warnings in 8.42s`)
* `test_phase1_stability.py`: **10/10 Passed**
* `test_phase2a_document_management.py`: **10/10 Passed**
* `test_phase2b_text_processing.py`: **8/8 Passed**
* `test_phase2c_chunking.py`: **8/8 Passed**
* `test_phase3a_hybrid_retrieval.py`: **7/7 Passed** *(notes step mock-tested)*

### Phase 3A 40-Scenario Coverage Matrix
| Scenarios | Test / Verification | Status |
| --- | --- | --- |
| 1, 2, 3, 4, 7, 15, 16, 17, 18, 19, 22, 23, 24, 31 | `test_phase3a_hybrid_retrieval.py::test_03_dense_sparse_hybrid_retrieval_isolation_and_lifecycle` | **Passed** |
| 5, 6 | `test_phase3a_hybrid_retrieval.py::test_02_fts5_query_escaping_acronyms_unicode_and_empty` | **Passed** |
| 8, 9, 10, 11, 12, 13, 14 | `test_phase3a_hybrid_retrieval.py::test_01_rrf_formula_dedup_single_list_unequal_and_deterministic` | **Passed** |
| 20, 21, 25, 26 | `test_phase3a_hybrid_retrieval.py::test_04_backfill_idempotent_failed_and_stale_excluded` | **Passed** |
| 28, 29, 30 | `test_phase3a_hybrid_retrieval.py::test_05_fallback_when_dense_or_sparse_fails_and_both_fail` | **Passed** |
| 34 | `test_phase3a_hybrid_retrieval.py::test_06_notes_generation_with_hybrid_strategy_mocked` | **Mock-tested (Passed)** |
| 36 | `test_phase3a_hybrid_retrieval.py::test_07_evaluation_metric_math_correctness` | **Passed** |
| 27, 32, 33, 35, 40 | `test_phase1_stability.py` + `test_phase2a_document_management.py` + `test_phase2b_text_processing.py` + `test_phase2c_chunking.py` | **Passed (36/36)** |
| 37, 38, 39 | Frontend `oxlint` (`0 errors, 29 warnings`) & `vite build` (`518ms`) | **Passed** |
| Browser E2E UI verification | Browser automation | **Not run** |
| Live Gemini hybrid notes test | External API | **Not run in Phase 3A** *(live Gemini verified in prior step with `gemini-3.5-flash-lite`)* |

---

## 7. Known Limitations & Recommended Next Steps (Phase 3B)

1. **Synthetic benchmark ceiling:** Expand evaluation to real multi-chapter, multi-hundred-page academic PDFs where lexical/dense divergence is stronger before tuning `RRF_K` or weights.
2. **No-answer threshold calibration:** Hybrid/dense still return `top_k=5` low-similarity chunks (`avg top cosine 0.1529`) on out-of-domain queries.
3. **Minor P3 warnings:** 29 `oxlint` warnings in frontend (including unused setters in `ExtractedTextViewer.jsx`), plus ChromaDB/Starlette deprecation warnings in pytest.
4. **PowerShell env quirk for `comprehensive_qa_suite.py`:** Setting `$env:GEMINI_API_KEY = ""` deletes the variable in PowerShell, triggering lazy `.env` loading. Use a dummy value or mock when running offline QA checks.
5. **Recommended Phase 3B candidates:** Cross-encoder / lightweight reranking over hybrid candidates, query rewriting/expansion for vague exam prompts, and empirical relevance-threshold gating for out-of-domain queries.
