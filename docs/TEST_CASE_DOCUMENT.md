# StudyCraft AI — Consolidated Test Case Document

> **Traceability note:** No formal PRD file exists in this repository. Test cases below trace directly to the implemented Phase 1–9 engineering specifications and source code. Unexecuted manual or live-network cases are explicitly marked **`Not Run`** or **`Blocked`**. No tester names or results are fabricated.

---

## PART 1 — Summary

| Metric | Value |
| --- | --- |
| Total Consolidated Test Cases Documented (Part B) | **46** |
| High-Value Scenarios (Part A) | **12** |
| Automated Backend Suites Passing (Single Run) | **14 suites (`118 passed, 0 failed, 0 skipped, 3 warnings`, `184.56s`)** |
| Line / Branch / Combined Coverage | **`85.2%` line (`4,993/5,859`), `81.5%` branch (`1,621/1,990`), `82%` combined** |
| Comprehensive QA Script (`comprehensive_qa_suite.py`) | **`15/15 PASSED`** |
| Playwright Browser E2E (`studycraft.spec.js`) | **`2 passed (57.2s)`, `0` unexpected console errors offline** |
| Open Defects / Risks Logged (Part C) | **5** (1 High pending user key rotation, 1 Medium, 3 Low) |

---

## PART A — High-Value Scenarios (HVS)

| HVS ID | Scenario | Priority | Linked Cases | Current Status |
| --- | --- | --- | --- | --- |
| **HVS-01** | Fresh PDF upload → extraction → chunking → indexing → ready | P0 | TC-DOC-01, TC-CH-01 | Pass (Automated + E2E) |
| **HVS-02** | Content-based SHA-256 duplicate detection (same/renamed file, delete+reupload) | P0 | TC-DOC-02, TC-DOC-03 | Pass (Automated + E2E) |
| **HVS-03** | Invalid, empty, encrypted, oversized, and page/char-bomb PDF rejection without orphan records | P0 | TC-SEC-04, TC-DOC-04 | Pass (Automated + E2E) |
| **HVS-04** | Hybrid RRF vs Dense vs Sparse search with source page citations | P0 | TC-RET-01, TC-RET-02 | Pass (Automated + E2E) |
| **HVS-05** | Seven academic answer modes + versioned prompt grounding | P0 | TC-GEN-01 | Pass (Automated + Mocked E2E) |
| **HVS-06** | Advisory DeBERTa NLI citation verification (no auto-deletion; model failure → unavailable) | P1 | TC-VER-01, TC-REL-04 | Pass (Automated) |
| **HVS-07** | Raster + vector diagram extraction, spatial captioning, and consent-gated Gemini vision | P1 | TC-VIS-01, TC-VIS-02 | Pass (Automated + E2E) |
| **HVS-08** | Raw `/storage` exposure blocked (only `/storage/images` served) | P0 | TC-SEC-01 | Pass (Automated + E2E) |
| **HVS-09** | XSS / unsafe LLM Markdown & `javascript:` link containment with KaTeX `trust: false` | P0 | TC-SEC-07, TC-E2E-02 | Pass (Playwright E2E) |
| **HVS-10** | Prompt injection isolation & fabricated chunk-ID rejection | P0 | TC-SEC-06 | Pass (Automated) |
| **HVS-11** | Secret exclusion & SHA-256 tamper detection in backup/isolated restore | P1 | TC-REL-02, TC-REL-03 | Pass (Automated) |
| **HVS-12** | Single-process rate limiting (`429` + `Retry-After`) & question preservation on error | P1 | TC-SEC-05, TC-E2E-03 | Pass (Automated + E2E) |

---

## PART B — Consolidated Detailed Test Cases

| Case ID | Phase | Area | Test Objective | Type | Status | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| TC-DOC-01 | 1/2A | Upload | Upload valid synthetic PDF, persist DB/file/chunks/vectors | Automated + E2E | Pass | `test_phase1_stability.py`, `studycraft.spec.js` |
| TC-DOC-02 | 2A | Deduplication | Reject duplicate content (identical or renamed) with existing doc ID | Automated + E2E | Pass | `test_phase2a_document_management.py`, `studycraft.spec.js` |
| TC-DOC-03 | 2A | Deduplication | Allow re-upload after document deletion; allow different PDFs with same filename | Automated | Pass | `test_phase2a_document_management.py` |
| TC-DOC-04 | 1/2A | Validation | Reject non-PDF, 0-byte, and >50 MB uploads cleanly with zero orphan DB/file rows | Automated + E2E | Pass | `test_phase1_stability.py`, `studycraft.spec.js` |
| TC-DOC-05 | 2A | Lifecycle | Metadata extraction (title, author, subject, coverage %) + delete cleanup | Automated + E2E | Pass | `test_phase2a_document_management.py`, `studycraft.spec.js` |
| TC-TXT-01 | 2B | Text Cleaning | Preserve `raw_text` unaltered alongside `cleaned_text` | Automated | Pass | `test_phase2b_text_processing.py` |
| TC-TXT-02 | 2B | Structure | Detect chapters, sections, printed page labels, and header/footer noise | Automated | Pass | `test_phase2b_text_processing.py` |
| TC-CH-01 | 2C | Chunking | Structure-aware & token-aware chunking within MiniLM `256`-token limit | Automated | Pass | `test_phase2c_chunking.py` |
| TC-CH-02 | 2C | Indexing | Deterministic chunk IDs, cross-page traceability, staged re-indexing | Automated | Pass | `test_phase2c_chunking.py` |
| TC-RET-01 | 3A | Retrieval | Dense, BM25 FTS5 sparse, and Hybrid RRF search return grounded excerpts | Automated + E2E | Pass | `test_phase3a_hybrid_retrieval.py`, `studycraft.spec.js` |
| TC-RET-02 | 3A | Retrieval | Sparse index sync on upload, reprocess, and delete (no stale chunks) | Automated | Pass | `test_phase3a_hybrid_retrieval.py` |
| TC-RET-03 | 3B | Reranking | Optional cross-encoder reranking & insufficient-evidence rejection | Automated | Pass | `test_phase3b_reranking.py` |
| TC-RET-04 | 3C | Query/Context | Query normalization, acronym expansion, multi-query, dedup, MMR, token budget | Automated | Pass | `test_phase3c_context_optimization.py` |
| TC-GEN-01 | 4 | Notes Modes | All 7 answer modes selectable & formatted via versioned `prompt_service.py` | Automated + E2E | Pass | `test_phase4_notes_generation.py`, `studycraft.spec.js` |
| TC-GEN-02 | 4 | Gemini Errors | Missing key (`503`), timeout, auth, rate-limit, empty/malformed output handling | Automated | Pass | `test_phase4_notes_generation.py`, `test_phase9_reliability.py` |
| TC-VER-01 | 5 | Citations | Claim extraction & canonical source ID validation against budgeted context | Automated | Pass | `test_phase5_citation_verification.py` |
| TC-VER-02 | 5 | Math/PDF Nav | KaTeX inline/display rendering + PDF highlight endpoint | Automated + E2E | Pass | `test_phase5_citation_verification.py`, `studycraft.spec.js` |
| TC-VIS-01 | 6 | Figures | Raster + vector extraction, spatial captioning, isolated `textbook_figures` index | Automated + E2E | Pass | `test_phase6_visual_intelligence.py`, `studycraft.spec.js` |
| TC-VIS-02 | 6 | Consent | `Generate Explanation` disabled until explicit per-figure privacy checkbox checked | E2E | Pass | `studycraft.spec.js` (`06_lightbox_consent_gate.png`) |
| TC-EVAL-01 | 7 | Evaluation | Leak-free unified offline RAG benchmark & length-bucketed embedding parity | Automated | Pass | `test_phase7_evaluation.py` |
| TC-EVAL-02 | 7 | Human Eval | Real-textbook human grading of answer usefulness & factual correctness | Manual | **Not Run** | Pending human evaluator review |
| TC-E2E-01 | 8 | UX / Themes | Simple vs Advanced mode, sidebar collapse, 6 responsive viewports, Dark/Light | E2E | Pass | `studycraft.spec.js` (`01`–`08` screenshots) |
| TC-E2E-02 | 9 | Security UX | Mocked `<script>`, `onerror`, `javascript:` link rendered safely without execution | E2E | Pass | `studycraft.spec.js` (`{ executed: false, scriptTags: 0, jsLinks: 0 }`) |
| TC-E2E-03 | 9 | Error UX | Mocked `429` error displays banner & preserves student question | E2E | Pass | `studycraft.spec.js` |
| TC-E2E-04 | 9 | Offline UX | Backend unreachable shows connection error banner | E2E | Pass | `studycraft.spec.js` (test 2 passed) |
| TC-E2E-05 | 9.1 | Console Cleanliness | Zero unexpected browser console errors offline | E2E | **Pass** | Google Fonts removed; `2 passed (57.2s)`, `0` errors |
| TC-SEC-01 | 9 | Static Mount | `/storage/uploads/*` & `/storage/chromadb/*` return `404`; `/storage/images/*` allowed | Automated + E2E | Pass | `test_phase9_security.py` |
| TC-SEC-02 | 9 | Headers & CORS | Security headers present; wildcard CORS disallowed; explicit methods/headers | Automated | Pass | `test_phase9_security.py` |
| TC-SEC-03 | 9 | Path Traversal | `resolve_contained_path()` rejects `../`, absolute paths, null bytes | Automated | Pass | `test_phase9_security.py` |
| TC-SEC-04 | 9 | PDF Safety | Magic-byte validation, encrypted PDF rejection, `MAX_PDF_PAGES`/`MAX_EXTRACTED_CHARS` | Automated | Pass | `test_phase9_security.py` |
| TC-SEC-05 | 9 | Rate Limiting | `SlidingWindowRateLimiter` returns `429` + `Retry-After` on burst; respects disable flag | Automated | Pass | `test_phase9_security.py` |
| TC-SEC-06 | 9 | LLM Safety | Prompt injection delimited; fabricated chunk IDs flagged by validator | Automated | Pass | `test_phase9_security.py` |
| TC-SEC-07 | 9 | Secret Redaction | `redact_secrets()` masks `AIza...`, `AQ....`, and bearer tokens | Automated | Pass | `test_phase9_security.py` |
| TC-SEC-08 | 9 | Input Bounds | Oversized `query`, `topic`, `api_key`, `context_token_budget` return `422` | Automated | Pass | `test_phase9_security.py` |
| TC-SEC-09 | 9 | External Fetch | Wikimedia JSON read cap (`2 MB`) and hardcoded HTTPS endpoints | Automated | Pass | `test_phase9_security.py` |
| TC-SEC-10 | 9 | Safe Errors | Unexpected `500` returns generic detail without stack trace or raw topic | Automated | Pass | `test_phase9_security.py` |
| TC-SEC-11 | 9 | FTS5 Injection | Special FTS5 operator queries do not crash or execute arbitrary SQL | Automated | Pass | `test_phase9_security.py` |
| TC-SEC-12 | 9 | Secret Scan | Tracked repo files contain zero real API key patterns | Automated | Pass | Sanitized `.env.example:6` → `0` matches |
| TC-REL-01 | 9 | Readiness | `/api/health` reports `readiness: {database, storage, models_cached}` offline | Automated | Pass | `test_phase9_reliability.py` |
| TC-REL-02 | 9 | Backup | Online SQLite backup excludes `.env`/`.key`/`.pem` & writes SHA-256 manifest | Automated | Pass | `test_phase9_reliability.py` |
| TC-REL-03 | 9 | Restore | Tampered backup fails verification; intact backup restores to isolated target dir | Automated | Pass | `test_phase9_reliability.py` |
| TC-REL-04 | 9 | Graceful Degrade | Corrupt ONNX NLI model returns `unavailable` (never `unsupported`); concurrent health OK | Automated | Pass | `test_phase9_reliability.py` |
| TC-SEC-13 | 9.1 | Symlink Escape | `resolve_contained_path()` rejects symlink/junction escape outside root | Automated | Pass | `test_phase9_1_validation.py::test_01` |
| TC-SEC-14 | 9.1 | Image Isolation | `_resolve_secure_image_path()` blocks `uploads/*.pdf` & `chromadb/chroma.sqlite3` | Automated | Pass | `test_phase9_1_validation.py::test_02` |
| TC-SEC-15 | 9.1 | Backend Consent | `POST /api/images/{id}/explain` rejects `consent_external_transfer=false` (`400`) | Automated | Pass | `test_phase9_1_validation.py::test_03` |
| TC-SEC-16 | 9.1 | Model Pinning | `HF_PINNED_REVISIONS` maps all 3 active repos to 40-char immutable SHAs | Automated | Pass | `test_phase9_1_validation.py::test_04` |
| TC-REL-05 | 9.1 | Cross-Store Restore | Quiesced backup & restore preserves SQLite, FTS5, ChromaDB counts & search | Automated | Pass | `test_phase9_1_validation.py::test_06` |

*(Additional manual/external tests not run in Phase 9.1: live external Gemini smoke test (`Not Run` awaiting explicit key rotation confirmation & API authorization); real-textbook human grading (`Not Run`); multi-user penetration test (`Not Applicable / Blocked` — no auth exists).)*

---

## PART C — Defect & Issue Log

| ID | Severity | Area | Description | Status | Resolution / Owner Action |
| --- | --- | --- | --- | --- | --- |
| **DEF-01** | **High** | `.env.example:6` | Real-looking 53-char `AQ.` Gemini key found in uncommitted working tree of tracked `.env.example` (git `HEAD` was clean) | **Remediated (Rotation Pending)** | Replaced with placeholder in working tree; user must revoke/rotate key if active. |
| **DEF-02** | **High** | `backend/app/main.py` | `/storage` static mount exposed raw uploaded PDFs & `chroma.sqlite3` | **Fixed** | Restricted mount to `/storage/images` only (`test_phase9_security.py`). |
| **DEF-03** | **Medium** | `orjson 3.13.0` | Upstream advisories `PYSEC-2026-4403`–`4406` have no upstream fix yet | **Open (Monitoring)** | Documented in risk register; monitor PyPI for patched release. |
| **DEF-04** | **Medium** | `frontend/src/index.css` | Lightbox zoom label `100%` tight spacing (from Phase 8) | **Fixed** | Increased `min-width` & gap; verified in `06_lightbox_consent_gate.png`. |
| **DEF-05** | **Low** | `frontend/index.html` | Google Fonts stylesheet logged `ERR_NAME_NOT_RESOLVED` when completely offline | **Fixed (Phase 9.1)** | Removed external `<link>` tags; system font stack verified (`0` console errors in Playwright). |
| **DEF-06** | **Low** | Backend warnings | `asyncio.iscoroutinefunction` (ChromaDB), `fitz` deprecation (`test_phase9_1_validation.py`), `HTTP_413_REQUEST_ENTITY_TOO_LARGE` | **Open** | Non-blocking deprecation warnings; documented without suppression. |
