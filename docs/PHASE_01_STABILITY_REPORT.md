# StudyCraft AI — Phase 1 Stability Report

**Date:** 2026-12-26  
**Scope:** Phase 1 only — Codebase Audit, Bug Fixes, Environment Setup, and Application Stability. No new product features were added, no UI redesign was performed, and no database schemas were changed.

---

## 1. Original Project Condition

* **Git state:** Branch `main`, 2 commits (`7754af4`, `ecfb2f1`, both `"Initial commit"`), clean working tree.
* **Local setup:** Fresh checkout with no `backend/venv`, no `backend/.env`, no `backend/sqlite.db`, no `backend/storage/`, and no `frontend/node_modules`.
* **Runtime environment:** Windows, Python `3.14.7` (`C:\Users\basir\AppData\Local\Python\bin\python.exe`), Node.js `v26.7.0`, `npm` `11.19.0` (note: PowerShell script execution policy restricts `npm.ps1`, so `npm.cmd` is used).
* **Documentation:** Root `README.md` contained only `# StudyCraft-AI`.

---

## 2. Confirmed Issues

### P0 — Application-Breaking
| ID | File | Function / Area | Root Cause | User Impact | Resolution |
| --- | --- | --- | --- | --- | --- |
| P0-1 | `backend/app/api/documents.py` | `search_textbook_chunks_get` | Used `Optional[str] = None` without importing `Optional` from `typing`. | Backend crashed on import with `NameError: name 'Optional' is not defined`. | Added `Optional` (and `Query`, `Dict`, `Set`) imports. |
| P0-2 | `backend/requirements.txt` | Dependency manifest | Missing directly imported runtime packages (`pymupdf`, `Pillow`, `numpy`, `onnxruntime`, `tokenizers`, `huggingface_hub`). | Fresh install could fail on PDF image extraction or local embeddings. | Added all required runtime packages to `backend/requirements.txt`; separated test/dev packages into `backend/requirements-dev.txt`. |
| P0-3 | `backend/app/services/vector_service.py` | `FastMiniLMEmbeddingFunction.__init__` | Installed `tokenizers 1.0.1` removed `Tokenizer.enable_truncation()` and requires `Tokenizer.truncation = Truncation(...)` + `tokenizer.compile()` to expose `encode_batch()`. | Embedding initialization threw `AttributeError`, breaking vector indexing and semantic search on fresh installs. | Added runtime compatibility branch supporting both `tokenizers < 1.0` and `tokenizers >= 1.0`. |

### P1 — Major Functional, Configuration & Security
| ID | File | Function / Area | Root Cause | User Impact | Resolution |
| --- | --- | --- | --- | --- | --- |
| P1-1 | `backend/app/services/notes_service.py` | `generate_exam_notes`, `parse_markdown_sections` | Hardcoded deprecated fallback models (`gemini-3.5-flash`, `gemini-3.7-flash`); conflated permanent credential/config errors with transient errors; no empty/unexpected response guard; regex `##` matched `###` subsections prematurely; cross-document image attachment omitted when `document_id` was `None`. | Unnecessary retries, vague errors, truncated markdown sections, missing diagrams on multi-doc queries. | Made fallback models configurable (`GEMINI_FALLBACK_MODELS`, default `gemini-3.8-flash` after `gemini-flash-latest` per Google AI docs), added error classification with HTTP status hints & bounded retries, added `_extract_response_text()`, fixed regex with `^##(?!#)`, and attached images across matched `(document_id, page_number)`. |
| P1-2 | `backend/app/api/documents.py` | `upload_pdf`, `extract_document_text_endpoint`, `chunk_document_endpoint` | Orphaned `Document` rows left in DB when validation or 50 MB limit failed; re-extraction did not remove old image files or refresh chunks/vectors; re-chunking could leave stale ChromaDB vectors; raw exception strings returned in HTTP 500; unvalidated `file.filename`. | Polluted library, duplicate/stale files and vectors, potential exposure of internal errors. | Added safe filename extraction, orphan cleanup on rejected/failed uploads, DB rollbacks, full disk/DB/vector cleanup on re-extract and re-chunk, parameter validation via `Query`, and safe user-facing errors with server-side logging. |
| P1-3 | `backend/app/main.py` & `backend/app/core/config.py` | CORS & config | `allow_origins` included `"*"` alongside `allow_credentials=True`; storage, DB, upload size, and CORS origins were hardcoded. | Unsafe CORS config; cannot configure isolated storage/DB/origins via env. | Wired `CORS_ORIGINS` (disallowing `*`), `HOST`, `PORT`, `MAX_FILE_SIZE_MB`, `DATABASE_URL`, `STORAGE_DIR`, `UPLOAD_DIR`, `CHROMA_DIR`, `IMAGES_DIR`, `GEMINI_MODEL`, `GEMINI_FALLBACK_MODELS`, `GEMINI_TIMEOUT_SECONDS`, `GEMINI_MAX_RETRIES`. Added `/api/health`. |
| P1-4 | `frontend/src/services/api.js` + 6 components | Backend URL configuration | `http://localhost:8000` hardcoded across `api.js`, `App.jsx`, `PdfUploader.jsx`, `DiagramsGalleryView.jsx`, `ExamNotesView.jsx`, `SearchResultsView.jsx`, `ImageLightboxModal.jsx`. | Changing backend host/port required editing 7 source files. | Centralized `BACKEND_ORIGIN`, `API_BASE_URL`, `resolveAssetUrl()`, `checkBackendHealth()`, and response parsing via `VITE_API_BASE_URL` in `api.js`. |
| P1-5 | `frontend/src/components/DiagramsGalleryView.jsx` | Web diagram search | `webSearchError` state was set on failure but never rendered in JSX. | Failed diagram searches appeared silently empty to users. | Rendered `webSearchError` inside an error banner. |

### P2 — Reliability & Maintainability
| ID | File | Area | Root Cause | Resolution |
| --- | --- | --- | --- | --- |
| P2-1 | `backend/app/services/image_service.py` | Image conversion & storage path | Converted CMYK/P/RGBA images with Pillow but wrote original unmodified `image_bytes` to disk; assumed `IMAGES_DIR.parent == STORAGE_DIR`. | Re-encodes converted JPEG images to RGB bytes; computes paths relative to `STORAGE_DIR`; uses `logging`. |
| P2-2 | `backend/app/api/images.py` | Image streaming | Did not guard against path traversal; emitted `image/jpg` instead of `image/jpeg`. | Added `relative_to(STORAGE_DIR.resolve())` check, proper MIME mapping, and safe server-side logging. |
| P2-3 | `backend/app/api/notes.py` | Error handling | Returned raw unexpected exception text in HTTP 500; ignored status code hints. | Propagates `GeminiServiceError.status_code`; hides internal details on unexpected errors. |
| P2-4 | `backend/app/services/vector_service.py` | Offline startup & delete logging | `HF_HUB_DISABLE_SYMLINKS_WARNING` set after importing `huggingface_hub`; always triggered HF network check; silent `except: pass` on delete. | Set env var before import; try `local_files_only=True` first; log delete failures. |
| P2-5 | `frontend/src/App.jsx` & image views | Error & broken-image handling | `handleDeleteDoc` swallowed errors silently; broken image loads showed browser broken icon. | Added dismissible `actionError` banner on delete failure; added `onError` handling across diagram views and lightbox fallback UI. |
| P2-6 | `.gitignore` | Ignored paths | Typo `chroma_db/` (missing `chromadb/`), missing `frontend/.env`, `.env.*`, `*.db`, `*.sqlite3`, `backend/storage/images/`. | Updated `.gitignore` with safe negation rules for `.env.example` templates. |

### P3 — Minor Cleanup (Documented, Not Changed in Phase 1)
* `backend/app/services/ai_service.py` is an unused placeholder stub.
* `frontend/package.json` includes unused dependency `axios`.
* `oxlint` reports 28 warnings (unused imports / `react-hooks/exhaustive-deps`), including unused `chunkError` state in `ExtractedTextViewer.jsx`.
* Pydantic v2 `class Config` deprecation warnings (4 models in `schemas.py`), Starlette `HTTP_413_REQUEST_ENTITY_TOO_LARGE` deprecation warning, and ChromaDB `EmbeddingFunction.name()` deprecation warnings.
* `npm audit` reported 4 vulnerabilities (`3 high, 1 critical`) in frontend transitive packages — not modified in Phase 1 to avoid unrequested dependency upgrades.

---

## 3. Files Created or Modified

**Modified**
* `backend/app/core/config.py`
* `backend/app/main.py`
* `backend/app/api/documents.py`
* `backend/app/api/images.py`
* `backend/app/api/notes.py`
* `backend/app/services/notes_service.py`
* `backend/app/services/image_service.py`
* `backend/app/services/vector_service.py`
* `backend/requirements.txt`
* `backend/.env.example`
* `backend/comprehensive_qa_suite.py` (accept HTTP 503 for missing API key)
* `backend/test_image_extraction_pipeline.py` (use temp dir, fix `sys.path`, handle offline web fetch cleanly)
* `.env.example`
* `.gitignore`
* `frontend/src/services/api.js`
* `frontend/src/App.jsx`
* `frontend/src/components/PdfUploader.jsx`
* `frontend/src/components/DiagramsGalleryView.jsx`
* `frontend/src/components/ExamNotesView.jsx`
* `frontend/src/components/SearchResultsView.jsx`
* `frontend/src/components/ImageLightboxModal.jsx`
* `README.md`

**Created**
* `backend/requirements-dev.txt`
* `frontend/.env.example`
* `backend/tests/test_phase1_stability.py`
* `docs/PHASE_01_STABILITY_REPORT.md`

---

## 4. Environment & Dependency Summary

* **Backend runtime (`backend/requirements.txt`):** `fastapi`, `uvicorn[standard]`, `pydantic`, `python-multipart`, `pypdf`, `pymupdf`, `Pillow`, `sqlalchemy`, `python-dotenv`, `chromadb`, `numpy`, `onnxruntime`, `tokenizers`, `huggingface_hub`, `google-genai`.
* **Backend dev/test (`backend/requirements-dev.txt`):** `reportlab`, `httpx`, `pytest`.
* **Key installed versions (`backend/venv`, Python 3.14.7):** `fastapi 0.168.5`, `uvicorn 0.58.0`, `pydantic 2.14.4`, `pypdf 7.4.2`, `pymupdf 2.3`, `Pillow 13.0.0`, `sqlalchemy 2.1.10`, `chromadb 1.5.9`, `numpy 2.5.5`, `onnxruntime 1.32.0`, `tokenizers 1.0.1`, `huggingface_hub 2.8.0`, `google-genai 3.12.0`, `pytest 9.2.0`, `reportlab 5.2.0`, `httpx 0.29.0`.
* **Embedding model cached locally:** `Xenova/all-MiniLM-L6-v2` (`onnx/model.onnx`, `tokenizer.json`) cached under `%USERPROFILE%\.cache\huggingface\hub`.
* **Gemini model verification:** Based on official Google AI developer documentation retrieved during Phase 1, `gemini-flash-latest` is the active mutable Flash alias, `gemini-3.5-flash` and `gemini-3.7-flash` are deprecated, and `gemini-3.8-flash` is the current direct replacement. Live provider model-listing could not be executed because no `GEMINI_API_KEY` is configured.

---

## 5. Test Execution Summary

| Test / Check | Execution Type | Status | Details |
| --- | --- | --- | --- |
| `backend/tests/test_phase1_stability.py` (10 tests) | Automated (pytest, isolated temp DB & storage) | **Passed (10/10)** | Health, CORS, invalid/empty/corrupt/encrypted/oversized PDFs, scanned blank PDF, extract + diagram + image stream + re-extract dedup + chunk validation + delete cleanup, real ONNX embeddings + ChromaDB GET/POST doc-isolated search, DB reopen persistence, missing Gemini key (503), 8-section parser preserving `###`, Gemini error classification & mocked responses (`11.39s`). |
| `backend/comprehensive_qa_suite.py` (15 steps) | Automated (isolated temp DB & storage) | **Passed (15/15)** | Root health, upload, extract, chunk metadata, ChromaDB storage, semantic search (`67.7%` top match on Page 1), missing key safety, invalid PDFs (400), empty topic (400), out-of-domain low relevance (`0.07`), 404 schemas, deletion cleanup. |
| `backend/test_image_extraction_pipeline.py` | Automated (temp PDF) | **Passed (PDF) / Offline (Web)** | Extracted 2/2 embedded diagrams (`600x350`) with captions. Wikipedia/Wikimedia Commons requests returned `URLError` inside the sandbox (no outbound internet). |
| `backend/create_test_pdf.py` | Automated (temp dir) | **Passed** | Generated valid 2-page synthetic PDF. |
| Live Uvicorn smoke + restart persistence | Live local HTTP server (isolated temp DB & storage, port `8019`) | **Passed** | All 13 OpenAPI routes registered; uploaded 2-page PDF (`201`); stopped & restarted server; doc persisted; `GET /api/documents/search` returned Page 2 (`74.7%` relevance); deleted cleanly (`204`, count `0`). |
| Frontend lint (`oxlint`) | Static analysis | **Passed (0 errors, 28 warnings)** | 13 files checked in `23ms`. |
| Frontend production build (`vite build`) | Build | **Passed** | `dist/` built in `1.13s`. |
| Live Gemini note generation | External API | **Unverified / Blocked** | No `GEMINI_API_KEY` configured in environment. Error handling & 8-section parsing verified via mocks only. |
| Live Wikipedia / Wikimedia Commons diagram search | External API | **Blocked in sandbox** | Outbound network unavailable inside sandbox; verify manually with internet access. |
| End-to-end browser UI automation | Browser | **Not run** | Browser subagent not invoked in this session; backend HTTP and frontend build/lint were verified separately. |

---

## 6. Remaining Issues & Known Limitations

1. **Live Gemini generation unverified:** Requires a user-supplied `GEMINI_API_KEY` in `backend/.env`.
2. **No OCR for scanned PDFs:** Image-only PDFs are safely flagged with `status="empty"`, not OCR-processed.
3. **Frontend lint warnings & npm audit notices:** 28 non-blocking `oxlint` warnings and 4 transitive npm advisories remain for targeted cleanup.
4. **No persisted note history / quiz module:** Out of scope for Phase 1.
5. **Re-chunking/re-extraction in `comprehensive_qa_suite.py`:** Still expects default storage unless isolated env vars are passed (recommended to wrap in a helper fixture in a later phase).

---

## 7. Recommended Next Steps (Phase 2)

1. Configure `backend/.env` with a valid `GEMINI_API_KEY` and run a live smoke test of `POST /api/notes/generate` and `GET /api/images/web`.
2. Run an interactive browser smoke test against both running servers (`backend` on `8000`, `frontend` on `5173`).
3. Address P3 cleanup items (unused imports/hook deps in frontend, Pydantic v2 `ConfigDict`, `HTTP_413_CONTENT_TOO_LARGE`, Chroma `EmbeddingFunction.name()`, unused `axios` and `ai_service.py`).
4. Proceed to Phase 2 feature work (e.g., persisted study notes history, quizzes/flashcards, or OCR fallback).
