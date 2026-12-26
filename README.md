# StudyCraft AI

StudyCraft AI is a textbook-grounded, RAG-powered academic study assistant. Upload digital PDF textbooks to extract text and embedded figures, index chunks into a local ChromaDB vector store with local ONNX embeddings (`Xenova/all-MiniLM-L6-v2`), run semantic search with page citations, and generate structured 8-section exam study notes powered by Google Gemini.

> For audit, stability, and phase reports, see:
> * [`docs/PHASE_01_STABILITY_REPORT.md`](docs/PHASE_01_STABILITY_REPORT.md)
> * [`docs/PHASE_02A_DOCUMENT_MANAGEMENT_REPORT.md`](docs/PHASE_02A_DOCUMENT_MANAGEMENT_REPORT.md)
> * [`docs/PHASE_02B_TEXT_PROCESSING_REPORT.md`](docs/PHASE_02B_TEXT_PROCESSING_REPORT.md)
> * [`docs/PHASE_02C_CHUNKING_REPORT.md`](docs/PHASE_02C_CHUNKING_REPORT.md)
> * [`docs/PHASE_03A_HYBRID_RETRIEVAL_REPORT.md`](docs/PHASE_03A_HYBRID_RETRIEVAL_REPORT.md)
> * [`docs/PHASE_03B_RERANKING_REPORT.md`](docs/PHASE_03B_RERANKING_REPORT.md)
> * [`docs/PHASE_03C_CONTEXT_OPTIMIZATION_REPORT.md`](docs/PHASE_03C_CONTEXT_OPTIMIZATION_REPORT.md)
> * [`docs/PHASE_04_NOTES_GENERATION_REPORT.md`](docs/PHASE_04_NOTES_GENERATION_REPORT.md)
> * [`docs/PHASE_05_CITATION_VERIFICATION_REPORT.md`](docs/PHASE_05_CITATION_VERIFICATION_REPORT.md)
> * [`docs/PHASE_06_VISUAL_INTELLIGENCE_REPORT.md`](docs/PHASE_06_VISUAL_INTELLIGENCE_REPORT.md)
> * [`docs/PHASE_07_RAG_EVALUATION_REPORT.md`](docs/PHASE_07_RAG_EVALUATION_REPORT.md)
> * [`docs/PHASE_08_UI_UX_REPORT.md`](docs/PHASE_08_UI_UX_REPORT.md)
> * [`docs/PHASE_08_UX_MOCKUP.md`](docs/PHASE_08_UX_MOCKUP.md)
> * [`docs/PHASE_09_SECURITY_HARDENING_REPORT.md`](docs/PHASE_09_SECURITY_HARDENING_REPORT.md)
> * [`docs/PHASE_09_1_RELEASE_VALIDATION_REPORT.md`](docs/PHASE_09_1_RELEASE_VALIDATION_REPORT.md)
> * [`docs/TEST_CASE_DOCUMENT.md`](docs/TEST_CASE_DOCUMENT.md)
> * [`SECURITY.md`](SECURITY.md) | [`docs/security/THREAT_MODEL.md`](docs/security/THREAT_MODEL.md) | [`docs/security/SECURITY_RISK_REGISTER.md`](docs/security/SECURITY_RISK_REGISTER.md) | [`docs/security/SECURE_CONFIGURATION.md`](docs/security/SECURE_CONFIGURATION.md) | [`docs/security/BACKUP_AND_RECOVERY.md`](docs/security/BACKUP_AND_RECOVERY.md)

![StudyCraft AI Desktop Workspace](docs/screenshots/03_notes_table_katex_dark.png)

---

## Tech Stack

* **Frontend:** React 19, Vite 8, Custom CSS, Lucide React, React Markdown, Oxlint
* **Backend:** Python, FastAPI, Uvicorn, SQLAlchemy, Pydantic v2
* **AI & RAG:** Google Gemini (`google-genai`), ChromaDB (persistent local storage), ONNX Runtime, `tokenizers`, `huggingface_hub`, `Xenova/all-MiniLM-L6-v2`
* **Documents & Media:** `pypdf`, PyMuPDF (`pymupdf`), Pillow
* **Storage:** SQLite (`backend/sqlite.db`), local PDF/image storage (`backend/storage/`), ChromaDB (`backend/storage/chromadb/`)

---

## Prerequisites (Windows)

* **Python 3.11+** (verified on Python `3.14.7`)
* **Node.js 20+** and `npm`
* **Google Gemini API Key** *(optional for PDF upload, extraction, and local semantic search; required for AI note generation)*

---

## Local Setup (Windows PowerShell)

### 1. Create Python Virtual Environment & Install Backend Dependencies

```powershell
cd backend
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

> **Note:** If `python` points to the Microsoft Store stub, invoke your installed Python path explicitly (for example, `C:\Users\basir\AppData\Local\Python\bin\python.exe -m venv venv`).  
> For runtime-only installs (without pytest/reportlab/httpx), use `requirements.txt`.

### 2. Install Frontend Dependencies

```powershell
cd ..\frontend
npm.cmd ci
```

> Use `npm.cmd` on Windows PowerShell if script execution policy blocks `npm.ps1`.

### 3. Configure Environment Variables

Copy the example templates (do **not** commit real `.env` files):

```powershell
cd ..
Copy-Item backend\.env.example backend\.env
Copy-Item frontend\.env.example frontend\.env
```

Edit `backend\.env` to set your Gemini API key and optional overrides:

| Variable | Default | Description |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(empty)* | Google AI Studio API key (required only for `/api/notes/generate`) |
| `GEMINI_MODEL` | `gemini-flash-latest` | Primary Gemini model identifier |
| `GEMINI_FALLBACK_MODELS` | `gemini-3.8-flash` | Comma-separated fallback models on unavailability/transient errors |
| `GEMINI_TIMEOUT_SECONDS` | `60` | Request timeout for Gemini API calls |
| `GEMINI_MAX_RETRIES` | `1` | Bounded retries per model on transient errors |
| `HOST` | `127.0.0.1` | Backend bind host |
| `PORT` | `8000` | Backend bind port |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated allowed frontend origins |
| `MAX_FILE_SIZE_MB` | `50` | Maximum PDF upload size |
| `DATABASE_URL` | `sqlite:///backend/sqlite.db` | SQLAlchemy database URL override |
| `STORAGE_DIR` | `backend/storage` | Base directory for uploads, images, and ChromaDB |
| `CHROMA_DIR` | `backend/storage/chromadb` | ChromaDB persistence directory override |

Edit `frontend\.env` if your backend runs at a different URL:

| Variable | Default | Description |
| --- | --- | --- |
| `VITE_API_BASE_URL` | `http://localhost:8000` | Backend origin (or full `/api` URL) |

---

## Running the Application

### Start Backend (Terminal 1)

```powershell
cd backend
.\venv\Scripts\uvicorn.exe app.main:app --reload --host 127.0.0.1 --port 8000
```

* API root: `http://127.0.0.1:8000/`
* Health check: `http://127.0.0.1:8000/api/health`
* Interactive API docs: `http://127.0.0.1:8000/docs`

### Start Frontend (Terminal 2)

```powershell
cd frontend
npm.cmd run dev
```

Open `http://localhost:5173` in your browser.

---

## Running Tests & Checks

### Backend Regression, Security & Reliability Suites (Isolated Temp Storage)

```powershell
cd backend
$env:STUDYCRAFT_DISABLE_DOTENV = "1"
$env:GEMINI_API_KEY = ""
.\venv\Scripts\python.exe -m pytest tests\test_phase1_stability.py tests\test_phase2a_document_management.py tests\test_phase2b_text_processing.py tests\test_phase2c_chunking.py tests\test_phase3a_hybrid_retrieval.py tests\test_phase3b_reranking.py tests\test_phase3c_context_optimization.py tests\test_phase4_notes_generation.py tests\test_phase5_citation_verification.py tests\test_phase6_visual_intelligence.py tests\test_phase7_evaluation.py tests\test_phase9_security.py tests\test_phase9_reliability.py tests\test_phase9_1_validation.py --cov=app --cov-branch -v
```

### Security & Static Analysis (Phase 9)

```powershell
cd backend
.\venv\Scripts\bandit.exe -r app -ll -q
.\venv\Scripts\ruff.exe check app --statistics
.\venv\Scripts\pip-audit.exe -r requirements.txt
```

## Security Model & Deployment Scope

StudyCraft AI is designed as a **single-user, local academic assistant** (default bind: `127.0.0.1`). Active Phase 9 protections include:

* Restricted static asset mount (`/storage/images` only — raw PDFs and ChromaDB are never statically exposed)
* Explicit CORS allow-list, HTTP security headers (`nosniff`, `SAMEORIGIN`, `Referrer-Policy`, `Permissions-Policy`, `X-Request-ID`), and safe structured request logging
* Secret redaction in error responses (`redact_secrets()`), canonical Windows-safe path containment, `http(s)`-only external links, and KaTeX `trust: false`
* Upload limits (`MAX_FILE_SIZE_MB=50`, `MAX_PDF_PAGES=1500`, `MAX_EXTRACTED_CHARS=5M`), schema input bounds, Wikimedia `2 MB` response cap, and single-process sliding-window rate limits (`HTTP 429` + `Retry-After`)
* Consistent online SQLite backup & SHA-256 verification helper (`backend/app/core/backup.py`)

**Public multi-user deployment prerequisites (not yet implemented):** user authentication, authorization/RBAC, per-user/tenant database and ChromaDB isolation, distributed rate limiting, HTTPS/TLS reverse proxy, pinned model revisions, and container/OS PDF parser sandboxing. See [`docs/PHASE_09_SECURITY_HARDENING_REPORT.md`](docs/PHASE_09_SECURITY_HARDENING_REPORT.md).

### Run Unified Phase 7 Evaluation Suite & Static HTML Dashboard

```powershell
cd backend
$env:STUDYCRAFT_DISABLE_DOTENV = "1"
$env:GEMINI_API_KEY = ""
.\venv\Scripts\python.exe evaluation\evaluate_rag.py --mode all --seed 42
# Static offline dashboard written to: backend/evaluation/results/phase7_dashboard.html
```

### Run Phase 6 Visual Extraction & Figure Retrieval Benchmark (30 Figures, 30 Queries + Optional Live Vision)

```powershell
cd backend
.\venv\Scripts\python.exe evaluation\evaluate_visual_retrieval.py
# Optional bounded live Gemini vision smoke test on 5 synthetic figures:
.\venv\Scripts\python.exe evaluation\evaluate_visual_retrieval.py --live
```

### Run Phase 5 Citation Verification Benchmark (120 Examples + Optional Live Gemini)

```powershell
cd backend
.\venv\Scripts\python.exe evaluation\evaluate_citation_verification.py
# Optional live Gemini -> real ONNX NLI end-to-end test:
.\venv\Scripts\python.exe evaluation\evaluate_citation_verification.py --live
```

### Run Phase 4 Answer Quality Benchmark (Offline or Bounded Live Gemini)

```powershell
cd backend
.\venv\Scripts\python.exe evaluation\evaluate_generation.py
# Optional live smoke test (uses synthetic excerpts + GEMINI_API_KEY in backend\.env):
.\venv\Scripts\python.exe evaluation\evaluate_generation.py --live
```

### Run Phase 3C Ablation & Quantization Evaluation

```powershell
cd backend
.\venv\Scripts\python.exe evaluation\evaluate_context_optimization.py
```

### Run Cross-Encoder Reranking Evaluation (108 Passages, 90 Queries)

```powershell
cd backend
.\venv\Scripts\python.exe evaluation\evaluate_reranking.py
```

### Run Retrieval Strategy Evaluation (Dense vs BM25 vs Hybrid RRF)

```powershell
cd backend
.\venv\Scripts\python.exe evaluation\evaluate_retrieval.py
```

### Run Chunking Strategy Evaluation (Baseline vs Structure-Token-Aware)

```powershell
cd backend
.\venv\Scripts\python.exe evaluation\evaluate_chunking.py
```

### Run Standalone Database Migration & Backfill Report (Optional)

*(Migrations also run automatically and idempotently on FastAPI startup.)*

```powershell
cd backend
.\venv\Scripts\python.exe -m app.core.migrations
```

### Existing QA Suite (Run with Isolated Temp Storage)

```powershell
cd backend
$tmp = Join-Path $env:TEMP "studycraft_qa"
$env:DATABASE_URL = "sqlite:///$($tmp -replace '\\','/')/qa.db"
$env:STORAGE_DIR = "$tmp\storage"
$env:CHROMA_DIR = "$tmp\storage\chromadb"
$env:UPLOAD_DIR = "$tmp\storage\uploads"
$env:IMAGES_DIR = "$tmp\storage\images"
.\venv\Scripts\python.exe comprehensive_qa_suite.py
Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
```

### Image Extraction Pipeline Check

```powershell
cd backend
.\venv\Scripts\python.exe test_image_extraction_pipeline.py
```

### Frontend Lint, Production Build & Playwright E2E

```powershell
cd frontend
npm.cmd run lint
npm.cmd run build
# Requires isolated backend running (see docs/PHASE_08_UI_UX_REPORT.md):
npx playwright test
```

---

## Troubleshooting

* **First PDF upload or search is slow:** The local ONNX embedding model (`Xenova/all-MiniLM-L6-v2`) is downloaded once from Hugging Face and cached locally under `%USERPROFILE%\.cache\huggingface\hub`. Subsequent runs load from disk.
* **`Gemini API Key is missing` (HTTP 503):** Add `GEMINI_API_KEY` to `backend\.env` (or paste a key in the UI's inline API Key settings) and restart the backend. PDF upload, text extraction, and semantic search work without a Gemini key.
* **PowerShell blocks `npm`:** Run `npm.cmd` instead of `npm`.
* **CORS error in browser:** Ensure your frontend origin (e.g., `http://localhost:5173`) is included in `CORS_ORIGINS` in `backend\.env`.
* **Scanned / image-only PDFs:** PDFs with no selectable text are accepted and flagged with status `empty` (OCR is not implemented yet).
