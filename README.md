# StudyCraft AI

StudyCraft AI is a textbook-grounded, RAG-powered academic study assistant. Upload digital PDF textbooks to extract text and embedded figures, index chunks into a local ChromaDB vector store with local ONNX embeddings (`Xenova/all-MiniLM-L6-v2`), run semantic search with page citations, and generate structured 8-section exam study notes powered by Google Gemini.

> For audit, stability, and phase reports, see:
> * [`docs/PHASE_01_STABILITY_REPORT.md`](docs/PHASE_01_STABILITY_REPORT.md)
> * [`docs/PHASE_02A_DOCUMENT_MANAGEMENT_REPORT.md`](docs/PHASE_02A_DOCUMENT_MANAGEMENT_REPORT.md)
> * [`docs/PHASE_02B_TEXT_PROCESSING_REPORT.md`](docs/PHASE_02B_TEXT_PROCESSING_REPORT.md)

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

### Backend Regression & Document Management Suites (Isolated Temp Storage)

```powershell
cd backend
.\venv\Scripts\python.exe -m pytest tests\test_phase1_stability.py tests\test_phase2a_document_management.py tests\test_phase2b_text_processing.py -v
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

### Frontend Lint & Production Build

```powershell
cd frontend
npm.cmd run lint
npm.cmd run build
```

---

## Troubleshooting

* **First PDF upload or search is slow:** The local ONNX embedding model (`Xenova/all-MiniLM-L6-v2`) is downloaded once from Hugging Face and cached locally under `%USERPROFILE%\.cache\huggingface\hub`. Subsequent runs load from disk.
* **`Gemini API Key is missing` (HTTP 503):** Add `GEMINI_API_KEY` to `backend\.env` (or paste a key in the UI's inline API Key settings) and restart the backend. PDF upload, text extraction, and semantic search work without a Gemini key.
* **PowerShell blocks `npm`:** Run `npm.cmd` instead of `npm`.
* **CORS error in browser:** Ensure your frontend origin (e.g., `http://localhost:5173`) is included in `CORS_ORIGINS` in `backend\.env`.
* **Scanned / image-only PDFs:** PDFs with no selectable text are accepted and flagged with status `empty` (OCR is not implemented yet).
