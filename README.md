# StudyCraft AI (`v1.0.0-rc1`)

> **Textbook-grounded, multimodal RAG academic study assistant.** Upload digital PDF textbooks, inspect extracted structure and diagrams, run hybrid dense + BM25 search with exact source citations, and generate structured exam-oriented study notes with Google Gemini — powered by a CPU-friendly local ONNX stack.

![StudyCraft AI Desktop Workspace](docs/screenshots/03_notes_table_katex_dark.png)

> **Deployment Scope Notice:** StudyCraft AI is a **single-user, local academic assistant** (`127.0.0.1`). It does **not** include user authentication, RBAC, tenant isolation, or distributed rate limiting and is **not** approved for public multi-user hosting.

---

## Problem & Solution

- **Problem:** Generic LLM chatbots frequently hallucinate textbook definitions, omit verifiable page numbers, mangle mathematical formulas, and ignore textbook diagrams.
- **Solution:** StudyCraft AI pairs non-destructive PDF extraction and structure/token-aware chunking with **hybrid retrieval (MiniLM dense + SQLite FTS5 BM25 + RRF)**, optional **ONNX cross-encoder reranking**, **versioned 7-mode Gemini prompts**, **advisory DeBERTa NLI citation verification**, **KaTeX math rendering (`trust: false`)**, and **raster/vector diagram intelligence with consent-gated multimodal explanations**.

---

## Implemented Features

- **Document Management:** PDF magic-byte validation, SHA-256 content-based duplicate detection, textbook metadata extraction, processing lifecycle & quality coverage %, deletion with vector/file cleanup.
- **Intelligent Extraction & Chunking:** Preserves `raw_text` alongside `cleaned_text`; detects chapters, sections, and printed page labels; structure- and token-aware chunking (`180` target / `240` max tokens within MiniLM's `256`-token window) with deterministic chunk IDs and cross-page traceability.
- **Hybrid Retrieval & Reranking:** Dense (`Xenova/all-MiniLM-L6-v2` + ChromaDB), sparse (SQLite FTS5 BM25), and Hybrid RRF fusion; optional `cross-encoder/ms-marco-MiniLM-L6-v2` reranking; query normalization, acronym expansion, multi-query fusion, deduplication, optional MMR, adaptive candidate pooling, and token budgeting.
- **Academic Notes Generation:** Seven answer modes (`Standard Notes`, `2-Mark`, `5-Mark`, `10-Mark`, `Concept Explain`, `Quick Revision`, `Comparison`), versioned prompt service, Markdown tables, and KaTeX math rendering (`trust: false`).
- **Citation Verification & PDF Navigation:** Claim extraction, canonical source-ID validation, advisory local `cross-encoder/nli-deberta-v3-xsmall` verification (never auto-deletes claims), click-through PDF serving with PyMuPDF excerpt highlighting.
- **Diagram Intelligence:** Raster + vector figure extraction, spatial captioning, isolated `textbook_figures` vector index, Wikipedia/Wikimedia diagram search, and opt-in consent-gated Gemini Vision explanations.
- **UI/UX:** Simple vs Advanced study modes, collapsible library sidebar, Settings & Privacy modal (session-only masked API key), offline native system font stack, responsive Light & Dark themes (`360–1920 px`), lazy-loaded bundles (`-64.7%` initial JS).
- **Security & Operations:** `/storage/images`-only static mount, strict `IMAGES_DIR` endpoint containment, explicit CORS allow-list, security headers middleware, safe request logging, `redact_secrets()`, single-process sliding-window rate limiting (`HTTP 429` + `Retry-After`), pinned immutable Hugging Face SHAs (`HF_PINNED_REVISIONS`), online SQLite + `chroma.sqlite3` backup/isolated restore utility, Docker/Nginx/Compose scaffolding, and GitHub Actions CI workflows.

---

## System Architecture

```mermaid
flowchart LR
    UI["React 19 + Vite SPA"] --> Proxy["Nginx Proxy / Vite Dev"]
    Proxy -->|"/api/* & /storage/images/*"| API["FastAPI (1 worker)"]
    API --> SQLite["SQLite + FTS5 BM25"]
    API --> Chroma["ChromaDB (Chunks + Figures)"]
    API --> ONNX["Local ONNX Runtime (MiniLM / Reranker / DeBERTa NLI)"]
    API -->|"HTTPS (API Key)"| Gemini["Google Gemini API"]
    API -->|"HTTPS (Host Allow-list, 2 MB cap)"| Wiki["Wikimedia / Wikipedia"]
```

See the full diagrams and low-level design in [`docs/TECHNICAL_DESIGN_DOCUMENT.md`](docs/TECHNICAL_DESIGN_DOCUMENT.md).

---

## Measured Evaluation & Quality Results

*Synthetic and real-textbook results are distinguished explicitly below. Live human grading of real-textbook answer quality remains pending.*

| Benchmark / Check | Dataset / Scope | Measured Result |
| --- | --- | --- |
| Real-textbook retrieval *(Phase 7)* | Open-licensed *Think OS* & *CNP3-2021* (`179` pages) | Hybrid RRF MRR **`0.7143`**, median latency **`48.91 ms`** |
| Embedding batching optimization *(Phase 7)* | Length-bucketed batching | **`-27.6%`** embedding time (`cos=1.000000` parity) |
| Reranking *(Phase 3B, synthetic)* | `108` synthetic passages, `90` queries | Hybrid MRR `0.9773` → Hybrid+Rerank **`1.0000`** (`342.58 ms` median) |
| Advisory NLI *(Phase 5, synthetic)* | `120` synthetic claim-evidence examples | `73.33%` accuracy, `100%` contradiction recall, `45%` false unsupported *(advisory only)* |
| Visual extraction & retrieval *(Phase 6, synthetic)* | `30` synthetic figures, `30` queries | `30/30` extracted, `100%` caption accuracy, combined MRR **`0.7400`**, Recall@5 **`0.76`** |
| Backend regression *(Phase 9.1, single run)* | `14` suites, isolated temp storage | **`118 passed, 0 failed`** (`184.56s`), **`85.2%` line / `81.5%` branch / `82%` combined** |
| Offline QA suite | `comprehensive_qa_suite.py` | **`15/15 PASSED`** (`STUDYCRAFT_DISABLE_DOTENV=1`) |
| Browser E2E *(Phase 9.1, offline)* | Playwright Chromium, `6` viewports | **`2 passed (57.2s)`**, **`0` unexpected console errors** |
| Frontend lint / build | `oxlint` / `vite build` | **`0 warnings, 0 errors`** / `245.27 kB` (`75.75 kB` gzip) entry JS |
| Static security *(Phase 9.1/10)* | `bandit -r app -ll -q` | **`0` High, `15` Medium, `10` Low** (`0` `B615`, `0` `#nosec`) |
| Secret scan | `158` tracked, `10` `dist/`, `31` docs/eval, `16` commits | **`0` secret matches** |

**Measured Local Resource Footprint** *(Windows 11, 8 CPU cores, 15.6 GB RAM)*: Active 3-model ONNX cache **`371.4 MiB`**; idle RSS `29.6–31.1 MiB`; MiniLM loaded `241.9 MiB` (cold `3.25 s`, warm `82.2 ms`); Reranker `343.6 MiB` (cold `0.67 s`); DeBERTa NLI `336.6 MiB` (cold `4.12 s`, warm `39.0 ms`).

---

## Screenshots

| Dark Mode (Comparison + KaTeX) | Light Mode (Settled) | Diagram Consent Gate |
| --- | --- | --- |
| ![Dark Mode](docs/screenshots/03_notes_table_katex_dark.png) | ![Light Mode](docs/screenshots/04_notes_light_theme.png) | ![Lightbox Consent](docs/screenshots/06_lightbox_consent_gate.png) |

*(Notes content in screenshots uses a deterministic mocked Gemini payload from the offline Playwright suite.)*

---

## Tech Stack

- **Frontend:** React 19, Vite 8, Custom CSS (native system font stack), Lucide React, React Markdown, KaTeX (`trust: false`), Oxlint, Playwright
- **Backend:** Python (`3.14.7` local / `3.12-slim` Docker), FastAPI, Uvicorn (`1` worker), SQLAlchemy, Pydantic v2
- **AI & RAG:** Google Gemini (`google-genai`), ChromaDB (persistent embedded), ONNX Runtime, `tokenizers`, `huggingface_hub` (pinned SHAs), `Xenova/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L6-v2`, `cross-encoder/nli-deberta-v3-xsmall`
- **Documents & Storage:** `pypdf`, PyMuPDF, Pillow, SQLite + FTS5, local `storage/`

---

## Native Local Setup (Windows PowerShell)

```powershell
# 1. Backend virtual environment & dependencies
cd backend
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt

# 2. Frontend dependencies (locked)
cd ..\frontend
npm.cmd ci

# 3. Environment config (NEVER commit real .env files)
cd ..
Copy-Item .env.example backend\.env
# Edit backend\.env to set GEMINI_API_KEY (optional for PDF upload/search)

# 4. Optional: prefetch & verify pinned ONNX models offline-ready
cd backend
.\venv\Scripts\python.exe scripts\prefetch_models.py

# 5. Start backend (Terminal 1) & frontend (Terminal 2)
.\venv\Scripts\uvicorn.exe app.main:app --reload --host 127.0.0.1 --port 8000
```

```powershell
cd frontend
npm.cmd run dev
```

Open `http://127.0.0.1:5173`. API health: `http://127.0.0.1:8000/api/health`.

---

## Local Docker Compose Setup *(Single-User Loopback Only)*

> **Note:** Docker Desktop was **not installed** on the Phase 10 verification host, so container build & smoke tests are pending execution on a Docker-enabled machine.

```powershell
Copy-Item .env.docker.example .env.docker
# Edit .env.docker locally to set GEMINI_API_KEY (never commit)
docker compose --env-file .env.docker config -q
docker compose --env-file .env.docker up -d --build
```

Open **`http://127.0.0.1:8080`**. Backend port `8000` is kept internal only.  
**Data safety:** Run `docker compose down` to stop. **Never** run `docker compose down -v` on real data (deletes `studycraft_data` and `studycraft_hf_cache` volumes).

---

## Running Tests & Security Checks

```powershell
# Backend 14-suite regression + line/branch coverage (isolated temp storage)
cd backend
$env:STUDYCRAFT_DISABLE_DOTENV = "1"
$env:GEMINI_API_KEY = ""
.\venv\Scripts\python.exe -m pytest `
  tests\test_phase1_stability.py tests\test_phase2a_document_management.py `
  tests\test_phase2b_text_processing.py tests\test_phase2c_chunking.py `
  tests\test_phase3a_hybrid_retrieval.py tests\test_phase3b_reranking.py `
  tests\test_phase3c_context_optimization.py tests\test_phase4_notes_generation.py `
  tests\test_phase5_citation_verification.py tests\test_phase6_visual_intelligence.py `
  tests\test_phase7_evaluation.py tests\test_phase9_security.py `
  tests\test_phase9_reliability.py tests\test_phase9_1_validation.py `
  --cov=app --cov-branch -v

# Security & lint
.\venv\Scripts\bandit.exe -r app -ll -q
.\venv\Scripts\pip-audit.exe -r requirements.txt
cd ..\frontend
npm.cmd run lint
npm.cmd run build
npm.cmd audit --json
```

---

## Documentation Index

Start at [`docs/INDEX.md`](docs/INDEX.md):
- [`docs/TECHNICAL_DESIGN_DOCUMENT.md`](docs/TECHNICAL_DESIGN_DOCUMENT.md)
- [`docs/SUPPORT_SOP.md`](docs/SUPPORT_SOP.md)
- [`docs/TEST_CASE_DOCUMENT.md`](docs/TEST_CASE_DOCUMENT.md)
- [`docs/PHASE_08_UX_MOCKUP.md`](docs/PHASE_08_UX_MOCKUP.md)
- [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md)
- [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md)
- [`CHANGELOG.md`](CHANGELOG.md) | [`SECURITY.md`](SECURITY.md)
- Latest report: [`docs/PHASE_10_DEPLOYMENT_READINESS_REPORT.md`](docs/PHASE_10_DEPLOYMENT_READINESS_REPORT.md)

---

## Known Limitations & Future Roadmap

- **Single-user local only:** Public multi-user deployment is **blocked** pending auth, RBAC, tenant isolation, distributed rate limiting, TLS reverse proxy, and parser sandboxing.
- **Unfixed upstream advisories:** `orjson 3.13.0` (`PYSEC-2026-4403`–`4406`, unfixed), `chromadb 1.5.9` (unused HTTP server/`SimpleRBAC`), `pillow 13.0.0` (unused `ImageMath`), nested `katex <0.18.2` (low, mitigated by `trust: false`).
- **Pending checks:** Docker runtime verification on a Docker-enabled host, real-textbook human evaluation, live Gemini Phase 9.1/10 smoke test (after manual key rotation confirmation), and live GitHub Actions execution.
- **Out-of-scope future enhancements:** OCR for scanned PDFs, quizzes/flashcards, multi-user auth/tenancy, and persistent notes history.
