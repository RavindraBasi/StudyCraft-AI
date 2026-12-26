# StudyCraft AI (`v1.0.0-rc1`)

**A textbook-grounded, multimodal RAG academic study assistant.**  
Upload digital PDF textbooks, extract structured text and diagrams, search with hybrid semantic + keyword retrieval, and generate exam-ready study notes with clean page citations (`[p. 65]`), KaTeX math, and textbook figures — powered by a CPU-friendly local ONNX stack and Google Gemini.

![StudyCraft AI Workspace — Dark Mode](docs/screenshots/03_notes_table_katex_dark.png)

> **Scope Note:** StudyCraft AI is a **single-user, local academic assistant** (`127.0.0.1`). It does **not** include multi-user login, RBAC, tenant isolation, or distributed rate limiting and is **not** approved for public multi-user hosting.

---

## Table of Contents

1. [Why StudyCraft AI?](#why-studycraft-ai)
2. [Key Features](#key-features)
3. [System Architecture Diagram](#system-architecture-diagram)
4. [Screenshots](#screenshots)
5. [Quick Start (Native Local — Windows)](#quick-start-native-local--windows)
6. [Quick Start (Docker Compose — Loopback Only)](#quick-start-docker-compose--loopback-only)
7. [Tech Stack](#tech-stack)
8. [Project Structure](#project-structure)
9. [Evaluation & Testing Results](#evaluation--testing-results)
10. [Security & Privacy](#security--privacy)
11. [Known Limitations & Roadmap](#known-limitations--roadmap)
12. [Documentation Hub](#documentation-hub)

---

## Why StudyCraft AI?

| Challenge with Generic AI Chatbots | How StudyCraft AI Solves It |
| --- | --- |
| Hallucinated definitions & missing citations | Grounds answers strictly in uploaded PDF chunks with clean page citations (`[p. 65]`, `[pp. 66–67]`) and click-through PDF highlighting |
| Ignored textbook diagrams | Extracts embedded raster **and** vector diagrams with caption-aware cropping & adjacent label preservation (e.g., `Figure 1-20: The OSI reference model`) |
| Same-length answers for every exam prompt | Mode-aware retrieval depth & budgets — **2-Mark** (`top_k=4`) up to **10-Mark** (`top_k=14`, `6,500` token budget, `3,072` output tokens) |
| Broken math formulas | Renders inline & display LaTeX via KaTeX with `trust: false` |
| Opaque RAG pipelines | Simple Mode for students; expandable Advanced Settings to inspect & tune Hybrid/Semantic/Keyword retrieval, reranking, and advisory NLI |

---

## Key Features

- **Smart PDF Ingestion:** Magic-byte validation, SHA-256 duplicate detection, metadata extraction, processing quality coverage %, and safe deletion with vector/file cleanup.
- **Non-Destructive Cleaning & Chunking:** Preserves `raw_text` alongside `cleaned_text`; detects chapters, sections, and printed page labels; structure- and token-aware chunking (`180` target / `240` max tokens within MiniLM's `256`-token window).
- **Hybrid Retrieval & Reranking:** Combines dense vectors (`Xenova/all-MiniLM-L6-v2` + ChromaDB), sparse BM25 (`SQLite FTS5`), and Reciprocal Rank Fusion (RRF), plus optional `cross-encoder/ms-marco-MiniLM-L6-v2` reranking, query optimization, deduplication, MMR, and token budgeting.
- **7 Exam-Oriented Answer Modes:** `Standard Notes`, `2-Mark`, `5-Mark`, `10-Mark`, `Concept Explain`, `Quick Revision`, and `Comparison` — with clean `[p. N]` citations (internal chunk hash IDs are humanized automatically) and versioned prompt templates.
- **Advisory Citation Verification & PDF Navigation:** Deterministic claim extraction, source-ID validation, local `cross-encoder/nli-deberta-v3-xsmall` entailment check (*advisory only — never deletes generated content*), and PyMuPDF excerpt highlighting.
- **Diagram Intelligence:** Extracts raster and vector textbook figures (caption-barrier splitting, narrow-stack fallback, outer-label expansion), indexes metadata in an isolated `textbook_figures` collection, searches Wikipedia/Wikimedia diagrams, and offers **consent-gated** Gemini Vision explanations.
- **Accessible, Responsive UI:** Dark & Light themes, offline native system font stack (`0` external font requests), collapsible sidebar, session-only masked API key settings, and lazy-loaded bundles (`-64.7%` initial JS).

---

## System Architecture Diagram

### End-to-End Application & RAG Pipeline

```mermaid
flowchart TB
    subgraph Client["Frontend (React 19 + Vite SPA)"]
        UI["Study Workspace (Simple & Advanced Modes)"]
        Views["Exam Notes + KaTeX | Diagrams Gallery | Search | Raw Textbook"]
        UI --> Views
    end

    subgraph Edge["Local Entry / Reverse Proxy"]
        Proxy["Vite Dev (:5173) or Nginx Unprivileged (:8080)"]
    end

    subgraph Backend["FastAPI Backend (1 Worker, Security Middleware)"]
        API["REST Routers (/api/documents, /api/notes, /api/images, /api/health)"]
        Sec["CORS Allow-List | Security Headers | Rate Limiter | Secret Redaction"]
        API --- Sec

        subgraph Ingest["1. Document & Visual Ingestion"]
            PDF["PDF Extract (PyMuPDF + pypdf)"]
            Clean["Text Cleaning & Structure Detection"]
            Chunk["Structure & Token-Aware Chunking"]
            Fig["Raster + Vector Diagram Extraction & Captioning"]
            PDF --> Clean --> Chunk
            PDF --> Fig
        end

        subgraph Retrieve["2. Hybrid Retrieval & Context"]
            Dense["Dense Vectors (MiniLM ONNX)"]
            Sparse["Sparse BM25 (SQLite FTS5)"]
            RRF["Hybrid RRF Fusion"]
            RR["Cross-Encoder Reranker (Optional)"]
            Ctx["Dedup, MMR & Mode-Aware Token Budget"]
            Dense --> RRF
            Sparse --> RRF
            RRF --> RR --> Ctx
        end

        subgraph Gen["3. Generation & Verification"]
            Prompt["Versioned Prompt Service (7 Modes)"]
            NLI["Claim Extraction + Advisory DeBERTa NLI"]
            CleanCite["Citation Humanizer ([p. N])"]
            Prompt --> NLI --> CleanCite
        end
    end

    subgraph Data["Persistent Local Storage"]
        SQLite[("SQLite + FTS5 (sqlite.db)")]
        Chroma[("ChromaDB (textbook_chunks & textbook_figures)")]
        Files[("Files (uploads/*.pdf, images/*.png)")]
        Cache[("Pinned ONNX Model Cache (371.4 MiB)")]
    end

    subgraph External["External APIs (Optional / Explicit Consent)"]
        Gemini["Google Gemini API (Notes & Opt-in Vision)"]
        Wiki["Wikipedia / Wikimedia Commons (2 MB Cap)"]
    end

    Client -->|"HTTP Loopback (127.0.0.1)"| Proxy
    Proxy -->|"/api/* & /storage/images/*"| API
    API --> Ingest
    API --> Retrieve
    API --> Gen
    Ingest --> SQLite
    Ingest --> Chroma
    Ingest --> Files
    Retrieve --> SQLite
    Retrieve --> Chroma
    Retrieve --> Cache
    Gen --> Cache
    Prompt -->|"HTTPS (API Key)"| Gemini
    Fig -.->|"Optional Web Search"| Wiki
```

### Local Docker Deployment Topology

```mermaid
flowchart LR
    Browser["Browser (127.0.0.1:8080)"] --> FE["frontend container (Nginx Unprivileged, UID 101)"]
    FE -->|"Internal Bridge Network (/api & /storage/images)"| BE["backend container (FastAPI, Python 3.12, UID 10001)"]
    BE --> V1[("studycraft_data volume (/data)")]
    BE --> V2[("studycraft_hf_cache volume (/models/huggingface)")]
```

*(Detailed sequence diagrams, ER schema, and low-level module design live in [`docs/TECHNICAL_DESIGN_DOCUMENT.md`](docs/TECHNICAL_DESIGN_DOCUMENT.md).)*

---

## Screenshots

| Dark Mode (Notes + KaTeX) | Light Mode (Settled) | Diagram Consent Gate |
| --- | --- | --- |
| ![Dark Mode](docs/screenshots/03_notes_table_katex_dark.png) | ![Light Mode](docs/screenshots/04_notes_light_theme.png) | ![Diagram Consent](docs/screenshots/06_lightbox_consent_gate.png) |

*(Notes content in screenshots uses a deterministic mocked Gemini payload from the offline Playwright suite.)*

---

## Quick Start (Native Local — Windows)

**Prerequisites:** Python `3.11+` (verified on `3.14.7`), Node.js `20+`, and an optional Google Gemini API key *(PDF upload, extraction, diagram extraction, and search work **without** an API key)*.

```powershell
# 1. Backend setup
cd backend
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt

# 2. Frontend setup (locked dependencies)
cd ..\frontend
npm.cmd ci

# 3. Environment config (NEVER commit real .env files)
cd ..
Copy-Item .env.example backend\.env
# Edit backend\.env and add GEMINI_API_KEY (optional for local search)

# 4. Optional: prefetch & verify pinned ONNX models for offline startup
cd backend
.\venv\Scripts\python.exe scripts\prefetch_models.py
```

**Run in two terminals:**

```powershell
# Terminal 1 — Backend API (http://127.0.0.1:8000 | Health: /api/health | Docs: /docs)
cd backend
.\venv\Scripts\uvicorn.exe app.main:app --reload --host 127.0.0.1 --port 8000
```

```powershell
# Terminal 2 — Frontend UI (http://127.0.0.1:5173)
cd frontend
npm.cmd run dev
```

---

## Quick Start (Docker Compose — Loopback Only)

> **Note:** Docker Desktop was **not installed** on the Phase 10 verification host, so container build and smoke tests are pending execution on a Docker-enabled machine.

```powershell
Copy-Item .env.docker.example .env.docker
# Edit .env.docker locally to set GEMINI_API_KEY (never commit)
docker compose --env-file .env.docker config -q
docker compose --env-file .env.docker up -d --build
```

- Open **`http://127.0.0.1:8080`** (backend port `8000` stays internal only).
- **Stop safely:** `docker compose down`  
- **Data warning:** Never run `docker compose down -v` on real data (deletes `studycraft_data` and `studycraft_hf_cache` volumes).

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| **Frontend** | React 19, Vite 8, Custom CSS (system fonts), Lucide React, React Markdown, KaTeX (`trust: false`), Oxlint, Playwright |
| **Backend** | Python (`3.14.7` local / `3.12-slim` Docker), FastAPI, Uvicorn (`1` worker), SQLAlchemy, Pydantic v2 |
| **AI & RAG** | Google Gemini (`google-genai`), ChromaDB (embedded), ONNX Runtime, `tokenizers`, `huggingface_hub` (pinned SHAs), `Xenova/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L6-v2`, `cross-encoder/nli-deberta-v3-xsmall` |
| **PDF & Storage** | `pypdf`, PyMuPDF, Pillow, SQLite + FTS5, local filesystem storage |
| **DevOps & CI** | Docker, Nginx Unprivileged, Docker Compose, GitHub Actions (Backend CI, Frontend CI, Container Validation) |

---

## Project Structure

```text
StudyCraft-AI/
├── backend/
│   ├── app/
│   │   ├── api/            # FastAPI routers (documents, notes, images)
│   │   ├── core/           # config, database, migrations, security, backup
│   │   ├── models/         # SQLAlchemy models & Pydantic schemas
│   │   └── services/       # PDF, cleaning, chunking, vector, BM25, hybrid,
│   │                       # reranking, prompt, notes, NLI, figure intelligence
│   ├── scripts/            # prefetch_models.py (pinned SHA-256 verifier)
│   ├── tests/              # 14 automated suites + conftest.py
│   ├── evaluation/         # Unified offline RAG evaluation framework
│   ├── Dockerfile
│   └── requirements*.txt   # runtime, dev & lock snapshots
├── frontend/
│   ├── src/
│   │   ├── components/     # StudyPanel, ExamNotesView, DiagramsGalleryView,
│   │   │                   # ImageLightboxModal, PdfUploader, DocumentList, etc.
│   │   └── services/api.js # Backend API client
│   ├── e2e/                # Playwright E2E spec + sample_e2e.pdf
│   ├── Dockerfile
│   └── nginx.conf          # Same-origin reverse proxy & SPA config
├── .github/workflows/      # backend-ci, frontend-ci, container-validation
├── docs/                   # INDEX, TDD, Support SOP, Test Cases, Reports 1–10
├── compose.yaml            # Loopback-only Docker Compose stack
├── .env.example            # Native config template (placeholders only)
├── .env.docker.example     # Docker config template (placeholders only)
├── CHANGELOG.md
└── SECURITY.md
```

---

## Evaluation & Testing Results

*Synthetic and real-textbook results are labeled separately. Real-textbook human grading of generated answers remains pending.*

| Check / Benchmark | Scope | Result |
| --- | --- | --- |
| **Real-textbook retrieval** *(Phase 7)* | Open-licensed *Think OS* & *CNP3-2021* (`179` pages) | Hybrid RRF MRR **`0.7143`**, median **`48.91 ms`** |
| **Real-textbook diagram fix** *(Post-Phase 10)* | Uploaded `CN Textbook.pdf` (`962` pages) | `9` → **`411` figures** (`402` vector, `379` captioned); `Figure 1-20` ranked **`#1`** |
| **Embedding optimization** *(Phase 7)* | Length-bucketed batching | **`-27.6%`** embedding time (`cos=1.000000` parity) |
| **Reranking** *(Phase 3B, synthetic)* | `108` passages, `90` queries | Hybrid MRR `0.9773` → **`1.0000`** (`342.58 ms` median) |
| **Advisory NLI** *(Phase 5, synthetic)* | `120` claim-evidence pairs | `73.33%` acc, `100%` contradiction recall, `45%` false unsupported |
| **Backend `pytest`** *(Phase 10, single run)* | `14` suites, isolated temp storage | **`118 passed, 0 failed`** (`139.83s`), **`85.2%` line / `81.4%` branch** |
| **Offline QA suite** | `comprehensive_qa_suite.py` | **`15/15 PASSED`** (`STUDYCRAFT_DISABLE_DOTENV=1`) |
| **Playwright E2E** *(Phase 9.1, offline)* | Chromium, `6` viewports (`360–1920 px`) | **`2 passed (57.2s)`**, **`0` console errors** |
| **Frontend lint / build** | `oxlint` / `vite build` | **`0 warnings, 0 errors`** / **`570 ms`** |
| **Bandit SAST** | `bandit -r app -ll -q` | **`0` High, `15` Medium, `10` Low** (`0` `B615`, `0` `#nosec`) |
| **Secret scan** | Tracked, `dist/`, docs/eval, `16` commits | **`0` matches** |

**Measured Local Footprint** *(Windows 11, 8 cores, 15.6 GB RAM)*: Active 3-model cache **`371.4 MiB`**; Python RSS: idle `29.6–31.1 MiB` → MiniLM `241.9 MiB` → Reranker `343.6 MiB` → NLI `336.6 MiB`.

### Run Tests Yourself

```powershell
# Backend full 14-suite regression + line/branch coverage (isolated)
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

# Security & frontend checks
.\venv\Scripts\bandit.exe -r app -ll -q
.\venv\Scripts\pip-audit.exe -r requirements.txt
cd ..\frontend
npm.cmd run lint
npm.cmd run build
```

---

## Security & Privacy

- **Local-first storage:** Static mount exposes `/storage/images` only — raw PDFs (`uploads/`) and ChromaDB are never exposed over static HTTP. Endpoint checks enforce canonical containment strictly inside `IMAGES_DIR`.
- **Safe defaults:** Explicit CORS allow-list, security headers middleware, single-process sliding-window rate limiting (`HTTP 429` + `Retry-After`), `redact_secrets()`, HTTPS host allow-list (`2 MB` cap) on Wikimedia fetches, KaTeX `trust: false`, and pinned immutable Hugging Face model revisions (`HF_PINNED_REVISIONS`).
- **Explicit consent:** Sending a single textbook figure to Gemini Vision requires checking the privacy consent box first (enforced on both UI and backend).
- **Backup & restore:** Online SQLite backup + `PRAGMA integrity_check` for both `sqlite.db` and `chroma.sqlite3` with SHA-256 manifests (`backend/app/core/backup.py`).

See [`SECURITY.md`](SECURITY.md) and [`docs/security/`](docs/security/).

---

## Known Limitations & Roadmap

- **Single-user local only:** Public multi-user deployment is **blocked** pending authentication, RBAC, tenant isolation, distributed rate limiting, TLS reverse proxy, and parser sandboxing.
- **Unfixed upstream advisories:** `orjson 3.13.0` (`PYSEC-2026-4403`–`4406`, unfixed upstream), `chromadb 1.5.9` (unused HTTP server/`SimpleRBAC`), `pillow 13.0.0` (unused `ImageMath`), nested `katex <0.18.2` (low, mitigated by `trust: false`).
- **Pending checks:** Docker runtime verification on a Docker-enabled host, real-textbook human evaluation, GitHub Actions CI execution, and manual API key rotation confirmation.
- **Future ideas (not implemented):** OCR for scanned PDFs, quizzes/flashcards, multi-user auth/tenancy, and persistent notes history.

---

## Documentation Hub

Browse everything from **[`docs/INDEX.md`](docs/INDEX.md)**:

| Document | Purpose |
| --- | --- |
| [`docs/TECHNICAL_DESIGN_DOCUMENT.md`](docs/TECHNICAL_DESIGN_DOCUMENT.md) | Architecture diagrams, ER schema, API design, deployment trade-offs |
| [`docs/SUPPORT_SOP.md`](docs/SUPPORT_SOP.md) | Incident severity & `16` operational runbooks |
| [`docs/TEST_CASE_DOCUMENT.md`](docs/TEST_CASE_DOCUMENT.md) | `46` consolidated test cases & `12` high-value scenarios |
| [`docs/PHASE_08_UX_MOCKUP.md`](docs/PHASE_08_UX_MOCKUP.md) | UX mockup & layout reference |
| [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md) | 5–8 minute recruiter walkthrough (with offline fallback) |
| [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md) | Model, library & dataset licences |
| [`docs/PHASE_10_DEPLOYMENT_READINESS_REPORT.md`](docs/PHASE_10_DEPLOYMENT_READINESS_REPORT.md) | Latest release-readiness report & gates |
| [`CHANGELOG.md`](CHANGELOG.md) | Version history (`v1.0.0-rc1`) |
