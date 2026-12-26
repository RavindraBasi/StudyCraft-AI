# Technical Design Document (TDD) — StudyCraft AI (`v1.0.0-rc1`)

## SECTION 1 — REFERENCES

| Document | Status | Path |
| --- | --- | --- |
| Product Requirements Document (PRD) | **Missing / Unavailable in repo** *(no requirement IDs fabricated)* | N/A |
| UX Mockup Document | Available | [`PHASE_08_UX_MOCKUP.md`](PHASE_08_UX_MOCKUP.md) |
| Test Case Document | Available | [`TEST_CASE_DOCUMENT.md`](TEST_CASE_DOCUMENT.md) |
| Technical Design Document | This document | [`TECHNICAL_DESIGN_DOCUMENT.md`](TECHNICAL_DESIGN_DOCUMENT.md) |
| Support SOP | Available | [`SUPPORT_SOP.md`](SUPPORT_SOP.md) |
| Phase Implementation Reports | Phases 1–10 | [`INDEX.md`](INDEX.md) |
| Security Documentation | Complete suite | [`THREAT_MODEL.md`](security/THREAT_MODEL.md), [`SECURITY_RISK_REGISTER.md`](security/SECURITY_RISK_REGISTER.md), [`SECURE_CONFIGURATION.md`](security/SECURE_CONFIGURATION.md), [`BACKUP_AND_RECOVERY.md`](security/BACKUP_AND_RECOVERY.md) |

---

## SECTION 2 — EXISTING SYSTEM AND CONSTRAINTS

- **Purpose:** Textbook-grounded, multimodal RAG academic study assistant transforming uploaded digital PDF textbooks into structured exam-oriented study notes with exact page citations and diagrams.
- **Boundary:** **Single-user, local deployment only** (`127.0.0.1`). No user authentication, RBAC, tenant isolation, or distributed rate limiting.
- **Design Constraints:**
  - Preserve lightweight CPU-only local inference via ONNX Runtime (no GPU required).
  - Never expose raw PDFs (`uploads/`) or ChromaDB (`chromadb/`) over static HTTP.
  - Keep `GEMINI_API_KEY` optional for PDF upload, indexing, and search; never bake keys into images or frontend bundles.
  - Keep single Uvicorn worker (`--workers 1`) while rate limiting and duplicate-upload locks remain process-local.
  - Preserve original `raw_text` alongside `cleaned_text` and never auto-delete generated claims based on advisory NLI scores.

---

## SECTION 3 — HIGH-LEVEL DESIGN

### 3.1 Overall System Architecture

```mermaid
flowchart TB
    User["Student (Browser)"] -->|"http://127.0.0.1:8080 (Docker) or :5173 (Native)"| Proxy["Nginx Unprivileged / Vite Dev"]
    Proxy -->|"/api/* & /storage/images/*"| API["FastAPI (1 worker, Security Middleware)"]
    API --> SQLite["SQLite + FTS5 (documents, pages, chunks, images)"]
    API --> Chroma["ChromaDB PersistentClient (textbook_chunks, textbook_figures)"]
    API --> FS["Local Filesystem (uploads/*.pdf, images/*.png)"]
    API --> ONNX["ONNX Runtime (MiniLM Embed, MS-MARCO Reranker, DeBERTa NLI)"]
    API -->|"HTTPS (API Key)"| Gemini["Google Gemini API"]
    API -->|"HTTPS (Host Allow-list, 2 MB cap)"| Wiki["Wikipedia / Wikimedia Commons"]
```

### 3.2 End-to-End Ingestion, RAG & Generation Pipeline

```mermaid
flowchart LR
    PDF["PDF Upload (SHA-256 Dedup)"] --> Extract["PyMuPDF + pypdf Extraction"]
    Extract --> Clean["Conservative Cleaning & Structure Detection"]
    Clean --> Chunk["Structure- & Token-Aware Chunking (180 target / 240 max)"]
    Extract --> Fig["Raster + Vector Figure Extraction & Spatial Captioning"]
    Chunk --> Dense["MiniLM ONNX → ChromaDB"]
    Chunk --> Sparse["SQLite FTS5 BM25"]
    Fig --> FigIdx["textbook_figures Collection"]
    Q["Student Query"] --> QOpt["Query Processing (Optional)"]
    QOpt --> Hyb["Hybrid Retrieval (Dense + BM25 + RRF)"]
    Hyb --> RR["Cross-Encoder Reranker (Optional)"]
    RR --> Ctx["Dedup / MMR / Token Budget"]
    Ctx --> Gen["Prompt Service → Gemini (7 Modes)"]
    Gen --> Ver["Claim Extraction + Advisory DeBERTa NLI"]
    Ver --> UI["React + KaTeX (trust:false) + PDF Highlight + Diagrams"]
```

### 3.3 Containerised Local Deployment Architecture

```mermaid
flowchart LR
    Host["Local Host Loopback (127.0.0.1:8080)"] --> FE["frontend (nginxinc/nginx-unprivileged:1.27-alpine, UID 101)"]
    FE -->|"Internal Docker Bridge"| BE["backend (python:3.12-slim, UID 10001, 1 worker)"]
    BE --> V1[("studycraft_data:/data")]
    BE --> V2[("studycraft_hf_cache:/models/huggingface")]
```

---

## SECTION 4 — DESIGN OPTIONS (WEIGHTED DEPLOYMENT COMPARISON)

Scoring scale: **`1` (Poor) to `5` (Excellent)**.

| Criterion | Weight | Option A: Native Local (Python + Node) | Option B: Local Docker Compose | Option C: Private Cloud / VM |
| --- | --- | --- | --- | --- |
| Team familiarity | 20% | `5` (1.00) | `4` (0.80) | `3` (0.60) |
| Scalability | 25% | `2` (0.50) | `3` (0.75) | `4` (1.00) |
| Implementation effort | 25% | `5` (1.25) | `4` (1.00) | `2` (0.50) |
| Cost (COGS) | 15% | `5` (0.75) | `5` (0.75) | `2` (0.30) |
| Support & maintenance | 15% | `3` (0.45) | `4` (0.60) | `3` (0.45) |
| **Weighted Total** | **100%** | **`3.95 / 5.00`** | **`3.90 / 5.00`** | **`2.85 / 5.00`** |

- **Selected primary approach:** **Option A (Native Local)** for immediate Windows development without Docker Desktop, paired with **Option B (Local Docker Compose)** as the reproducible release packaging target once Docker Desktop is installed.
- **Why Option C is deferred:** Hosting publicly/remotely without authentication, tenant isolation, TLS termination, and distributed rate limiting violates security gates.

---

## SECTION 5 — LOW-LEVEL DESIGN

### 5.1 Database Schema & Entity Relationships

```mermaid
erDiagram
    DOCUMENTS ||--o{ DOCUMENT_PAGES : has
    DOCUMENTS ||--o{ DOCUMENT_CHUNKS : has
    DOCUMENTS ||--o{ DOCUMENT_IMAGES : has
    DOCUMENT_CHUNKS ||--|| CHUNKS_FTS : indexes

    DOCUMENTS {
        string id PK
        string filename
        string content_hash
        string status
        string indexing_status
        int page_count
        string display_title
    }
    DOCUMENT_PAGES {
        string id PK
        string document_id FK
        int page_number
        text raw_text
        text cleaned_text
        string chapter_title
        string section_title
    }
    DOCUMENT_CHUNKS {
        string id PK
        string document_id FK
        int page_number
        int token_count
        text text_content
        string content_type
    }
    DOCUMENT_IMAGES {
        string id PK
        string document_id FK
        int page_number
        string file_path
        text caption
        string visual_type
    }
```

### 5.2 Key Module Responsibilities

| Layer | Module | Responsibility |
| --- | --- | --- |
| API | `app/api/documents.py` | Upload, SHA-256 dedup, extract, chunk, search (`POST`/`GET`), PDF serve, highlight, figure reprocess, delete |
| API | `app/api/notes.py` | `POST /api/notes/generate` with rate limiting & redacted errors |
| API | `app/api/images.py` | Textbook figure list/search/details/file (`IMAGES_DIR` confined), web search, consent-gated explain |
| Core | `app/core/security.py` | `redact_secrets`, `resolve_contained_path`, single-process `SlidingWindowRateLimiter` |
| Core | `app/core/backup.py` | Online SQLite backup for `sqlite.db` & `chroma.sqlite3`, SHA-256 manifest, isolated restore |
| Core | `app/core/config.py` | Env parsing, limits, `HF_PINNED_REVISIONS` immutable SHAs |
| RAG | `pdf_service.py`, `text_cleaning_service.py`, `document_structure_service.py`, `chunking_service.py` | Bounded extraction, non-destructive cleaning, structure & token-aware chunking |
| Retrieval | `vector_service.py`, `sparse_retrieval_service.py`, `hybrid_retrieval_service.py`, `reranking_service.py`, `query_processing_service.py`, `context_selection_service.py` | Dense MiniLM, FTS5 BM25, RRF fusion, optional ONNX reranking, query/context optimization |
| Generation | `prompt_service.py`, `notes_service.py`, `claim_extraction_service.py`, `citation_verification_service.py` | 7 modes, versioned prompts, Gemini error handling, advisory DeBERTa NLI |
| Visuals | `image_service.py`, `figure_intelligence_service.py`, `visual_retrieval_service.py`, `visual_explanation_service.py` | Raster/vector extraction, captioning, figure index, opt-in Gemini Vision |

### 5.3 Request Sequence (Notes Generation)

```mermaid
sequenceDiagram
    participant UI as React SPA
    participant API as FastAPI /api/notes/generate
    participant RL as Rate Limiter
    participant RET as Hybrid Retrieval + Rerank
    participant GEM as Google Gemini API
    participant NLI as DeBERTa NLI (Advisory)

    UI->>API: POST topic, mode, doc_id, options
    API->>RL: enforce_rate_limit("notes_generate")
    RL-->>API: OK or 429 + Retry-After
    API->>RET: Retrieve & budget textbook chunks
    RET-->>API: Budgeted context + source IDs
    API->>GEM: Delimited prompt (versioned)
    GEM-->>API: Structured Markdown + LaTeX
    API->>NLI: Extract claims & verify vs evidence
    NLI-->>API: Advisory statuses (never deletes claims)
    API-->>UI: Notes + citations + verification summary
```

### 5.4 Concurrency & Data Integrity
- Reference-counted per-hash locks (`_hash_locks` in `documents.py`) prevent in-process duplicate-upload races alongside SQLite unique indexing.
- Staged vector replacement avoids leaving stale chunks after reprocessing.
- Migrations (`migrations.py`) are additive and idempotent on startup; schema rollback is **not** implemented (restore from verified backup instead).

---

## SECTION 6 — MONITORING AND LOGGING

- **Health endpoint (`GET /api/health`):** Returns `status` (`online`/`degraded`) and `readiness` (`database`, `storage`, `models_cached` honoring `HUGGINGFACE_HUB_CACHE`/`HF_HOME`). Zero Gemini calls, zero downloads, zero secret exposure.
- **Structured request logging:** `req_id`, `method`, `path`, `status`, `duration_ms` — never logs query strings, bodies, student questions, or API keys.
- **Proxy liveness (`GET /healthz`):** Plain `200 ok` on Nginx port `8080`.

---

## SECTION 7 — INFRASTRUCTURE AND COST (MEASURED + ILLUSTRATIVE INR)

### 7.1 Measured Local Resource Usage (`Windows 11, 8 cores, 15.6 GB RAM`)
- **Active 3-model HF cache:** **`371.4 MiB`** (`all-MiniLM-L6-v2` `86.9 MiB`, `ms-marco-MiniLM-L6-v2` `109.6 MiB`, `nli-deberta-v3-xsmall` `174.9 MiB`).
- **Idle Python RSS (pre-import):** `29.6–31.1 MiB`.
- **After MiniLM init + 1 embed:** `241.9 MiB` RSS (cold `3,245.8 ms`, warm `82.22 ms`).
- **After Reranker init + 1 score:** `343.6 MiB` RSS (cold `668.9 ms`).
- **After DeBERTa NLI init + 1 predict:** `336.6 MiB` RSS (cold `4,121.6 ms`, warm `38.96 ms`).
- **Sample synthetic E2E PDF:** `153,642 bytes` (`150.0 KiB`).
- **Docker image sizes:** *Not measured locally (`docker` not installed on this host).*

### 7.2 Recommended Specifications & Illustrative Cost (INR — Assumptions Only)
- **Recommended local / Docker host:** `2–4 vCPU`, `4 GB RAM` (`2 GB` minimum if NLI/reranker disabled), `5 GB` free disk (models + textbooks + backups).
- **Illustrative private single-user VM (e.g., 2 vCPU / 4 GB RAM):** Approx. **₹1,500–₹3,500/month** *(illustrative range only; no cloud infrastructure provisioned or billed)*.
- **Gemini API cost:** Depends on Google AI Studio tier (free quota available with rate limits; paid usage billed per token). Local upload, extraction, indexing, and search incur **₹0** API cost.

---

## SECTION 8 — SECURITY AND PRIVACY

See [`THREAT_MODEL.md`](security/THREAT_MODEL.md) and [`SECURITY_RISK_REGISTER.md`](security/SECURITY_RISK_REGISTER.md). Highlights: `/storage/images`-only mount, strict `IMAGES_DIR` endpoint containment, `HF_PINNED_REVISIONS`, HTTPS host allow-list on Wikimedia fetches, `redact_secrets()`, `trust: false` on KaTeX, consent-gated diagram vision, and `STUDYCRAFT_DISABLE_DOTENV=1` offline test isolation. Public multi-user deployment remains **BLOCKED** pending auth, RBAC, tenant isolation, distributed rate limiting, TLS reverse proxy, and parser sandboxing.

---

## SECTION 9 — LIMITATIONS AND FUTURE WORK

- **Implemented:** Full Phase 1–10 core roadmap (native app, Docker/Nginx/Compose scaffolding, CI workflows, security hardening, docs).
- **Pending / Unverified:** Docker container runtime verification (Docker not installed locally), live GitHub Actions execution, manual API key rotation confirmation, real-textbook human evaluation, live Gemini Phase 9.1/10 smoke test.
- **Not Implemented (Out of Scope):** Multi-user auth/RBAC, tenant isolation, OCR, quizzes/flashcards, chat history, subscriptions.
