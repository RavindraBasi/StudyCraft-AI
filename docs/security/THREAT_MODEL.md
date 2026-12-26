# StudyCraft AI — Threat Model (Phase 9)

> **Scope notice:** StudyCraft AI is a **single-user, local academic study assistant** bound to `127.0.0.1` by default. It does **not** implement multi-user authentication, role-based authorization, tenant isolation, or distributed rate limiting. Do **not** deploy it as a public multi-user service without completing the public-deployment prerequisites listed in [`docs/PHASE_09_SECURITY_HARDENING_REPORT.md`](../PHASE_09_SECURITY_HARDENING_REPORT.md).

## 1. System Assets

| Asset | Location | Sensitivity | Impact if Compromised |
| --- | --- | --- | --- |
| Uploaded PDF textbooks | `backend/storage/uploads/` | Medium–High (copyrighted/private study material) | Unauthorized disclosure or copyright exposure |
| Extracted raster & vector figures | `backend/storage/images/` | Medium (derived from user PDFs) | Exposure of private textbook diagrams |
| SQLite metadata, pages, chunks, FTS5 index | `backend/sqlite.db` | Medium (full extracted textbook text & metadata) | Disclosure, tampering, or corruption of study corpus |
| ChromaDB persistent vectors | `backend/storage/chromadb/` | Medium (chunk texts + embeddings + metadata) | Disclosure, vector poisoning, or retrieval denial |
| Gemini API credentials | `backend/.env` (`GEMINI_API_KEY`) or session-only UI input | **Critical** (billable external credential) | Quota theft, unauthorized charges, account abuse |
| Student questions & generated notes | In-memory request/response only (no server-side history DB) | Low–Medium | Privacy leakage via verbose logs or external APIs |
| Local ONNX model cache | `%USERPROFILE%\.cache\huggingface\hub` | Low (public models) | Supply-chain tampering if unpinned download intercepted |

## 2. Entry Points & Attack Surfaces

| Entry Point | Protocol / Interface | Trust Boundary | Primary Threats |
| --- | --- | --- | --- |
| React SPA (`localhost:5173`) | Browser DOM, React Markdown + KaTeX | Untrusted LLM output & PDF-derived text → Browser | XSS, malicious links (`javascript:`), clickjacking |
| `POST /api/documents/upload` | Multipart HTTP upload | External/user PDF → Backend parsers (`pypdf`, PyMuPDF, Pillow) | Malformed/oversized PDF DoS, decompression bombs, path traversal, disguised files |
| `GET /api/documents/{id}/pdf` | HTTP `FileResponse` | Client ID → Filesystem | Path traversal (`../`), serving files outside `UPLOAD_DIR` |
| `GET /api/documents/{id}/pages/{n}/highlight` | HTTP JSON + PyMuPDF search | Query text → PyMuPDF search | Excess query length, CPU amplification |
| `POST/GET /api/documents/search` | HTTP JSON / query string | User query → SQLite FTS5, ChromaDB, ONNX reranker | FTS5 syntax injection, oversized query, resource exhaustion |
| `POST /api/notes/generate` | HTTP JSON | Student prompt + untrusted PDF chunks → Gemini API → UI | Prompt injection, indirect PDF injection, API key leakage, unbounded token/cost consumption |
| `GET /api/images/web` | HTTP query string | User query → Wikimedia/Wikipedia HTTPS APIs | External response bloat, malformed URLs, outbound privacy leakage |
| `POST /api/images/{id}/explain` | HTTP JSON (opt-in consent) | Extracted image bytes + prompt → Gemini Vision API | Unconsented private-image egress, API key exposure, rate abuse |
| `/storage/images/*` | FastAPI `StaticFiles` | Local HTTP → `IMAGES_DIR` only | Previously `/storage` exposed raw PDFs & `chroma.sqlite3` (**FIXED in Phase 9**) |

## 3. Trust Boundaries

```mermaid
flowchart LR
    User["Local User / Browser"] -->|"HTTP 127.0.0.1 (No Auth)"| SPA["React 19 + Vite SPA"]
    SPA -->|"CORS-restricted JSON / Multipart"| API["FastAPI Backend (127.0.0.1:8000)"]
    API -->|"Parameterized SQL / FTS5"| DB["SQLite (sqlite.db)"]
    API -->|"Embedded PersistentClient"| Chroma["ChromaDB (storage/chromadb)"]
    API -->|"Contained Path + Magic Bytes"| FS["storage/uploads & storage/images"]
    API -->|"Local CPU Inference"| ONNX["ONNX Runtime (MiniLM / Reranker / DeBERTa NLI)"]
    API -->|"HTTPS (Explicit API Key)"| Gemini["Google Gemini API"]
    API -->|"HTTPS (Read-capped 2 MB)"| Wiki["Wikimedia / Wikipedia API"]
```

## 4. Threat Actors Considered

1. **Malicious or malformed document author:** Supplies a crafted PDF (huge page count, deeply nested objects, embedded prompt-injection text, invalid magic bytes, path-traversal filename).
2. **Untrusted local network / browser tab:** Attempts cross-origin requests via permissive CORS, embeds the UI in an iframe, or probes `/storage/*` for raw files.
3. **Hostile LLM response / indirect prompt injection:** Textbook text instructs Gemini to ignore grounding rules, fabricate citations, emit `<script>`/`javascript:` links, or leak system prompt fragments.
4. **Accidental operator error / repository leak:** Commits `.env` or pastes an API key into a tracked template (confirmed & remediated in `.env.example` during Phase 9!).
5. **Upstream dependency vulnerability:** Transitive or direct package flaw (`pillow`, `chromadb`, `orjson`, `katex`).

## 5. OWASP Mapping Summary (Web, API & LLM Top 10)

| Category | StudyCraft AI Exposure | Key Controls / Status |
| --- | --- | --- |
| **A01 / API1 Broken Access Control** | **Architectural gap for multi-user**; single-user local only | Bound to `127.0.0.1`; public multi-user deployment **BLOCKED** pending auth/authz/tenant isolation |
| **A02 Cryptographic / Secret Exposure** | High if key leaks in git/logs | `redact_secrets()` on error responses; `backend/.env` gitignored; `.env.example` sanitized; key rotation recommended; HTTPS required outside localhost |
| **A03 Injection (SQL/FTS5/Path/XSS)** | PDF filenames, FTS5 queries, Markdown/LaTeX output | SQLAlchemy parameterized queries; FTS5 token quoting; `resolve_contained_path()`; `react-markdown` without raw HTML; `rehypeKatex` `trust: false`; `http(s)`-only `source_url` links |
| **A04 / API4 Resource Exhaustion** | Large PDFs, burst uploads/notes/search calls | `MAX_FILE_SIZE_MB=50`, `MAX_PDF_PAGES=1500`, `MAX_EXTRACTED_CHARS=5M`, schema `max_length` bounds, `SlidingWindowRateLimiter` (single-process HTTP `429` + `Retry-After`) |
| **A05 Security Misconfiguration** | Broad `/storage` static mount & CORS headers | **Fixed:** mounted `/storage/images` only; explicit CORS methods/headers; security headers middleware (`nosniff`, `SAMEORIGIN`, `Referrer-Policy`, `Permissions-Policy`) |
| **A06 Vulnerable Components** | `pip-audit` (14 advisories) & `npm audit` (4 low `katex`) | Documented with practical-exposure analysis in [`SECURITY_RISK_REGISTER.md`](SECURITY_RISK_REGISTER.md); no destructive force-upgrades |
| **A10 / API7 SSRF** | Outbound requests go only to hardcoded Wikimedia/Wikipedia & Gemini SDK endpoints | No user-supplied URL fetching; Wikimedia JSON reads capped at `2 MB` |
| **LLM01 Prompt Injection** | Textbook excerpts may contain adversarial instructions | Delimited prompt templates (`prompt_service.py`), explicit grounding instruction treating excerpts as untrusted data, post-generation citation ID validation |
| **LLM02 Improper Output Handling** | Gemini returns arbitrary Markdown/LaTeX | No `dangerouslySetInnerHTML`, no `innerHTML`, `rehypeKatex` `trust: false`, Playwright XSS regression test |
| **LLM06 Excessive Agency / Sensitive Disclosure** | Single-user RAG with opt-in vision | No tool-execution/shell-execution agency; diagram vision gated behind explicit consent checkbox; API keys masked and never stored in browser storage |
| **LLM10 Unbounded Consumption** | Repeated `/api/notes/generate` or `/explain` calls | Rate limiting (`RATE_LIMIT_NOTES_PER_MIN=20`), `context_token_budget <= 16000`, `GEMINI_MAX_OUTPUT_TOKENS=2048`, `GEMINI_TIMEOUT_SECONDS=60` |
