# Changelog — StudyCraft AI

All notable changes to StudyCraft AI follow [Keep a Changelog](https://keepachangelog.com/) conventions and [Semantic Versioning](https://semver.org/).

## [1.0.0-rc1] — 2026-12-27 (Release Candidate — Local Single-User Scope)

> **Release status:** Local single-user release candidate. **NOT** approved for public multi-user deployment (no auth, RBAC, tenant isolation, or distributed rate limiting). Docker image builds/smoke tests pending Docker installation on the local Windows host.

### Added (Phase 10 — Containerisation, CI/CD & Release Preparation)
- `backend/Dockerfile`, `frontend/Dockerfile` (multi-stage Nginx unprivileged), `frontend/nginx.conf` (same-origin reverse proxy), `compose.yaml` (loopback `127.0.0.1:8080`), `.dockerignore`, and `.env.docker.example`.
- `backend/scripts/prefetch_models.py` for controlled download & SHA-256 verification of pinned Hugging Face ONNX artifacts.
- `backend/requirements-lock.txt` snapshot of verified installed Python packages; expanded `backend/requirements-dev.txt`.
- GitHub Actions workflows: `.github/workflows/backend-ci.yml`, `frontend-ci.yml`, and `container-validation.yml`.
- `_check_local_model_cache()` in `backend/app/main.py` now respects `HUGGINGFACE_HUB_CACHE` and `HF_HOME`.
- Documentation suite: `docs/TECHNICAL_DESIGN_DOCUMENT.md`, `docs/SUPPORT_SOP.md`, `docs/INDEX.md`, `docs/DEMO_GUIDE.md`, `docs/THIRD_PARTY_NOTICES.md`, `docs/PHASE_10_DEPLOYMENT_READINESS_REPORT.md`, and this `CHANGELOG.md`.

### Fixed & Hardened (Phase 9 & 9.1)
- Removed external Google Fonts `<link>` tags from `frontend/index.html` (`0` offline console errors in Playwright).
- Pinned immutable 40-char Hugging Face commit SHAs (`HF_PINNED_REVISIONS`); eliminated all `6` Bandit `B615` findings (`21 → 15` Medium, `0` High).
- Restricted static mount to `/storage/images` only and enforced `IMAGES_DIR` containment on `/api/images/{id}/file`.
- Added HTTPS host allow-list check (`en.wikipedia.org`, `commons.wikimedia.org`) and `2 MB` payload read cap on Wikimedia calls.
- Added security headers middleware, explicit CORS allow-list, safe request logging, `redact_secrets()`, PDF page/char limits, and single-process sliding-window rate limiting (`HTTP 429` + `Retry-After`).
- Added online SQLite + ChromaDB `chroma.sqlite3` backup/restore utility (`backend/app/core/backup.py`) with SHA-256 manifests and `PRAGMA integrity_check`.
- Added `backend/tests/conftest.py` (rate-limiter reset per test), `test_phase9_security.py`, `test_phase9_reliability.py`, and `test_phase9_1_validation.py` (`118/118` single-run pytest).

### Prior Roadmap Phases (1–8)
- **Phase 8:** Simple vs Advanced study modes, `SettingsModal.jsx`, collapsible sidebar, library search/filter, lazy-loaded code splitting (`-64.7%` initial JS), responsive light/dark themes, Playwright E2E.
- **Phase 7:** Unified offline RAG evaluation framework (`156` questions + open-licensed textbooks `Think OS` & `CNP3-2021`), length-bucketed batching (`-27.6%` embedding time).
- **Phase 6:** Raster + vector figure extraction, spatial captioning, isolated `textbook_figures` index, opt-in consent-gated Gemini vision explanations.
- **Phase 5:** Claim extraction, canonical source ID validation, local DeBERTa NLI verification (advisory), PyMuPDF source highlighting, KaTeX math rendering (`trust: false`).
- **Phase 4:** Seven academic answer modes and versioned prompt management (`prompt_service.py`).
- **Phase 3A–3C:** SQLite FTS5 BM25 sparse retrieval, hybrid RRF, local ONNX cross-encoder reranking (`ms-marco-MiniLM-L6-v2`), query normalization/expansion, multi-query fusion, deduplication, MMR, adaptive pooling, context token budgeting.
- **Phase 2A–2C:** SHA-256 duplicate detection, metadata extraction, raw/cleaned text separation, chapter/section detection, structure- & token-aware chunking (`Xenova/all-MiniLM-L6-v2`).
- **Phase 1:** Repository stability audit, import/startup fixes, environment standardization, regression baseline.

### Known Limitations
- Single-user local architecture (no auth, RBAC, tenant isolation, or distributed rate limits).
- Unfixed upstream advisories: `orjson 3.13.0` (`PYSEC-2026-4403`–`4406`), `pillow 13.0.0` (`CVE-2026-137940`, unused `ImageMath`), `chromadb 1.5.9` (`PYSEC-2026-311`/`3813`–`3815`, unused HTTP server/`SimpleRBAC`), nested `katex <0.18.2` (`GHSA-238p-pmpm-9mq7`, low, mitigated by `trust: false`).
- Real-textbook human evaluation and manual API key rotation confirmation remain pending.
