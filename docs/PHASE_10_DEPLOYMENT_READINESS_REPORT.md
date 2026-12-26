# Phase 10 — Containerisation, CI/CD, Deployment Readiness, Technical Documentation & v1.0 Release Preparation Report

**Date:** 2026-12-27  
**Project:** StudyCraft AI (`C:\Users\basir\Desktop\StudyCraft\StudyCraft-AI`)  
**Release Candidate:** `v1.0.0-rc1` (single-user local scope)  
**Starting Git HEAD:** `efceedd Final corrective verification` (clean tree)

> **Key Rotation Notice:** Manual revocation/rotation of the previously exposed Gemini API key remains a **user responsibility**. This report does **not** confirm key rotation and performs **zero** live Gemini API calls.

---

## A. Phase 10 Implementation Status

Complete core roadmap infrastructure, CI/CD definitions, documentation consolidation, and release-candidate metadata implemented cleanly. Container runtime execution is **blocked** solely because Docker / Docker Desktop is **not installed** on this Windows host.

## B. Baseline Verification Results

- **Git working tree:** Clean at `efceedd` before Phase 10 changes.
- **Host & Runtimes:** Windows 11 (`10.0.26300`), `8` CPU cores, `15.6 GB` RAM (`3.2 GB` avail), `474.3 GB` disk (`268.2 GB` free), Python `3.14.7`, Node.js `v26.7.0`, npm `11.19.0`.
- **Docker / Compose:** **Not installed** (`where.exe docker` not found; `C:\Program Files\Docker\Docker\...` absent).
- **Phase 9.1 carried baseline:** `118/118` pytest (`85.2%` line / `81.5%` branch), `15/15` QA, `2/2` Playwright E2E (`0` console errors), `0` High Bandit, `0` secret matches.

## C. Deployment Options Comparison

Weighted score (`1` Poor – `5` Excellent):

| Criterion | Weight | Option A: Native Local | Option B: Local Docker Compose | Option C: Private Cloud / VM |
| --- | --- | --- | --- | --- |
| Team familiarity | 20% | `5` (1.00) | `4` (0.80) | `3` (0.60) |
| Scalability | 25% | `2` (0.50) | `3` (0.75) | `4` (1.00) |
| Implementation effort | 25% | `5` (1.25) | `4` (1.00) | `2` (0.50) |
| Cost (COGS) | 15% | `5` (0.75) | `5` (0.75) | `2` (0.30) |
| Support & maintenance | 15% | `3` (0.45) | `4` (0.60) | `3` (0.45) |
| **Total** | **100%** | **`3.95 / 5.00`** | **`3.90 / 5.00`** | **`2.85 / 5.00`** |

## D. Selected Deployment Architecture

**Option A (Native Local)** for immediate Windows usage without Docker Desktop, paired with **Option B (Local Docker Compose)** as the reproducible loopback-only (`127.0.0.1:8080`) release target once Docker Desktop is installed. Option C is deferred until auth/RBAC/tenancy/TLS exist.

## E. Backend Docker Configuration

Created [`backend/Dockerfile`](../backend/Dockerfile) and [`.dockerignore`](../.dockerignore):
- Base: `python:3.12-slim` (prebuilt Linux wheels for `onnxruntime`, `chromadb`, `pymupdf`; local dev verified on `3.14.7`).
- Non-root user `studycraft` (`UID/GID 10001`), minimal libs (`ca-certificates`, `curl`, `libgl1`, `libglib2.0-0`).
- **Single Uvicorn worker (`--workers 1`)**, no `--reload`, `--timeout-graceful-shutdown 30` (preserves process-local rate limiter and duplicate-upload hash locks).
- Persistent paths: `/data` (`sqlite.db`, `storage/*`) and `/models/huggingface` (`HF_HOME`, `HUGGINGFACE_HUB_CACHE`).
- `.dockerignore` excludes `.env*` (keeping examples), DBs, `storage/`, `real_corpus/`, `venv/`, `node_modules/`, `dist/`, `.git/`, and tests.
- **Image size:** *Blocked / Not measured (Docker not installed).*

## F. Frontend Docker Configuration

Created multi-stage [`frontend/Dockerfile`](../frontend/Dockerfile):
- Builder stage: `node:22-alpine`, `npm ci`, `ARG VITE_API_BASE_URL=/api` (same-origin proxy; **never** accepts `GEMINI_API_KEY`), `npm run build`.
- Runtime stage: `nginxinc/nginx-unprivileged:1.27-alpine` (`UID 101`, port `8080`), `/healthz` health check.
- **Image size:** *Blocked / Not measured (Docker not installed).*

## G. Reverse Proxy Configuration

Created [`frontend/nginx.conf`](../frontend/nginx.conf):
- Proxies `/api/` (with `proxy_buffering off`, `proxy_request_buffering off`, `180s` read/send timeouts, `client_max_body_size 55m`, preserving PDF `Range` requests) and `/storage/images/` ONLY.
- Explicitly blocks all other `/storage/` paths (`return 404;`) at the proxy edge.
- Adds security headers (`nosniff`, `SAMEORIGIN`, `Referrer-Policy`, `Permissions-Policy`) without an incompatible CSP that breaks KaTeX or PDF viewing.
- **Live proxy test:** *Blocked (Docker not installed).*

## H. Docker Compose Configuration

Created [`compose.yaml`](../compose.yaml) (YAML syntax validated via PyYAML):
- Internal `studycraft_internal` bridge network; backend **not** exposed to host.
- Frontend published strictly on **`127.0.0.1:${STUDYCRAFT_PORT:-8080}:8080`**.
- `depends_on: backend (service_healthy)`, `restart: unless-stopped`, named volumes `studycraft_data` and `studycraft_hf_cache`.
- `docker compose config` validation: *Blocked (Docker CLI absent); static YAML parse passed.*

## I. Persistent Storage Architecture

- `studycraft_data:/data` → `sqlite.db`, `storage/uploads/`, `storage/images/`, `storage/chromadb/`.
- `studycraft_hf_cache:/models/huggingface` → pinned ONNX model cache reused across restarts.
- Updated `_check_local_model_cache()` in [`backend/app/main.py`](../backend/app/main.py) to honor `HUGGINGFACE_HUB_CACHE` and `HF_HOME` (verified via temp-dir test `[CACHE CHECK OK]`).

## J. Model Reproducibility

Created [`backend/scripts/prefetch_models.py`](../backend/scripts/prefetch_models.py) using `HF_PINNED_REVISIONS` and verifying SHA-256 checksums for all 7 active runtime artifacts:
- Verified offline (`--local-only`): **`7/7 [OK]`** (`Xenova/all-MiniLM-L6-v2@751bff37182d`, `cross-encoder/ms-marco-MiniLM-L6-v2@233902d25c44`, `cross-encoder/nli-deberta-v3-xsmall@a15087641532`).

## K. Environment & Secret Management

- Created [`.env.docker.example`](../.env.docker.example) (placeholders only); updated [`.gitignore`](../.gitignore) to allow `!.env.docker.example` while ignoring real `.env.docker`.
- Runtime secret injection via `env_file` (`required: false`) — zero API keys baked into Docker image layers.
- Phase 10 secret scan across `20` created/modified files: **`0` matches**.

## L. CI/CD Workflow Implementation

Created 3 least-privilege (`permissions: contents: read`) GitHub Actions workflows (all YAML-validated):
- [`.github/workflows/backend-ci.yml`](../.github/workflows/backend-ci.yml): Python `3.12`, pinned model cache + prefetch SHA-256 check, offline QA (`STUDYCRAFT_DISABLE_DOTENV=1`), 14-suite pytest + line/branch XML coverage (`14`-day artifact), Bandit (`-lll`), `pip-audit` (report-only).
- [`.github/workflows/frontend-ci.yml`](../.github/workflows/frontend-ci.yml): Node `22`, `npm ci`, `oxlint`, `vite build`, `npm audit --audit-level=high`, Playwright Chromium E2E against isolated backend + Vite, failure traces (`7`-day retention).
- [`.github/workflows/container-validation.yml`](../.github/workflows/container-validation.yml): Compose check, Buildx builds (no push), Trivy report-only scans, isolated Compose smoke check (`127.0.0.1:18080`, verifies `/storage/uploads/test.pdf` returns `404`).
- *Note:* Third-party Actions use major version tags (no fabricated commit SHAs). Pin to verified SHAs once running on GitHub.

## M. Actual CI Execution Status

**Not Executed** — Workflows are authored and YAML-validated locally, not yet pushed or executed on GitHub Actions.

## N. Container Build Results

**Blocked** — Docker / Docker Desktop is not installed on this Windows host (`where.exe docker` not found).

## O. Container Smoke Test Results

**Blocked** — Steps 1–25 could not execute inside Docker due to missing Docker daemon. Equivalent **native** flows (`upload`, `dedup`, `extract`, `chunk`, `dense/sparse/hybrid`, `mocked notes`, `citations`, `PDF serve`, `figures`, `consent`, `delete`, `backup/restore`, `offline error`) are verified via `pytest` (`118/118`), `comprehensive_qa_suite.py` (`15/15`), and Playwright (`2/2`).

## P. Persistence Verification

- **Container restart/recreation:** **Blocked** (Docker absent).
- **Native DB/file/vector persistence:** **Passed** (`test_phase1_stability.py`, `test_phase9_1_validation.py`).

## Q. Backup and Restore Verification

- **Native quiesced backup & isolated restore:** **Passed** (`test_phase9_1_validation.py::test_06` — `sqlite.db` + `chroma.sqlite3` `PRAGMA integrity_check == ok`, exact doc/page/chunk/figure/FTS5/Chroma counts, working restored search).
- **Docker volume backup commands:** Documented in [`docs/SUPPORT_SOP.md`](SUPPORT_SOP.md); runtime test blocked (Docker absent).

## R. Resource Usage Measurements (Actual Local Host)

- Hardware: Windows 11, `8` CPU cores, `15.6 GB` RAM (`3.2 GB` avail), `474.3 GB` disk (`268.2 GB` free).
- Active 3-model ONNX cache: **`371.4 MiB`** (`MiniLM`: `86.9 MiB`, `Reranker`: `109.6 MiB`, `DeBERTa NLI`: `174.9 MiB`).
- Python RSS: idle `29.6–31.1 MiB` → MiniLM `241.9 MiB` (cold `3,245.8 ms`, warm `82.22 ms`) → Reranker `343.6 MiB` (cold `668.9 ms`) → DeBERTa NLI `336.6 MiB` (cold `4,121.6 ms`, warm `38.96 ms`).
- Representative PDF (`sample_e2e.pdf`): `150.0 KiB`.
- Docker image sizes: *Blocked (Docker absent).*

## S. Final Regression Results

| Check | Status | Exact Result |
| --- | --- | --- |
| Complete backend `pytest` (`14` suites, single isolated run) | **Passed** | **`118 passed, 0 failed, 0 skipped, 3 warnings`** (`139.83s`) |
| Coverage (`--cov=app --cov-branch`) | **Passed** | **`85.2%` line** (`4,998/5,866`), **`81.4%` branch** (`1,623/1,994`), **`82%` combined** |
| Model prefetch `--local-only` SHA-256 check | **Passed** | **`7/7 [OK]`** |
| `HUGGINGFACE_HUB_CACHE` readiness override check | **Passed** | **`[CACHE CHECK OK]`** |
| YAML syntax validation (`compose.yaml` + 3 workflows) | **Passed** | **`4/4 [YAML OK]`** |
| Bandit (`bandit -r app -ll -q`) | **Passed** | **`0` High, `15` Medium, `10` Low** (`0` `B615`, `0` `#nosec`) |
| Frontend `oxlint` / `vite build` | **Passed** | **`0 warnings, 0 errors`** / **built in `1.68s`** |
| Phase 10 secret scan (`20` files) | **Passed** | **`0` matches** |
| `comprehensive_qa_suite.py` *(Phase 9.1 unchanged code)* | **Carried Pass** | **`15/15 PASSED`** |
| Playwright E2E *(Phase 9.1 unchanged frontend)* | **Carried Pass** | **`2 passed (57.2s)`, `0` console errors** |
| Live Gemini smoke test | **Not Run** | Awaits user key-rotation confirmation & authorization |
| Docker builds & smoke tests | **Blocked** | Docker not installed on host |
| GitHub Actions execution | **Not Run** | Not pushed / triggered yet |

## T. Dependency Security Findings

Unchanged from Phase 9.1 live audits (`pip-audit`: `14` entries across `pillow 13.0.0`, `chromadb 1.5.9`, `orjson 3.13.0`, `"fixes": []`; `npm audit`: `4` low `GHSA-238p-pmpm-9mq7` nested `katex <0.18.2`, breaking downgrade only). Created [`backend/requirements-lock.txt`](../backend/requirements-lock.txt) (`pip freeze`) and expanded [`backend/requirements-dev.txt`](../backend/requirements-dev.txt).

## U. Technical Design Document

Created [`docs/TECHNICAL_DESIGN_DOCUMENT.md`](TECHNICAL_DESIGN_DOCUMENT.md) (Sections 1–9, Mermaid diagrams, weighted comparison, schemas, sequences, illustrative INR costs).

## V. Support SOP

Created [`docs/SUPPORT_SOP.md`](SUPPORT_SOP.md) (Parts A–E, Sev 1–4 targets, `16` runbooks, postmortem & maintenance checklist; no invented email addresses).

## W. Five-Document Traceability Status

Consolidated in [`docs/INDEX.md`](INDEX.md): 4 of 5 formal documents complete (`UX Mockup`, `Test Case Document`, `TDD`, `Support SOP`); **PRD unavailable in repo** (documented honestly without fabricated IDs).

## X. README & Demonstration Guide

- Updated [`README.md`](../README.md) with problem/solution, architecture diagram, measured evaluation results (synthetic vs real-textbook clearly separated), screenshots, native & Docker setup, test commands, and limitations.
- Created [`docs/DEMO_GUIDE.md`](DEMO_GUIDE.md) (5–8 min recruiter walkthrough + clearly labeled offline mocked fallback).

## Y. Release Candidate Preparation

- Version aligned to **`v1.0.0-rc1`** (`compose.yaml`, `CHANGELOG.md`, `README.md`, `TDD`, `SUPPORT_SOP.md`; FastAPI `version="1.0.0"` unchanged).
- Created [`CHANGELOG.md`](../CHANGELOG.md) and [`docs/THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) (flags PyMuPDF AGPL-3.0 / commercial dual licence and missing root `LICENSE`).

## Z. Files Created and Modified

- **Created:** `.dockerignore`, `.env.docker.example`, `compose.yaml`, `CHANGELOG.md`, `backend/Dockerfile`, `backend/requirements-lock.txt`, `backend/scripts/prefetch_models.py`, `frontend/Dockerfile`, `frontend/nginx.conf`, `.github/workflows/backend-ci.yml`, `.github/workflows/frontend-ci.yml`, `.github/workflows/container-validation.yml`, `docs/TECHNICAL_DESIGN_DOCUMENT.md`, `docs/SUPPORT_SOP.md`, `docs/INDEX.md`, `docs/DEMO_GUIDE.md`, `docs/THIRD_PARTY_NOTICES.md`, `docs/PHASE_10_DEPLOYMENT_READINESS_REPORT.md`
- **Modified:** `.gitignore`, `backend/app/main.py`, `backend/requirements-dev.txt`, `README.md`

## AA. Remaining Blockers & Residual Risks

1. Manual confirmation of Gemini API key revocation/rotation (user action).
2. Docker Desktop not installed on current Windows machine (blocks local container build/smoke verification).
3. GitHub Actions workflows not yet executed remotely.
4. Real-textbook human evaluation pending.
5. Upstream unfixed advisories (`orjson 3.13.0`, `chromadb 1.5.9`, `pillow 13.0.0`, nested `katex <0.18.2`).
6. No root `LICENSE` file; PyMuPDF AGPL-3.0 review needed before redistribution/hosting.

## AB. Release Readiness Decisions

| Gate | Decision | Basis |
| --- | --- | --- |
| **A. Native local single-user release** | **READY (Conditional on key rotation)** | `118/118` pytest, `15/15` QA, `2/2` Playwright (`0` errors), `0` High Bandit, `0` secret hits, verified backup/restore. |
| **B. Docker local single-user release** | **CONDITIONAL / BLOCKED** | Files complete & YAML-validated; runtime build/smoke tests not yet run (Docker missing). |
| **C. Controlled academic pilot** | **CONDITIONAL** | Needs real-textbook human eval, `orjson` monitoring, quiesced backup schedule, key rotation. |
| **D. Private single-user deployment** | **CONDITIONAL / NOT YET TESTED** | Needs Docker/VM verification, VPN/firewall restriction, HTTPS proxy, key rotation. |
| **E. Public multi-user deployment** | **BLOCKED (FAIL)** | Missing auth, RBAC, tenant isolation, distributed rate limiting, TLS reverse proxy, parser sandboxing, monitoring. |

## AC. Exact Local Startup Instructions

- **Native (Windows PowerShell):** See `README.md` → *Native Local Setup* (`uvicorn app.main:app --reload --host 127.0.0.1 --port 8000` + `npm.cmd run dev`).
- **Docker Compose (once Docker Desktop is installed):**
  ```powershell
  Copy-Item .env.docker.example .env.docker
  docker compose --env-file .env.docker config -q
  docker compose --env-file .env.docker up -d --build
  # Open http://127.0.0.1:8080
  ```

## AD. Recommended Manual Git Release Commands *(Not Executed)*

```powershell
git status
git add -A
git commit -m "Phase 10: containerisation, CI/CD workflows, TDD, SOP, and v1.0.0-rc1 release prep"
git push origin main
# Only after Docker verification & key rotation confirmation:
git tag -a v1.0.0-rc1 -m "StudyCraft AI v1.0.0-rc1 (local single-user release candidate)"
git push origin v1.0.0-rc1
```

## AE. Future Development Recommendations

1. Install Docker Desktop (or push to run `container-validation.yml`) to verify image sizes, Nginx proxy, and volume persistence.
2. Complete real-textbook human evaluation using `docs/evaluation/HUMAN_EVALUATION_WORKSHEET.md`.
3. Select a repository `LICENSE` (review PyMuPDF AGPL-3.0 obligations first).
4. Pin GitHub Actions to verified commit SHAs.
5. Clear remaining 3 deprecation warnings (`import pymupdf`, `HTTP_413_CONTENT_TOO_LARGE`).
6. Separately architect auth, RBAC, tenant isolation, Redis rate limiting, and parser sandboxing if multi-user hosted deployment is ever desired.
