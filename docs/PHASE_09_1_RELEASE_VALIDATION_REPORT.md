# Phase 9.1 — Final Corrective Fixes, Regression Verification & Release Validation Report

**Date:** 2026-12-26  
**Project:** StudyCraft AI (`C:\Users\basir\Desktop\StudyCraft\StudyCraft-AI`)  
**Previous Report:** [`PHASE_09_SECURITY_HARDENING_REPORT.md`](PHASE_09_SECURITY_HARDENING_REPORT.md)

> **Scope & Honesty Notice:** Focused corrective validation only — no new product features, no UI redesign, no RAG/model changes, no automatic commits or pushes, and no live Gemini API calls. No PRD file exists in the repository; requirements trace to implemented Phase 1–9 specifications.

---

## A. Implementation Status

| Corrective Area | Status | Evidence |
| --- | --- | --- |
| Offline Google Fonts dependency removal | **Completed & Verified** | Removed 3 `<link>` tags from `frontend/index.html`; Playwright E2E `2/2` passed with `0` console errors offline |
| Hugging Face immutable model revision pinning | **Completed & Verified** | Added `HF_PINNED_REVISIONS` (40-char SHAs from local cache); Bandit `B615` dropped `6 → 0` |
| Strict `IMAGES_DIR` path containment & external host allow-list | **Completed & Verified** | Hardened `_resolve_secure_image_path` (`images.py`) and `_assert_allowed_api_url` (`image_service.py`) |
| Safe exception logging (`images.py`) | **Completed & Verified** | Removed raw `query=%r` from web-image error log |
| Quiesced multi-store backup + `chroma.sqlite3` online backup | **Completed & Verified** | Enhanced `backup.py` with `PRAGMA integrity_check` and `consistency_mode`; verified cross-store counts + live search on isolated restore |
| Complete single-run backend regression suite (`14` suites) | **Completed & Verified** | **`118 passed, 0 failed, 0 skipped, 3 warnings`** (`184.56s`), `85.2%` line / `81.5%` branch / `82%` combined coverage |
| Isolated offline QA suite | **Completed & Verified** | **`15/15 PASSED`** (`STUDYCRAFT_DISABLE_DOTENV=1`) |
| Complete Playwright E2E (offline, managed Chromium) | **Completed & Verified** | **`2 passed (57.2s)`**, `0` console errors |
| Live Gemini smoke test | **Not Run** | Awaits explicit user confirmation of key rotation and authorization for live paid API calls |

---

## B. Secret Hygiene Verification

Safe regex scan (`AIza...`, `AQ....`, `sk-...`, private key headers; **never printing matched values**):

| Target | Files / Commits Scanned | Matches |
| --- | --- | --- |
| Tracked working-tree files (`git ls-files`) | `158` files | **`0` (NONE)** |
| Frontend production bundle (`frontend/dist/`) | `10` files | **`0` (NONE)** |
| Documentation & evaluation artifacts (`docs/`, `backend/evaluation/results/`) | `31` files | **`0` (NONE)** |
| Accessible Git history (`git rev-list --all`, `--no-textconv`) | `16` commits | **`0` (NONE)** |

- `backend/.env` is verified gitignored (`.gitignore:33:backend/.env`).
- `.env.example` contains placeholder values only (`GEMINI_API_KEY=your_gemini_api_key_here`).
- Offline tests enforce `STUDYCRAFT_DISABLE_DOTENV=1` and `GEMINI_API_KEY=""`.
- **Important:** API key revocation and rotation in Google AI Studio are **manual user responsibilities**. This report does **not** claim rotation has occurred.

---

## C. Offline Font Dependency Resolution

- **Root cause:** `frontend/index.html` lines 8–10 loaded `fonts.googleapis.com` / `fonts.gstatic.com`, causing `net::ERR_NAME_NOT_RESOLVED` in offline Playwright verification.
- **Fix (Option B — System Font Stack):** Removed all three external Google Fonts `<link>` tags from [`frontend/index.html`](../frontend/index.html). `frontend/src/index.css` already defines a clean native stack (`-apple-system, BlinkMacSystemFont, 'SF Pro Display', 'SF Pro Text', 'Inter', system-ui, sans-serif` and monospace fallback).
- **Bundle effect:** `dist/index.html` reduced from `0.85 kB` → **`0.50 kB`** (`0.33 kB` gzip). Zero redistribution-license files required, zero network dependency at startup.
- **Visual verification:** Re-inspected [`03_notes_table_katex_dark.png`](screenshots/03_notes_table_katex_dark.png) and [`04_notes_light_theme.png`](screenshots/04_notes_light_theme.png) — both Dark and Light themes remain crisp and intact.

---

## D. Complete Backend Regression Results (Single Run)

Executed **all 14 suites in one uninterrupted run** inside isolated temp storage (`STUDYCRAFT_DISABLE_DOTENV=1`, `GEMINI_API_KEY=""`):

- **Note on root cause discovered during first Phase 9.1 run:** Adding `enforce_rate_limit(request, "upload", 30)` caused cross-test `HTTP 429` bleed when all 14 suites executed within ~62 s from `testclient` (15 false failures). Fixed cleanly by adding [`backend/tests/conftest.py`](../backend/tests/conftest.py) (`autouse=True` reset of the in-memory `rate_limiter` between tests), leaving production rate limiting **100% enabled**.
- **Final single execution:**
  - Collected: **`118`**
  - Passed: **`118`**
  - Failed: **`0`**
  - Skipped: **`0`**
  - Warnings: **`3`**
    1. `chromadb/telemetry/opentelemetry/__init__.py:128` — `DeprecationWarning: 'asyncio.iscoroutinefunction'` (upstream, Python 3.14)
    2. `fitz/__init__.py:17` — `FutureWarning: The fitz API is deprecated` (from `import fitz` in `test_phase9_1_validation.py`)
    3. `fastapi/routing.py:389` — `StarletteDeprecationWarning: 'HTTP_413_REQUEST_ENTITY_TOO_LARGE'`
  - Duration: **`184.56s` (`0:03:04`)**

---

## E. Line and Branch Coverage

From the same single `pytest --cov=app --cov-branch` execution:

| Metric | Covered / Total | Percentage |
| --- | --- | --- |
| **Line (statement) coverage** | `4,993 / 5,859` (`866` missed) | **`85.2%`** |
| **Branch coverage** | `1,621 / 1,990` (`369` partial) | **`81.5%`** |
| **Combined `pytest-cov` `Cover`** | — | **`82%`** |
| Modules at `100%` | `3` files | — |

Lowest modules: `image_service.py` (`51%`, unmocked live Wikimedia paths), `api/images.py` (`64%`), `chunking_service.py` (`68%`). Key security/core modules: `main.py` (`96%`), `api/notes.py` (`96%`), `prompt_service.py` (`96%`), `migrations.py` (`91%`), `schemas.py` (`99%`), `security.py` (`85%`), `backup.py` (`85%`).

---

## F. Comprehensive QA Results

`comprehensive_qa_suite.py` (isolated temp storage, `STUDYCRAFT_DISABLE_DOTENV=1`, `GEMINI_API_KEY=""`):
- **`15/15 STEPS PASSED`** (upload, extraction, chunking, vector storage, retrieval, missing-key safe handling, source citations, invalid PDF rejection, empty query rejection, out-of-domain low relevance, 404 handling, JSON error schema, deletion + vector cleanup).

---

## G. Complete Playwright E2E Results

Executed against isolated temp FastAPI (`:8013`) and Vite dev server (`:5181`), managed Chromium headless:
- **Passed:** **`2 / 2` (`57.2s`)**
  1. `full student workflow, responsive checks, accessibility & screenshots` — **Passed (`48.8s`)**: startup, online indicator, no Suggested Topics, Simple mode default, invalid `.txt` rejection, real PDF upload, duplicate detection, metadata expand & library filter, all 7 modes, Advanced drawer & Settings modal (`Escape`, masked session-only key not persisted), Dense/Sparse/Hybrid search + ranking diagnostics, mocked Markdown table + KaTeX + advisory NLI, Dark & Light themes, Diagrams gallery + Lightbox consent gate, Raw Textbook viewer, sidebar collapse, 6 responsive viewports (`360–1920 px`), XSS payload check (`{ executed: false, scriptTags: 0, jsLinks: 0 }`), mocked `429` error preserving question, textbook deletion cleanup, and **`0` unexpected console errors**.
  2. `backend unavailable shows clear error banner` — **Passed (`3.0s`)**.

---

## H. Model Revision Pinning

Verified directly against `%USERPROFILE%\.cache\huggingface\hub` (`refs/main` + snapshot files + SHA-256) and pinned in `HF_PINNED_REVISIONS` ([`backend/app/core/config.py`](../backend/app/core/config.py)):

| Repository ID | Immutable Revision SHA | Primary Runtime Artifact | Size (bytes) | SHA-256 | License (Prior Phase Audit) |
| --- | --- | --- | --- | --- | --- |
| `Xenova/all-MiniLM-L6-v2` | `751bff37182d3f1213fa05d7196b954e230abad9` | `onnx/model.onnx` | `90,387,606` | `759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e` | Apache-2.0 (upstream MiniLM; Xenova card metadata unverified online) |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | `233902d25c440f23af6f7d6e94d2946bac0bee0a` | `onnx/model.onnx` | `91,011,230` | `5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a` | `apache-2.0` (`card_data`, Phase 3B) |
| `cross-encoder/nli-deberta-v3-xsmall` | `a150876415327c80daeff35ca6f68f5ed8cf5c24` | `onnx/model_quint8_avx2.onnx` | `87,377,068` | `21b14751a95520953bfcc607ceeb617de7cbeaeb6d60f4c8966716c743985337` | `apache-2.0` (`card_data`, Phase 5) |
| `Xenova/nli-deberta-v3-small` *(cached eval)* | `6bc2a55c7c0f7e2bc68de60bb248e523e2612abb` | `onnx/model_int8.onnx` | `160,932,259` | `fda286f22872be2ac08f2d08d18465fb39a630aef496ca1c148da804a1f26f0e` | Not active runtime default |

Offline cached reuse is preserved (`local_files_only=True` tried first). No additional visual model is used.

---

## I. Dependency Audit Results (Live)

| Tool | Result | Reachability & Fix Status |
| --- | --- | --- |
| **`pip-audit -r requirements.txt`** (live) | **`14` advisory entries across `3` packages**, **`"fixes": []`** | `pillow 13.0.0` (`CVE-2026-137940` / `GHSA-rr9w-vmjp-9cg9`: `ImageMath` — **unused**); `chromadb 1.5.9` (`PYSEC-2026-311` x2, `3813`, `3814`, `3815` / `CVE-2026-45829`–`45833`: HTTP server/`SimpleRBAC` — **unused**, embedded `PersistentClient` only); `orjson 3.13.0` (`PYSEC-2026-4403`–`4406` x2 feeds / `CVE-2026-111182`, `111186`, `111189`: **unfixed upstream** transitive dependency). |
| **`npm audit --json`** (live) | **`4` low, `0` moderate, `0` high, `0` critical** | `GHSA-238p-pmpm-9mq7` (CWE-807, CVSS `0`): nested `katex` (`>=0.11.0 <0.18.2`) inside `micromark-extension-math` & `rehype-katex` (`package.json` top-level `katex` is `^0.19.2`). Available npm fix is a **semver-major breaking downgrade** (`rehype-katex@1.2.0` / `remark-math@3.0.1`), therefore NOT applied. Mitigated by `trust: false` and no raw HTML rendering. |

---

## J. Static Analysis Findings

- **`bandit -r app -ll -q`** (`10,154` LOC): **`0` High, `15` Medium** (down from `21` — **all `6` `B615` eliminated**), **`10` Low**, **`0` `#nosec` suppressions**.
  - `13` `B608` (Low confidence): static allowlisted SQL identifiers (`FTS_TABLE_NAME`, hardcoded migration keys, `ACTIVE_DOCUMENT_STATUSES`) with parameterized values.
  - `2` `B310` (High confidence): `urllib.request.urlopen` on Wikipedia/Wikimedia HTTPS endpoints now preceded by `_assert_allowed_api_url` host/scheme guard and `2 MB` read cap.
- **`ruff check app --statistics`**: **`1,109` notices** (mostly style modernization: `572` `UP006`, `328` `UP045`, `80` `UP035`; `47` `BLE001`, `19` `B008`, `18` `I001`, `10` `F401`; zero syntax errors). No destructive bulk refactor performed.

---

## K. Backup and Restore Verification

Enhanced [`backend/app/core/backup.py`](../backend/app/core/backup.py) to use SQLite online `Connection.backup()` + `PRAGMA integrity_check` for **both** `sqlite.db` and `storage/chromadb/chroma.sqlite3`, skip transient `-wal`/`-shm` sidecars, exclude `.env`/`.key`/`.pem`, and record `consistency_mode` (`quiesced` vs `online_best_effort`).

Verified end-to-end in `test_phase9_1_validation.py::test_06_quiesced_backup_and_isolated_restore_consistency`:
- `sqlite.db` integrity check: `ok`
- Document count, page count, chunk count, figure count, sparse `chunks_fts` count: **exact match** after isolated restore
- Sparse FTS5 `MATCH "handshake"` query on restored DB: **>=1 hit**
- Restored ChromaDB `PersistentClient` dense vector count (`textbook_chunks`): **exact match** + live `query_texts` returned **>=1 hit**
- Restored `textbook_figures` index verified when figures extracted

---

## L. Security Coverage Gaps Addressed

Added [`backend/tests/test_phase9_1_validation.py`](../backend/tests/test_phase9_1_validation.py) (`6` new tests):
1. Symlink / junction escape blocked by `resolve_contained_path`.
2. Strict `IMAGES_DIR` confinement in `/api/images` (`uploads/*.pdf` and `chromadb/chroma.sqlite3` rejected).
3. Backend consent enforcement (`POST /api/images/{id}/explain` with `consent_external_transfer=false` → HTTP `400`, Gemini never called).
4. Immutable 40-hex-char SHA pinning verified for all 3 active Hugging Face models.
5. Concurrent duplicate uploads (`ThreadPoolExecutor`, 2 workers) produce exactly 1 active record (`[False, True]`) + deleted doc excluded from dense, sparse, and hybrid search.
6. Quiesced multi-store backup & isolated restore consistency verification.

---

## M. Live Gemini Smoke-Test Status

**Not Run.** Pending explicit user confirmation that the previously exposed Gemini API key has been revoked/rotated and authorization for bounded live API calls using synthetic content.

---

## N. Files Created and Modified (Phase 9.1)

- **Created:** `backend/tests/conftest.py`, `backend/tests/test_phase9_1_validation.py`, `docs/PHASE_09_1_RELEASE_VALIDATION_REPORT.md`
- **Modified:** `frontend/index.html`, `backend/app/core/config.py`, `backend/app/core/backup.py`, `backend/app/services/vector_service.py`, `backend/app/services/reranking_service.py`, `backend/app/services/citation_verification_service.py`, `backend/app/services/image_service.py`, `backend/app/api/images.py`, `docs/PHASE_09_SECURITY_HARDENING_REPORT.md`, `docs/security/SECURITY_RISK_REGISTER.md`, `docs/security/BACKUP_AND_RECOVERY.md`, `docs/security/SECURE_CONFIGURATION.md`, `docs/TEST_CASE_DOCUMENT.md`, `SECURITY.md`, `README.md`

---

## O. Remaining Vulnerabilities

- `orjson 3.13.0` (`PYSEC-2026-4403`–`4406`, unfixed upstream) — **Medium**
- `chromadb 1.5.9` (`PYSEC-2026-311`, `3813`–`3815`, unused server/`SimpleRBAC`) — **Low (local)**
- `pillow 13.0.0` (`CVE-2026-137940`, unused `ImageMath`) — **Low**
- `katex <0.18.2` nested copies (`GHSA-238p-pmpm-9mq7`, CVSS `0`, mitigated by `trust: false`) — **Low**

---

## P. Remaining Blockers

- **Manual key rotation confirmation:** User must confirm revocation of the old key exposed in chat / Phase 9 working tree (and consider rotating any key pasted into chat).
- **Real-textbook human answer-quality evaluation:** Pending since Phase 7.
- **Public deployment architectural blockers:** See Section S.

---

## Q. Local Release Readiness

**READY (CONDITIONAL ON USER KEY ROTATION)** — Single-run `118/118` backend tests (`85.2%` line / `81.5%` branch), `15/15` offline QA, `2/2` offline Playwright E2E (`0` console errors), `0` secret hits across tracked/dist/docs/history, pinned model SHAs, `0` High Bandit findings, and verified backup/restore consistency.

---

## R. Controlled Academic Pilot Readiness

**CONDITIONAL** — Requires real-textbook human evaluation, `orjson 3.13.0` patch monitoring, scheduled quiesced verified backups, and strict `127.0.0.1` / trusted LAN access controls.

---

## S. Public Multi-User Deployment Blockers

**BLOCKED (NOT READY):** Missing authentication, authorization/RBAC, per-user/tenant SQLite & ChromaDB isolation, distributed rate limiting, production TLS/HTTPS reverse proxy, container/OS PDF parser sandboxing, and monitoring/alerting.

---

## T. Phase 10 Recommendations

1. Complete real-textbook human evaluation using `docs/evaluation/HUMAN_EVALUATION_WORKSHEET.md`.
2. Switch `import fitz` → `import pymupdf` in `test_phase9_1_validation.py` and `HTTP_413_REQUEST_ENTITY_TOO_LARGE` → `HTTP_413_CONTENT_TOO_LARGE` to clear remaining deprecation warnings.
3. Monitor PyPI for patched `orjson`, `pillow`, and `chromadb`, and npm for `rehype-katex` / `remark-math` deduplication removing nested `katex <0.18.2`.
4. Add `overrides` evaluation only if compatible and tested against KaTeX math rendering.
5. Design auth/tenant isolation architecture separately if multi-user hosted deployment is ever planned.
