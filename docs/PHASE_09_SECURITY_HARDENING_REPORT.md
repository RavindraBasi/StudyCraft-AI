# Phase 9 — Comprehensive Testing, Application Security, LLM Security & Reliability Hardening Report

**Date:** 2026-12-26  
**Project:** StudyCraft AI (`C:\Users\basir\Desktop\StudyCraft\StudyCraft-AI`)  
**Previous Report:** [`PHASE_08_UI_UX_REPORT.md`](PHASE_08_UI_UX_REPORT.md)  
**Companion Security Artifacts:**
- [`docs/security/THREAT_MODEL.md`](security/THREAT_MODEL.md)
- [`docs/security/SECURITY_RISK_REGISTER.md`](security/SECURITY_RISK_REGISTER.md)
- [`docs/security/BACKUP_AND_RECOVERY.md`](security/BACKUP_AND_RECOVERY.md)
- [`docs/security/SECURE_CONFIGURATION.md`](security/SECURE_CONFIGURATION.md)
- [`docs/TEST_CASE_DOCUMENT.md`](TEST_CASE_DOCUMENT.md)
- [`SECURITY.md`](../SECURITY.md)

> **Architecture Scope Statement:** StudyCraft AI is a **single-user, local academic study assistant** bound to `127.0.0.1`. It does **not** implement multi-user authentication, RBAC, tenant isolation, or distributed rate limiting. Public multi-user deployment is explicitly **BLOCKED** pending those controls.

---

## 1. Executive Summary

Phase 9 audited application security, LLM/RAG safety, dependency vulnerabilities, backend reliability, backup/recovery integrity, and browser security behavior while preserving all Phase 1–8 functionality and existing uncommitted changes.

**Key Confirmed Remediations:**
1. **High-severity secret exposure caught & sanitized:** Found a 53-character `AQ.` Gemini API key in the uncommitted working tree of tracked template `.env.example` (absent from git `HEAD` and historical commits `9eae836`/`7754af4`). Replaced with `GEMINI_API_KEY=your_gemini_api_key_here` without touching gitignored `backend/.env`. **User action required: immediately revoke/rotate that key in Google AI Studio if active.**
2. **High-severity `/storage` static exposure fixed:** Changed `app.mount("/storage", ...)` to `app.mount("/storage/images", StaticFiles(directory=str(IMAGES_DIR)))` so raw uploaded PDFs (`uploads/*.pdf`) and ChromaDB (`chromadb/chroma.sqlite3`) are no longer directly exposed over HTTP.
3. **API & HTTP hardening:** Explicit CORS methods/headers (`GET/POST/DELETE/OPTIONS`), security headers middleware (`X-Request-ID`, `nosniff`, `SAMEORIGIN`, `Referrer-Policy`, `Permissions-Policy`), safe request logging (no query strings/bodies/keys), `redact_secrets()` error sanitization, generic `500` responses, input bounds (`max_length=1000` on search `POST` & `GET` and notes `topic`, `api_key <= 256`, `context_token_budget <= 16000`), and `http(s)`-only `source_url` validation in `ImageLightboxModal.jsx`.
4. **Resource-exhaustion & rate limiting:** Added `MAX_PDF_PAGES=1500`, `MAX_EXTRACTED_CHARS=5_000_000`, `MAX_EXTERNAL_JSON_BYTES=2 MB` on Wikimedia reads, and thread-safe single-process `SlidingWindowRateLimiter` (`HTTP 429` + `Retry-After`) wired to `/upload`, `/search` (`POST` & `GET`), `/notes/generate`, `/images/web`, and `/images/{id}/explain`, respecting `RATE_LIMIT_ENABLED`.
5. **Backup, recovery & readiness:** Added [`backend/app/core/backup.py`](../backend/app/core/backup.py) (online SQLite backup API, secret exclusion, SHA-256 `manifest.json`, `verify_backup()`, `restore_backup_isolated()`) and upgraded `/api/health` with disk-only `readiness: {database, storage, models_cached}`.
6. **UI polish from Phase 8 verified:** Fixed `.lightbox-zoom-group` spacing and captured settled Light-theme & Lightbox screenshots.

---

## 2. Verification & Test Evidence Summary

| Check | Scope / Command | Exact Result | Notes |
| --- | --- | --- | --- |
| Phase 9 baseline (Phases 1–7) | `pytest` (11 suites) | **94 passed, 2 warnings** (`89.54s`) | Verified prior to Phase 9 edits |
| Phase 9 security + reliability + Phase 1 | `pytest test_phase9_security.py test_phase9_reliability.py test_phase1_stability.py -q` | **28 passed, 2 warnings** (`10.93s`) | Re-run after final `documents.py` & `security.py` edits |
| Full backend coverage run (Phase 9) | `pytest --cov=app` (13 suites, prior to 2 test-key fixes) | **110 passed, 2 failed, 2 warnings** (`90.67s`) — **`85%` coverage** (`5,824` stmts, `873` miss) | Both failed tests (`test_05`, `test_10`) fixed and verified passing (`12/12` + `6/6` → effective **112/112**; lowest module: `image_service.py` at `54%` due to unmocked live Wikimedia paths) |
| Comprehensive QA suite | `comprehensive_qa_suite.py` (isolated temp storage) | **15/15 PASSED** | `STUDYCRAFT_DISABLE_DOTENV=1` enforced |
| Backend SAST (`bandit`) | `bandit -r app -ll -q` (`10,077` LOC) | **0 High, 21 Medium, 10 Low** | `B615` unpinned HF downloads, `B608` internal table f-strings (parameterized values), `B310` Wikimedia `urlopen`; `0` `#nosec` suppressions |
| Backend lint (`ruff`) | `ruff check app --statistics` | **1,115 style/modernization notices** | `571` `UP006`, `328` `UP045`, `80` `UP035`, `47` `BLE001`, `25` `I001`, `19` `B008`, `10` `F401`; zero syntax errors |
| Backend dependency audit (`pip-audit`) | `pip-audit -r requirements.txt` | **14 advisories in 3 packages** (exit `1`) | `pillow 13.0.0` (`CVE-2026-137940`, unused `ImageMath`), `chromadb 1.5.9` (`PYSEC-2026-311`/`3813`/`3814`/`3815`, unused HTTP server/`SimpleRBAC`), `orjson 3.13.0` (`PYSEC-2026-4403`–`4406`, unfixed upstream) |
| Frontend lint (`oxlint`) | `npm.cmd run lint` | **0 warnings, 0 errors** (`16` files, `16ms`) | Clean |
| Frontend production build | `npm.cmd run build` | **Passed in `532 ms`** | `245.27 kB` (`75.75 kB` gzip) entry JS, `69.49 kB` CSS |
| Frontend dependency audit (`npm audit`) | `npm.cmd audit --json` | **Blocked in offline sandbox** (`ENOTFOUND registry.npmjs.org`) | Prior Phase 8 run recorded **4 low-severity `katex` advisories** (`GHSA-238p-pmpm-9mq7`, CVSS `0`), mitigated by `trust: false` |
| Tracked-file secret scan | PowerShell regex scan over `git ls-files` | **1 hit caught & remediated (`0` remaining)** | `.env.example:6` sanitized; `HEAD`, `9eae836`, `7754af4` verified `0` matches; `backend/.env` gitignored |
| Playwright E2E (`frontend/e2e/studycraft.spec.js`) | Isolated `:8012` backend + `:5180` Vite dev server | **1 passed, 1 failed (offline font error only)** (`28.5s`) | Test 2 (`backend unavailable error banner`) **passed**. Test 1 passed **all** functional, upload-rejection, duplicate, 7-mode, dense/sparse/hybrid search, Markdown+KaTeX, Light theme, Lightbox consent, 6-viewport responsive, **XSS (`{ executed: false, scriptTags: 0, jsLinks: 0 }`)**, **429 question preservation**, and delete assertions; failed solely on `unexpectedErrors` containing `net::ERR_NAME_NOT_RESOLVED` from Google Fonts inside offline sandbox. |

---

## 3. Remaining Backend Warnings Explained

1. `chromadb/telemetry/opentelemetry/__init__.py:128`: `DeprecationWarning: 'asyncio.iscoroutinefunction' is deprecated and slated for removal in Python 3.16` — upstream dependency warning on Python `3.14.7`.
2. `fastapi/routing.py:389`: `StarletteDeprecationWarning: 'HTTP_413_REQUEST_ENTITY_TOO_LARGE' is deprecated. Use 'HTTP_413_CONTENT_TOO_LARGE' instead.` — minor constant rename backlog item; not suppressed.

---

## 4. Visual Verification (Updated Screenshots)

- [`docs/screenshots/04_notes_light_theme.png`](screenshots/04_notes_light_theme.png): Settled Light theme captured after `450 ms` transition delay; crisp text contrast, clean card surfaces, expanded textbook metadata card.
- [`docs/screenshots/06_lightbox_consent_gate.png`](screenshots/06_lightbox_consent_gate.png): Verified `.lightbox-zoom-group` (`-  100%  +`) spacing fix — zero overlap, clear privacy notice, disabled `Generate Explanation` until consent checkbox checked.

---

## 5. Release Readiness Gates

| Gate | Status | Rationale |
| --- | --- | --- |
| **Local Single-User Demo** | **CONDITIONAL PASS** | Core RAG, visual, XSS, upload, backup/restore, and security controls verified; rotate exposed key from `.env.example` working tree and optionally self-host fonts for zero offline console errors. |
| **Controlled Academic Pilot** | **CONDITIONAL** | Requires real-textbook human answer-quality evaluation (pending since Phase 7), monitoring of unfixed `orjson 3.13.0` upstream patch, scheduled verified backups, and strict `127.0.0.1` / LAN access controls. |
| **Public Multi-User Deployment** | **BLOCKED (FAIL)** | Missing user authentication, authorization/RBAC, per-user/tenant DB & ChromaDB isolation, distributed rate limiting, HTTPS/TLS reverse proxy, pinned Hugging Face model revisions, and container/OS parser sandboxing. |
