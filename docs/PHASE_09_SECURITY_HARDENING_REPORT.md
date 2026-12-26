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

> **Update (Phase 9.1):** See [`PHASE_09_1_RELEASE_VALIDATION_REPORT.md`](PHASE_09_1_RELEASE_VALIDATION_REPORT.md) for final single-run verification (`118/118` pytest, `85.2%` line / `81.5%` branch coverage, `2/2` offline Playwright E2E with `0` console errors, pinned HF model revisions, `B615` eliminated, live `pip-audit`/`npm audit`, and full quiesced backup/restore validation).

| Check | Scope / Command | Exact Result | Notes |
| --- | --- | --- | --- |
| Phase 9 baseline (Phases 1–7) | `pytest` (11 suites) | **94 passed, 2 warnings** (`89.54s`) | Verified prior to Phase 9 edits |
| Phase 9 security + reliability + Phase 1 | `pytest test_phase9_security.py test_phase9_reliability.py test_phase1_stability.py -q` | **28 passed, 2 warnings** (`10.93s`) | Re-run after final `documents.py` & `security.py` edits |
| Full backend regression run (Phase 9.1) | `pytest` (14 suites, `--cov=app --cov-branch`, single isolated run) | **118 passed, 0 failed, 3 warnings** (`184.56s`) | Line: `85.2%` (`4,993/5,859`), Branch: `81.5%` (`1,621/1,990`), Combined: `82%` (prior Phase 9 partial run had `110 passed, 2 failed`, superseded here) |
| Comprehensive QA suite | `comprehensive_qa_suite.py` (isolated temp storage) | **15/15 PASSED** | `STUDYCRAFT_DISABLE_DOTENV=1` enforced |
| Backend SAST (`bandit`) | `bandit -r app -ll -q` (`10,154` LOC) | **0 High, 15 Medium, 10 Low** | All `6` `B615` eliminated via `HF_PINNED_REVISIONS`; remaining: `13` `B608` (static allowlisted SQL), `2` `B310` (host-allowlisted Wikimedia HTTPS) |
| Backend lint (`ruff`) | `ruff check app --statistics` | **1,109 style/modernization notices** | Zero syntax errors |
| Backend dependency audit (`pip-audit`) | `pip-audit -r requirements.txt` (live) | **14 advisory entries in 3 packages**, `"fixes": []` | `pillow 13.0.0` (unused `ImageMath`), `chromadb 1.5.9` (unused HTTP server/`SimpleRBAC`), `orjson 3.13.0` (unfixed upstream) |
| Frontend lint (`oxlint`) | `npm.cmd run lint` | **0 warnings, 0 errors** (`16` files, `18ms`) | Clean |
| Frontend production build | `npm.cmd run build` | **Passed in `557 ms`** | `index.html` `0.50 kB` (Google Fonts removed), `245.27 kB` (`75.75 kB` gzip) entry JS |
| Frontend dependency audit (`npm audit`) | `npm.cmd audit --json` (live) | **4 low, 0 moderate, 0 high, 0 critical** | `GHSA-238p-pmpm-9mq7` (nested `katex <0.18.2`); fix requires breaking downgrade; mitigated by `trust: false` |
| Tracked-file, dist, docs & history secret scan | Safe regex scan (no values printed) | **`0` matches** | `158` tracked, `10` dist, `31` docs/eval, `16` git commits clean |
| Playwright E2E (`frontend/e2e/studycraft.spec.js`) | Isolated `:8013` backend + `:5181` Vite dev server | **2 passed (`57.2s`), `0` console errors** | Google Fonts removed; all functional, XSS, `429`, responsive, and offline-error assertions pass |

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
