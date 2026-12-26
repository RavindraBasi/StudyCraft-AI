# Support & Operations SOP — StudyCraft AI (`v1.0.0-rc1`)

> **Support Model Notice:** StudyCraft AI is a **student-maintained single-user local project**. There is **no** staffed 24/7 support team or SLA contract. Targets below are proposed best-effort targets for maintainer triage. No external support email address is configured.

---

## PART A — INCIDENT SEVERITY

| Severity | Definition | Example | Best-Effort Response | Target Resolution |
| --- | --- | --- | --- | --- |
| **Sev 1 — Critical** | Data loss, exposed API key, or arbitrary file exposure | Key committed to git, corrupted `sqlite.db`, `/storage` exposure | Immediate (same day) | Revoke key / restore backup immediately |
| **Sev 2 — High** | Core local workflow completely unusable | Backend fails startup, PDF upload crashes, search broken | 1–2 days | 2–5 days |
| **Sev 3 — Medium** | Feature degraded with workaround available | Gemini timeout, Wikimedia diagram fetch failed, NLI unavailable | 3–5 days | Next minor fix |
| **Sev 4 — Low** | Cosmetic UI glitch, doc typo, deprecation warning | Minor spacing, upstream warning noise | Next planned pass | Backlog |

---

## PART B — CUSTOMER / USER SUPPORT WORKFLOW

- **Channels:** Repository issue tracker (do **not** post API keys, `.env` contents, or copyrighted PDFs).
- **Intake checklist:** OS version, deployment mode (native vs Docker), Python/Node version, error message + `X-Request-ID` header, minimal synthetic reproduction steps.
- **Triage & Escalation:** Reproduce on isolated temp storage using synthetic PDF → classify Sev 1–4 → apply minimal fix + regression test.
- **Known Issues:**
  - `orjson 3.13.0` upstream advisories (`PYSEC-2026-4403`–`4406`, no patch yet).
  - Nested `katex <0.18.2` low advisories (`GHSA-238p-pmpm-9mq7`, mitigated by `trust: false`).
  - Scanned/image-only PDFs report `status: empty` (OCR not implemented).
- **User Response Template:**
  > *"Thanks for reporting this (`[Sev X]`). Please confirm you removed any API keys or private PDFs, and share your OS, deployment mode, and the `X-Request-ID` from the failing response. Workaround: [steps]. Status: [investigating / fixed in commit]."*

---

## PART C — TECHNICAL OPERATIONS RUNBOOKS

1. **Backend unavailable:** Check process/container (`curl http://127.0.0.1:8000/api/health` or `docker compose ps`); inspect logs for port conflict or missing venv dependency.
2. **Frontend unavailable:** Verify Vite (`npm.cmd run dev`) or Nginx (`curl http://127.0.0.1:8080/healthz`); check `VITE_API_BASE_URL`.
3. **Invalid Gemini key (HTTP 401/403/503):** Verify `GEMINI_API_KEY` in gitignored `backend/.env` or `.env.docker`; test in Settings modal (session-only) and restart backend if `.env` changed.
4. **Provider rate limit (HTTP 429):** Respect `Retry-After` header; wait before retrying or reduce burst requests. Local search works without Gemini.
5. **Provider timeout:** Increase `GEMINI_TIMEOUT_SECONDS` if needed (default `60`); confirm outbound HTTPS access; note Nginx `proxy_read_timeout` is `180s`.
6. **Missing model cache:** Run `python backend/scripts/prefetch_models.py` while online (or `--local-only` to verify SHA-256 checksums); verify `HUGGINGFACE_HUB_CACHE` / `HF_HOME`.
7. **Failed PDF processing:** Check file magic bytes (`%PDF`), encryption status, `MAX_FILE_SIZE_MB=50`, `MAX_PDF_PAGES=1500`, `MAX_EXTRACTED_CHARS=5M`. Retry via **Reprocess** in the library.
8. **Database lock (`SQLITE_BUSY`):** Ensure only **one** Uvicorn process (`--workers 1`) accesses `sqlite.db`. Stop duplicate Python/container processes before resuming.
9. **Vector index inconsistency:** Compare SQLite chunk count vs ChromaDB count; trigger **Reprocess** on the affected textbook (uses staged replacement).
10. **Missing textbook files:** Verify `STORAGE_DIR`/`UPLOAD_DIR` volume mount points to `studycraft_data` (Docker) or `backend/storage` (native). Restore from verified backup if deleted.
11. **Failed figure extraction:** Click **Reprocess Figures**; check PyMuPDF logs for malformed page drawing streams; note raster-only fallback still works.
12. **Storage exhaustion:** Check free disk (`df -h` / Windows Explorer); delete unneeded large test textbooks via UI (cleans files + DB + vectors).
13. **Failed container startup:** Run `docker compose config -q` and `docker compose logs backend frontend`; check volume UID `10001` permissions on `/data` and `/models`.
14. **Failed health check:** Call `/api/health` and inspect `readiness.database`, `readiness.storage`, `readiness.models_cached`.
15. **Failed backup:** Verify disk space, stop backend for quiesced snapshot (`quiesced=True`), and inspect `manifest.json` `sqlite_integrity` fields.
16. **Failed restore:** Always restore into a **clean isolated directory** first via `restore_backup_isolated()`; if SHA-256 verification fails, pick an earlier intact backup.

---

## PART D — INCIDENT MANAGEMENT

1. **Identify:** Capture timestamp, `X-Request-ID`, affected component, and severity.
2. **Assess impact:** Determine whether data integrity, secrets, or availability are impacted.
3. **Contain:** Revoke leaked keys immediately; stop backend on suspected DB corruption or unwanted exposure.
4. **Recover:** Restore latest verified backup into isolated dir → verify counts & search → swap cleanly with rollback `.bak` copy.
5. **Verify:** Run `/api/health`, search check, and relevant pytest suite.
6. **Communicate & Postmortem:** Record root cause, timeline, fix, and preventive test in a brief incident note (no secrets!).

---

## PART E — ROUTINE MAINTENANCE

- **Monthly / before release:** Run `pip-audit -r requirements.txt`, `npm audit --json`, `bandit -r app -ll -q`, and full `14`-suite `pytest --cov=app --cov-branch`.
- **Model review:** Check `HF_PINNED_REVISIONS` and run `python scripts/prefetch_models.py --local-only`.
- **Backups:** Take periodic quiesced backups using `app/core/backup.py` and test `restore_backup_isolated()`.
- **Release checklist:** Verify `git status` clean of `.env`/secrets, zero unexpected Playwright errors, updated `CHANGELOG.md`, and manual tagging/push by maintainer.
