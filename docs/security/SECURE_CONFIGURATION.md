# Secure Configuration Guide — StudyCraft AI

## 1. Local Single-User Defaults (Recommended Baseline)

Copy the template without committing real credentials:

```powershell
Copy-Item .env.example backend\.env
```

Never commit `backend\.env` or paste real keys into `.env.example`, documentation, screenshots, or chat logs.

## 2. Core Security & Reliability Environment Variables

| Variable | Default | Security / Reliability Role |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | Bind loopback only for local single-user operation. Do **not** bind `0.0.0.0` without an authenticated HTTPS reverse proxy. |
| `PORT` | `8000` | Backend listening port. |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Explicit allow-list; wildcard `*` is stripped automatically by `config.py`. |
| `GEMINI_API_KEY` | *(empty)* | Optional for local PDF ingestion & search; required only for `/api/notes/generate` and opt-in diagram explanations. |
| `GEMINI_TIMEOUT_SECONDS` | `60` | Prevents hung upstream calls from pinning worker threads. |
| `GEMINI_MAX_RETRIES` | `1` | Bounded retry count for transient Gemini errors. |
| `GEMINI_MAX_OUTPUT_TOKENS` | `2048` | Caps per-request LLM token cost and response size. |
| `MAX_FILE_SIZE_MB` | `50` | Maximum uploaded PDF size (rejects larger files cleanly). |
| `MAX_PDF_PAGES` | `1500` | Rejects runaway PDF page counts before full extraction. |
| `MAX_EXTRACTED_CHARS` | `5000000` | Rejects text-bomb PDFs cleanly with `PDFProcessingError`. |
| `RATE_LIMIT_ENABLED` | `true` | Enables single-process sliding-window rate limits (`HTTP 429` + `Retry-After`). |
| `RATE_LIMIT_UPLOAD_PER_MIN` | `30` | Upload requests per minute per client host. |
| `RATE_LIMIT_NOTES_PER_MIN` | `20` | Notes generation / diagram explanation requests per minute. |
| `RATE_LIMIT_SEARCH_PER_MIN` | `120` | Search requests per minute. |
| `RATE_LIMIT_WEB_IMAGES_PER_MIN` | `40` | Wikimedia/Wikipedia image searches per minute. |
| `RELEVANCE_FILTER_ENABLED` | `false` | Optional strict reranker threshold filtering (keep off until calibrated on your own corpus). |
| `CITATION_VERIFICATION_ENABLED` | `true` | Advisory local ONNX NLI verification; never deletes answers automatically. |
| `STUDYCRAFT_DISABLE_DOTENV` | *(unset)* | Set to `1` in automated tests to guarantee `backend\.env` is never loaded. |

## 3. HTTP Hardening Controls Active by Default

- **Static mount & image endpoint restriction:** Only `backend/storage/images` is mounted at `/storage/images`, and `/api/images/{id}/file` enforces canonical containment strictly within `IMAGES_DIR` (rejecting `uploads/*` and `chromadb/*`).
- **Pinned AI model revisions:** Active Hugging Face models (`Xenova/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L6-v2`, `cross-encoder/nli-deberta-v3-xsmall`) are pinned to verified immutable 40-char commit SHAs via `HF_PINNED_REVISIONS` in `config.py`.
- **External API host allow-list:** Outbound diagram searches verify `https://` scheme and host membership in `{"en.wikipedia.org", "commons.wikimedia.org"}` with a `2 MB` payload read cap.
- **Offline UI fonts:** External Google Fonts `<link>` tags are removed; the UI renders using local native system font stacks.
- **CORS allow-list:** Only `GET`, `POST`, `DELETE`, `OPTIONS` and headers `Content-Type`, `Accept`, `Authorization`, `X-Request-ID` are allowed.
- **Security response headers:** Every HTTP response includes `X-Request-ID`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: strict-origin-when-cross-origin`, `X-Frame-Options: SAMEORIGIN`, and `Permissions-Policy: camera=(), microphone=(), geolocation=()`.
- **Safe logging:** Middleware logs method, path, status, latency, and request ID — never query strings, request bodies, student questions, or API keys.
- **Safe error responses:** Upstream exceptions are passed through `redact_secrets()`, and unexpected `500` errors return a generic message without tracebacks.

## 4. Key Rotation & Incident Response (If a Key Is Exposed)

1. Immediately **revoke/delete** the exposed key in Google AI Studio / Google Cloud Console.
2. Generate a replacement key restricted to the Gemini API (and IP/quota limits where available).
3. Update only your gitignored local `backend\.env` (never `.env.example`).
4. Check `git status` and repository history before pushing.
5. Note: A local `AQ.` key string was detected in the uncommitted working tree of `.env.example` during Phase 9 audit and replaced with the safe placeholder `your_gemini_api_key_here`. **Rotate that key if it is active.**

## 5. Offline Test Isolation

Always run automated tests with:

```powershell
$env:STUDYCRAFT_DISABLE_DOTENV = "1"
$env:GEMINI_API_KEY = ""
```

and temporary `DATABASE_URL`, `STORAGE_DIR`, `UPLOAD_DIR`, `IMAGES_DIR`, and `CHROMA_DIR` paths.
