import logging
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text

from app.api.router import api_router
from app.core.config import CORS_ORIGINS, IMAGES_DIR, RATE_LIMIT_ENABLED, STORAGE_DIR, UPLOAD_DIR
from app.core.database import Base, engine
from app.core.migrations import run_phase2a_migrations
from app.core.security import rate_limiter

logger = logging.getLogger(__name__)

# Ensure storage directories exist, initialize database tables, and run safe additive migrations
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
Base.metadata.create_all(bind=engine)
run_phase2a_migrations(engine, UPLOAD_DIR)
rate_limiter.enabled = RATE_LIMIT_ENABLED

app = FastAPI(
    title="AI Study Assistant API",
    description="Backend API for PDF uploading, page text extraction, semantic search, diagram extraction, and exam note generation.",
    version="1.0.0",
)

# Restrict CORS methods and headers explicitly (no wildcards with credentials)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", "Authorization", "X-Request-ID"],
)


@app.middleware("http")
async def security_headers_and_audit_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
    t0 = time.perf_counter()
    response = await call_next(request)
    dur_ms = round((time.perf_counter() - t0) * 1000, 2)

    response.headers["X-Request-ID"] = req_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"

    # Safe structured request log — never logs query strings, API keys, or bodies
    logger.info(
        "req_id=%s method=%s path=%s status=%d duration_ms=%.2f",
        req_id, request.method, request.url.path, response.status_code, dur_ms,
    )
    return response


# Security fix (Phase 9): Mount ONLY extracted images directory so raw PDFs
# and ChromaDB sqlite files inside STORAGE_DIR are NEVER directly exposed.
app.mount("/storage/images", StaticFiles(directory=str(IMAGES_DIR)), name="storage_images")

app.include_router(api_router)


def _check_local_model_cache() -> dict:
    """Lightweight disk check only — never downloads models or calls external APIs."""
    import os

    hub_env = os.getenv("HUGGINGFACE_HUB_CACHE", "").strip()
    hf_home = os.getenv("HF_HOME", "").strip()
    if hub_env:
        hub_dir = Path(hub_env)
    elif hf_home:
        hub_dir = Path(hf_home) / "hub"
    else:
        hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    return {
        "embedding_minilm_cached": (hub_dir / "models--Xenova--all-MiniLM-L6-v2").exists(),
        "reranker_ms_marco_cached": (hub_dir / "models--cross-encoder--ms-marco-MiniLM-L6-v2").exists(),
        "nli_deberta_cached": (hub_dir / "models--cross-encoder--nli-deberta-v3-xsmall").exists(),
    }


@app.get("/")
def root():
    return {"message": "AI Study Assistant API is running", "status": "online"}


@app.get("/api/health")
def health():
    db_ok = False
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    storage_ok = STORAGE_DIR.exists() and UPLOAD_DIR.exists() and IMAGES_DIR.exists()
    overall = "online" if (db_ok and storage_ok) else "degraded"
    return {
        "message": "AI Study Assistant API is running",
        "status": overall,
        "readiness": {
            "database": "ready" if db_ok else "error",
            "storage": "ready" if storage_ok else "error",
            "models_cached": _check_local_model_cache(),
        },
    }

