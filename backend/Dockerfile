# StudyCraft AI — Backend Release Dockerfile
# Uses Python 3.12-slim for wide Linux wheel compatibility (onnxruntime, chromadb, pymupdf).
# Note: Local dev was verified on Python 3.14.7; run CI container build before releasing.
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    STORAGE_DIR=/data/storage \
    UPLOAD_DIR=/data/storage/uploads \
    IMAGES_DIR=/data/storage/images \
    CHROMA_DIR=/data/storage/chromadb \
    DATABASE_URL=sqlite:////data/sqlite.db \
    HF_HOME=/models/huggingface \
    HUGGINGFACE_HUB_CACHE=/models/huggingface/hub \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

# Minimal runtime libs for PyMuPDF / Pillow / SQLite health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root runtime user and persistent volume directories
RUN groupadd --gid 10001 studycraft \
    && useradd --uid 10001 --gid studycraft --create-home --shell /usr/sbin/nologin studycraft \
    && mkdir -p /app /data/storage/uploads /data/storage/images /data/storage/chromadb /models/huggingface/hub \
    && chown -R studycraft:studycraft /app /data /models

WORKDIR /app

# Install runtime dependencies separately for efficient Docker layer caching
COPY --chown=studycraft:studycraft backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend source & prefetch utility (no .env, DB, storage, venv, or tests via .dockerignore)
COPY --chown=studycraft:studycraft backend/app ./app
COPY --chown=studycraft:studycraft backend/scripts ./scripts

USER studycraft

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

# Single Uvicorn worker required because SlidingWindowRateLimiter and upload hash locks
# are process-local. No --reload in release containers.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-graceful-shutdown", "30"]
