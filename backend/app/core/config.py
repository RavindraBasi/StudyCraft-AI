import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Load .env from backend directory and project root without overriding process env
load_dotenv(BASE_DIR / ".env", override=False)
load_dotenv(BASE_DIR.parent / ".env", override=False)
load_dotenv(override=False)


def _resolve_path(env_value: str, default: Path) -> Path:
    if not env_value or not env_value.strip():
        return default
    candidate = Path(env_value.strip())
    if not candidate.is_absolute():
        candidate = (BASE_DIR / candidate).resolve()
    return candidate


def _parse_csv(env_value: str, default: List[str]) -> List[str]:
    if not env_value or not env_value.strip():
        return list(default)
    items = [item.strip() for item in env_value.split(",") if item.strip()]
    return items or list(default)


def _parse_int(env_value: str, default: int, min_value: int = 0) -> int:
    try:
        parsed = int(env_value)
        return max(min_value, parsed)
    except (TypeError, ValueError):
        return default


STORAGE_DIR = _resolve_path(os.getenv("STORAGE_DIR", ""), BASE_DIR / "storage")
UPLOAD_DIR = _resolve_path(os.getenv("UPLOAD_DIR", ""), STORAGE_DIR / "uploads")
CHROMA_DIR = _resolve_path(os.getenv("CHROMA_DIR", ""), STORAGE_DIR / "chromadb")
IMAGES_DIR = _resolve_path(os.getenv("IMAGES_DIR", ""), STORAGE_DIR / "images")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

_default_db_path = BASE_DIR / "sqlite.db"
DATABASE_URL = os.getenv("DATABASE_URL", "").strip() or f"sqlite:///{_default_db_path}"

HOST = os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1"
PORT = _parse_int(os.getenv("PORT", "8000"), default=8000, min_value=1)

_raw_cors = os.getenv("CORS_ORIGINS", "") or os.getenv("CORS_ORIGIN", "")
CORS_ORIGINS = [
    origin for origin in _parse_csv(
        _raw_cors,
        ["http://localhost:5173", "http://127.0.0.1:5173"],
    )
    if origin != "*"
]
if not CORS_ORIGINS:
    CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]

MAX_FILE_SIZE_MB = _parse_int(os.getenv("MAX_FILE_SIZE_MB", "50"), default=50, min_value=1)
ALLOWED_EXTENSIONS = {".pdf"}

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest").strip() or "gemini-flash-latest"
GEMINI_FALLBACK_MODELS = _parse_csv(
    os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.8-flash"),
    ["gemini-3.8-flash"],
)
GEMINI_TIMEOUT_SECONDS = _parse_int(os.getenv("GEMINI_TIMEOUT_SECONDS", "60"), default=60, min_value=5)
GEMINI_MAX_RETRIES = _parse_int(os.getenv("GEMINI_MAX_RETRIES", "1"), default=1, min_value=0)




