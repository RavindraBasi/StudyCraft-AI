import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Load .env from backend directory and project root without overriding process env
# Tests can set STUDYCRAFT_DISABLE_DOTENV=1 to prevent accidentally reading backend/.env
_DISABLE_DOTENV = os.getenv("STUDYCRAFT_DISABLE_DOTENV", "").strip().lower() in ("1", "true", "yes")
if not _DISABLE_DOTENV:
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


def _parse_float(env_value: str, default: float) -> float:
    try:
        val = float(env_value)
        if val != val:  # NaN guard
            return default
        return val
    except (TypeError, ValueError):
        return default


def _parse_bool(env_value: str, default: bool) -> bool:
    if env_value is None or str(env_value).strip() == "":
        return default
    raw = str(env_value).strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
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
MAX_PDF_PAGES = _parse_int(os.getenv("MAX_PDF_PAGES", "1500"), default=1500, min_value=1)
MAX_EXTRACTED_CHARS = _parse_int(os.getenv("MAX_EXTRACTED_CHARS", "5000000"), default=5_000_000, min_value=1000)
ALLOWED_EXTENSIONS = {".pdf"}

# Phase 9.1: Verified immutable Hugging Face snapshot SHAs (from local cache used in Phase 1-8 evals)
HF_PINNED_REVISIONS = {
    "Xenova/all-MiniLM-L6-v2": "751bff37182d3f1213fa05d7196b954e230abad9",
    "cross-encoder/ms-marco-MiniLM-L6-v2": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    "cross-encoder/nli-deberta-v3-xsmall": "a150876415327c80daeff35ca6f68f5ed8cf5c24",
    "Xenova/nli-deberta-v3-small": "6bc2a55c7c0f7e2bc68de60bb248e523e2612abb",
}

# Phase 9: Single-process sliding-window rate limits (configurable; generous defaults)
RATE_LIMIT_ENABLED = _parse_bool(os.getenv("RATE_LIMIT_ENABLED", "true"), default=True)
RATE_LIMIT_UPLOAD_PER_MIN = _parse_int(os.getenv("RATE_LIMIT_UPLOAD_PER_MIN", "30"), default=30, min_value=1)
RATE_LIMIT_NOTES_PER_MIN = _parse_int(os.getenv("RATE_LIMIT_NOTES_PER_MIN", "20"), default=20, min_value=1)
RATE_LIMIT_SEARCH_PER_MIN = _parse_int(os.getenv("RATE_LIMIT_SEARCH_PER_MIN", "120"), default=120, min_value=1)
RATE_LIMIT_WEB_IMAGES_PER_MIN = _parse_int(os.getenv("RATE_LIMIT_WEB_IMAGES_PER_MIN", "40"), default=40, min_value=1)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODELS = _parse_csv(
    os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemini-3.8-flash"),
    ["gemini-3.1-flash-lite", "gemini-3.8-flash"],
)
GEMINI_TIMEOUT_SECONDS = _parse_int(os.getenv("GEMINI_TIMEOUT_SECONDS", "60"), default=60, min_value=5)
GEMINI_MAX_RETRIES = _parse_int(os.getenv("GEMINI_MAX_RETRIES", "1"), default=1, min_value=0)

# Phase 2C: Token-aware, structure-aware chunking defaults
# Actual ONNX model hard positional limit is 512 tokens; runtime sequence window is 256 tokens.
EMBEDDING_MAX_SEQ_LENGTH = _parse_int(os.getenv("EMBEDDING_MAX_SEQ_LENGTH", "256"), default=256, min_value=32)
CHUNKING_STRATEGY = os.getenv("CHUNKING_STRATEGY", "structure_token_aware").strip() or "structure_token_aware"
CHUNKING_TARGET_TOKENS = _parse_int(os.getenv("CHUNKING_TARGET_TOKENS", "180"), default=180, min_value=32)
CHUNKING_MAX_TOKENS = _parse_int(os.getenv("CHUNKING_MAX_TOKENS", "240"), default=240, min_value=32)
CHUNKING_MIN_TOKENS = _parse_int(os.getenv("CHUNKING_MIN_TOKENS", "24"), default=24, min_value=1)
CHUNKING_OVERLAP_TOKENS = _parse_int(os.getenv("CHUNKING_OVERLAP_TOKENS", "28"), default=28, min_value=0)
CHUNKING_VERSION = "phase2c-v1"

# Phase 3A: Sparse BM25 + Hybrid Reciprocal Rank Fusion retrieval settings
_VALID_RETRIEVAL_STRATEGIES = {"dense", "sparse", "hybrid"}
_raw_strategy = os.getenv("RETRIEVAL_STRATEGY", "hybrid").strip().lower()
RETRIEVAL_STRATEGY = _raw_strategy if _raw_strategy in _VALID_RETRIEVAL_STRATEGIES else "hybrid"
DENSE_CANDIDATE_K = _parse_int(os.getenv("DENSE_CANDIDATE_K", "20"), default=20, min_value=1)
SPARSE_CANDIDATE_K = _parse_int(os.getenv("SPARSE_CANDIDATE_K", "20"), default=20, min_value=1)
RRF_K = _parse_int(os.getenv("RRF_K", "60"), default=60, min_value=1)
RETRIEVAL_TOP_K = _parse_int(os.getenv("RETRIEVAL_TOP_K", "5"), default=5, min_value=1)

# Phase 3B: Local ONNX Cross-Encoder Reranking & Relevance Filtering
# Verified on cross-encoder/ms-marco-MiniLM-L6-v2 (Apache-2.0, ONNX max_position_embeddings=512).
RERANKING_ENABLED = _parse_bool(os.getenv("RERANKING_ENABLED", "true"), default=True)
RERANKER_MODEL = (
    os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2").strip()
    or "cross-encoder/ms-marco-MiniLM-L6-v2"
)
RERANKER_CANDIDATE_K = _parse_int(os.getenv("RERANKER_CANDIDATE_K", "20"), default=20, min_value=1)
RERANKER_TOP_K = _parse_int(os.getenv("RERANKER_TOP_K", "5"), default=5, min_value=1)
RERANKER_BATCH_SIZE = _parse_int(os.getenv("RERANKER_BATCH_SIZE", "8"), default=8, min_value=1)
RERANKER_MAX_SEQ_LENGTH = min(
    512, _parse_int(os.getenv("RERANKER_MAX_SEQ_LENGTH", "512"), default=512, min_value=32)
)
RERANKER_TIMEOUT = max(0.5, _parse_float(os.getenv("RERANKER_TIMEOUT", "15.0"), default=15.0))

# Relevance filtering stays disabled by default until validated on real noisy textbooks.
# -2.0 is the dev-calibrated raw logit threshold from backend/evaluation/evaluate_reranking.py.
RELEVANCE_FILTER_ENABLED = _parse_bool(os.getenv("RELEVANCE_FILTER_ENABLED", "false"), default=False)
RELEVANCE_THRESHOLD = _parse_float(os.getenv("RELEVANCE_THRESHOLD", "-2.0"), default=-2.0)

# Phase 4: Intelligent Academic Notes & Answer Generation Modes
DEFAULT_ANSWER_MODE = os.getenv("DEFAULT_ANSWER_MODE", "standard").strip().lower() or "standard"
GEMINI_TEMPERATURE = max(0.0, min(1.0, _parse_float(os.getenv("GEMINI_TEMPERATURE", "0.2"), default=0.2)))
GEMINI_MAX_OUTPUT_TOKENS = _parse_int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "2048"), default=2048, min_value=128)

# Phase 5: Local ONNX NLI Claim-Level Citation Verification
# Verified on cross-encoder/nli-deberta-v3-xsmall (Apache-2.0, onnx/model_quint8_avx2.onnx, 87.4 MB).
CITATION_VERIFICATION_ENABLED = _parse_bool(os.getenv("CITATION_VERIFICATION_ENABLED", "true"), default=True)
NLI_MODEL = (
    os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-xsmall").strip()
    or "cross-encoder/nli-deberta-v3-xsmall"
)
NLI_ONNX_FILE = (
    os.getenv("NLI_ONNX_FILE", "onnx/model_quint8_avx2.onnx").strip()
    or "onnx/model_quint8_avx2.onnx"
)
NLI_BATCH_SIZE = _parse_int(os.getenv("NLI_BATCH_SIZE", "8"), default=8, min_value=1)
NLI_MAX_SEQ_LENGTH = min(
    512, _parse_int(os.getenv("NLI_MAX_SEQ_LENGTH", "512"), default=512, min_value=32)
)
NLI_TIMEOUT = max(0.5, _parse_float(os.getenv("NLI_TIMEOUT", "20.0"), default=20.0))
# Dev-calibrated thresholds from backend/evaluation/evaluate_citation_verification.py
NLI_ENTAILMENT_THRESHOLD = max(
    0.0, min(1.0, _parse_float(os.getenv("NLI_ENTAILMENT_THRESHOLD", "0.45"), default=0.45))
)
NLI_CONTRADICTION_THRESHOLD = max(
    0.0, min(1.0, _parse_float(os.getenv("NLI_CONTRADICTION_THRESHOLD", "0.60"), default=0.60))
)
MAX_VERIFICATION_CLAIMS = _parse_int(os.getenv("MAX_VERIFICATION_CLAIMS", "30"), default=30, min_value=1)

# Phase 3C: Query Processing, Multi-Query Fusion, Context Optimization & Reranker Options
RERANKER_ONNX_FILE = os.getenv("RERANKER_ONNX_FILE", "onnx/model.onnx").strip() or "onnx/model.onnx"
ADAPTIVE_CANDIDATE_POOL_ENABLED = _parse_bool(
    os.getenv("ADAPTIVE_CANDIDATE_POOL_ENABLED", "false"), default=False
)
QUERY_OPTIMIZATION_ENABLED = _parse_bool(
    os.getenv("QUERY_OPTIMIZATION_ENABLED", "false"), default=False
)
MULTI_QUERY_ENABLED = _parse_bool(os.getenv("MULTI_QUERY_ENABLED", "false"), default=False)
MULTI_QUERY_MAX_VARIANTS = _parse_int(os.getenv("MULTI_QUERY_MAX_VARIANTS", "4"), default=4, min_value=1)
CONTEXT_OPTIMIZATION_ENABLED = _parse_bool(
    os.getenv("CONTEXT_OPTIMIZATION_ENABLED", "true"), default=True
)
CONTEXT_NEAR_DUP_THRESHOLD = max(
    0.5, min(1.0, _parse_float(os.getenv("CONTEXT_NEAR_DUP_THRESHOLD", "0.85"), default=0.85))
)
CONTEXT_MMR_ENABLED = _parse_bool(os.getenv("CONTEXT_MMR_ENABLED", "false"), default=False)
CONTEXT_MMR_LAMBDA = max(
    0.0, min(1.0, _parse_float(os.getenv("CONTEXT_MMR_LAMBDA", "0.7"), default=0.7))
)
CONTEXT_TOKEN_BUDGET = _parse_int(os.getenv("CONTEXT_TOKEN_BUDGET", "4000"), default=4000, min_value=128)




