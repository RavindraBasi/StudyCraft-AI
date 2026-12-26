"""
Reproducibility metadata capture, JSON/CSV exporters, and live API budget guard
for Phase 7 StudyCraft AI evaluation experiments.
"""

import csv
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import psutil
except ImportError:
    psutil = None

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _git_info() -> Dict[str, Any]:
    try:
        rev = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        return {"revision": rev, "dirty": dirty}
    except Exception:
        return {"revision": "unknown", "dirty": None}


def _pkg_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def capture_metadata(
    experiment_id: str,
    dataset_version: str,
    sample_count: int,
    seed: int = 42,
    model_ids: Optional[Dict[str, str]] = None,
    prompt_version: Optional[str] = None,
    retrieval_config: Optional[Dict[str, Any]] = None,
    chunking_config: Optional[Dict[str, Any]] = None,
    cache_state: str = "warm_local_onnx_cache",
) -> Dict[str, Any]:
    ram_gb = None
    if psutil is not None:
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    return {
        "experiment_id": experiment_id or f"exp_{uuid.uuid4().hex[:8]}",
        "dataset_version": dataset_version,
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sample_count": int(sample_count),
        "git": _git_info(),
        "hardware": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "logical_cores": os.cpu_count(),
            "ram_gb": ram_gb,
        },
        "python_version": sys.version.split()[0],
        "dependencies": {
            "chromadb": _pkg_version("chromadb"),
            "onnxruntime": _pkg_version("onnxruntime"),
            "tokenizers": _pkg_version("tokenizers"),
            "pymupdf": _pkg_version("pymupdf"),
            "pypdf": _pkg_version("pypdf"),
            "fastapi": _pkg_version("fastapi"),
            "sqlalchemy": _pkg_version("sqlalchemy"),
            "google-genai": _pkg_version("google-genai"),
            "numpy": _pkg_version("numpy"),
        },
        "models": model_ids or {},
        "prompt_version": prompt_version,
        "retrieval_config": retrieval_config or {},
        "chunking_config": chunking_config or {},
        "cache_state": cache_state,
        "offline_dotenv_disabled": os.getenv("STUDYCRAFT_DISABLE_DOTENV", "") in ("1", "true", "yes"),
    }


def export_json(payload: Dict[str, Any], filename: str, results_dir: Optional[Path] = None) -> Path:
    out_dir = Path(results_dir or RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def export_csv(rows: List[Dict[str, Any]], filename: str, results_dir: Optional[Path] = None) -> Path:
    out_dir = Path(results_dir or RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return path


class LiveBudgetExceededError(RuntimeError):
    """Raised when a live evaluation run would exceed its configured budget."""


class LiveBudgetGuard:
    """Enforces explicit request, token, and USD cost caps for live API evaluation."""

    def __init__(self, max_requests: int = 10, max_tokens: int = 40000, max_cost_usd: float = 0.05):
        self.max_requests = int(max_requests)
        self.max_tokens = int(max_tokens)
        self.max_cost_usd = float(max_cost_usd)
        self.requests_used = 0
        self.tokens_used = 0
        self.cost_usd_used = 0.0

    def check_before_call(self, estimated_tokens: int = 2000, estimated_cost_usd: float = 0.002) -> None:
        if self.requests_used + 1 > self.max_requests:
            raise LiveBudgetExceededError(f"Live request budget exceeded ({self.requests_used + 1} > {self.max_requests}).")
        if self.tokens_used + estimated_tokens > self.max_tokens:
            raise LiveBudgetExceededError(f"Live token budget exceeded ({self.tokens_used + estimated_tokens} > {self.max_tokens}).")
        if self.cost_usd_used + estimated_cost_usd > self.max_cost_usd:
            raise LiveBudgetExceededError(f"Live cost budget exceeded (${self.cost_usd_used + estimated_cost_usd:.5f} > ${self.max_cost_usd:.5f}).")

    def record_call(self, actual_tokens: int, actual_cost_usd: float) -> None:
        self.requests_used += 1
        self.tokens_used += int(actual_tokens)
        self.cost_usd_used += float(actual_cost_usd)

    def summary(self) -> Dict[str, Any]:
        return {
            "requests_used": self.requests_used,
            "max_requests": self.max_requests,
            "tokens_used": self.tokens_used,
            "max_tokens": self.max_tokens,
            "cost_usd_used": round(self.cost_usd_used, 6),
            "max_cost_usd": self.max_cost_usd,
        }
