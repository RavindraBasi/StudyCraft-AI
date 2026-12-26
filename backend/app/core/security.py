"""
Application Security Utilities (Phase 9):
- Thread-safe single-process sliding-window rate limiter (explicitly NOT distributed).
- Secret/API-key redaction helper for safe logging & error sanitization.
- Canonical storage-path containment helper (Windows-safe).
"""

import re
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, Optional, Tuple

from fastapi import HTTPException, Request, status

_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"AQ\.[0-9A-Za-z\-_]{20,}"),
    re.compile(r"(?i)bearer\s+[0-9A-Za-z\-_\.]{16,}"),
)


def redact_secrets(text: str) -> str:
    """Mask likely API key / bearer token patterns from log or diagnostic strings."""
    if not text:
        return ""
    masked = str(text)
    for pat in _SECRET_PATTERNS:
        masked = pat.sub("[REDACTED_SECRET]", masked)
    return masked


def resolve_contained_path(base_dir: Path, relative_or_name: str) -> Optional[Path]:
    """
    Resolve a candidate path strictly inside `base_dir` (Windows/POSIX canonical check).
    Returns None on absolute injection, traversal (`..`), symlink/junction escape, or missing root.
    """
    if not relative_or_name or not isinstance(relative_or_name, str):
        return None
    if "\x00" in relative_or_name:
        return None
    raw = Path(relative_or_name)
    if raw.is_absolute():
        return None
    root = base_dir.resolve()
    try:
        candidate = (root / raw).resolve()
        candidate.relative_to(root)
    except (ValueError, OSError):
        return None
    return candidate


class SlidingWindowRateLimiter:
    """
    Bounded in-memory sliding-window rate limiter keyed by (bucket, client_key).
    Single-process scope only; distributed/multi-worker deployments require an
    external gateway or shared store.
    """

    def __init__(self, enabled: bool = True, max_buckets: int = 2048):
        self.enabled = enabled
        self._max_buckets = max_buckets
        self._lock = threading.Lock()
        self._hits: Dict[Tuple[str, str], Deque[float]] = defaultdict(deque)

    def check(self, bucket: str, client_key: str, limit: int, window_seconds: int = 60) -> Tuple[bool, int]:
        if not self.enabled or limit <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - window_seconds
        key = (bucket, client_key or "local")
        with self._lock:
            if len(self._hits) > self._max_buckets:
                # Evict stale empty buckets conservatively to bound memory
                stale_keys = [k for k, dq in self._hits.items() if not dq or dq[-1] < cutoff]
                for sk in stale_keys:
                    self._hits.pop(sk, None)
            dq = self._hits[key]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, int(window_seconds - (now - dq[0])) + 1)
                return False, retry_after
            dq.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = SlidingWindowRateLimiter(enabled=True)


def enforce_rate_limit(request: Request, bucket: str, limit: int, window_seconds: int = 60) -> None:
    """FastAPI helper raising HTTP 429 with Retry-After when limit is exceeded."""
    from app.core import config as app_config

    if not getattr(app_config, "RATE_LIMIT_ENABLED", True):
        return
    client_host = request.client.host if request.client else "local"
    allowed, retry_after = rate_limiter.check(bucket, client_host, limit, window_seconds)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded for {bucket}. Please retry in {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )
