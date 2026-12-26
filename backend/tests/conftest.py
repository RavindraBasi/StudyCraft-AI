"""
Shared pytest fixtures for StudyCraft AI backend test suites.

Isolates per-test state for the single-process in-memory sliding-window rate limiter
so running all 14 suites back-to-back never triggers cross-test HTTP 429 bleed,
while leaving production rate limiting 100% enabled and fully testable within any test.
"""

import pytest

from app.core.security import rate_limiter


@pytest.fixture(autouse=True)
def _reset_in_memory_rate_limiter():
    rate_limiter.reset()
    yield
    rate_limiter.reset()
