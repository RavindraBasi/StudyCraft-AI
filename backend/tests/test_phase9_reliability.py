"""
Phase 9 Automated Reliability, Backup/Restore, Fallback & Concurrency Test Suite.

All operations run against isolated temporary SQLite databases, storage roots,
and mocked provider/model failures (never touches user data or external APIs).
"""

import concurrent.futures
import json
import os
import sqlite3
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ["STUDYCRAFT_DISABLE_DOTENV"] = "1"
os.environ["GEMINI_API_KEY"] = ""

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import pytest
from fastapi.testclient import TestClient

from app.core.backup import create_backup, restore_backup_isolated, verify_backup
from app.main import app
from app.services.citation_verification_service import verify_generated_answer
from app.services.notes_service import _classify_gemini_error, _extract_response_text, GeminiServiceError


def test_01_health_readiness_endpoint():
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in ("online", "degraded")
    assert body["readiness"]["database"] == "ready"
    assert body["readiness"]["storage"] == "ready"
    assert "models_cached" in body["readiness"]


def test_02_backup_excludes_secrets_verifies_sha256_and_restores_isolated(tmp_path):
    db_file = tmp_path / "live.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute("CREATE TABLE documents (id TEXT PRIMARY KEY, filename TEXT)")
    conn.execute("INSERT INTO documents VALUES ('d1', 'networks.pdf')")
    conn.commit()
    conn.close()

    storage = tmp_path / "storage"
    (storage / "uploads").mkdir(parents=True)
    (storage / "images").mkdir(parents=True)
    (storage / "uploads" / "d1.pdf").write_bytes(b"%PDF-1.4 sample")
    (storage / "images" / "fig1.png").write_bytes(b"PNGDATA")
    # Accidental secret inside storage must be EXCLUDED from backup
    (storage / ".env").write_text("GEMINI_API_KEY=SHOULD_NOT_BE_BACKED_UP", encoding="utf-8")

    backup_dir = tmp_path / "backup_out"
    manifest = create_backup(db_file, storage, backup_dir)
    assert manifest["secrets_excluded"] is True
    assert not (backup_dir / "storage" / ".env").exists()
    assert "sqlite.db" in manifest["files"]

    ver = verify_backup(backup_dir)
    assert ver["valid"] is True and ver["checked"] == 3

    restore_dir = tmp_path / "restored"
    res = restore_backup_isolated(backup_dir, restore_dir)
    assert res["restored"] is True
    rc = sqlite3.connect(str(restore_dir / "sqlite.db"))
    rows = rc.execute("SELECT id, filename FROM documents").fetchall()
    rc.close()
    assert rows == [("d1", "networks.pdf")]

    # Tampered file must fail integrity check!
    (backup_dir / "storage" / "uploads" / "d1.pdf").write_bytes(b"CORRUPTED")
    tampered = verify_backup(backup_dir)
    assert tampered["valid"] is False
    assert any(m["reason"] == "sha256_mismatch" for m in tampered["mismatches"])


def test_03_gemini_error_classification_matrix():
    assert _classify_gemini_error(Exception("401 API_KEY_INVALID"))[2] == 401
    assert _classify_gemini_error(Exception("429 quota exceeded RESOURCE_EXHAUSTED"))[2] == 429
    assert _classify_gemini_error(Exception("429 rate limit too many requests"))[2] == 429
    assert _classify_gemini_error(Exception("504 deadline_exceeded timeout"))[2] == 504
    assert _classify_gemini_error(Exception("404 model not found"))[2] == 503
    assert _classify_gemini_error(Exception("503 overloaded temporarily unavailable"))[2] == 503
    assert _classify_gemini_error(Exception("400 invalid_argument"))[2] == 400


def test_04_empty_and_malformed_gemini_responses_rejected():
    with pytest.raises(GeminiServiceError):
        _extract_response_text(None)
    blank = MagicMock()
    blank.text = "   "
    with pytest.raises(GeminiServiceError):
        _extract_response_text(blank)
    bad = MagicMock()
    bad.text = 12345
    with pytest.raises(GeminiServiceError):
        _extract_response_text(bad)


def test_05_nli_failure_returns_unavailable_never_unsupported():
    chunks = [{"chunk_id": "deadbeef_p1_c1", "page_number": 1, "text": "TCP is a reliable transport protocol."}]
    with patch("app.services.citation_verification_service.get_nli_verifier", side_effect=RuntimeError("corrupt onnx")):
        res = verify_generated_answer(
            "TCP is a reliable transport protocol [deadbeef_p1_c1].",
            chunks,
            enabled=True,
        )
    # Must report unavailable / degraded rather than marking factual claim false/unsupported
    assert res["verification_status"] in ("verification_unavailable", "degraded", "unavailable") or any(
        c.get("status") == "verification_unavailable" for c in res.get("claims", [])
    )


def test_06_concurrent_health_and_validation_requests():
    client = TestClient(app)

    def _hit(i: int) -> int:
        return client.get("/api/health").status_code

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        codes = list(ex.map(_hit, range(12)))
    assert all(c == 200 for c in codes)
