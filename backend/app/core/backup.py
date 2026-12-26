"""
Safe, consistent local backup & isolated restore verification utility (Phase 9).

Guarantees:
- Uses SQLite's online backup API (`Connection.backup`) so active writes remain consistent.
- Excludes `.env` / secret files by default.
- Records SHA-256 digests for backed-up files in `manifest.json`.
- Never restores over live user data unless caller explicitly supplies target paths.
"""

import hashlib
import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def create_backup(
    db_path: Path,
    storage_dir: Path,
    backup_dir: Path,
) -> Dict[str, Any]:
    """Create a secret-free consistent backup of SQLite DB and storage directory."""
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    backup_dir.mkdir(parents=True, exist_ok=True)

    manifest_files: Dict[str, str] = {}

    # 1. Consistent SQLite online backup
    if db_path.exists():
        dest_db = backup_dir / "sqlite.db"
        src_conn = sqlite3.connect(str(db_path))
        dst_conn = sqlite3.connect(str(dest_db))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()
        manifest_files["sqlite.db"] = _sha256_file(dest_db)

    # 2. Copy storage assets (excluding any accidental .env or secret files)
    storage_dst = backup_dir / "storage"
    if storage_dir.exists():
        for src_file in sorted(storage_dir.rglob("*")):
            if not src_file.is_file():
                continue
            if src_file.name.startswith(".env") or src_file.suffix.lower() in (".key", ".pem"):
                continue
            rel = src_file.relative_to(storage_dir)
            out_file = storage_dst / rel
            out_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, out_file)
            manifest_files[f"storage/{rel.as_posix()}"] = _sha256_file(out_file)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "secrets_excluded": True,
        "file_count": len(manifest_files),
        "files": manifest_files,
    }
    (backup_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_backup(backup_dir: Path) -> Dict[str, Any]:
    """Verify every file recorded in `manifest.json` exists and matches its SHA-256 digest."""
    manifest_path = backup_dir / "manifest.json"
    if not manifest_path.exists():
        return {"valid": False, "error": "manifest.json missing", "checked": 0, "mismatches": []}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files") or {}
    mismatches = []
    for rel_path, expected_sha in files.items():
        candidate = (backup_dir / rel_path).resolve()
        try:
            candidate.relative_to(backup_dir.resolve())
        except ValueError:
            mismatches.append({"path": rel_path, "reason": "path_escape"})
            continue
        if not candidate.exists():
            mismatches.append({"path": rel_path, "reason": "missing"})
            continue
        if _sha256_file(candidate) != expected_sha:
            mismatches.append({"path": rel_path, "reason": "sha256_mismatch"})
    return {
        "valid": len(mismatches) == 0,
        "checked": len(files),
        "mismatches": mismatches,
    }


def restore_backup_isolated(backup_dir: Path, target_dir: Path) -> Dict[str, Any]:
    """Verify and restore a backup into a clean isolated target directory."""
    ver = verify_backup(backup_dir)
    if not ver["valid"]:
        raise ValueError(f"Backup integrity verification failed: {ver['mismatches']}")
    target_dir.mkdir(parents=True, exist_ok=True)
    db_src = backup_dir / "sqlite.db"
    if db_src.exists():
        shutil.copy2(db_src, target_dir / "sqlite.db")
    st_src = backup_dir / "storage"
    if st_src.exists():
        shutil.copytree(st_src, target_dir / "storage", dirs_exist_ok=True)
    return {"restored": True, "target": str(target_dir), "verified_files": ver["checked"]}
