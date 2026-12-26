# Backup and Recovery Guide — StudyCraft AI

StudyCraft AI stores persistent user data locally in SQLite, uploaded/extracted files, and ChromaDB. Phase 9 adds [`backend/app/core/backup.py`](../../backend/app/core/backup.py) to create consistent, secret-free backups with SHA-256 integrity verification and isolated restore testing.

## 1. What Is Backed Up vs Excluded

**Included:**
- SQLite database (`sqlite.db`) via Python's online `sqlite3.Connection.backup()` API + `PRAGMA integrity_check`
- `storage/chromadb/chroma.sqlite3` via Python's online `sqlite3.Connection.backup()` API + `PRAGMA integrity_check` (skipping transient `-wal`/`-shm` sidecars)
- `storage/uploads/` (original PDF textbooks) and `storage/images/` (extracted raster & vector figures)
- `storage/chromadb/` HNSW segment files (for cross-store consistency across SQLite, Chroma segments, and filesystem assets, **stop the backend first** and pass `quiesced=True`)
- `manifest.json` (UTC timestamp, `consistency_mode`, `sqlite_integrity`, file count, SHA-256 checksum for every file)

**Explicitly excluded (secrets):**
- `.env`, `.env.*`, `*.key`, `*.pem` (never copied into backup archives)

## 2. Create a Verified Backup (Windows PowerShell)

```powershell
cd StudyCraft-AI\backend
.\venv\Scripts\python.exe -c "
from pathlib import Path
from app.core.backup import create_backup, verify_backup
dest = Path(r'C:\Backups\StudyCraft-2026-12-26')
manifest = create_backup(dest)
print('Backed up files:', manifest['file_count'])
ok, issues = verify_backup(dest)
print('Verify OK:', ok, 'Issues:', issues)
"
```

## 3. Verify an Existing Backup

`verify_backup()` recomputes SHA-256 for every listed file and detects missing files, byte-length mismatches, or tampering:

```powershell
cd StudyCraft-AI\backend
.\venv\Scripts\python.exe -c "
from pathlib import Path
from app.core.backup import verify_backup
ok, issues = verify_backup(Path(r'C:\Backups\StudyCraft-2026-12-26'))
print('Verify OK:', ok, 'Issues:', issues)
"
```

## 4. Restore to an Isolated Directory First (Recommended)

Always test restores in a separate directory before replacing live data:

```powershell
cd StudyCraft-AI\backend
.\venv\Scripts\python.exe -c "
from pathlib import Path
from app.core.backup import restore_backup_isolated
res = restore_backup_isolated(
    backup_dir=Path(r'C:\Backups\StudyCraft-2026-12-26'),
    target_dir=Path(r'C:\Temp\StudyCraft-Restore-Test'),
)
print(res)
"
```

To perform a live cutover after verifying the isolated restore:
1. Stop the FastAPI backend cleanly so no process holds `sqlite.db` or `chroma.sqlite3` locks.
2. Rename existing `backend\sqlite.db` and `backend\storage` to `.bak` (keep rollback copies!).
3. Copy restored `sqlite.db` and `storage\` into `backend\`.
4. Recreate `backend\.env` separately from your secure password manager / secret store.
5. Start the backend and check `GET http://127.0.0.1:8000/api/health` (`readiness.database === true` and `readiness.storage === true`).

## 5. Automated Verification Evidence

[`backend/tests/test_phase9_reliability.py`](../../backend/tests/test_phase9_reliability.py) and [`backend/tests/test_phase9_1_validation.py`](../../backend/tests/test_phase9_1_validation.py) verify:
- `.env` and secret files are excluded from backups.
- `manifest.json` SHA-256 checks pass on intact backups and **fail** on tampered files.
- `sqlite.db` and `chroma.sqlite3` pass `PRAGMA integrity_check`.
- `restore_backup_isolated()` restores consistent document, page, chunk, figure, sparse FTS5, and ChromaDB dense/figure counts **and** working search to a clean target directory without modifying live data.
