# Backup and Recovery Guide — StudyCraft AI

StudyCraft AI stores persistent user data locally in SQLite, uploaded/extracted files, and ChromaDB. Phase 9 adds [`backend/app/core/backup.py`](../../backend/app/core/backup.py) to create consistent, secret-free backups with SHA-256 integrity verification and isolated restore testing.

## 1. What Is Backed Up vs Excluded

**Included:**
- SQLite database (`sqlite.db`) via Python's online `sqlite3.Connection.backup()` API (consistent even if the app is running)
- `storage/uploads/` (original PDF textbooks)
- `storage/images/` (extracted raster & vector figures)
- `storage/chromadb/` (persistent vector store; rebuildable from SQLite if desired, included for fast recovery)
- `manifest.json` (UTC timestamp, file count, byte sizes, SHA-256 checksum for every file)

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

[`backend/tests/test_phase9_reliability.py`](../../backend/tests/test_phase9_reliability.py) verifies:
- `.env` and secret files are excluded from backups.
- `manifest.json` SHA-256 checks pass on intact backups and **fail** on tampered files.
- `restore_backup_isolated()` restores consistent SQLite tables and storage files to a clean target directory without modifying live data.
