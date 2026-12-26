"""
Controlled Hugging Face Model Prefetch & Checksum Verification Utility (Phase 10).

Downloads ONLY the pinned immutable revisions declared in `app.core.config.HF_PINNED_REVISIONS`
into the configured `HUGGINGFACE_HUB_CACHE` / `HF_HOME` directory and verifies SHA-256 checksums
for the active runtime ONNX artifacts. Safe to re-run offline once cached.

Usage:
    python scripts/prefetch_models.py [--local-only]
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from huggingface_hub import hf_hub_download

from app.core.config import HF_PINNED_REVISIONS

# Active runtime artifacts and verified SHA-256 digests from Phase 9.1 local cache inspection
REQUIRED_ARTIFACTS = [
    (
        "Xenova/all-MiniLM-L6-v2",
        "onnx/model.onnx",
        "759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e",
    ),
    (
        "Xenova/all-MiniLM-L6-v2",
        "tokenizer.json",
        "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
    ),
    (
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        "onnx/model.onnx",
        "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
    ),
    (
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        "tokenizer.json",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
    (
        "cross-encoder/nli-deberta-v3-xsmall",
        "onnx/model_quint8_avx2.onnx",
        "21b14751a95520953bfcc607ceeb617de7cbeaeb6d60f4c8966716c743985337",
    ),
    (
        "cross-encoder/nli-deberta-v3-xsmall",
        "tokenizer.json",
        "5124ef2ead1a10a717703bc436de7f353da76d6340e4587719b42b1693707964",
    ),
    (
        "cross-encoder/nli-deberta-v3-xsmall",
        "config.json",
        "8d9f07bf7ba54a6fc3b1962483056f94c39dcf188db4cf61843e1c88f94b2342",
    ),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Prefetch and verify pinned StudyCraft AI ONNX models.")
    parser.add_argument("--local-only", action="store_true", help="Verify local cache only without downloading.")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    failures = 0

    for repo_id, filename, expected_sha in REQUIRED_ARTIFACTS:
        revision = HF_PINNED_REVISIONS[repo_id]
        try:
            local_path = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    revision=revision,
                    local_files_only=args.local_only,
                )
            )
            actual_sha = _sha256(local_path)
            if actual_sha != expected_sha:
                print(f"[MISMATCH] {repo_id}@{revision[:12]}:{filename} expected={expected_sha[:12]} actual={actual_sha[:12]}")
                failures += 1
            else:
                print(f"[OK] {repo_id}@{revision[:12]}:{filename} ({local_path.stat().st_size:,} bytes)")
        except Exception as exc:
            print(f"[MISSING/ERROR] {repo_id}@{revision[:12]}:{filename} -> {type(exc).__name__}: {exc}")
            failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
