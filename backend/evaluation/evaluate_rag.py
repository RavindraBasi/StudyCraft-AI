"""
Unified Phase 7 RAG Evaluation CLI.

Supports:
  --mode retrieval   Run controlled 6-way retrieval + ablation on 156-question gold dataset
  --mode nli         Compare 3 local ONNX NLI models + calibrate uncertain band (dev-only)
  --mode real        Evaluate real open-licensed textbooks (Think OS + CNP3-2021)
  --mode performance Run stage timings, 1/3/5/10-book scalability, concurrency & USD/INR cost
  --mode dashboard   Build static offline HTML dashboard from backend/evaluation/results/*.json
  --mode all         Run all offline suites + build dashboard

Strictly offline by default (STUDYCRAFT_DISABLE_DOTENV=1, GEMINI_API_KEY="").
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("STUDYCRAFT_DISABLE_DOTENV", "1")
os.environ.setdefault("GEMINI_API_KEY", "")
os.environ.setdefault("STUDYCRAFT_DISABLE_MODEL_DOWNLOAD", "1")

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from evaluation.reproducibility import RESULTS_DIR


def main() -> int:
    parser = argparse.ArgumentParser(description="StudyCraft AI Phase 7 Unified Evaluation CLI")
    parser.add_argument(
        "--mode",
        choices=["retrieval", "ablation", "nli", "real", "performance", "dashboard", "all"],
        default="all",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}

    if args.mode in ("retrieval", "ablation", "all"):
        from evaluation.evaluate_ablation import run_ablation_evaluation
        print("[Phase 7] Running retrieval & ablation suite (156 questions, 6 pipelines)...")
        res = run_ablation_evaluation(seed=args.seed)
        summary["ablation"] = {"status": "ok", "leak_free": res["leakage_check"]["leak_free"], "configs": len(res["retrieval_and_ablation"])}

    if args.mode in ("nli", "all"):
        from evaluation.evaluate_nli_comparison import run_nli_comparison
        print("[Phase 7] Running 3-way local ONNX NLI comparison & calibration (144 pairs)...")
        res = run_nli_comparison()
        summary["nli"] = {"status": "ok", "candidates": len(res["candidates"])}

    if args.mode in ("real", "all"):
        from evaluation.evaluate_real_textbooks import run_real_textbook_evaluation
        print("[Phase 7] Running real open-licensed textbook evaluation (Think OS + CNP3-2021)...")
        res = run_real_textbook_evaluation()
        summary["real_textbooks"] = {"status": res.get("status", "ok"), "books": len(res.get("books", []))}

    if args.mode in ("performance", "all"):
        from evaluation.evaluate_performance import run_scalability_and_perf
        print("[Phase 7] Running stage performance, scalability (1/3/5/10 books) & cost analysis...")
        res = run_scalability_and_perf()
        summary["performance"] = {"status": "ok", "scales": len(res["scalability"])}

    if args.mode in ("dashboard", "all"):
        from evaluation.build_dashboard import build_html_dashboard
        print("[Phase 7] Generating static offline HTML evaluation dashboard...")
        out = build_html_dashboard()
        summary["dashboard"] = {"status": "ok", "path": str(out)}

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
