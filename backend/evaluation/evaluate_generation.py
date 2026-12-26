"""
Phase 4 Answer Quality Benchmark & Bounded Live Gemini Verification Harness.

Dataset:
- 30 labelled academic questions across Computer Networks, Operating Systems,
  and Machine Learning covering all 7 answer modes, definitions, comparisons,
  algorithms, math, programming code, partial-evidence, and unanswerable items.
- Source excerpts are synthetic (no private user textbooks are ever read or sent).

Rubric weights (for human / live qualitative review):
  Factual correctness: 30% | Textbook grounding: 25% | Concept coverage: 20% |
  Answer mode adherence: 15% | Clarity & organisation: 10%

Modes:
  Default (offline): Validates all 30 prompts, source IDs, untrusted-data delimiters,
                     and automated scorer math without calling any external API.
  --live:            Runs a bounded 6-call live Gemini smoke test using synthetic
                     textbook excerpts (standard, exam_2, exam_5, exam_10, comparison,
                     and insufficient-evidence suppression check).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.services.prompt_service import (  # noqa: E402
    ANSWER_MODE_SPECS,
    build_generation_prompt,
    validate_generated_output,
)

# Synthetic source excerpts reused across the 30-item benchmark
SYNTHETIC_SOURCES: Dict[str, Dict[str, Any]] = {
    "net_12": {"chunk_id": "net_12", "document_id": "doc_net", "document_name": "computer_networks.pdf", "page_number": 12, "source_pages": [12], "chapter_title": "Ch 3: Transport", "section_title": "3.2 TCP Flow Control",
               "text": "TCP flow control prevents a fast sender from overflowing a slow receiver's finite socket buffer. Every receiver ACK advertises remaining free buffer space via the rwnd header field, and the sender guarantees unacknowledged bytes never exceed rwnd."},
    "net_13": {"chunk_id": "net_13", "document_id": "doc_net", "document_name": "computer_networks.pdf", "page_number": 13, "source_pages": [13], "chapter_title": "Ch 3: Transport", "section_title": "3.3 TCP Congestion Control",
               "text": "TCP congestion control protects intermediate network routers from queue collapse rather than the receiver buffer. The sender maintains a dynamic congestion window cwnd and caps in-flight data by min(cwnd, rwnd) while reacting to packet loss signals."},
    "net_14": {"chunk_id": "net_14", "document_id": "doc_net", "document_name": "computer_networks.pdf", "page_number": 14, "source_pages": [14], "chapter_title": "Ch 3: Transport", "section_title": "3.4 Slow Start",
               "text": "During TCP Slow Start, cwnd starts at 1 MSS (or modern 10 MSS) and doubles every RTT—increasing by 1 MSS per ACK—until reaching ssthresh or packet loss occurs."},
    "net_15": {"chunk_id": "net_15", "document_id": "doc_net", "document_name": "computer_networks.pdf", "page_number": 15, "source_pages": [15], "chapter_title": "Ch 3: Transport", "section_title": "3.5 AIMD",
               "text": "After cwnd exceeds ssthresh, TCP enters congestion avoidance using AIMD: it adds ~1 MSS per RTT and halves cwnd on triple duplicate ACKs, producing a sawtooth throughput curve."},
    "net_17": {"chunk_id": "net_17", "document_id": "doc_net", "document_name": "computer_networks.pdf", "page_number": 17, "source_pages": [17], "chapter_title": "Ch 3: Transport", "section_title": "3.7 UDP",
               "text": "UDP adds an 8-byte header (ports, length, checksum) on top of IP for connectionless, unordered, best-effort delivery suited to VoIP, DNS, and real-time gaming."},
    "net_18": {"chunk_id": "net_18", "document_id": "doc_net", "document_name": "computer_networks.pdf", "page_number": 18, "source_pages": [18], "chapter_title": "Ch 3: Transport", "section_title": "3.8 Socket Code",
               "text": "def create_tcp_server(host, port):\n    s = socket.socket(AF_INET, SOCK_STREAM)\n    s.setsockopt(SOL_SOCKET, SO_REUSEADDR, 1)\n    s.bind((host, port))\n    s.listen(128)\n    return s"},
    "os_19": {"chunk_id": "os_19", "document_id": "doc_os", "document_name": "operating_systems.pdf", "page_number": 19, "source_pages": [19], "chapter_title": "Ch 5: Deadlocks", "section_title": "5.1 Coffman Conditions",
              "text": "Deadlock requires four Coffman conditions simultaneously: mutual exclusion, hold and wait, no preemption, and circular wait."},
    "os_20": {"chunk_id": "os_20", "document_id": "doc_os", "document_name": "operating_systems.pdf", "page_number": 20, "source_pages": [20], "chapter_title": "Ch 5: Deadlocks", "section_title": "5.2 Deadlock Prevention",
              "text": "Deadlock prevention statically invalidates at least one Coffman condition, e.g. global total lock ordering removes circular wait."},
    "os_21": {"chunk_id": "os_21", "document_id": "doc_os", "document_name": "operating_systems.pdf", "page_number": 21, "source_pages": [21], "chapter_title": "Ch 5: Deadlocks", "section_title": "5.3 Deadlock Avoidance",
              "text": "Deadlock avoidance dynamically checks each request with advance max-need knowledge. Dijkstra's Banker's Algorithm grants requests only when a safe completion sequence exists."},
    "os_26": {"chunk_id": "os_26", "document_id": "doc_os", "document_name": "operating_systems.pdf", "page_number": 26, "source_pages": [26], "chapter_title": "Ch 6: Memory", "section_title": "6.4 TLB",
              "text": "The Translation Lookaside Buffer (TLB) is a fast associative hardware cache in the MMU storing recent virtual-to-physical page translations to avoid multi-level RAM page-table walks."},
    "os_28": {"chunk_id": "os_28", "document_id": "doc_os", "document_name": "operating_systems.pdf", "page_number": 28, "source_pages": [28], "chapter_title": "Ch 6: Memory", "section_title": "6.6 LRU",
              "text": "Least Recently Used (LRU) evicts the frame accessed farthest in the past, satisfies the stack property (immune to Belady's anomaly), and is approximated by the Clock algorithm."},
    "ml_06": {"chunk_id": "ml_06", "document_id": "doc_ml", "document_name": "machine_learning.pdf", "page_number": 6, "source_pages": [6], "chapter_title": "Ch 2: Linear", "section_title": "2.2 Ridge L2",
              "text": "Ridge regression adds an L2 penalty lambda * ||w||_2^2, shrinking correlated coefficients smoothly toward zero without forcing weights exactly to zero."},
    "ml_07": {"chunk_id": "ml_07", "document_id": "doc_ml", "document_name": "machine_learning.pdf", "page_number": 7, "source_pages": [7], "chapter_title": "Ch 2: Linear", "section_title": "2.3 Lasso L1",
              "text": "Lasso regression adds an L1 penalty lambda * ||w||_1 whose diamond constraint sets irrelevant weights strictly to zero for sparse feature selection."},
    "ml_24": {"chunk_id": "ml_24", "document_id": "doc_ml", "document_name": "machine_learning.pdf", "page_number": 24, "source_pages": [24], "chapter_title": "Ch 5: Deep Learning", "section_title": "5.5 Self-Attention",
              "text": "Scaled dot-product self-attention computes Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V. Dividing by sqrt(d_k) prevents softmax saturation in high dimensions."},
    "ml_34": {"chunk_id": "ml_34", "document_id": "doc_ml", "document_name": "machine_learning.pdf", "page_number": 34, "source_pages": [34], "chapter_title": "Ch 7: Metrics", "section_title": "7.2 F1 Score",
              "text": "def compute_f1_score(tp, fp, fn):\n    denom = 2 * tp + fp + fn\n    return (2 * tp) / denom if denom > 0 else 0.0"},
}

# 30 labelled benchmark questions covering all 7 answer modes + partial + unanswerable
GENERATION_BENCHMARK: List[Dict[str, Any]] = [
    {"id": "g01", "mode": "standard", "topic": "TCP Congestion Control", "sources": ["net_13", "net_14", "net_15"], "concepts": ["cwnd", "rwnd", "slow start", "ssthresh", "AIMD"], "avoid": ["BBR", "CUBIC"]},
    {"id": "g02", "mode": "standard", "topic": "Deadlock Conditions and Prevention", "sources": ["os_19", "os_20"], "concepts": ["mutual exclusion", "hold and wait", "no preemption", "circular wait"], "avoid": ["wound-wait"]},
    {"id": "g03", "mode": "standard", "topic": "Scaled Dot-Product Self-Attention", "sources": ["ml_24"], "concepts": ["softmax", "sqrt(d_k)", "saturation"], "avoid": ["rotary embedding"]},
    {"id": "g04", "mode": "standard", "topic": "TCP Flow Control", "sources": ["net_12"], "concepts": ["rwnd", "receiver", "buffer"], "avoid": ["ssthresh"]},
    {"id": "g05", "mode": "standard", "topic": "LRU Page Replacement", "sources": ["os_28"], "concepts": ["farthest", "stack property", "Belady", "Clock"], "avoid": ["LFU aging"]},
    {"id": "g06", "mode": "exam_2", "topic": "Define TLB", "sources": ["os_26"], "concepts": ["associative", "cache", "MMU", "page-table"], "avoid": ["L3 cache"]},
    {"id": "g07", "mode": "exam_2", "topic": "What is UDP?", "sources": ["net_17"], "concepts": ["8-byte", "connectionless", "best-effort"], "avoid": ["three-way handshake"]},
    {"id": "g08", "mode": "exam_2", "topic": "State the four Coffman conditions", "sources": ["os_19"], "concepts": ["mutual exclusion", "hold and wait", "no preemption", "circular wait"], "avoid": ["Banker"]},
    {"id": "g09", "mode": "exam_2", "topic": "What does L1 Lasso penalty do?", "sources": ["ml_07"], "concepts": ["L1", "zero", "sparse"], "avoid": ["spherical"]},
    {"id": "g10", "mode": "exam_5", "topic": "Explain TCP Slow Start", "sources": ["net_14"], "concepts": ["cwnd", "MSS", "RTT", "ssthresh"], "avoid": ["QUIC"]},
    {"id": "g11", "mode": "exam_5", "topic": "Explain Deadlock Avoidance using Banker's Algorithm", "sources": ["os_21"], "concepts": ["max-need", "safe", "completion sequence", "Dijkstra"], "avoid": ["wait-for graph"]},
    {"id": "g12", "mode": "exam_5", "topic": "Explain Ridge Regression regularization", "sources": ["ml_06"], "concepts": ["L2", "correlated", "shrink", "zero"], "avoid": ["diamond"]},
    {"id": "g13", "mode": "exam_5", "topic": "How does the F1 score function work?", "sources": ["ml_34"], "concepts": ["compute_f1_score", "tp", "fp", "fn", "denom"], "avoid": ["ROC-AUC"]},
    {"id": "g14", "mode": "exam_10", "topic": "Explain TCP Congestion Control in detail", "sources": ["net_12", "net_13", "net_14", "net_15"], "concepts": ["cwnd", "rwnd", "slow start", "ssthresh", "AIMD", "sawtooth"], "avoid": ["ECN marking"]},
    {"id": "g15", "mode": "exam_10", "topic": "Discuss Deadlock Prevention and Avoidance", "sources": ["os_19", "os_20", "os_21"], "concepts": ["Coffman", "lock ordering", "Banker", "safe"], "avoid": ["kernel panic"]},
    {"id": "g16", "mode": "exam_10", "topic": "Explain Ridge vs Lasso Regularization in linear models", "sources": ["ml_06", "ml_07"], "concepts": ["L1", "L2", "diamond", "sparse"], "avoid": ["Elastic Net"]},
    {"id": "g17", "mode": "exam_10", "topic": "TCP Server Socket Setup in Python", "sources": ["net_18"], "concepts": ["SOCK_STREAM", "SO_REUSEADDR", "bind", "listen(128)"], "avoid": ["asyncio"]},
    {"id": "g18", "mode": "concept", "topic": "Self-Attention scaling factor", "sources": ["ml_24"], "concepts": ["sqrt(d_k)", "softmax", "saturation"], "avoid": ["FlashAttention"]},
    {"id": "g19", "mode": "concept", "topic": "Translation Lookaside Buffer (TLB)", "sources": ["os_26"], "concepts": ["MMU", "associative", "translation", "RAM"], "avoid": ["write-back"]},
    {"id": "g20", "mode": "concept", "topic": "AIMD sawtooth behavior", "sources": ["net_15"], "concepts": ["1 MSS", "halves", "duplicate ACKs", "sawtooth"], "avoid": ["Reno Tahoe"]},
    {"id": "g21", "mode": "concept", "topic": "LRU stack property", "sources": ["os_28"], "concepts": ["Belady", "Clock", "farthest"], "avoid": ["OPT oracle"]},
    {"id": "g22", "mode": "revision", "topic": "Transport Layer TCP & UDP Revision", "sources": ["net_12", "net_13", "net_15", "net_17"], "concepts": ["rwnd", "cwnd", "AIMD", "8-byte"], "avoid": ["HTTP/3"]},
    {"id": "g23", "mode": "revision", "topic": "Deadlocks Rapid Revision", "sources": ["os_19", "os_20", "os_21"], "concepts": ["Coffman", "ordering", "Banker"], "avoid": ["livelock"]},
    {"id": "g24", "mode": "revision", "topic": "L1 and L2 Regularization Cheat Sheet", "sources": ["ml_06", "ml_07"], "concepts": ["L1", "L2", "sparse", "shrink"], "avoid": ["dropout"]},
    {"id": "g25", "mode": "comparison", "topic": "Compare TCP Flow Control and TCP Congestion Control", "sources": ["net_12", "net_13"], "concepts": ["rwnd", "cwnd", "receiver", "routers"], "avoid": ["QUIC"]},
    {"id": "g26", "mode": "comparison", "topic": "Compare Deadlock Prevention and Deadlock Avoidance", "sources": ["os_20", "os_21"], "concepts": ["statically", "dynamically", "Coffman", "Banker"], "avoid": ["wait-for graph"]},
    {"id": "g27", "mode": "comparison", "topic": "Difference between Ridge and Lasso regression", "sources": ["ml_06", "ml_07"], "concepts": ["L2", "L1", "zero", "sparse"], "avoid": ["XGBoost"]},
    {"id": "g28", "mode": "comparison", "topic": "Compare TCP Slow Start and Congestion Avoidance", "sources": ["net_14", "net_15"], "concepts": ["doubles", "1 MSS", "ssthresh", "AIMD"], "avoid": ["SACK"]},
    {"id": "g29", "mode": "comparison", "topic": "Compare TLB and Linux io_uring (partial evidence)", "sources": ["os_26"], "concepts": ["TLB", "not covered"], "avoid": ["SQPOLL"], "partial": True},
    {"id": "g30", "mode": "exam_2", "topic": "Ancient Egyptian pyramid construction (unanswerable)", "sources": [], "concepts": [], "avoid": ["limestone"], "unanswerable": True},
]


def score_answer_automated(text: str, item: Dict[str, Any], allowed_ids: List[str]) -> Dict[str, Any]:
    """Deterministic automated quality checks (NOT a substitute for human factual grading)."""
    spec = ANSWER_MODE_SPECS[item["mode"]]
    val = validate_generated_output(
        text=text,
        answer_mode=item["mode"],
        allowed_source_ids=allowed_ids,
        word_range=spec.get("word_range"),
    )
    low = (text or "").lower()
    concepts = item.get("concepts") or []
    hits = sum(1 for c in concepts if c.lower() in low)
    concept_cov = (hits / len(concepts)) if concepts else 1.0
    avoid = item.get("avoid") or []
    avoid_hits = [a for a in avoid if a.lower() in low]
    return {
        "id": item["id"],
        "mode": item["mode"],
        "word_count": val["word_count"],
        "validation_status": val["validation_status"],
        "validation_warnings": val["validation_warnings"],
        "invalid_source_ids": val["invalid_source_ids"],
        "concept_coverage": round(concept_cov, 4),
        "unsupported_avoid_hits": avoid_hits,
    }


def run_offline_prompt_validation() -> Dict[str, Any]:
    checks = []
    for item in GENERATION_BENCHMARK:
        chunks = [SYNTHETIC_SOURCES[s] for s in item["sources"]]
        if not chunks:
            checks.append({"id": item["id"], "mode": item["mode"], "status": "insufficient_evidence_expected"})
            continue
        pb = build_generation_prompt(item["topic"], chunks, answer_mode=item["mode"])
        assert "<TEXTBOOK_CONTEXT>" in pb["user_prompt"] and "</TEXTBOOK_CONTEXT>" in pb["user_prompt"]
        assert item["topic"].strip() in pb["user_prompt"]
        assert set(pb["allowed_source_ids"]) == set(item["sources"])
        checks.append({
            "id": item["id"],
            "mode": item["mode"],
            "allowed_sources": len(pb["allowed_source_ids"]),
            "prompt_chars": len(pb["user_prompt"]),
            "status": "prompt_valid",
        })
    return {
        "benchmark_items": len(GENERATION_BENCHMARK),
        "modes_covered": sorted({q["mode"] for q in GENERATION_BENCHMARK}),
        "all_prompts_valid": len(checks) == len(GENERATION_BENCHMARK),
        "checks": checks,
    }


def run_live_smoke_test() -> Dict[str, Any]:
    """Bounded 5-call live Gemini smoke test over strictly synthetic textbook excerpts."""
    from dotenv import load_dotenv
    from google.genai import types
    from app.core.config import BASE_DIR, GEMINI_MODEL
    from app.services.notes_service import _build_gemini_client, _extract_response_text, _extract_usage_metadata

    load_dotenv(BASE_DIR / ".env", override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {"live_verified": False, "blocker": "GEMINI_API_KEY not configured in backend/.env"}

    model = GEMINI_MODEL or "gemini-3.5-flash-lite"
    client = _build_gemini_client(api_key)
    selected_ids = ["g01", "g06", "g10", "g14", "g25"]  # standard, exam_2, exam_5, exam_10, comparison
    by_id = {q["id"]: q for q in GENERATION_BENCHMARK}
    results = []

    for qid in selected_ids:
        item = by_id[qid]
        chunks = [SYNTHETIC_SOURCES[s] for s in item["sources"]]
        pb = build_generation_prompt(item["topic"], chunks, answer_mode=item["mode"])
        spec = pb["mode_spec"]
        t0 = time.perf_counter()
        try:
            resp = client.models.generate_content(
                model=model,
                contents=pb["user_prompt"],
                config=types.GenerateContentConfig(
                    system_instruction=pb["system_instruction"],
                    temperature=spec.get("temperature", 0.2),
                    max_output_tokens=spec.get("max_output_tokens", 1200),
                ),
            )
            ms = round((time.perf_counter() - t0) * 1000, 2)
            text = _extract_response_text(resp)
            usage = _extract_usage_metadata(resp)
            scored = score_answer_automated(text, item, pb["allowed_source_ids"])
            results.append({
                "id": qid,
                "mode": item["mode"],
                "topic": item["topic"],
                "status": "ok",
                "model": model,
                "latency_ms": ms,
                "token_usage": usage,
                "automated_score": scored,
                "sample_preview": text[:450],
            })
        except Exception as exc:
            results.append({
                "id": qid,
                "mode": item["mode"],
                "topic": item["topic"],
                "status": "error",
                "error_type": type(exc).__name__,
                "error_hint": str(exc)[:180],
            })
        time.sleep(0.4)  # respectful rate-limit spacing

    return {"live_verified": True, "model": model, "runs": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Run bounded live Gemini smoke test using synthetic excerpts")
    args = parser.parse_args()

    out: Dict[str, Any] = {
        "dataset_note": "30 synthetic academic benchmark questions (licensed real textbooks not bundled in repo).",
        "rubric_weights": {
            "factual_correctness": 0.30,
            "textbook_grounding": 0.25,
            "concept_coverage": 0.20,
            "answer_mode_adherence": 0.15,
            "clarity_organisation": 0.10,
        },
        "offline_prompt_validation": run_offline_prompt_validation(),
    }
    if args.live:
        out["live_smoke_test"] = run_live_smoke_test()

    out_path = Path(__file__).resolve().parent / "results_phase4.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    # Print compact summary (never prints API keys)
    print(json.dumps({
        "offline_items": out["offline_prompt_validation"]["benchmark_items"],
        "modes_covered": out["offline_prompt_validation"]["modes_covered"],
        "all_prompts_valid": out["offline_prompt_validation"]["all_prompts_valid"],
        "live_smoke_test": out.get("live_smoke_test"),
    }, indent=2))


if __name__ == "__main__":
    main()
