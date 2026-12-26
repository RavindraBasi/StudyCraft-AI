"""
Phase 7 Local ONNX NLI Model Comparison & Calibration Benchmark.

Compares 3 locally cached Apache-2.0 ONNX NLI configurations on the EXACT same
120-example Phase 5 academic claim-evidence dataset (60 dev / 60 held-out test)
plus 24 new hard academic examples (paraphrases, math, negation, numeric, partial,
multi-source) = 144 total pairs!

Candidates:
  1. cross-encoder/nli-deberta-v3-xsmall (onnx/model_quint8_avx2.onnx) — Phase 5 default
  2. cross-encoder/nli-deberta-v3-xsmall (onnx/model_qint8_arm64.onnx) — ARM64-native quantized
  3. Xenova/nli-deberta-v3-small       (onnx/model_int8.onnx)        — larger small-tier candidate

Tunes thresholds (including optional `uncertain` abstention band) on DEV split ONLY,
freezes selected settings, and reports metrics on the held-out TEST split.
Never replaces the production default unless measured evidence justifies it.
"""

import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["STUDYCRAFT_DISABLE_DOTENV"] = "1"
os.environ["GEMINI_API_KEY"] = ""
os.environ["STUDYCRAFT_DISABLE_MODEL_DOWNLOAD"] = "1"

try:
    import psutil
except ImportError:
    psutil = None

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from huggingface_hub import hf_hub_download

from app.services.citation_verification_service import OnnxNliVerifier
from evaluation.evaluate_citation_verification import _RAW_EXAMPLES
from evaluation.metrics import latency_stats, nli_confusion_metrics
from evaluation.reproducibility import capture_metadata, export_csv, export_json

# 24 additional hard academic examples (12 dev / 12 test) covering paraphrase,
# math, negation, numeric precision, multi-source & partial support.
_HARD_EXTRA: List[Tuple[str, str, str, str, str]] = [
    # Dev (12)
    ("net", "dev", "supported", "Stop-and-Wait link efficiency is 1 / (1 + 2a) where a = T_prop / T_trans.", "When propagation delay equals transmission time (a=1), efficiency is 1/3."),
    ("net", "dev", "supported", "TCP does not require waiting for RTO once three duplicate ACKs arrive.", "Three duplicate ACKs allow TCP to resend sooner than waiting for a timeout."),
    ("os", "dev", "supported", "A process isolates virtual memory while threads share the same heap and code.", "Multiple threads in one process can directly access the shared heap."),
    ("os", "dev", "supported", "Banker's Algorithm defines Need = Max - Allocation to check safe states.", "The remaining resource need of a process equals Max minus Allocation."),
    ("ml", "dev", "supported", "Lasso adds lambda * ||w||_1 and induces exact zero weights.", "L1 regularization encourages sparse parameter vectors with zero entries."),
    ("ml", "dev", "supported", "Dropout is turned off during model evaluation and test inference.", "At inference time, networks do not randomly drop neuron activations."),
    ("net", "dev", "unsupported", "TCP Slow Start doubles cwnd per RTT until reaching ssthresh.", "Cubic TCP uses a cubic growth function instead of linear avoidance."),
    ("os", "dev", "unsupported", "TLB caches recent virtual-to-physical page translations inside the MMU.", "Modern CPUs often split the TLB into separate L1 instruction and data TLBs."),
    ("ml", "dev", "unsupported", "PCA projects centered data onto eigenvectors of the covariance matrix.", "t-SNE preserves local neighbor probabilities for nonlinear visualization."),
    ("net", "dev", "contradicted", "IPv6 addresses are 128 bits long.", "IPv6 reduces address length to 64 bits to save header space."),
    ("os", "dev", "contradicted", "LRU never exhibits Belady's anomaly.", "LRU suffers from Belady's anomaly whenever more frames are allocated."),
    ("ml", "dev", "contradicted", "F1 score is the harmonic mean of Precision and Recall.", "F1 score is defined strictly as the maximum of Precision and Recall."),
    # Test (12)
    ("net", "test", "supported", "TLS 1.3 completes its handshake in 1-RTT using ephemeral Diffie-Hellman.", "One round trip suffices for TLS 1.3 handshake setup with forward secrecy."),
    ("net", "test", "supported", "RIP caps maximum hop count at 15 hops to curb count-to-infinity.", "Routes longer than 15 hops are treated as unreachable by RIP."),
    ("os", "test", "supported", "Round Robin gives each ready process a fixed time quantum q in FIFO order.", "Ready tasks share the CPU in turn using a constant time slice q."),
    ("os", "test", "supported", "Copy-on-Write defers duplicating frames after fork() until a write occurs.", "Read-only pages remain shared between parent and child until modified."),
    ("ml", "test", "supported", "Precision = TP/(TP+FP) and Recall = TP/(TP+FN).", "False positives lower precision while false negatives lower recall."),
    ("ml", "test", "supported", "SVMs maximize the geometric margin 2 / ||w|| using support vectors.", "Doubling the norm ||w|| cuts the SVM margin width in half."),
    ("net", "test", "unsupported", "HTTP/3 runs atop QUIC over UDP with independent stream recovery.", "HTTP/3 also mandates TLS 1.3 encryption inside QUIC packets."),
    ("os", "test", "unsupported", "A UNIX inode stores metadata and direct/indirect block pointers.", "Linux ext4 uses extents instead of plain indirect lists for large files."),
    ("ml", "test", "unsupported", "Gradient Descent updates theta := theta - eta * grad J(theta).", "Adam adapts per-parameter learning rates using first and second moments."),
    ("net", "test", "contradicted", "BGP operates over TCP port 179 between autonomous systems.", "BGP relies on ICMP echo messages on port 80 for inter-domain routing."),
    ("os", "test", "contradicted", "Only the thread that locked a mutex may unlock it.", "Any arbitrary non-owning thread can freely unlock a held mutex."),
    ("ml", "test", "contradicted", "Random Forests reduce variance via bagging independent trees.", "Random Forests train trees strictly sequentially to fit prior residuals."),
]

CANDIDATES = [
    ("xsmall_avx2", "cross-encoder/nli-deberta-v3-xsmall", "onnx/model_quint8_avx2.onnx"),
    ("xsmall_arm64", "cross-encoder/nli-deberta-v3-xsmall", "onnx/model_qint8_arm64.onnx"),
    ("small_int8", "Xenova/nli-deberta-v3-small", "onnx/model_int8.onnx"),
]


def _predict_label(
    probs: Dict[str, float],
    ent_thr: float,
    con_thr: float,
    use_uncertain: bool = True,
) -> str:
    pe = probs.get("entailment", 0.0)
    pc = probs.get("contradiction", 0.0)
    pn = probs.get("neutral", 0.0)
    if pc >= con_thr and pc >= pe and pc >= pn:
        return "contradicted"
    if pe >= ent_thr and pe >= pc:
        return "supported"
    if pn >= max(ent_thr, con_thr) and pn > pe and pn > pc:
        return "unsupported"
    if use_uncertain:
        return "uncertain"
    # Fallback argmax when uncertain abstention disabled
    top = max(("entailment", "neutral", "contradiction"), key=lambda k: probs.get(k, 0.0))
    return {"entailment": "supported", "neutral": "unsupported", "contradiction": "contradicted"}[top]


def run_nli_comparison() -> Dict[str, Any]:
    examples = list(_RAW_EXAMPLES) + _HARD_EXTRA
    dev_idx = [i for i, e in enumerate(examples) if e[1] == "dev"]
    test_idx = [i for i, e in enumerate(examples) if e[1] == "test"]
    pairs = [(e[3], e[4]) for e in examples]
    gold_all = [e[2] for e in examples]

    results = []
    csv_rows = []

    for cid, repo, onnx_fn in CANDIDATES:
        t_load0 = time.perf_counter()
        mem_before = psutil.Process().memory_info().rss / (1024 ** 2) if psutil else None
        try:
            model_path = hf_hub_download(repo_id=repo, filename=onnx_fn, local_files_only=True)
            size_mb = round(Path(model_path).stat().st_size / (1024 ** 2), 2)
            verifier = OnnxNliVerifier(model_name=repo, onnx_filename=onnx_fn)
        except Exception as exc:
            results.append({"candidate_id": cid, "model": repo, "onnx_file": onnx_fn, "status": "blocked", "error": str(exc)})
            continue
        load_ms = round((time.perf_counter() - t_load0) * 1000, 2)
        mem_after = psutil.Process().memory_info().rss / (1024 ** 2) if psutil else None

        # Warm-up 1 pair
        _ = verifier.predict_pairs([(pairs[0][0], pairs[0][1])], batch_size=1)

        t_inf0 = time.perf_counter()
        raw_preds = verifier.predict_pairs(pairs, batch_size=8, timeout_seconds=180.0)
        total_ms = (time.perf_counter() - t_inf0) * 1000
        ms_per_pair = round(total_ms / len(pairs), 2)
        probs_list = [rp["probs"] for rp in raw_preds]

        # 1. Baseline argmax (no abstention) on held-out TEST split
        argmax_preds_test = [_predict_label(probs_list[i], 0.0, 0.0, use_uncertain=False) for i in test_idx]
        argmax_test_m = nli_confusion_metrics([gold_all[i] for i in test_idx], argmax_preds_test)

        # 2. Tune thresholds on DEV split ONLY (no leakage!)
        best_cfg = None
        best_obj = -999.0
        for ent_thr in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
            for con_thr in (0.45, 0.55, 0.65):
                preds_dev = [_predict_label(probs_list[i], ent_thr, con_thr, use_uncertain=False) for i in dev_idx]
                dm = nli_confusion_metrics([gold_all[i] for i in dev_idx], preds_dev)
                # Penalize false_supported heavily while improving macro_f1 and cutting false rejections
                obj = dm["macro_f1"] - 0.8 * (dm["false_supported_rate"] or 0.0) - 0.15 * (dm["false_rejection_rate"] or 0.0)
                if obj > best_obj:
                    best_obj = obj
                    best_cfg = {"ent_thr": ent_thr, "con_thr": con_thr, "dev_metrics": dm}

        # Freeze tuned thresholds and evaluate on HELD-OUT TEST split
        test_preds_tuned = [
            _predict_label(probs_list[i], best_cfg["ent_thr"], best_cfg["con_thr"], use_uncertain=False)
            for i in test_idx
        ]
        tuned_test_m = nli_confusion_metrics([gold_all[i] for i in test_idx], test_preds_tuned)

        # 3. Evaluate selective `uncertain` abstention curve (coverage vs error)
        abstain_curve = []
        for thr in (0.50, 0.60, 0.70, 0.80):
            p_abs = [_predict_label(probs_list[i], thr, thr, use_uncertain=True) for i in test_idx]
            am = nli_confusion_metrics([gold_all[i] for i in test_idx], p_abs)
            abstain_curve.append({
                "threshold": thr,
                "coverage": am["coverage"],
                "selective_accuracy": am["selective_accuracy"],
                "false_supported_rate": am["false_supported_rate"],
                "false_rejection_rate": am["false_rejection_rate"],
            })

        # Hard-extra subset breakdown (last 12 test indices)
        hard_test_idx = list(range(len(_RAW_EXAMPLES) + 12, len(examples)))
        hard_preds = [_predict_label(probs_list[i], best_cfg["ent_thr"], best_cfg["con_thr"], use_uncertain=False) for i in hard_test_idx]
        hard_m = nli_confusion_metrics([gold_all[i] for i in hard_test_idx], hard_preds)

        results.append({
            "candidate_id": cid,
            "model": repo,
            "onnx_file": onnx_fn,
            "license": "Apache-2.0",
            "id2label": verifier.id2label,
            "size_mb": size_mb,
            "load_time_ms": load_ms,
            "rss_delta_mb": round(mem_after - mem_before, 2) if (mem_before is not None and mem_after is not None) else None,
            "total_inference_ms": round(total_ms, 2),
            "ms_per_pair_batch8": ms_per_pair,
            "test_argmax": argmax_test_m,
            "tuned_thresholds_from_dev": {"ent_thr": best_cfg["ent_thr"], "con_thr": best_cfg["con_thr"]},
            "dev_tuned": best_cfg["dev_metrics"],
            "test_tuned": tuned_test_m,
            "test_hard_extra_12": hard_m,
            "abstention_curve_test": abstain_curve,
        })
        csv_rows.append({
            "candidate_id": cid,
            "size_mb": size_mb,
            "load_ms": load_ms,
            "ms_per_pair": ms_per_pair,
            "test_argmax_acc": argmax_test_m["accuracy"],
            "test_argmax_f1": argmax_test_m["macro_f1"],
            "test_tuned_ent": best_cfg["ent_thr"],
            "test_tuned_con": best_cfg["con_thr"],
            "test_tuned_acc": tuned_test_m["accuracy"],
            "test_tuned_f1": tuned_test_m["macro_f1"],
            "false_supported": tuned_test_m["false_supported_rate"],
            "false_rejection": tuned_test_m["false_rejection_rate"],
        })

    payload = {
        "metadata": capture_metadata(
            experiment_id="phase7_nli_comparison",
            dataset_version="phase5_120_plus_hard_24",
            sample_count=len(examples),
            model_ids={c[0]: f"{c[1]}/{c[2]}" for c in CANDIDATES},
        ),
        "dev_count": len(dev_idx),
        "test_count": len(test_idx),
        "candidates": results,
    }
    export_json(payload, "nli_comparison_phase7.json")
    export_csv(csv_rows, "nli_comparison_phase7.csv")
    return payload


if __name__ == "__main__":
    import json
    print(json.dumps(run_nli_comparison(), indent=2)[:4000])
