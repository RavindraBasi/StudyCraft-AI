"""
Unified, transparent evaluation metrics for Phase 7 RAG evaluation.

Every metric defines its denominator explicitly, handles undefined cases
(e.g., recall when there are 0 relevant items -> None), separates cold vs warm
latencies, and distinguishes heuristic/model scores from human ground truth.
"""

import math
import statistics
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Official Google Gemini API paid-tier pricing (USD per 1M tokens)
# Source: https://ai.google.dev/gemini-api/docs/pricing (retrieved 2026-12-26)
GEMINI_PRICING_USD_PER_1M: Dict[str, Dict[str, float]] = {
    "gemini-3.5-flash-lite": {
        "input_per_1m": 0.30,
        "output_per_1m": 2.50,
        "cached_input_per_1m": 0.03,
    },
    "gemini-3.1-flash-lite": {
        "input_per_1m": 0.25,
        "output_per_1m": 1.50,
        "cached_input_per_1m": 0.025,
    },
}

# December 2026 monthly average USD -> INR exchange rate (range Rs 91.56 - Rs 93.20)
# Sources: investing.com, x-rates.com, exchangerates.org.uk (retrieved 2026-12-26)
DEFAULT_USD_TO_INR = 92.57
EXCHANGE_RATE_META = {
    "rate": DEFAULT_USD_TO_INR,
    "period": "December 2026 monthly average",
    "sources": ["investing.com", "x-rates.com", "exchangerates.org.uk"],
    "retrieved_date": "2026-12-26",
}

RUBRIC_WEIGHTS: Dict[str, float] = {
    "factual_correctness": 0.30,
    "textbook_faithfulness": 0.25,
    "concept_coverage": 0.20,
    "answer_mode_adherence": 0.15,
    "clarity_organisation": 0.10,
}


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> Optional[float]:
    if k <= 0:
        return None
    top_k = list(retrieved_ids[:k])
    if not top_k:
        return 0.0 if relevant_ids else None
    hits = sum(1 for item in top_k if item in relevant_ids)
    return hits / k


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> Optional[float]:
    """Return None (undefined) when relevant_ids is empty."""
    if not relevant_ids or k <= 0:
        return None
    top_k = set(retrieved_ids[:k])
    return len(top_k & relevant_ids) / len(relevant_ids)


def hit_rate_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> Optional[float]:
    if not relevant_ids or k <= 0:
        return None
    return 1.0 if any(item in relevant_ids for item in retrieved_ids[:k]) else 0.0


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: Set[str]) -> Optional[float]:
    if not relevant_ids:
        return None
    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevance_grades: Dict[str, float],
    k: int,
) -> Optional[float]:
    """Compute binary or graded nDCG@K. Returns None when no relevant items exist."""
    positive_grades = sorted((g for g in relevance_grades.values() if g > 0), reverse=True)
    if not positive_grades or k <= 0:
        return None

    def _dcg(grades: Sequence[float]) -> float:
        return sum((2.0 ** g - 1.0) / math.log2(i + 2) for i, g in enumerate(grades))

    dcg = _dcg([float(relevance_grades.get(doc_id, 0.0)) for doc_id in retrieved_ids[:k]])
    idcg = _dcg(positive_grades[:k])
    if idcg <= 0.0:
        return None
    return dcg / idcg


def aggregate_retrieval_metrics(
    query_records: List[Dict[str, Any]],
    ks: Sequence[int] = (1, 3, 5, 10),
    relevance_unit: str = "chunk",
) -> Dict[str, Any]:
    """
    Aggregate IR metrics over answerable queries ONLY; report unanswerable
    rejection separately so undefined recall is never polluted by zeros.
    """
    ans_records = [r for r in query_records if r.get("relevant_ids")]
    no_ans_records = [r for r in query_records if not r.get("relevant_ids")]

    summary: Dict[str, Any] = {
        "relevance_unit": relevance_unit,
        "total_queries": len(query_records),
        "answerable_count": len(ans_records),
        "unanswerable_count": len(no_ans_records),
    }

    for k in ks:
        p_vals = [precision_at_k(r["retrieved_ids"], set(r["relevant_ids"]), k) for r in ans_records]
        r_vals = [recall_at_k(r["retrieved_ids"], set(r["relevant_ids"]), k) for r in ans_records]
        h_vals = [hit_rate_at_k(r["retrieved_ids"], set(r["relevant_ids"]), k) for r in ans_records]
        p_clean = [v for v in p_vals if v is not None]
        r_clean = [v for v in r_vals if v is not None]
        h_clean = [v for v in h_vals if v is not None]
        summary[f"precision_at_{k}"] = round(statistics.mean(p_clean), 4) if p_clean else None
        summary[f"recall_at_{k}"] = round(statistics.mean(r_clean), 4) if r_clean else None
        summary[f"hit_rate_at_{k}"] = round(statistics.mean(h_clean), 4) if h_clean else None

    mrr_vals = [reciprocal_rank(r["retrieved_ids"], set(r["relevant_ids"])) for r in ans_records]
    mrr_clean = [v for v in mrr_vals if v is not None]
    summary["mrr"] = round(statistics.mean(mrr_clean), 4) if mrr_clean else None

    for k in (5, 10):
        nd_vals = []
        for r in ans_records:
            grades = r.get("relevance_grades") or {rid: 1.0 for rid in r["relevant_ids"]}
            val = ndcg_at_k(r["retrieved_ids"], grades, k)
            if val is not None:
                nd_vals.append(val)
        summary[f"ndcg_at_{k}"] = round(statistics.mean(nd_vals), 4) if nd_vals else None

    # Relevant page retrieval accuracy (if page sets supplied)
    page_hits = []
    for r in ans_records:
        if r.get("relevant_pages"):
            rel_p = set(r["relevant_pages"])
            ret_p = set(r.get("retrieved_pages") or [])
            page_hits.append(1.0 if (rel_p & ret_p) else 0.0)
    summary["page_hit_rate"] = round(statistics.mean(page_hits), 4) if page_hits else None

    # Unanswerable rejection metrics (separate)
    if no_ans_records:
        abstained = sum(1 for r in no_ans_records if not r.get("retrieved_ids"))
        summary["unanswerable_rejection_count"] = abstained
        summary["unanswerable_rejection_rate"] = round(abstained / len(no_ans_records), 4)
        summary["false_retrieval_rate"] = round(1.0 - (abstained / len(no_ans_records)), 4)
    else:
        summary["unanswerable_rejection_count"] = None
        summary["unanswerable_rejection_rate"] = None
        summary["false_retrieval_rate"] = None

    return summary


def unanswerable_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Evaluate system abstention across answerable & unanswerable questions.
    Each record: {expected_answerable: bool, abstained: bool, llm_called: bool, diagram_attached: bool}
    """
    ans = [r for r in records if r.get("expected_answerable")]
    unans = [r for r in records if not r.get("expected_answerable")]

    correct_abst = sum(1 for r in unans if r.get("abstained"))
    false_ans = sum(1 for r in unans if not r.get("abstained"))
    incorrect_abst = sum(1 for r in ans if r.get("abstained"))
    unnec_llm = sum(1 for r in unans if r.get("llm_called"))
    wrong_diag = sum(1 for r in unans if r.get("diagram_attached"))

    return {
        "answerable_total": len(ans),
        "unanswerable_total": len(unans),
        "correct_abstention_rate": round(correct_abst / len(unans), 4) if unans else None,
        "false_answer_rate": round(false_ans / len(unans), 4) if unans else None,
        "incorrect_abstention_rate": round(incorrect_abst / len(ans), 4) if ans else None,
        "unnecessary_llm_calls": unnec_llm,
        "incorrect_diagram_attachment_count": wrong_diag,
    }


def generation_rubric_score(scores: Dict[str, float]) -> Dict[str, Any]:
    """
    Compute weighted academic rubric score on a 0..1 or 0..5 normalized scale.
    Default weights: 30% factual, 25% faithfulness, 20% coverage, 15% mode, 10% clarity.
    """
    missing = [k for k in RUBRIC_WEIGHTS if k not in scores or scores[k] is None]
    if missing:
        return {"weighted_score": None, "missing_dimensions": missing, "weights": RUBRIC_WEIGHTS}
    total = sum(float(scores[k]) * w for k, w in RUBRIC_WEIGHTS.items())
    return {
        "weighted_score": round(total, 4),
        "missing_dimensions": [],
        "weights": RUBRIC_WEIGHTS,
    }


def citation_metrics(claims: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute claim-level citation & grounding metrics with explicit denominators.
    Each claim dict: {status, has_citation, citation_valid, extracted_ok}
    """
    total = len(claims)
    if total == 0:
        return {
            "total_claims": 0,
            "citation_validity_rate": None,
            "citation_completeness_rate": None,
            "claim_support_rate": None,
            "unsupported_claim_rate": None,
            "contradiction_rate": None,
            "uncertain_rate": None,
            "verification_coverage": None,
        }
    with_cit = [c for c in claims if c.get("has_citation")]
    valid_cit = [c for c in with_cit if c.get("citation_valid")]
    verifiable = [c for c in claims if c.get("status") not in ("not_applicable", "verification_unavailable", None)]
    supported = sum(1 for c in verifiable if c.get("status") == "supported")
    unsupported = sum(1 for c in verifiable if c.get("status") in ("unsupported", "missing_citation", "invalid_citation"))
    contradicted = sum(1 for c in verifiable if c.get("status") == "contradicted")
    uncertain = sum(1 for c in verifiable if c.get("status") == "uncertain")

    return {
        "total_claims": total,
        "cited_claims_denominator": len(with_cit),
        "verifiable_claims_denominator": len(verifiable),
        "citation_validity_rate": round(len(valid_cit) / len(with_cit), 4) if with_cit else None,
        "citation_completeness_rate": round(len(with_cit) / total, 4),
        "verification_coverage": round(len(verifiable) / total, 4),
        "claim_support_rate": round(supported / len(verifiable), 4) if verifiable else None,
        "unsupported_claim_rate": round(unsupported / len(verifiable), 4) if verifiable else None,
        "contradiction_rate": round(contradicted / len(verifiable), 4) if verifiable else None,
        "uncertain_rate": round(uncertain / len(verifiable), 4) if verifiable else None,
    }


def nli_confusion_metrics(
    gold_labels: Sequence[str],
    pred_labels: Sequence[str],
    classes: Sequence[str] = ("supported", "unsupported", "contradicted"),
    abstain_label: str = "uncertain",
) -> Dict[str, Any]:
    """
    Compute 3-class confusion matrix, macro F1, per-class P/R/F1, false supported
    rate, false rejection rate (gold=supported predicted as unsupported/contradicted),
    and selective coverage when predictions use `uncertain` abstention.
    """
    if len(gold_labels) != len(pred_labels) or not gold_labels:
        raise ValueError("gold_labels and pred_labels must be non-empty and equal length.")

    total = len(gold_labels)
    covered_pairs = [(g, p) for g, p in zip(gold_labels, pred_labels) if p != abstain_label]
    abstained = total - len(covered_pairs)
    coverage = len(covered_pairs) / total

    matrix: Dict[str, Dict[str, int]] = {
        g: {p: 0 for p in list(classes) + [abstain_label]} for g in classes
    }
    for g, p in zip(gold_labels, pred_labels):
        if g in matrix:
            matrix[g][p] = matrix[g].get(p, 0) + 1

    correct = sum(1 for g, p in covered_pairs if g == p)
    overall_acc = sum(1 for g, p in zip(gold_labels, pred_labels) if g == p) / total
    selective_acc = (correct / len(covered_pairs)) if covered_pairs else None

    per_class: Dict[str, Dict[str, Optional[float]]] = {}
    f1s: List[float] = []
    for cls in classes:
        tp = sum(1 for g, p in zip(gold_labels, pred_labels) if g == cls and p == cls)
        fp = sum(1 for g, p in zip(gold_labels, pred_labels) if g != cls and p == cls)
        fn = sum(1 for g, p in zip(gold_labels, pred_labels) if g == cls and p != cls)
        prec = tp / (tp + fp) if (tp + fp) else None
        rec = tp / (tp + fn) if (tp + fn) else None
        f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else 0.0
        f1s.append(f1)
        per_class[cls] = {
            "precision": round(prec, 4) if prec is not None else None,
            "recall": round(rec, 4) if rec is not None else None,
            "f1": round(f1, 4),
            "support": tp + fn,
        }

    # False supported rate: gold != supported, predicted == supported
    non_sup = [(g, p) for g, p in zip(gold_labels, pred_labels) if g != "supported"]
    false_sup = sum(1 for _, p in non_sup if p == "supported")
    # False rejection rate: gold == supported, predicted in {unsupported, contradicted}
    gold_sup = [(g, p) for g, p in zip(gold_labels, pred_labels) if g == "supported"]
    false_rej = sum(1 for _, p in gold_sup if p in ("unsupported", "contradicted"))

    return {
        "total": total,
        "coverage": round(coverage, 4),
        "abstained_count": abstained,
        "accuracy": round(overall_acc, 4),
        "selective_accuracy": round(selective_acc, 4) if selective_acc is not None else None,
        "macro_f1": round(statistics.mean(f1s), 4),
        "false_supported_rate": round(false_sup / len(non_sup), 4) if non_sup else None,
        "false_rejection_rate": round(false_rej / len(gold_sup), 4) if gold_sup else None,
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    """Nearest-rank percentile for q in [0, 100]."""
    if not values:
        return None
    if q < 0 or q > 100:
        raise ValueError("Percentile q must be within [0, 100].")
    s = sorted(float(v) for v in values)
    idx = min(len(s) - 1, max(0, math.ceil((q / 100.0) * len(s)) - 1))
    return s[idx]


def latency_stats(
    samples_ms: Sequence[float],
    cold_first: bool = False,
) -> Dict[str, Any]:
    """
    Separate cold-start measurement from warm repeated measurements so
    cold execution never biases median or P95 comparisons.
    """
    if not samples_ms:
        return {
            "sample_count": 0,
            "cold_ms": None,
            "warm_count": 0,
            "median_ms": None,
            "mean_ms": None,
            "p95_ms": None,
            "min_ms": None,
            "max_ms": None,
        }
    cold_ms = round(float(samples_ms[0]), 2) if cold_first else None
    warm = [float(x) for x in (samples_ms[1:] if cold_first else samples_ms)]
    p95 = percentile(warm, 95)
    return {
        "sample_count": len(samples_ms),
        "cold_ms": cold_ms,
        "warm_count": len(warm),
        "median_ms": round(statistics.median(warm), 2) if warm else None,
        "mean_ms": round(statistics.mean(warm), 2) if warm else None,
        "p95_ms": round(p95, 2) if p95 is not None else None,
        "min_ms": round(min(warm), 2) if warm else None,
        "max_ms": round(max(warm), 2) if warm else None,
    }


def estimate_cost(
    model_name: str,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    usd_to_inr: float = DEFAULT_USD_TO_INR,
) -> Dict[str, Any]:
    """
    Estimate API cost from official published pricing (USD per 1M tokens).
    Returns None cost fields honestly when model pricing is unavailable.
    """
    pricing = GEMINI_PRICING_USD_PER_1M.get(model_name)
    if pricing is None:
        return {
            "model_name": model_name,
            "pricing_available": False,
            "cost_usd": None,
            "cost_inr": None,
            "note": f"No verified pricing entry configured for '{model_name}'.",
        }
    billable_in = max(0, int(input_tokens) - int(cached_input_tokens))
    usd = (
        (billable_in / 1_000_000.0) * pricing["input_per_1m"]
        + (max(0, int(cached_input_tokens)) / 1_000_000.0) * pricing.get("cached_input_per_1m", pricing["input_per_1m"])
        + (max(0, int(output_tokens)) / 1_000_000.0) * pricing["output_per_1m"]
    )
    inr = usd * float(usd_to_inr)
    return {
        "model_name": model_name,
        "pricing_available": True,
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "cached_input_tokens": int(cached_input_tokens),
        "cost_usd": round(usd, 8),
        "cost_inr": round(inr, 6),
        "usd_to_inr": float(usd_to_inr),
        "pricing_basis": "estimated_from_official_paid_tier_docs",
    }
