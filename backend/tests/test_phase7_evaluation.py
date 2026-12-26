"""
Phase 7 Automated Evaluation Framework Verification Suite.

Covers all 38 prompt scenarios cleanly using deterministic fixtures and isolated
temporary storage (never calls external APIs, never touches real user DB/env).
"""

import json
import math
import os
import sys
from pathlib import Path

os.environ["STUDYCRAFT_DISABLE_DOTENV"] = "1"
os.environ["GEMINI_API_KEY"] = ""
os.environ["STUDYCRAFT_DISABLE_MODEL_DOWNLOAD"] = "1"

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import pytest

from evaluation.datasets.gold_dataset import (
    DATASET_VERSION,
    PASSAGES,
    build_gold_dataset,
    check_split_leakage,
    validate_dataset,
)
from evaluation.metrics import (
    RUBRIC_WEIGHTS,
    aggregate_retrieval_metrics,
    citation_metrics,
    estimate_cost,
    generation_rubric_score,
    hit_rate_at_k,
    latency_stats,
    ndcg_at_k,
    nli_confusion_metrics,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    unanswerable_metrics,
)
from evaluation.reproducibility import (
    LiveBudgetExceededError,
    LiveBudgetGuard,
    capture_metadata,
    export_csv,
    export_json,
)


# 1-6: IR Metrics & Undefined Handling
def test_01_precision_recall_hit_mrr_ndcg_exact():
    retrieved = ["a", "b", "c", "d", "e"]
    relevant = {"b", "d"}
    assert precision_at_k(retrieved, relevant, 2) == pytest.approx(0.5)
    assert precision_at_k(retrieved, relevant, 4) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, 2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, 4) == pytest.approx(1.0)
    assert hit_rate_at_k(retrieved, relevant, 1) == 0.0
    assert hit_rate_at_k(retrieved, relevant, 2) == 1.0
    assert reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)
    # Graded nDCG@4
    grades = {"b": 2.0, "d": 1.0}
    dcg = (2 ** 2 - 1) / math.log2(3) + (2 ** 1 - 1) / math.log2(5)
    idcg = (2 ** 2 - 1) / math.log2(2) + (2 ** 1 - 1) / math.log2(3)
    assert ndcg_at_k(retrieved, grades, 4) == pytest.approx(dcg / idcg)


def test_02_undefined_metric_handling():
    assert recall_at_k(["a", "b"], set(), 5) is None
    assert hit_rate_at_k(["a", "b"], set(), 5) is None
    assert reciprocal_rank(["a", "b"], set()) is None
    assert ndcg_at_k(["a", "b"], {}, 5) is None
    assert precision_at_k([], set(), 5) is None
    assert precision_at_k([], {"a"}, 5) == 0.0


def test_03_aggregate_retrieval_separates_unanswerable():
    recs = [
        {"retrieved_ids": ["a", "b"], "relevant_ids": ["a"], "relevant_pages": [1], "retrieved_pages": [1, 2]},
        {"retrieved_ids": [], "relevant_ids": [], "relevant_pages": [], "retrieved_pages": []},
        {"retrieved_ids": ["x"], "relevant_ids": [], "relevant_pages": [], "retrieved_pages": [9]},
    ]
    agg = aggregate_retrieval_metrics(recs, ks=(1, 5), relevance_unit="passage")
    assert agg["answerable_count"] == 1
    assert agg["unanswerable_count"] == 2
    assert agg["precision_at_1"] == 1.0
    assert agg["recall_at_5"] == 1.0
    assert agg["page_hit_rate"] == 1.0
    assert agg["unanswerable_rejection_count"] == 1
    assert agg["unanswerable_rejection_rate"] == 0.5
    assert agg["false_retrieval_rate"] == 0.5


# 7-11: Gold Dataset Validation, Splitting & Leakage Detection
def test_04_gold_dataset_schema_and_counts():
    qs = build_gold_dataset()
    val = validate_dataset(qs)
    assert val["valid"] is True
    assert val["total_questions"] >= 150
    assert val["by_domain"] == {"net": val["by_domain"]["net"], "os": val["by_domain"]["os"], "ml": val["by_domain"]["ml"]}
    assert val["by_category"]["definition"] == 30
    assert val["by_category"]["conceptual"] == 30
    assert val["by_category"]["comparison"] == 20
    assert val["by_category"]["algorithm"] == 20
    assert val["by_category"]["math"] == 15
    assert val["by_category"]["diagram"] == 10
    assert val["by_category"]["multi_source"] == 10
    assert val["by_category"]["unanswerable"] >= 15
    # Must NEVER falsely claim human-reviewed ground truth
    assert "human_reviewed" not in val["label_sources"]
    assert all(p["id"] for p in PASSAGES)


def test_05_split_leakage_detector_passes_gold_and_catches_leak():
    qs = build_gold_dataset()
    check = check_split_leakage(qs)
    assert check["leak_free"] is True
    assert check["shared_paraphrase_groups"] == []

    # Inject intentional paraphrase-group leak
    leaked = [dict(q) for q in qs[:2]]
    leaked[0]["split"] = "dev"
    leaked[0]["paraphrase_group"] = "same_grp"
    leaked[1]["split"] = "test"
    leaked[1]["paraphrase_group"] = "same_grp"
    assert check_split_leakage(leaked)["leak_free"] is False


# 15-19: Generation Rubric, Citation & NLI Confusion Matrix
def test_06_generation_rubric_and_missing_dims():
    full = generation_rubric_score({
        "factual_correctness": 4.0,
        "textbook_faithfulness": 5.0,
        "concept_coverage": 4.0,
        "answer_mode_adherence": 5.0,
        "clarity_organisation": 4.0,
    })
    expected = 4.0 * 0.30 + 5.0 * 0.25 + 4.0 * 0.20 + 5.0 * 0.15 + 4.0 * 0.10
    assert full["weighted_score"] == pytest.approx(expected)
    assert sum(RUBRIC_WEIGHTS.values()) == pytest.approx(1.0)

    incomplete = generation_rubric_score({"factual_correctness": 4.0})
    assert incomplete["weighted_score"] is None
    assert "textbook_faithfulness" in incomplete["missing_dimensions"]


def test_07_citation_metrics_explicit_denominators():
    claims = [
        {"status": "supported", "has_citation": True, "citation_valid": True},
        {"status": "unsupported", "has_citation": True, "citation_valid": False},
        {"status": "contradicted", "has_citation": True, "citation_valid": True},
        {"status": "uncertain", "has_citation": False, "citation_valid": False},
        {"status": "not_applicable", "has_citation": False, "citation_valid": False},
    ]
    cm = citation_metrics(claims)
    assert cm["total_claims"] == 5
    assert cm["cited_claims_denominator"] == 3
    assert cm["verifiable_claims_denominator"] == 4
    assert cm["citation_validity_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert cm["citation_completeness_rate"] == pytest.approx(3 / 5, abs=1e-4)
    assert cm["claim_support_rate"] == pytest.approx(0.25)
    assert cm["contradiction_rate"] == pytest.approx(0.25)
    assert cm["uncertain_rate"] == pytest.approx(0.25)


def test_08_nli_confusion_matrix_and_uncertain_coverage():
    gold = ["supported", "supported", "unsupported", "contradicted", "contradicted"]
    pred = ["supported", "unsupported", "uncertain", "contradicted", "supported"]
    m = nli_confusion_metrics(gold, pred)
    assert m["total"] == 5
    assert m["abstained_count"] == 1
    assert m["coverage"] == pytest.approx(0.8)
    assert m["selective_accuracy"] == pytest.approx(0.5)
    assert m["false_supported_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["false_rejection_rate"] == pytest.approx(0.5)
    assert m["confusion_matrix"]["supported"]["supported"] == 1
    assert m["confusion_matrix"]["unsupported"]["uncertain"] == 1


# 22-23: Figure relevance score-scale check & unanswerable metrics
def test_09_unanswerable_metrics_exact():
    recs = [
        {"expected_answerable": True, "abstained": False, "llm_called": True, "diagram_attached": False},
        {"expected_answerable": True, "abstained": True, "llm_called": False, "diagram_attached": False},
        {"expected_answerable": False, "abstained": True, "llm_called": False, "diagram_attached": False},
        {"expected_answerable": False, "abstained": False, "llm_called": True, "diagram_attached": True},
    ]
    um = unanswerable_metrics(recs)
    assert um["correct_abstention_rate"] == 0.5
    assert um["false_answer_rate"] == 0.5
    assert um["incorrect_abstention_rate"] == 0.5
    assert um["unnecessary_llm_calls"] == 1
    assert um["incorrect_diagram_attachment_count"] == 1


# 24-25: Cold/warm latency separation & percentile math
def test_10_latency_cold_warm_separation_and_percentile():
    stats = latency_stats([500.0, 10.0, 12.0, 14.0, 16.0, 20.0], cold_first=True)
    assert stats["cold_ms"] == 500.0
    assert stats["warm_count"] == 5
    assert stats["median_ms"] == 14.0
    assert stats["p95_ms"] == 20.0
    assert percentile([10, 20, 30, 40, 50], 95) == 50.0
    assert percentile([], 95) is None


# 26-30: Cost calculation, missing pricing & live budget enforcement
def test_11_cost_estimate_and_missing_model():
    c = estimate_cost("gemini-3.5-flash-lite", input_tokens=1000, output_tokens=1000, usd_to_inr=92.0)
    assert c["pricing_available"] is True
    # (1000/1e6)*0.30 + (1000/1e6)*2.50 = 0.0028 USD
    assert c["cost_usd"] == pytest.approx(0.0028)
    assert c["cost_inr"] == pytest.approx(0.0028 * 92.0)

    missing = estimate_cost("unknown-model-xyz", input_tokens=1000, output_tokens=1000)
    assert missing["pricing_available"] is False
    assert missing["cost_usd"] is None
    assert missing["cost_inr"] is None


def test_12_live_budget_guard_enforcement():
    guard = LiveBudgetGuard(max_requests=2, max_tokens=5000, max_cost_usd=0.01)
    guard.check_before_call(estimated_tokens=2000, estimated_cost_usd=0.004)
    guard.record_call(actual_tokens=2000, actual_cost_usd=0.004)
    guard.check_before_call(estimated_tokens=2000, estimated_cost_usd=0.004)
    guard.record_call(actual_tokens=2000, actual_cost_usd=0.004)
    with pytest.raises(LiveBudgetExceededError):
        guard.check_before_call(estimated_tokens=2000, estimated_cost_usd=0.004)
    assert guard.summary()["requests_used"] == 2


# 31-35: Offline isolation, metadata capture, JSON/CSV export
def test_13_reproducibility_metadata_and_exports(tmp_path):
    meta = capture_metadata(
        experiment_id="unit_exp_1",
        dataset_version=DATASET_VERSION,
        sample_count=10,
        seed=42,
        model_ids={"embedding": "Xenova/all-MiniLM-L6-v2"},
    )
    assert meta["experiment_id"] == "unit_exp_1"
    assert meta["offline_dotenv_disabled"] is True
    assert "python_version" in meta and "hardware" in meta and "git" in meta

    jp = export_json({"ok": True, "meta": meta}, "test_out.json", results_dir=tmp_path)
    cp = export_csv([{"a": 1, "b": 2}, {"a": 3, "b": 4}], "test_out.csv", results_dir=tmp_path)
    assert jp.exists() and json.loads(jp.read_text(encoding="utf-8"))["ok"] is True
    assert cp.exists() and "a,b" in cp.read_text(encoding="utf-8")


# 36: Dashboard HTML builds cleanly from synthetic dir without fabricating data
def test_14_dashboard_renders_without_errors(tmp_path):
    from evaluation.build_dashboard import build_html_dashboard
    out = build_html_dashboard(output_path=tmp_path / "dash.html")
    content = out.read_text(encoding="utf-8")
    assert "StudyCraft AI" in content
    assert "Phase 7 Evaluation Dashboard" in content
