"""
Lightweight zero-dependency static HTML dashboard generator for Phase 7 results.

Reads actual JSON exports inside `backend/evaluation/results/` (and Phase 6
results if present) and emits a self-contained HTML report with explicit badges
distinguishing synthetic vs real-textbook, dev vs held-out, and offline vs live.
"""

import html
import json
from pathlib import Path
from typing import Any, Dict, Optional

RESULTS_DIR = Path(__file__).resolve().parent / "results"
PHASE6_PATH = Path(__file__).resolve().parent / "results_phase6.json"


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val))


def build_html_dashboard(output_path: Optional[Path] = None) -> Path:
    ab = _load_json(RESULTS_DIR / "retrieval_ablation_phase7.json")
    nli = _load_json(RESULTS_DIR / "nli_comparison_phase7.json")
    real = _load_json(RESULTS_DIR / "real_textbooks_phase7.json")
    perf = _load_json(RESULTS_DIR / "performance_scalability_phase7.json")
    p6 = _load_json(PHASE6_PATH)

    sections = []

    if ab:
        rows = "".join(
            f"<tr><td>{_esc(c['label'])}</td><td>{_esc(c['overall']['precision_at_1'])}</td>"
            f"<td>{_esc(c['overall']['recall_at_5'])}</td><td>{_esc(c['overall']['mrr'])}</td>"
            f"<td>{_esc(c['overall']['ndcg_at_5'])}</td><td>{_esc(c['test_held_out']['mrr'])}</td>"
            f"<td>{_esc(c['latency']['median_ms'])} ms</td><td>{_esc(c['latency']['p95_ms'])} ms</td></tr>"
            for c in ab.get("retrieval_and_ablation", [])
        )
        cal = ab.get("relevance_filter_calibration", {})
        sections.append(f"""
        <section>
          <h2>1. Retrieval &amp; Ablation (156 Questions) <span class="badge syn">SYNTHETIC</span> <span class="badge dev">DEV &amp; HELD-OUT</span></h2>
          <p>Dataset valid: <b>{_esc(ab['dataset_validation']['valid'])}</b> | Leak-free splits: <b>{_esc(ab['leakage_check']['leak_free'])}</b> | Frozen dev threshold: <b>{_esc(cal.get('frozen_threshold'))}</b> (held-out abstention: {_esc((cal.get('held_out_test') or {}).get('correct_abstention_rate'))}, false rejection: {_esc((cal.get('held_out_test') or {}).get('incorrect_abstention_rate'))})</p>
          <table><thead><tr><th>Pipeline</th><th>P@1</th><th>R@5</th><th>MRR</th><th>nDCG@5</th><th>Test MRR</th><th>Median</th><th>P95</th></tr></thead><tbody>{rows}</tbody></table>
        </section>""")

    if real:
        brows = "".join(
            f"<tr><td>{_esc(b['title'])}</td><td>{_esc(b['license'])}</td><td>{_esc(b['evaluated_pages'])}/{_esc(b['full_pdf_pages'])}</td>"
            f"<td>{_esc(b['chunk_count'])}</td><td>{_esc(b['chapter_count'])}</td><td>{_esc(b['figures_extracted'])} ({_esc(b['figures_raster'])}R/{_esc(b['figures_vector'])}V)</td></tr>"
            for b in real.get("books", [])
        )
        rrows = "".join(
            f"<tr><td>{_esc(r['method'])}</td><td>{_esc(r['precision_at_1'])}</td><td>{_esc(r['recall_at_5'])}</td>"
            f"<td>{_esc(r['hit_rate_at_5'])}</td><td>{_esc(r['mrr'])}</td><td>{_esc(r['ndcg_at_5'])}</td>"
            f"<td>{_esc(r['latency']['median_ms'])} ms</td></tr>"
            for r in real.get("retrieval_comparison", [])
        )
        sections.append(f"""
        <section>
          <h2>2. Real Open-Licensed Textbook Evaluation <span class="badge real">REAL PDFS</span> <span class="badge auto">TERM-OVERLAP LABELS</span></h2>
          <table><thead><tr><th>Textbook</th><th>License</th><th>Pages</th><th>Chunks</th><th>Chapters</th><th>Figures</th></tr></thead><tbody>{brows}</tbody></table>
          <table><thead><tr><th>Method</th><th>P@1</th><th>R@5</th><th>Hit@5</th><th>MRR</th><th>nDCG@5</th><th>Warm Median</th></tr></thead><tbody>{rrows}</tbody></table>
        </section>""")

    if nli:
        nrows = "".join(
            f"<tr><td>{_esc(c['candidate_id'])}</td><td>{_esc(c.get('size_mb'))} MB</td><td>{_esc(c.get('ms_per_pair_batch8'))} ms</td>"
            f"<td>{_esc((c.get('test_tuned') or {}).get('accuracy'))}</td><td>{_esc((c.get('test_tuned') or {}).get('macro_f1'))}</td>"
            f"<td>{_esc((c.get('test_tuned') or {}).get('false_supported_rate'))}</td><td>{_esc((c.get('test_tuned') or {}).get('false_rejection_rate'))}</td>"
            f"<td>{_esc((c.get('tuned_thresholds_from_dev') or {}).get('ent_thr'))}/{_esc((c.get('tuned_thresholds_from_dev') or {}).get('con_thr'))}</td></tr>"
            for c in nli.get("candidates", []) if c.get("status") != "blocked"
        )
        sections.append(f"""
        <section>
          <h2>3. Local ONNX NLI Comparison (144 Pairs) <span class="badge syn">SYNTHETIC</span> <span class="badge dev">DEV-TUNED / TEST</span></h2>
          <table><thead><tr><th>Candidate</th><th>Size</th><th>ms/pair</th><th>Test Acc</th><th>Macro F1</th><th>False Sup</th><th>False Rej</th><th>Ent/Con Thr</th></tr></thead><tbody>{nrows}</tbody></table>
        </section>""")

    if perf:
        srows = "".join(
            f"<tr><td>{_esc(s['books'])}</td><td>{_esc(s['total_chunks'])}</td><td>{_esc(s['index_duration_ms'])} ms</td>"
            f"<td>{_esc(s['sqlite_kb'])} KB</td><td>{_esc(s['chroma_kb'])} KB</td>"
            f"<td>{_esc(s['dense_search']['median_ms'])} ms</td><td>{_esc(s['sparse_search']['median_ms'])} ms</td>"
            f"<td>{_esc(s['hybrid_search']['median_ms'])} ms</td><td>{_esc(s['hybrid_rerank_search']['median_ms'])} ms</td></tr>"
            for s in perf.get("scalability", [])
        )
        cost = perf.get("cost_analysis", {})
        crows = "".join(
            f"<tr><td>{_esc(m)}</td><td>${_esc(v['per_text_answer_est']['cost_usd'])} (₹{_esc(v['per_text_answer_est']['cost_inr'])})</td>"
            f"<td>${_esc(v['per_visual_explanation_est']['cost_usd'])} (₹{_esc(v['per_visual_explanation_est']['cost_inr'])})</td>"
            f"<td>₹{_esc(v['per_100_text_answers_inr'])}</td><td>₹{_esc(v['per_1000_text_answers_inr'])}</td>"
            f"<td>₹{_esc(v['monthly_2000_notes_400_visuals_inr'])}</td></tr>"
            for m, v in (cost.get("models") or {}).items()
        )
        sections.append(f"""
        <section>
          <h2>4. Scalability &amp; Cost Analysis <span class="badge syn">SYNTHETIC SCALE</span> <span class="badge auto">ESTIMATED BILLING</span></h2>
          <table><thead><tr><th>Books</th><th>Chunks</th><th>Index Time</th><th>SQLite</th><th>Chroma</th><th>Dense Med</th><th>BM25 Med</th><th>Hybrid Med</th><th>Rerank Med</th></tr></thead><tbody>{srows}</tbody></table>
          <p>Exchange rate: ₹{_esc((cost.get('exchange_rate') or {}).get('rate'))}/USD ({_esc((cost.get('exchange_rate') or {}).get('period'))}) | MiniLM/(chars/4) ratio: {_esc((cost.get('token_estimator_calibration') or {}).get('avg_minilm_over_chars_div_4'))}</p>
          <table><thead><tr><th>Model</th><th>Per Text Note</th><th>Per Vision Call</th><th>100 Notes</th><th>1,000 Notes</th><th>2k Notes + 400 Vis/mo</th></tr></thead><tbody>{crows}</tbody></table>
        </section>""")

    if p6:
        vrows = "".join(
            f"<tr><td>{_esc(r['method'])}</td><td>{_esc(r['precision_at_1'])}</td><td>{_esc(r['recall_at_5'])}</td>"
            f"<td>{_esc(r['mrr'])}</td><td>{_esc(r['no_relevant_rejected'])}/{_esc(r['no_relevant_total'])}</td>"
            f"<td>{_esc(r['median_latency_ms'])} ms</td></tr>"
            for r in p6.get("retrieval_comparison", [])
        )
        sections.append(f"""
        <section>
          <h2>5. Visual Retrieval (Phase 6 Corpus) <span class="badge syn">SYNTHETIC</span></h2>
          <table><thead><tr><th>Method</th><th>P@1</th><th>R@5</th><th>MRR</th><th>No-Rel Rejected</th><th>Median</th></tr></thead><tbody>{vrows}</tbody></table>
        </section>""")

    doc_html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>StudyCraft AI — Phase 7 Evaluation Dashboard</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:1180px;margin:2rem auto;padding:0 1rem;background:#0f172a;color:#e2e8f0;line-height:1.5}}
h1{{margin-bottom:.25rem;color:#f8fafc}} h2{{margin-top:2rem;border-bottom:1px solid #334155;padding-bottom:.4rem;color:#93c5fd}}
section{{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:1rem 1.25rem;margin-bottom:1.25rem}}
table{{width:100%;border-collapse:collapse;margin:.75rem 0;font-size:.9rem}} th,td{{padding:.48rem .6rem;border-bottom:1px solid #334155;text-align:left}}
th{{background:#0f172a;color:#cbd5e1}} tr:hover td{{background:#263449}}
.badge{{font-size:.7rem;padding:.18rem .45rem;border-radius:4px;margin-left:.4rem;font-weight:600;vertical-align:middle}}
.syn{{background:#334155;color:#fcd34d}} .real{{background:#065f46;color:#6ee7b7}} .dev{{background:#1e3a8a;color:#bfdbfe}} .auto{{background:#4c1d95;color:#ddd6fe}}
</style></head><body>
<h1>StudyCraft AI — Phase 7 Evaluation Dashboard</h1>
<p>Static offline report generated directly from JSON artifacts. No live API calls or human scores fabricated.</p>
{''.join(sections) if sections else '<section><p>No result artifacts found yet.</p></section>'}
</body></html>"""

    out = Path(output_path or (RESULTS_DIR / "phase7_dashboard.html"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc_html, encoding="utf-8")
    return out


if __name__ == "__main__":
    print(build_html_dashboard())
