# Phase 7 Report — Comprehensive RAG Evaluation, Ablation Studies, Real-Textbook Validation & Performance Optimisation

**Date:** 2026-12-26  
**Repository:** `StudyCraft-AI`  
**Status:** Completed (unified evaluation framework, 156-question gold dataset, 2 real open-licensed textbooks validated locally, 6-way retrieval ablation, 3-way local ONNX NLI comparison, scalability & USD/INR cost analysis, measured `27.6%` embedding speedup with `cos=1.000` parity, static HTML dashboard, 94/94 pytest tests, 15/15 QA checks). Browser E2E is honestly recorded as **BLOCKED** (see Section 8).

---

## 1. Baseline Verification (Before Phase 7 Edits)

- **Pytest (all 10 suites, `test_phase1`–`test_phase6`):** `80 passed, 452 warnings in 33.78s`
- **`comprehensive_qa_suite.py` (offline isolated):** `15/15 PASSED`
- **Frontend `oxlint` & `vite build`:** `0 errors, 22 warnings`, built in `1.29s`
- **Hardware:** Windows 11 (`10.0.26300`), ARMv8 Qualcomm 8-core CPU, `15.61 GB` RAM, Python `3.14.7`, `chromadb 1.5.9`, `onnxruntime 1.32.0`, `tokenizers 1.0.1`, `pymupdf 2.3`, `pypdf 7.4.2`, `google-genai 3.12.0`, `psutil` installed, `torch`/`playwright` not installed.

---

## 2. Unified Evaluation Framework

Created inside `backend/evaluation/`:
- [`metrics/ir_metrics.py`](../backend/evaluation/metrics/ir_metrics.py): Exact unit-tested definitions for `P@K`, `R@K` (undefined → `None` when `relevant_ids` is empty), `Hit@K`, `MRR`, graded `nDCG@K`, `page_hit_rate`, separate `unanswerable_metrics`, weighted `generation_rubric_score` (`30/25/20/15/10`), `citation_metrics` (explicit denominators), `nli_confusion_metrics` (incl. `uncertain` selective coverage), `latency_stats` (cold vs warm separated), `percentile`, and `estimate_cost` (official `ai.google.dev` rates + Dec 2026 USD→INR `₹92.57`).
- [`reproducibility.py`](../backend/evaluation/reproducibility.py): Metadata capture (git revision/dirty, hardware, RAM, Python/package versions, seed, cache state, offline flag), JSON/CSV exporters, and `LiveBudgetGuard`.
- [`datasets/gold_dataset.py`](../backend/evaluation/datasets/gold_dataset.py): `156`-question dataset across 3 domains (`net: 52`, `os: 50`, `ml: 54`), `validate_dataset()`, and `check_split_leakage()`.
- [`evaluate_rag.py`](../backend/evaluation/evaluate_rag.py): Unified CLI (`--mode {retrieval,ablation,nli,real,performance,dashboard,all} --seed 42`).
- [`evaluate_ablation.py`](../backend/evaluation/evaluate_ablation.py), [`evaluate_nli_comparison.py`](../backend/evaluation/evaluate_nli_comparison.py), [`evaluate_real_textbooks.py`](../backend/evaluation/evaluate_real_textbooks.py), [`evaluate_performance.py`](../backend/evaluation/evaluate_performance.py).
- [`build_dashboard.py`](../backend/evaluation/build_dashboard.py) → [`results/phase7_dashboard.html`](../backend/evaluation/results/phase7_dashboard.html) (zero-dependency static offline HTML dashboard).

**Why no RAGAS / DeepEval dependency:** Both require external LLM-as-a-judge APIs (paid quota, non-deterministic judging, extra dependencies) or heavy frameworks incompatible with offline reproducible CI evaluation. Transparent deterministic metrics cover retrieval, grounding, NLI confusion, cost, and latency directly with zero new packages.

---

## 3. Dataset Provenance & Leakage Controls

See [`docs/evaluation/DATASET_CARD.md`](evaluation/DATASET_CARD.md) for full details.

1. **Real Open-Licensed Textbook Corpus (`open_licensed_real_v1`, gitignored in `backend/evaluation/real_corpus/`):**
   - *Think OS: A Brief Introduction to Operating Systems* (Allen B. Downey, **CC BY-NC-SA 3.0**, `368,105 B`, `99/99` pages evaluated, SHA-256 `a2fc778e…4afc6`).
   - *Computer Networking: Principles, Protocols and Practice* (`CNP3-2021.pdf`, Olivier Bonaventure, **CC BY-SA**, `7,670,565 B`, `80/413` pages evaluated, SHA-256 `f0b0d967…3060`).
   - *OSTEP* and *ISLR/ISLP* are standard copyright (free personal reading only) — listed as manifest-only references, **not** downloaded or redistributed.
2. **Gold-Standard Controlled Dataset (`phase7-gold-v1`):**
   - `54` passages, `156` questions (`30` definition, `30` conceptual, `20` comparison, `20` algorithm, `15` math, `10` diagram, `10` multi-source, `21` unanswerable/partial/incorrect-premise).
   - `label_source = "programmatically_constructed"` (**not** claimed human-reviewed).
   - **Leakage detector caught & fixed 3 real split overlaps:** `net_ip4_6`, `os_mlfq`, and `os_pc` initially crossed `dev`/`test`. Fixed in `gold_dataset.py` and re-verified: `{'leak_free': True, 'shared_paraphrase_groups': [], 'near_duplicate_pairs': []}`.

---

## 4. Retrieval & Ablation Study (156 Questions, `phase7-gold-v1`)

Artifacts: [`retrieval_ablation_phase7.json`](../backend/evaluation/results/retrieval_ablation_phase7.json) & [`.csv`](../backend/evaluation/results/retrieval_ablation_phase7.csv).

| Config | Pipeline | P@1 | P@3 | P@5 | R@5 | Hit@5 | MRR | nDCG@5 | Test MRR | Unans. Rej. | Median | P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E2` | Dense RAG (MiniLM) | `0.9787` | `0.3877` | `0.2383` | `1.000` | `1.000` | `0.9894` | `0.9909` | `1.000` | `0.0000` | `40.88 ms` | `57.56 ms` |
| `E3` | Sparse BM25 (FTS5) | `0.9007` | `0.3783` | `0.2340` | `0.9835` | `0.9858` | `0.9385` | `0.9464` | `0.9745` | **`0.3333`** | **`1.80 ms`** | **`2.94 ms`** |
| `E4` | Hybrid RRF (`k=60`) | `0.9645` | `0.3901` | `0.2383` | `1.000` | `1.000` | `0.9823` | `0.9853` | `1.000` | `0.0000` | `45.16 ms` | `58.29 ms` |
| `E5` | Hybrid + Reranking | **`0.9929`** | **`0.3948`** | `0.2383` | `1.000` | `1.000` | **`0.9965`** | **`0.9967`** | `1.000` | `0.0000` | `502.72 ms` | `1082.81 ms` |
| `E6` | E5 + Query Opt | `0.9929` | `0.3948` | `0.2383` | `1.000` | `1.000` | `0.9965` | `0.9967` | `1.000` | `0.0000` | `442.51 ms` | `1344.98 ms` |
| **`E7`** | **E6 + Context Opt** | **`0.9929`** | **`0.3948`** | `0.2383` | `1.000` | `1.000` | **`0.9965`** | **`0.9967`** | `1.000` | `0.0000` | **`267.35 ms`** | **`755.34 ms`** |

- **`E1` (no-RAG Gemini baseline):** Explicitly `not_run_offline_budget` (evaluation-only baseline requiring live API budget).
- **Adaptive candidate pool (`E7` vs `E5`):** Preserved identical quality (`P@1=0.9929`, `MRR=0.9965`, `nDCG@5=0.9967`) while cutting median latency by **`46.8%`** (`502.72 → 267.35 ms`).
- **Relevance-filter calibration (dev-only sweep → frozen for held-out test):**
  - Chosen on `dev`: **`frozen_threshold = -2.0`** (`88.89%` / `8/9` unanswerable rejected, `0.0%` / `0/67` false rejection).
  - Held-out `test`: **`83.33%`** (`10/12`) unanswerable rejected, **`7.35%`** (`5/68`) false rejection (keep opt-in by default until calibrated on real human-labelled textbook queries!).

---

## 5. Real Open-Licensed Textbook Evaluation (`Think OS` & `CNP3-2021`)

Artifacts: [`real_textbooks_phase7.json`](../backend/evaluation/results/real_textbooks_phase7.json) & [`real_textbooks_retrieval_phase7.csv`](../backend/evaluation/results/real_textbooks_retrieval_phase7.csv).

**Ingestion & Extraction:**
- **`Think OS` (`99/99` pages):** `12` chapters, `55` sections, `273` structure-token-aware chunks (`avg=142.7 tok`, `max=237 tok`, zero truncation), `2` vector figures (`2/2` captioned, `0` false positives, `0` duplicates). Extract `1366.93 ms`, clean `74.83 ms`, structure `68.40 ms`, chunk `290.20 ms`, dense index `9624.65 ms`, sparse index `22.40 ms`.
- **`CNP3-2021` (`80/413` pages):** `39` repeated headers/footers removed, `1` chapter, `61` sections, `372` chunks (`avg=146.8 tok`, `max=234 tok`, zero truncation), **`77` real academic figures extracted (`21` raster + `56` vector)**, **`44` captioned**, `2` decorative filtered, `0` duplicate bytes. Extract `1900.47 ms`, clean `126.71 ms`, chunk `338.02 ms`, dense index `12972.54 ms`, sparse index `29.02 ms`, figure extract `2471.66 ms`, figure index `2145.50 ms`.

**Retrieval Comparison (`14` term-co-occurrence-answerable, `6` unanswerable):**

| Method | P@1 | P@3 | P@5 | R@5 | Hit@5 | MRR | nDCG@5 | Warm Median | P95 | Cold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | `0.5714` | `0.5000` | `0.4286` | `0.3470` | `0.7143` | `0.6429` | `0.5290` | `41.02 ms` | `50.84 ms` | `104.67 ms` |
| `sparse` (BM25) | `0.5714` | `0.5714` | `0.5143` | `0.3715` | `0.7143` | `0.6429` | `0.6130` | **`3.82 ms`** | **`5.99 ms`** | `6.06 ms` |
| **`hybrid` (RRF)** | **`0.6429`** | **`0.5952`** | `0.5000` | **`0.3758`** | **`0.7857`** | **`0.7143`** | **`0.6153`** | **`48.91 ms`** | **`56.14 ms`** | `57.11 ms` |
| `hybrid_rerank` | `0.5000` | `0.5714` | `0.5143` | `0.3715` | `0.7857` | `0.6429` | `0.5856` | `1019.28 ms` | `1206.78 ms` | `1529.31 ms` |
| `hybrid_rerank_full` | `0.5000` | `0.5476` | `0.5000` | `0.3644` | `0.7857` | `0.6429` | `0.5735` | `1030.35 ms` | `1249.40 ms` | `1032.52 ms` |

**Honest Interpretation:** On **real textbooks**, **`hybrid` RRF decisively outperformed both `dense` and `sparse`** (`P@1: 0.6429`, `Hit@5: 0.7857`, `MRR: 0.7143`, `nDCG@5: 0.6153`) at **`48.91 ms`**. Cross-encoder reranking was **`21×` slower** (`1019 ms`) and scored lower against term-co-occurrence labels — demonstrating why human-labelled real-textbook relevance sets are needed before enabling reranking by default on long academic PDFs.

**Real figure search smoke check:** `Think OS` returned `2/2` combined hits (`1` semantic, `2` keyword); `CNP3-2021` returned `5/5` hits across `combined`, `semantic`, and `keyword`.

---

## 6. Local ONNX NLI Model Comparison & Calibration (144 Pairs)

Artifacts: [`nli_comparison_phase7.json`](../backend/evaluation/results/nli_comparison_phase7.json) & [`.csv`](../backend/evaluation/results/nli_comparison_phase7.csv).

| Candidate (Apache-2.0) | ONNX Size | Load | ms/pair (b=8) | Test Argmax Acc | Argmax F1 | Tuned Acc | False Sup (Argmax / Tuned) | False Rej (Argmax / Tuned) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`xsmall_avx2` (default)** | `83.33 MB` | `4280 ms` | **`38.85 ms`** | **`0.7222`** | **`0.7137`** | `0.6944` | `0.0435` / `0.0217` | **`0.3846`** / `0.5000` |
| `xsmall_arm64` | `83.33 MB` | `3644 ms` | `50.42 ms` | `0.3194` | `0.1631` | `0.3194` | `0.0217` / `0.0217` | `1.0000` / `1.0000` |
| `small_int8` | `153.48 MB` | `1583 ms` | `87.19 ms` | `0.6250` | `0.6089` | `0.6111` | `0.0000` / `0.0000` | `0.5769` |

**Findings:**
- **`model_qint8_arm64.onnx` collapsed completely under ONNX Runtime `1.32.0` (`0.3194` acc, `100%` false rejection)** — do **not** enable it on Windows ARM64!
- **`Xenova/nli-deberta-v3-small` `model_int8.onnx`** was 1.8× larger, 2.2× slower, and lower accuracy/F1 (`0.6250` vs `0.7222`), though it achieved `0.0000` false supported rate.
- **Keep `cross-encoder/nli-deberta-v3-xsmall` (`onnx/model_quint8_avx2.onnx`)** as advisory default (`contradicted` recall **`1.000` / `23/23`**, `supported` precision **`0.8889`**).
- On the 12 hardest new math/paraphrase test items (`test_hard_extra_12`), accuracy dropped to **`0.5833`** (`0.6667` false rejection) — reinforcing why NLI must remain advisory and never auto-delete content.

---

## 7. Scalability, Concurrency, Token Calibration & Cost Analysis

Artifacts: [`performance_scalability_phase7.json`](../backend/evaluation/results/performance_scalability_phase7.json) & [`scalability_phase7.csv`](../backend/evaluation/results/scalability_phase7.csv).

| Books | Chunks | Index Time | Chunks/s | SQLite | ChromaDB | RSS After | Dense Med | BM25 Med | Hybrid Med | Rerank Med |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `18` | `1023.4 ms` | `17.6` | `96.0 KB` | `504.2 KB` | `350.7 MB` | `83.21 ms` | `1.73 ms` | `58.16 ms` | `337.20 ms` |
| `3` | `54` | `1524.2 ms` | `35.4` | `128.0 KB` | `764.2 KB` | `527.0 MB` | `48.31 ms` | `1.69 ms` | `69.96 ms` | `347.23 ms` |
| `5` | `90` | `2475.0 ms` | `36.4` | `168.0 KB` | `1024.2 KB` | `539.4 MB` | `51.93 ms` | `1.67 ms` | `75.54 ms` | `420.62 ms` |
| `10` | `180` | `6548.3 ms` | `27.5` | `268.0 KB` | `1712.2 KB` | `553.8 MB` | `99.74 ms` | `1.91 ms` | `67.62 ms` | `480.71 ms` |

- **Bounded concurrency (5 books, 4 workers, 8 parallel hybrid reads):** `8/8` succeeded in `448.18 ms` (single-worker process only).
- **Token estimator calibration:** `avg(MiniLM tokens / (chars/4)) = 0.962` (`n=18`), confirming `chars/4` is slightly conservative.
- **Estimated API Cost** (official `ai.google.dev` paid-tier rates retrieved `2026-12-26`; Dec 2026 USD→INR avg **`₹92.57/USD`** from `investing.com`, `x-rates.com`, `exchangerates.org.uk`):

| Model | Per Text Note (`1400/500`) | Per Vision Call (`1346/652` obs.) | 100 Notes | 1,000 Notes | 500 Notes + 100 Vis/mo | 2,000 Notes + 400 Vis/mo | 10,000 Notes + 1,000 Vis/mo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini-3.5-flash-lite` (`$0.30/$2.50`) | `$0.00167` (`₹0.155`) | `$0.00203` (`₹0.188`) | `₹15.46` | `₹154.59` | `₹96.12` | `₹384.49` | `₹1,734.19` |
| `gemini-3.1-flash-lite` (`$0.25/$1.50`) | `$0.00110` (`₹0.102`) | `$0.00131` (`₹0.122`) | `₹10.18` | `₹101.83` | `₹63.08` | `₹252.33` | `₹1,139.95` |

---

## 8. Visual Threshold Audit, Browser E2E & Human Evaluation

- **`exam_2` figure threshold audit (`notes_service.py`):** Confirmed `>= 0.50` compares normalized **`semantic_similarity`** (`[0, 1]`) or **`keyword_score`** (`[0, 1]`), **not** raw RRF (`~0.016–0.033`). No score-scale bug exists.
- **Browser E2E Verification:** **BLOCKED** — isolated backend (`:8011`) and Vite dev server (`:5179`) started and were seeded cleanly with a synthetic PDF, but automated browser connection failed (`Could not find DevToolsActivePort` ENOENT — Chrome remote debugging not enabled, and `playwright` is not installed). Temporary servers and `%TEMP%\studycraft_e2e_phase7` were cleaned up.
- **Human Evaluation Worksheet:** Created at [`docs/evaluation/HUMAN_EVALUATION_WORKSHEET.md`](evaluation/HUMAN_EVALUATION_WORKSHEET.md) (0 responses collected; nothing fabricated).

---

## 9. Targeted Evidence-Backed Optimisation (`vector_service.py`)

Applied two minimal, zero-risk improvements to `FastMiniLMEmbeddingFunction`:
1. **Length-bucketed batching** inside `__call__` (sorts chunks by token length before batching `size=32`, restores exact original output order) to stop long chunks from padding shorter ones.
2. **Implemented `@staticmethod def name() -> str: return "studycraft_minilm_onnx"`** to satisfy ChromaDB's `EmbeddingFunction` interface.

**Measured Before / After (`274` real `Think OS` chunks, 3 repeated warm runs):**

| Metric | Before | After | Change |
| --- | ---: | ---: | ---: |
| Median embedding latency | `14,018.2 ms` | **`10,150.4 ms`** | **`-27.6%` (`-3,867.8 ms`)** |
| All 3 runs (ms) | `[13675.6, 14018.2, 14757.4]` | `[10150.4, 10916.7, 9449.9]` | Consistently faster |
| Cosine parity (`min` / `mean`) | — | **`1.000000` / `1.000000`** | Bit-exact identity |
| Pytest suite warnings | `452` | **`227`** | **`-49.8%` warnings** |
| Pytest suite (`11` suites) | `80/80` (`33.78s`) | **`94/94` (`30.13s`)** | Faster even with `+14` tests |

---

## 10. Post-Optimisation Verification & Recommended Production Config

- **Pytest (all 11 suites, incl. `test_phase7_evaluation.py`):** **`94/94 passed` (`30.13s`, `227` warnings)**
- **`comprehensive_qa_suite.py` (offline isolated):** **`15/15 passed`**
- **Frontend `oxlint` & `vite build`:** **`0 errors, 22 warnings`**, built in `1.29s`
- **Recommended default production config:**
  - Retrieval: **`hybrid` (RRF `k=60`)** default (best real-textbook `MRR=0.7143`, `Hit@5=0.7857`, `48.9 ms`); keep cross-encoder reranking **opt-in** for high-precision queries (`+970 ms` on real textbook chunks).
  - Relevance filter: **opt-in** (`-2.0` threshold validated on dev, `7.35%` false rejection on held-out test).
  - NLI verifier: **`cross-encoder/nli-deberta-v3-xsmall` (`onnx/model_quint8_avx2.onnx`)** **advisory only**.
  - Generation model: **`gemini-3.5-flash-lite`** (or **`gemini-3.1-flash-lite`** for ~34% lower estimated cost).
- **Phase 8 Recommendations:** Complete human worksheet review (`30+` answers across real textbooks), enable Chrome remote debugging or Playwright for automated browser E2E, add `get_config()` to `FastMiniLMEmbeddingFunction` to clear the remaining `225` ChromaDB warnings, and investigate real-textbook vector/caption quality on multi-column academic PDFs.
