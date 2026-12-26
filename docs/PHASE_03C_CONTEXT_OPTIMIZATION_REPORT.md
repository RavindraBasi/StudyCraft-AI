# StudyCraft AI — Phase 3C Report: Intelligent Query Processing, Context Optimisation & Retrieval Performance

**Date:** 2026-12-26  
**Scope:** Phase 3C only — Deterministic query normalisation, conservative academic acronym expansion with contextual ambiguity handling, conservative comparison/multi-concept decomposition, deduplicated multi-query RRF fusion, context deduplication & near-duplicate removal, optional Maximal Marginal Relevance (MMR) diversity selection, conservative Gemini-oriented context token budgeting, adaptive candidate pooling, quantized vs full-precision ONNX reranker benchmark, API/frontend controls & expandable diagnostics, and automated regression testing. No new Gemini prompts, answer length modes, citation verification architecture, LLM context summarisation, new embedding models, agentic/graph RAG, OCR, quizzes, flashcards, auth, notes history, deployment, or UI redesign were implemented.

---

## 1. Baseline Status
* `comprehensive_qa_suite.py` (offline isolated, `STUDYCRAFT_DISABLE_DOTENV=1`): **15/15 Passed**.
* Combined pytest (`test_phase1`–`test_phase3b`): **50/50 Passed** (`20.69s`).
* Prior working tree changes preserved cleanly (`backend/.env` remains gitignored).

---

## 2. Implemented Services & Architecture

### A. Query Processing ([query_processing_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/query_processing_service.py))
* **Original query preservation:** `original_query` is always preserved verbatim as `variants[0]`, and **always** used for cross-encoder reranking and notes generation.
* **Normalisation (`normalize_query`):** Unicode NFC, typographic quote/dash/NBSP normalization, whitespace collapsing. Preserves math symbols (`α`, `β`, `O(n log n)`), operators (`!=`, `C++`), slashes (`TCP/IP`), hyphenated technical terms (`real-time`, `self-attention`), and negations. Includes safe spelling variants (`back propagation` → `backpropagation`, etc.).
* **Conservative acronym expansion (`expand_acronyms`):**
  * Maintainable `UNAMBIGUOUS_ACRONYMS` dictionary (CS/Networks/OS/ML terms; original acronyms preserved intact).
  * `AMBIGUOUS_ACRONYMS` (`ML`, `IP`, `MAC`, `RR`, `NN`, `PR`): expanded **only** when contextual cues in query or filename (separators `_`, `-`, `.`, `/` normalized to spaces) uniquely identify one meaning; otherwise skipped and logged in `ambiguous_skipped`.
  * Unknown capitalized words are never expanded.
  * *Bugs caught and fixed by tests:* removed `"ml"` from its own cue list; normalized filename separators for cue matching; preserved exact untrimmed `original` as `variants[0]`.
* **Conservative decomposition (`decompose_multi_concept_query`):** Splits explicit comparison patterns (`Compare X and Y`, `Difference between X and Y`, `X vs Y`, `Explain X and Y`) with tight compound noun propagation (`Ridge and Lasso regression` → `Ridge regression`, `Lasso regression`). Refuses to split when negations exist or clauses are too short/long/ambiguous.
* **Controlled variants:** Deduplicated case-insensitively and capped at `MULTI_QUERY_MAX_VARIANTS=4`.

### B. Multi-Query Fusion, Adaptive Pool & Context Optimisation
* **Multi-query variant RRF (`_fuse_variant_lists_rrf` in [hybrid_retrieval_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/hybrid_retrieval_service.py)):** Executes dense/sparse/hybrid retrieval per unique variant and fuses rankings via `sum(1 / (rrf_k + variant_rank))`, deduplicating within each variant so repeated entries cannot inflate scores. Reranking always scores against the **original query**.
* **Context selection ([context_selection_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/context_selection_service.py)):**
  * Exact `chunk_id` and near-duplicate lexical removal (`near_dup_threshold=0.85`).
  * **Optional MMR (`enable_mmr`):** `MMR(d) = lambda * norm_rel(d) - (1 - lambda) * max_sim(d, selected)`. Primary relevance scores are min-max normalized to `[0, 1]` before combining with `[0, 1]` cached-embedding cosine similarity (fallback: word-Jaccard). Never mixes raw logits and cosine similarities.
  * **Token budgeting:** Conservative Gemini estimate (`ceil(len(text) / 4.0)`, explicitly labelled `token_count_method="estimated_chars_div_4"` — distinct from MiniLM embedding tokens and cross-encoder tokens). Reserves system (`280`) and prompt overhead (`160`) tokens plus query estimate; keeps whole academic blocks intact (never slices code/equations mid-block).
* **Reranker optimisation ([reranking_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/reranking_service.py)):** Configurable `RERANKER_ONNX_FILE` (default remains full-precision `onnx/model.onnx` — see Section 4) and in-call formatted-text deduplication so identical passage strings are never scored twice.

---

## 3. Configuration Defaults ([config.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/core/config.py))
| Setting | Default | Rationale |
| --- | --- | --- |
| `QUERY_OPTIMIZATION_ENABLED` | `false` | Opt-in: no accuracy gain over baseline on clean synthetic benchmark |
| `MULTI_QUERY_ENABLED` | `false` | Opt-in: adds variant retrieval latency without gain on clean synthetic fixture |
| `MULTI_QUERY_MAX_VARIANTS` | `4` | Caps variant fan-out |
| `CONTEXT_OPTIMIZATION_ENABLED` | `true` | Safe exact + near-duplicate removal (`0.85`) |
| `CONTEXT_MMR_ENABLED` | `false` | Opt-in pending real-textbook evaluation |
| `CONTEXT_MMR_LAMBDA` | `0.7` | Balanced default when MMR enabled |
| `CONTEXT_TOKEN_BUDGET` | `4000` | Conservative estimated Gemini input budget |
| `ADAPTIVE_CANDIDATE_POOL_ENABLED` | `false` | Opt-in (`10` concise / `20` complex) |
| `RERANKER_ONNX_FILE` | `onnx/model.onnx` | Full-precision faster than quantized on this CPU |
| `RELEVANCE_FILTER_ENABLED` | `false` | Opt-in (`RELEVANCE_THRESHOLD=-2.0` dev-calibrated) |

---

## 4. Controlled Evaluation, Ablations & Quantization Comparison

* **Harness:** [evaluate_context_optimization.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/evaluation/evaluate_context_optimization.py) → [results_phase3c.json](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/evaluation/results_phase3c.json).
* **Environment:** `Windows-11-10.0.26300-SP0`, `Python 3.14.7`, `8` CPUs, `seed=42`, offline (`STUDYCRAFT_DISABLE_MODEL_DOWNLOAD=1`).
* **Real-textbook evaluation status:** **Not run / Unavailable** — no separately licensed public textbook PDFs are bundled in this repository, and private user textbooks are never copied or sent externally. All metrics below are from the **synthetic** 108-passage / 90-query benchmark (`33` test, `33` dev, `24` no-answer).

### Ablation Comparison (Held-Out Test Split, `n=33`)
| Pipeline | Test P@1 | Test MRR | Test nDCG@5 | Multi-Concept Cov | Avg Est. Tokens | Budget Violations | Median ms | P95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A. Hybrid + Rerank | `1.0000` | `1.0000` | `0.9989` | `1.0000` | — | `0` | `784.69` | `1885.41` |
| B. Query Opt + Hybrid + Rerank | `1.0000` | `1.0000` | `0.9989` | `1.0000` | — | `0` | `940.04` | `1769.59` |
| C. Multi-Query + Hybrid + Rerank | `1.0000` | `1.0000` | `0.9989` | `1.0000` | — | `0` | `964.42` | `2181.87` |
| D. Hybrid + Rerank + Dedup | `1.0000` | `1.0000` | `0.9989` | `1.0000` | `414.9` | `0` | `758.52` | `1833.22` |
| E. Hybrid + Rerank + MMR(0.7) + Budget | `1.0000` | `1.0000` | `0.9989` | `1.0000` | `409.5` | `0` | `835.75` | `2121.91` |
| F. Full Optimised | `1.0000` | `1.0000` | `0.9989` | `1.0000` | `411.1` | `0` | `855.91` | `1839.12` |

*\*Note on similarity metric:* D reported `avg_pairwise_similarity = 0.0574` (word-Jaccard, since cached embeddings are fetched only when MMR is enabled), whereas E (`0.2216`) and F (`0.2248`) reported MiniLM cosine similarity. These two scales are not directly comparable.  
*\*Duplicate stress test:* 4 input chunks (1 exact duplicate + 1 near-duplicate + 2 distinct concepts) → `selected_count=2`, `duplicate_removed_count=2`, kept `["c1", "c3"]`.

### MMR Lambda Sweep (Dev Split, Cosine Similarity Scale)
| `lambda` | Dev MRR | Dev nDCG@5 | Multi-Concept Cov | Avg Pairwise Cosine Sim |
| --- | --- | --- | --- | --- |
| `0.5` | `1.0000` | `1.0000` | `1.0000` | `0.1695` (most diverse) |
| `0.7` | `1.0000` | `1.0000` | `1.0000` | `0.2411` |
| `0.9` | `1.0000` | `1.0000` | `1.0000` | `0.3049` (least diverse) |

### Candidate Pool Comparison (Test Split, `n=33`)
| Mode | Avg Pool K | Test MRR | Test nDCG@5 | Median ms | P95 ms |
| --- | --- | --- | --- | --- | --- |
| Fixed `K=5` | `5.0` | `1.0000` | `0.9989` | `114.14` | `132.61` |
| Fixed `K=10` | `10.0` | `1.0000` | `0.9989` | `311.05` | `347.78` |
| Fixed `K=20` | `20.0` | `1.0000` | `0.9989` | `481.70` | `614.17` |
| **Adaptive** (`10` concise / `20` complex) | `17.6` | `1.0000` | `0.9989` | **`298.81`** | `384.69` |

### Full-Precision vs Quantized ONNX Reranker (Measured on This Windows CPU)
| Artifact | Size | Cold Load | Test MRR | Test nDCG@5 | Median Rerank ms | P95 ms | Filter @ `-2.0` (`33` test ans / `24` no-ans) | Min Ans / Max No-Ans Logit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`onnx/model.onnx` (FP32, Default)** | `91.0 MB` | `420.17 ms` | `1.0000` | `0.9989` | **`285.42 ms`** | **`352.77 ms`** | `33/33` ans, `24/24` no-ans | `+0.8511` / `-2.5341` |
| `onnx/model_quint8_avx2.onnx` (INT8) | `23.2 MB` | `355.24 ms` | `1.0000` | `0.9989` | `495.59 ms` *(+73.6% slower)* | `540.53 ms` | `33/33` ans, `24/24` no-ans | `+0.5494` / `-2.6455` |

**Decision:** Keep **full-precision `onnx/model.onnx`** as default. The quantized AVX2 model cuts disk usage by `3.9×` with identical accuracy, but ran **`73.6%` slower** on this CPU.

---

## 5. API & Frontend Changes
* **`POST`/`GET /api/documents/search` & `POST /api/notes/generate`:** Accept optional `query_optimization`, `multi_query`, `context_optimization`, `mmr`, `mmr_lambda`, `context_token_budget`, `candidate_k`, `adaptive_candidate_pool`, and expose `original_query`, `normalized_query`, `applied_expansions`, `query_variants`, `decomposition_applied`, `duplicate_removed_count`, `selected_context_count`, `excluded_context_count`, `estimated_context_tokens`, `context_budget_tokens`, `token_count_method`, `mmr_applied`, `avg_pairwise_similarity`, `context_selection_duration_ms`.
* **Frontend ([StudyPanel.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/components/StudyPanel.jsx), [SearchResultsView.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/components/SearchResultsView.jsx), [ExamNotesView.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/components/ExamNotesView.jsx)):** Added **Query optimisation** (default off) and **Context optimisation** (default on) checkboxes, expandable `<details>` query/context diagnostics panel in search results, and duplicate/token-estimate summary in the notes grounding drawer.

---

## 6. Test Coverage Matrix & Actual Results
* **Combined pytest (`test_phase1`–`test_phase3c`):** **57/57 Passed** (`45.76s`).
* **`comprehensive_qa_suite.py` (offline isolated):** **15/15 Passed**.
* **Frontend `oxlint`:** **Passed** (`0` errors, `28` warnings).
* **Frontend `vite build`:** **Passed** (`842ms`).
* **Real-textbook evaluation:** **Unavailable / Not run**.
* **Browser E2E & Live Gemini Phase 3C smoke test:** **Not run**.

| Scenarios | Test / Verification | Status |
| --- | --- | --- |
| 1, 2, 3, 4, 5, 6 | `test_phase3c_context_optimization.py::test_01_query_normalization_preserves_math_code_identifiers_and_negations` | **Passed** |
| 7, 8, 9 | `test_phase3c_context_optimization.py::test_02_acronym_expansion_ambiguous_and_unknown` | **Passed** |
| 10, 11, 12, 13, 14 | `test_phase3c_context_optimization.py::test_03_decomposition_variant_dedup_and_cap` | **Passed** |
| 15, 16 | `test_phase3c_context_optimization.py::test_04_multi_query_variant_rrf_deduplicates_and_prevents_inflation` | **Passed** |
| 19, 20, 21, 22, 23, 24, 25, 26 | `test_phase3c_context_optimization.py::test_05_context_dedup_mmr_diversity_and_token_budget` | **Passed** |
| 17, 18, 27, 29, 34, 35, 36 | `test_phase3c_context_optimization.py::test_06_api_end_to_end_query_opt_context_opt_adaptive_pool_and_notes` | **Passed** *(Gemini mocked)* |
| 38 | `test_phase3c_context_optimization.py::test_07_estimate_tokens_and_evaluation_metric_math` | **Passed** |
| 28, 30, 31, 32, 33, 37, 40 | `test_phase1`–`test_phase3b` regression suites | **Passed (50/50)** |
| 39 | Frontend `oxlint` & `vite build` | **Passed** |

---

## 7. Remaining Limitations & Phase 4 Recommendations
1. **No public real-textbook PDFs bundled:** All quantitative benchmarks remain on synthetic corpora; calibrating `RELEVANCE_THRESHOLD`, MMR `lambda`, and multi-query gains requires licensed multi-hundred-page academic textbooks.
2. **Estimated Gemini token count:** Uses conservative `ceil(len(text)/4)` heuristic; exact Gemini `count_tokens` API integration could be added when live-connected.
3. **Synthetic benchmark ceiling:** Pipelines A–F tied on `MRR=1.0000`, so `QUERY_OPTIMIZATION_ENABLED` and `MULTI_QUERY_ENABLED` stay off by default pending real-textbook evidence.
4. **Minor P3 warnings:** `28` `oxlint` warnings and ChromaDB/Starlette deprecation warnings remain.
5. **Phase 4 candidates:** Real-textbook benchmarking, live answer-quality & citation-groundedness evaluation, exam answer length modes, and browser E2E verification.
