# StudyCraft AI — Phase 3B Report: Cross-Encoder Reranking, Relevance Filtering & Insufficient Evidence Detection

**Date:** 2026-12-26  
**Scope:** Phase 3B only — Offline QA environment isolation fix, local ONNX cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L6-v2`), explicit pair token-budget & truncation handling, optional dev-calibrated relevance filtering, insufficient-evidence detection (suppressing Gemini calls on rejected evidence), graceful fallback handling, API/notes/frontend integration, challenging 108-passage / 90-query benchmark, and automated regression testing. No query expansion, query rewriting, HyDE, context compression, new embedding models, LLM-based reranking, agentic/graph RAG, new Gemini prompts, OCR, quizzes, flashcards, auth, notes history, deployment, or UI redesign were implemented.

---

## 1. Baseline Status & Phase 3A Follow-Up Fix

### Baseline Results (Before Phase 3B Edits)
* Combined pytest (`test_phase1` through `test_phase3a`): **43/43 Passed** in `17.75s`.
* Working tree preserved all prior Phase 1, 2A, 2B, 2C, 3A, and uncommitted user edits.

### Offline QA Environment-Isolation Fix
* **Root cause:** PowerShell `$env:GEMINI_API_KEY = ""` removes the env var instead of keeping an empty string, so lazy `load_dotenv(...)` in `config.py` and `notes_service.py` loaded `backend/.env` and tried hitting Gemini inside the offline sandbox.
* **Fix:** Added opt-in `STUDYCRAFT_DISABLE_DOTENV=1` guard in [config.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/core/config.py) and [notes_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/notes_service.py). Updated [comprehensive_qa_suite.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/comprehensive_qa_suite.py) to set `STUDYCRAFT_DISABLE_DOTENV=1`, `GEMINI_API_KEY=""`, and default to an isolated temp directory for SQLite/uploads/images/ChromaDB (cleaned up in `finally:`).
* **Result:** `comprehensive_qa_suite.py` now runs **15/15 Passed** offline without ever touching `backend/.env` or real user data.

---

## 2. Cross-Encoder Model Selection & Empirical Inspection

Inspected directly from Hugging Face Hub metadata:

| Model Repository | `onnx/model.onnx` Size | Quantized Options | License (`card_data`) | Decision |
| --- | --- | --- | --- | --- |
| **`cross-encoder/ms-marco-MiniLM-L6-v2`** | `91,011,230 bytes` (`~86.8 MiB`) | `model_quint8_avx2.onnx` (`23.2 MB`) etc. | **`apache-2.0`** | **Selected** (official repo, explicit Apache-2.0, native ONNX) |
| `Xenova/ms-marco-MiniLM-L-6-v2` | `90,992,115 bytes` | `model_int8.onnx` (`23.0 MB`) | `None` | Rejected (missing license metadata) |
| `Xenova/ms-marco-MiniLM-L-4-v2` | `76,753,689 bytes` | `model_int8.onnx` (`19.4 MB`) | `None` | Rejected (missing license metadata) |
| `Xenova/ms-marco-TinyBERT-L-2-v2` | `17,596,473 bytes` | `model_int8.onnx` (`4.5 MB`) | `None` | Rejected (missing license metadata) |

### Verified Local ONNX Model Contract (`cross-encoder/ms-marco-MiniLM-L6-v2`)
* **Architecture:** `bert`, `hidden_size=384`, `num_hidden_layers=6`, `vocab_size=30522`.
* **Sequence limit:** `max_position_embeddings = 512`, `model_max_length = 512`.
* **Special tokens:** `[CLS]`, `[SEP]`, `[PAD]` (`3` special tokens per query-passage pair: `[CLS] query [SEP] passage [SEP]`).
* **Inputs:** `input_ids`, `attention_mask`, `token_type_ids` (`tensor(int64)`, `[batch_size, sequence_length]`).
* **Output:** `logits` (`tensor(float)`, `[batch_size, 1]`) — raw unbounded relevance logits, **not** calibrated probabilities.
* **Cold load time (cached):** `284.42 ms` model/tokenizer load only (`294.51 ms` including first warmup inference).

---

## 3. Architecture, Filtering & Insufficient Evidence

### Pipeline
`Query -> Dense (ChromaDB) + Sparse (FTS5 BM25) -> RRF Fusion -> Candidate Pool (K=20) -> Local ONNX Cross-Encoder Reranking -> Optional Relevance Filter -> Final Top-K -> Evidence Status`

### Key Implementation Files
* **[reranking_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/reranking_service.py):** Lazy thread-safe singleton (`local_files_only=True` preferred, `STUDYCRAFT_DISABLE_MODEL_DOWNLOAD=1` respected), deterministic `[CLS] query [SEP] passage [SEP]` encoding, explicit truncation capping query only when needed and recording `reranker_truncated=True`, batched ONNX inference with per-batch timeout checks, deduplication, deterministic tie-breaking `(-reranker_score, pre_rerank_rank, chunk_id)`, safe fallback on errors/timeouts.
* **[hybrid_retrieval_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/hybrid_retrieval_service.py):** Orchestrates reranking, optional logit threshold filtering (`apply_relevance_filter`, never rejecting unscored candidates), and explicit evidence statuses:
  * `sufficient_evidence`
  * `insufficient_evidence` (message: *"The selected textbooks do not contain sufficient relevant information for this topic."*)
  * `retrieval_degraded` (single engine or reranker failed while fallback candidates exist — **never** misreported as insufficient evidence)
  * `retrieval_failed` (`503` when retrieval fails completely)
* **[config.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/core/config.py):** `RERANKING_ENABLED=true`, `RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L6-v2`, `RERANKER_CANDIDATE_K=20`, `RERANKER_TOP_K=5`, `RERANKER_BATCH_SIZE=8`, `RERANKER_MAX_SEQ_LENGTH=512`, `RERANKER_TIMEOUT=15.0`, `RELEVANCE_FILTER_ENABLED=false` (opt-in default off), `RELEVANCE_THRESHOLD=-2.0` (dev-calibrated starting value).
* **[schemas.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/models/schemas.py), [documents.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/api/documents.py), [notes.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/api/notes.py), [notes_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/notes_service.py):** Optional `rerank`, `relevance_filter`, `relevance_threshold` params and full diagnostics. When the relevance filter rejects all candidates, `generate_exam_notes` returns a structured `insufficient_evidence` response **without calling Gemini**.
* **Frontend ([api.js](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/services/api.js), [StudyPanel.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/components/StudyPanel.jsx), [SearchResultsView.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/components/SearchResultsView.jsx), [ExamNotesView.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/components/ExamNotesView.jsx)):** Added cross-encoder reranking checkbox toggle, rerank logit + rank-shift badge (`from #N`, never shown as percentage), truncation badge, candidate filter count, degraded warning banner, and dedicated insufficient-evidence empty state.

---

## 4. Challenging 3-Domain Benchmark & Evaluation Results

* **Dataset:** [benchmark_phase3b_data.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/evaluation/benchmark_phase3b_data.py) — **108 distinct synthetic passages** (`36` Computer Networks, `36` Operating Systems, `36` Machine Learning) with hard-negative sibling concepts, **66 answerable queries** (`33` dev / `33` test, graded relevance `2`/`1`), and **24 no-answer queries** (`12` dev / `12` test: `12` out-of-domain + `12` plausible in-domain absent CS/ML topics).
* **Harness:** [evaluate_reranking.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/evaluation/evaluate_reranking.py) → [results_phase3b.json](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/evaluation/results_phase3b.json). Both ONNX models pre-warmed; 2 shuffled repeated passes (`seed=42`, `n=132` latency samples per strategy).
* **Candidate pool Recall@20 (before reranking):** **`1.0000`** (`66/66`).

### Retrieval Quality & Warm Latency Comparison
| Strategy | Agg P@1 | Agg R@1 | Agg R@5 | Agg MRR | Agg nDCG@5 | Test P@1 | Test MRR | Test nDCG@5 | Median ms | P95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **A. Dense** | `0.9242` | `0.8788` | `0.9924` | `0.9596` | `0.9606` | `0.9091` | `0.9495` | `0.9446` | `27.68` | `97.18` |
| **B. Sparse (BM25)** | `0.9848` | `0.9394` | `0.9924` | `0.9924` | `0.9918` | `0.9697` | `0.9848` | `0.9836` | `1.78` | `3.25` |
| **C. Hybrid RRF (`k=60`)** | `0.9545` | `0.9091` | `1.0000` | `0.9773` | `0.9806` | `0.9394` | `0.9697` | `0.9735` | `31.48` | `108.10` |
| **D. Hybrid + Rerank** | **`1.0000`** | **`0.9545`** | **`1.0000`** | **`1.0000`** | **`0.9995`** | **`1.0000`** | **`1.0000`** | **`0.9989`** | `342.58` | `812.32` |
| **E. Hybrid + Rerank + Filter (`-2.0`)** | — | — | — | — | — | **`1.0000`** | **`1.0000`** | `0.9947` | — | — |

* **Reranker-only latency (`n=132`):** Median **`310.70 ms`**, P95 **`756.97 ms`**, Mean **`389.28 ms`**.
* **Top-1 rank changes (Hybrid → Hybrid+Rerank):** **`3/3` improved, `0` worsened** (`q06`: BGP `net_24` `+7.22` over socket `net_18` `-8.28`; `q46`: preemptive SRTF `os_11` `+7.57` over non-preemptive SJF `os_10` `+3.10`; `q52`: TLB `os_26` `+5.13` over Paging `os_23` `-6.36`).

### Relevance Filtering & No-Answer Rejection (Threshold `-2.0`, Selected Strictly on Dev Split)
* **BM25 zero-results on no-answer:** Only **`5/24`** (12 in-domain absent queries shared technical keywords like "Linux", "BGP", "fine-tuning").
* **Cross-encoder logit separation:** Out-of-domain max logit **`-10.8514`**, in-domain absent max logit **`-2.5341`**, dev min answerable logit **`-6.9935`** (`q28`), test min answerable logit **`+0.8511`**.
* **Dev split (`33` ans / `12` no-ans):** Rejection rate **`1.0000`** (`12/12`), false rejection **`0.0303`** (`1/33`, colloquial paraphrase `q28`), precision `1.0000`, recall `0.9697`, coverage `0.7111`, risk `0.0000`, balanced accuracy `0.9848`.
* **Held-out Test split (`33` ans / `12` no-ans):** Rejection rate **`1.0000`** (`12/12`), false rejection **`0.0000`** (`0/33`), precision `1.0000`, recall `1.0000`, coverage `0.7333`, risk `0.0000`, balanced accuracy `1.0000`.
* **Why default stays `RELEVANCE_FILTER_ENABLED=false`:** On `q28` (a low-lexical-overlap colloquial paraphrase correctly ranked #1), the raw logit was `-6.99`, showing that a single threshold tuned on synthetic passages can suppress unusual student paraphrases on real textbooks.

### Candidate Pool & Batch Size Sweeps
| `candidate_k` (test split) | Test MRR | Test nDCG@5 | Median ms | P95 ms | `batch_size` (20 pairs) | Median ms | P95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `5` | `1.0000` | `0.9989` | `210.65` | `375.82` | `1` | `313.49` | `404.32` |
| `10` | `1.0000` | `0.9989` | `333.09` | `521.57` | `4` | `280.44` | `295.18` |
| `20` | `1.0000` | `0.9989` | `479.99` | `561.05` | `8` | `277.36` | `318.51` |
| — | — | — | — | — | `16` | `276.43` | `296.47` |

---

## 5. Test Coverage Matrix & Actual Results

* **Combined pytest (6 suites: P1, P2A, P2B, P2C, P3A, P3B):** **50/50 Passed** (`25.83s`, `274` deprecation warnings from ChromaDB/Starlette).
* **`comprehensive_qa_suite.py` (isolated offline):** **15/15 Passed**.
* **Frontend `oxlint`:** **Passed** (`0` errors, `28` warnings).
* **Frontend `vite build`:** **Passed** (`1.74s`).
* **Browser E2E click-through:** **Not run**.
* **Live Gemini hybrid+rerank smoke test:** **Not run in Phase 3B** *(Gemini suppression on insufficient evidence mock-verified)*.

| Scenarios | Test / Verification | Type | Status |
| --- | --- | --- | --- |
| 1, 2, 3, 4, 5, 6, 12, 13, 14 | `test_phase3b_reranking.py::test_01_real_onnx_reranker_lazy_load_token_limits_and_truncation` | Real local ONNX | **Passed** |
| 7, 8, 9, 10, 11, 15, 16 | `test_phase3b_reranking.py::test_02_rerank_candidates_dedup_single_empty_metadata_and_deterministic` | Real + Mock tie-break | **Passed** |
| 19, 20, 21, 22, 33 | `test_phase3b_reranking.py::test_03_rerank_failure_and_timeout_fallbacks_never_claim_insufficient_evidence` | Real + Mock failures | **Passed** |
| 17, 18, 24, 25, 26, 27 | `test_phase3b_reranking.py::test_04_relevance_filtering_and_api_search_diagnostics` | Real local ONNX | **Passed** |
| 28, 29, 30, 31 | `test_phase3b_reranking.py::test_05_notes_insufficient_evidence_never_calls_gemini_and_success_works` | Real rerank + Mock Gemini | **Passed** |
| 35 | `test_phase3b_reranking.py::test_06_offline_qa_isolation_flag_blocks_dotenv_loading` + `comprehensive_qa_suite.py` | Offline isolated | **Passed (15/15)** |
| 34 | `test_phase3b_reranking.py::test_07_evaluation_metric_math_correctness` | Unit | **Passed** |
| 32, 40 | `test_phase1`–`test_phase3a` suites | Regression | **Passed (43/43)** |
| 36, 37, 38, 39 | Frontend `oxlint` & `vite build` | Lint/Build | **Passed** |

---

## 6. Known Limitations & Phase 3C Recommendations

1. **CPU latency overhead:** Reranking 20 candidates adds `~311 ms` median (`+~343 ms` total hybrid+rerank vs `31 ms` hybrid-only). Optional toggle lets users disable it when speed matters; switching to `onnx/model_quint8_avx2.onnx` (`23 MB`) or `candidate_k=10` is a low-risk Phase 3C speedup.
2. **Synthetic benchmark scope:** Although harder than Phase 3A (108 passages, hard negatives, 24 no-answer queries), passages are short (~30–55 words) and clean. Calibrating `RELEVANCE_THRESHOLD` on real multi-hundred-page textbooks is required before enabling `RELEVANCE_FILTER_ENABLED=true` globally.
3. **Colloquial paraphrase logit gap:** Low-overlap paraphrases (`q28`, `-6.99`) scored below `-2.0` even when correctly ranked #1; Phase 3C could investigate query rewriting or hybrid signals (rank + logit + semantic score) before hard-filtering.
4. **Minor P3 warnings:** `28` `oxlint` warnings and ChromaDB/Starlette deprecation warnings remain.
