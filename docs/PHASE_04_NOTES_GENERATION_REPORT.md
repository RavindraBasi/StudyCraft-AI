# StudyCraft AI — Phase 4 Report: Intelligent Academic Notes & Exam-Oriented Answer Generation

**Date:** 2026-12-26  
**Scope:** Phase 4 only — Seven answer generation modes (`standard`, `exam_2`, `exam_5`, `exam_10`, `concept`, `revision`, `comparison`), versioned prompt engineering service (`phase4-v1`), untrusted-data delimiter / prompt-injection hardening, stable source-ID & output validation, provider token-usage extraction, partial-evidence detection, safe zero-dependency Markdown pipe-table rendering, frontend mode selector & stale-response guard, 30-item answer quality benchmark, and bounded live Gemini smoke test over synthetic excerpts. No new embedding/retrieval architectures, agentic/graph RAG, full claim-level citation verification, OCR, quizzes, flashcards, auth, notes history, deployment, or UI redesign were implemented.

---

## 1. Baseline Verification & Confirmed Limitations

### Baseline Results (Before Phase 4 Edits)
* `comprehensive_qa_suite.py` (offline isolated): **15/15 Passed**.
* Combined pytest (`test_phase1`–`test_phase3c`): **57/57 Passed** (`21.13s`).

### Confirmed Pre-Phase-4 Limitations
1. Single hardcoded prompt embedded inside `notes_service.py` with no exam-length or pedagogical mode differentiation.
2. No prompt versioning, no `<TEXTBOOK_CONTEXT>` untrusted-data boundary, and no explicit attribution labels (`[Analogy]`, `[Derived Example]`).
3. Excerpts sent to Gemini lacked stable `chunk_id` / `document_id` / `printed_page_labels` / `chapter` / `section` identifiers, and outputs were not checked for invented source IDs or unsafe raw HTML.
4. Missing generation diagnostics (`answer_mode`, `prompt_version`, `model_used`, `generation_duration_ms`, `word_count`, provider `usage_metadata`).
5. No partial-evidence warning for comparison queries where one concept is missing from retrieved chunks.
6. `StudyPanel.jsx` lacked stale-response protection (`requestIdRef`), and `react-markdown` v10 lacked Markdown pipe-table rendering (`remark-gfm` not installed).

---

## 2. Answer Generation Modes & Prompt Architecture

Created **[prompt_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/prompt_service.py)** (`PROMPT_VERSION = "phase4-v1"`):

| Mode ID | Label | Target Word Range (Flexible) | Max Output Tokens | Temp | Structure |
| --- | --- | --- | --- | --- | --- |
| `standard` | Standard Study Notes | — | `2048` | `0.20` | Exact classic 8 sections preserved |
| `exam_2` | 2-Mark Answer | `30–70` | `350` | `0.15` | Direct definition + 1–2 essential points + sources |
| `exam_5` | 5-Mark Answer | `120–250` | `800` | `0.20` | Definition, concepts, working, example, sources |
| `exam_10` | 10-Mark Answer | `300–600` | `1800` | `0.20` | Intro, definition, explanation, algorithm, example, pros/cons, conclusion |
| `concept` | Concept Explanation | `150–400` | `1200` | `0.25` | Simple, technical, working, `[Analogy]`, `[Derived Example]`, terminology |
| `revision` | Quick Revision | `80–220` | `700` | `0.15` | Scannable bullets: definitions, formulas, differences, facts |
| `comparison` | Comparison Mode | `150–400` | `1200` | `0.20` | Definitions, Markdown pipe table, similarities/differences, conclusion |

### Grounding, Safety & Validation
* **Prompt-injection hardening:** Wraps PDF excerpts inside `<TEXTBOOK_CONTEXT>...</TEXTBOOK_CONTEXT>` as untrusted reference data; `sanitize_excerpt_text()` neutralizes closing delimiters (`[REDACTED_DELIMITER]`) and flags suspicious injection phrases (`injection_warning`). Not claimed as a complete prompt-injection defence.
* **Source-ID validation (`validate_generated_output`):** Checks chunk-ID-shaped citations against `allowed_source_ids` strictly from the budgeted context supplied to Gemini; detects invented source IDs, unsafe raw HTML (`<script>`, `<iframe>`, `on*=`), missing comparison tables, empty outputs, and extreme word-count deviations.
* **Partial & insufficient evidence:** `_detect_partial_evidence()` flags decomposed comparison concepts missing from retrieved chunks (`partial_evidence=True`). When retrieval rejects all evidence (`filtered_out_count > 0`), Gemini is **never called** (`validation_status="skipped_insufficient_evidence"`).
* **Provider token usage (`_extract_usage_metadata`):** Extracts exact `prompt_token_count`, `candidates_token_count`, and `total_token_count` reported by Gemini (`source="provider_reported"`), distinct from Phase 3C's estimated `ceil(len(text)/4)` input heuristic.

---

## 3. API & Frontend Changes

* **`POST /api/notes/generate` ([notes.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/api/notes.py), [schemas.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/models/schemas.py), [notes_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/notes_service.py)):** Added optional `answer_mode` (default `standard`, pattern-validated `422`). Exposes `answer_mode`, `prompt_version`, `source_references`, `model_used`, `generation_duration_ms`, `word_count`, `token_usage`, `validation_status`, `validation_warnings`, `invalid_source_ids`, `cited_source_ids`, `partial_evidence`, `partial_evidence_warning`, `injection_warning`.
* **Config ([config.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/core/config.py)):** Added `DEFAULT_ANSWER_MODE=standard`, `GEMINI_TEMPERATURE=0.2`, `GEMINI_MAX_OUTPUT_TOKENS=2048`.
* **Frontend ([api.js](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/services/api.js), [StudyPanel.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/components/StudyPanel.jsx), [ExamNotesView.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/components/ExamNotesView.jsx)):**
  * 7-mode selector with brief descriptions.
  * Duplicate-click prevention and `requestIdRef` stale-response guard.
  * Zero-dependency `SafeMarkdownContent` pipe-table renderer (renders every cell via `react-markdown` with raw HTML disabled — no `dangerouslySetInnerHTML`, no new npm dependency).
  * Mode badge, **Regenerate** button, partial-evidence & validation warning banners, expandable `<details>` **Generation diagnostics** panel.

---

## 4. Generation Benchmark & Live Gemini Verification

* **Benchmark:** [evaluate_generation.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/evaluation/evaluate_generation.py) → [results_phase4.json](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/evaluation/results_phase4.json).
* **Dataset:** **30 labelled synthetic academic questions** across Computer Networks, Operating Systems, and Machine Learning covering all 7 modes, code, math, partial-evidence (`g29`), and unanswerable (`g30`). *(Licensed real textbooks not bundled in repo; no private user textbooks were read or sent.)*
* **Offline prompt validation:** **`30/30` prompts valid** (`7/7` modes covered).
* **Evaluation rubric weights:** Factual correctness `30%`, textbook grounding `25%`, concept coverage `20%`, answer mode adherence `15%`, clarity & organisation `10%`. *(Automated checks below measure deterministic format/grounding/concept overlap; human rubric grading was not performed.)*

### Bounded Live Gemini Smoke Test (`gemini-3.5-flash-lite`, Synthetic Excerpts Only)
| ID | Mode | Topic | Status | Latency ms | Provider Tokens (in / out / total) | Words | Validation | Concept Cov | Avoid Hits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `g01` | `standard` | TCP Congestion Control | **ok** | `3,776.12` | `891 / 1,033 / 1,924` | `591` | **`valid`** | **`1.0`** | `[]` |
| `g06` | `exam_2` | Define TLB | **ok** | `1,227.42` | `565 / 94 / 659` | **`60`** | **`valid`** | **`1.0`** | `[]` |
| `g10` | `exam_5` | Explain TCP Slow Start | **ok** | `2,211.62` | `553 / 281 / 834` | **`172`** | **`valid`** | **`1.0`** | `[]` |
| `g14` | `exam_10` | Explain TCP Congestion Control in detail | **ok** | `3,337.24` | `921 / 913 / 1,834` | **`536`** | **`valid`** | **`1.0`** | `[]` |
| `g25` | `comparison` | Compare TCP Flow & Congestion Control | **ok** | `2,768.47` | `681 / 753 / 1,434` | `411` | **`valid`** | **`1.0`** | `[]` |

All 5 live calls returned `validation_status="valid"`, `invalid_source_ids=[]`, `concept_coverage=1.0`, `unsupported_avoid_hits=[]`, and exact provider-reported token counts. Word counts for `exam_2` (`60`), `exam_5` (`172`), and `exam_10` (`536`) all landed strictly inside their target exam ranges (`30–70`, `120–250`, `300–600`).

---

## 5. Test Coverage Matrix & Actual Results
* **Combined pytest (8 suites, Phase 1–4):** **62/62 Passed** (`12.29s`).
* **`comprehensive_qa_suite.py` (offline isolated):** **15/15 Passed**.
* **Frontend `oxlint`:** **Passed** (`0` errors, `26` warnings).
* **Frontend `vite build`:** **Passed** (`484ms`).
* **Live Gemini smoke test (`--live`):** **5/5 Passed** (synthetic excerpts only).
* **Browser E2E click-through:** **Not run**.

| Scenarios | Test / Verification | Status |
| --- | --- | --- |
| 1–10, 15, 16 | `test_phase4_notes_generation.py::test_01_all_seven_answer_modes_and_invalid_mode_rejection` | **Passed** |
| 13, 14, 31, 32 | `test_phase4_notes_generation.py::test_02_source_id_validation_html_safety_and_prompt_injection_hardening` | **Passed** |
| 1, 11, 12, 17, 18, 19, 28, 29, 30 | `test_phase4_notes_generation.py::test_03_api_modes_standard_compat_partial_evidence_and_usage` | **Passed** *(Gemini mocked)* |
| 21, 22, 23, 24, 25, 26, 27, 35 | `test_phase4_notes_generation.py::test_04_error_handling_empty_malformed_timeout_ratelimit_auth_and_offline_guard` | **Passed** *(mocked errors)* |
| 39 | `test_phase4_notes_generation.py::test_05_generation_benchmark_offline_and_metric_math` + `--live` | **Passed** |
| 20, 33, 34, 40 | `test_phase1`–`test_phase3c` regression suites | **Passed (57/57)** |
| 36, 37, 38 | Frontend `oxlint` & `vite build` | **Passed** *(no automated browser click test)* |

---

## 6. Known Limitations & Phase 5 Recommendations
1. **LaTeX math rendering:** Live Gemini outputs occasionally include inline LaTeX (e.g., `$\min(cwnd, rwnd)$`). Currently rendered as literal text because KaTeX was not added.
2. **Claim-level citation verification:** Phase 4 validates cited `chunk_id` format and membership in the context pool, not whether every individual sentence is semantically entailed by that chunk (Phase 5 scope).
3. **Synthetic benchmark only & no human grading:** Automated concept/format checks are not substitutes for human academic rubric evaluation on real multi-page textbooks.
4. **Minor P3 warnings:** `26` `oxlint` warnings and ChromaDB/Starlette deprecation warnings remain.
5. **Phase 5 candidates:** Claim-level citation verification & entailment checking, optional KaTeX math rendering, real-textbook end-to-end human evaluation, and browser E2E testing.
