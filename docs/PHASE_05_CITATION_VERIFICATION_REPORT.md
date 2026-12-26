# StudyCraft AI — Phase 5 Report: Intelligent Citation Verification, Claim-Level Grounding, Source Navigation & Mathematical Rendering

**Date:** 2026-12-26  
**Scope:** Phase 5 only — Deterministic claim extraction, canonical citation tracking, local ONNX NLI semantic entailment verification (`cross-encoder/nli-deberta-v3-xsmall`), multi-source & conflict handling, secure PDF serving with path-traversal protection, PyMuPDF source evidence highlighting (`exact_match` / `approximate_match` / `unavailable`), KaTeX mathematical rendering (`remark-math` + `rehype-katex` with `trust: false`), clickable citation & claim-verification UI, 120-example NLI benchmark, and bounded live Gemini end-to-end verification (`concept`, `revision`, partial-evidence `comparison`). No new embedding/retrieval architectures, agentic/graph RAG, OCR, quizzes, flashcards, auth, notes history, deployment, or UI redesign were implemented.

---

## 1. Baseline Status & Confirmed Pre-Phase-5 Limitations
* `comprehensive_qa_suite.py` (offline isolated): **15/15 Passed**.
* Combined pytest (`test_phase1`–`test_phase4`): **62/62 Passed** (`16.97s`).
* Confirmed limitations addressed: source-ID membership checks did not test semantic entailment; no click-through PDF endpoint or bounding-box highlighter existed; inline/display LaTeX rendered as literal text; `concept` and `revision` modes lacked live smoke verification.

---

## 2. Architecture & Services Implemented

### A. Deterministic Claim Extraction ([claim_extraction_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/claim_extraction_service.py))
* Extracts atomic claims from paragraphs, bullets, numbered lists, and Markdown comparison tables (converting rows into `Concept (Criterion): value` claims).
* Preserves `claim_id`, `text`, `hypothesis_text` (citations stripped for NLI), `section_name`, `origin`, `claim_type`, `cited_source_ids`, and `char_start`/`char_end`.
* Distinguishes and tracks headings, fenced code blocks, pure display math blocks, source lines, `[Analogy]`, `[Derived Example]`, questions, gap notices (`[Not covered...]`), and `unparseable` fragments (never silently omitted). Zero mandatory LLM calls.

### B. Local ONNX NLI Model Selection & Verification ([citation_verification_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/citation_verification_service.py))
| Model Repository | `onnx/model_quint8_avx2.onnx` / FP32 Size | License (`card_data`) | Decision |
| --- | --- | --- | --- |
| **`cross-encoder/nli-deberta-v3-xsmall`** | **`87.4 MB`** (quantized) / `284.2 MB` (FP32) | **`apache-2.0`** | **Selected** (official repo, Apache-2.0, compact CPU ONNX) |
| `cross-encoder/nli-deberta-v3-small` | `172.5 MB` (quantized) / `568.0 MB` (FP32) | `apache-2.0` | Skipped (2× larger download/RAM) |
| `Xenova/nli-deberta-v3-xsmall` / `small` | `87.2 MB` / `172.4 MB` | `None` | Rejected (missing license metadata) |

* **Verified `config.json` label mapping (loaded dynamically, never assumed):** **`0: contradiction`**, **`1: entailment`**, **`2: neutral`**.
* **Model contract:** `deberta-v2`, `hidden_size=384`, `num_hidden_layers=12`, `max_position_embeddings=512`, 3 special tokens (`[CLS] premise [SEP] hypothesis [SEP]`), inputs `input_ids` + `attention_mask`, output `logits [batch_size, 3]`.
* **Statuses:** `supported`, `partially_supported`, `unsupported`, `contradicted`, `uncertain`, `missing_citation`, `invalid_citation`, `not_applicable`, `verification_unavailable`.
* **Multi-source & conflicts:** Evaluates each cited chunk independently plus a joint concatenated premise check for multi-source claims; conflicting entailment + contradiction sets `contradicted` with `conflict_detected=True`.
* **Safe limits & caching:** Deduplicates identical `(premise, hypothesis)` pairs per call; enforces `MAX_VERIFICATION_CLAIMS=30`, `NLI_TIMEOUT=20.0s`, and explicit `truncated=True` tracking. Model unavailability/timeout never reports claims as unsupported.
* **Dev-calibrated thresholds ([config.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/core/config.py)):** `NLI_ENTAILMENT_THRESHOLD=0.45`, `NLI_CONTRADICTION_THRESHOLD=0.60`.

### C. Secure PDF Serving & PyMuPDF Highlighting ([pdf_highlight_service.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/services/pdf_highlight_service.py), [documents.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/app/api/documents.py))
* **`GET /api/documents/{doc_id}/pdf`:** Strictly validates `doc_id` (`^[A-Za-z0-9_-]{1,128}$`) and confines resolved path inside `UPLOAD_DIR` (blocks path traversal); serves inline `application/pdf`.
* **`GET /api/documents/{doc_id}/pages/{page_number}/highlight?text=...`:** Uses PyMuPDF (`fitz`) read-only to return bounding boxes, `page_width`, `page_height`, `rotation`, and honest status: **`exact_match`**, **`approximate_match`**, or **`unavailable`**. Original PDFs are never modified.

### D. Mathematical Rendering & Dependency Audit
* Installed `remark-math`, `rehype-katex`, and `katex` (bundled locally in Vite build, `katex.min.css` imported in [main.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/main.jsx)).
* Configured `rehype-katex` with **`{ trust: false, strict: 'ignore', throwOnError: false }`** — disables untrusted LaTeX commands (`\href`, `\htmlClass`, external URLs) and degrades malformed LaTeX safely without crashing or enabling raw HTML.
* **`npm audit --json`:** `0` critical, `0` high, `0` moderate, **`4` low** (all chained from transitive `katex < 0.18.2` advisory `GHSA-238p-pmpm-9mq7`, CVSS 0, prototype-pollution trust bypass — mitigated by `trust: false` and no `npm audit fix --force`).

### E. API & Frontend Changes
* `POST /api/notes/generate` accepts optional `verify_citations` and returns `citation_verification` (summary metrics, denominators, disclaimer, per-claim results, NLI scores, durations).
* Frontend ([StudyPanel.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/components/StudyPanel.jsx), [ExamNotesView.jsx](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/components/ExamNotesView.jsx), [api.js](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/frontend/src/services/api.js)):
  * Optional **Verify citations (NLI)** toggle (default `true`).
  * Verification summary banner with student-friendly labels (`Supported by retrieved evidence`, `Partially supported`, `Needs verification`, `Conflicting evidence`, `Citation missing`, `Verification unavailable`) + explicit NLI disclaimer.
  * Expandable **Inspect Claims** drawer with clickable source-ID chips opening the **Source Evidence & PDF Highlight Drawer** (displaying physical PDF page, printed page label separately, chapter/section, PyMuPDF highlight status, and **Open PDF Page** link).

---

## 3. Controlled 120-Example NLI Benchmark

* **Harness:** [evaluate_citation_verification.py](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/evaluation/evaluate_citation_verification.py) → [results_phase5.json](file:///c:/Users/basir/Desktop/StudyCraft/StudyCraft-AI/backend/evaluation/results_phase5.json).
* **Dataset:** **120 balanced synthetic academic examples** (`40` Networks, `40` OS, `40` ML; `40` `supported`, `40` `unsupported`, `40` `contradicted`; split `60` dev / `60` held-out test). *No licensed public real textbooks are bundled in the repo.*
* **Dev-tuned thresholds:** `entailment = 0.45`, `contradiction = 0.60` (`dev_macro_f1 = 0.6972`).

### Held-Out Test Comparison (`n=60`)
| Method | Accuracy | Macro F1 | False Supported Rate | False Unsupported Rate |
| --- | --- | --- | --- | --- |
| A. Source-ID validation only | `0.3333` | `0.1667` | `1.0000` | `0.0000` |
| B. Source-ID + lexical overlap (`0.45`) | `0.3833` | `0.2567` | `0.1000` | `0.8500` |
| **C. Local ONNX NLI (`nli-deberta-v3-xsmall`)** | **`0.7333`** | **`0.7236`** | **`0.0250`** | `0.4500` |

### NLI Confusion Matrix (Held-Out Test, `n=60`)
| Gold \ Predicted | `supported` | `unsupported` | `contradicted` |
| --- | --- | --- | --- |
| **`supported` (20)** | `11` | `7` | `2` |
| **`unsupported` (20)** | `1` | `13` | `6` |
| **`contradicted` (20)** | `0` | `0` | **`20`** |

* **Latency:** Cold start `1,359.05 ms` (`1,325.96 ms` load only); `60` pairs batch-8 = **`1,120.27 ms`** (**`18.67 ms/claim`**); single-claim median **`24.18 ms`** (`P95 = 26.73 ms`).
* **Honest error analysis:** Contradiction recall was **`20/20 (100%)`** and false-supported rate was only **`1/40 (2.5%)`**, while `xsmall` was conservative on `supported` claims (`11/20`), occasionally labelling valid paraphrases as `unsupported`/`neutral`.

---

## 4. Live Gemini → Real ONNX NLI End-to-End Verification (`gemini-3.5-flash-lite`)

| Mode | Topic | Gen ms | Ver ms | Tokens (in/out/total) | Factual Claims | Citation Validity | Support / Partial / Unsup / Contra / Missing |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `concept` | Self-Attention scaling factor | `3,224.92` | `414.13` | `561 / 813 / 1,374` | `16` | `1.0000` | `1 / 0 / 4 / 3 / 8` |
| `revision` | Transport Layer TCP & UDP Revision | `3,718.37` | `862.31` | `859 / 660 / 1,519` | `17` | `1.0000` | `14 / 1 / 1 / 0 / 1` |
| `comparison` | Compare TLB & Linux `io_uring` (partial) | `1,603.77` | `300.92` | `559 / 480 / 1,039` | `8` | `1.0000` | `2 / 2 / 1 / 1 / 2` |

* `revision` achieved `14` supported, `1` partial, `0` contradicted (`citation_precision=0.9375`).
* `comparison` partial-evidence properly wrote **`Linux io_uring: [Not covered in provided excerpts]`**.
* `concept` highlighted that `xsmall` NLI conservatively flags LaTeX-heavy/paraphrased explanatory prose (and 8 sentences lacked inline citations).

---

## 5. Test Results & Remaining Limitations
* **Combined pytest (9 suites, Phase 1–5):** **68/68 Passed** (`15.03s`).
* **`comprehensive_qa_suite.py` (offline isolated):** **15/15 Passed**.
* **Frontend `oxlint`:** **Passed** (`0` errors, `25` warnings).
* **Frontend `vite build`:** **Passed** (`547ms`, KaTeX fonts/CSS bundled).
* **Browser E2E & real licensed textbook human evaluation:** **Not run / Unavailable**.

### Remaining Limitations & Phase 6 Recommendations
1. `nli-deberta-v3-xsmall` is conservative on valid paraphrases/math-heavy prose (`false_unsupported_rate=0.45` on synthetic test).
2. `fitz` emits a `FutureWarning` recommending `import pymupdf` in future releases.
3. No licensed public textbook PDFs bundled; manual human grading worksheet remains needed for real-textbook evaluation.
4. `4` low-severity transitive npm advisories (`katex < 0.18.2`, mitigated by `trust: false`); `25` `oxlint` warnings; Vite chunk size notice (`684 kB` due to KaTeX).
5. **Phase 6 candidates:** Real-textbook end-to-end human evaluation, browser E2E testing, optional larger NLI model comparison, and user-facing persistence/export features (e.g., notes history or quizzes).
