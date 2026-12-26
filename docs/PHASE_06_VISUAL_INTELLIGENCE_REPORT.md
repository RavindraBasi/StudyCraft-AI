# Phase 6 Report — Intelligent Diagram Retrieval, Figure-Caption Association & Multimodal Academic Learning

**Date:** 2026-12-26  
**Repository:** `StudyCraft-AI`  
**Status:** Completed (local visual intelligence, isolated figure vector index, multimodal Gemini explanation service, UI cleanup + integration, tests, synthetic benchmark, and bounded live synthetic vision verification).

---

## 1. Summary of Completed Work

### Part 1 — UI Cleanup (`StudyPanel.jsx`)
- Removed the **Suggested topics** (`QUICK_TOPICS`) section and `handleQuickChipClick` handler from [`frontend/src/components/StudyPanel.jsx`](../frontend/src/components/StudyPanel.jsx).
- Rearranged the remaining controls (Answer mode selector, Search mode selector, pipeline toggles: `Reranking`, `Query optimisation`, `Context optimisation`, `Verify citations`, and inline `API Key settings`) into a clean bordered 3-row panel using existing CSS variables and design tokens.

### Part 2 — Phase 6 Visual Intelligence & Multimodal Learning
1. **Enhanced Figure Extraction & Quality Filtering** — [`backend/app/services/figure_intelligence_service.py`](../backend/app/services/figure_intelligence_service.py)
   - Extracts **embedded raster images** and **conservative vector-drawn figure regions** (`page.get_drawings()`, clustering both separate drawings and compound multi-path PDF shapes, rendered at 150 DPI clipped PNG without altering the source PDF).
   - Filters tiny decorative icons (`<70×70 px`), blank images (std-dev `<3.5`, checked before byte size for accurate diagnostic reason), small files (`<800 B`), corrupted images, and repeated logos/watermarks (xref appearing on `≥3` pages and `≥60%` of document). Tracks exact filter reasons in `filtered_out`.
   - Computes SHA-256 `content_hash` and marks exact duplicate bytes via `duplicate_of` while **preserving occurrences** that may have distinct captions or page contexts.
2. **Spatial Figure-Caption Association & Classification**
   - Supports captions above or below figures, multi-line captions, multi-column horizontal overlap filtering (`h_ov ≥ 0.2`), and subfigures (`Figure 5(a)`, `Fig. 2.3`, `FIGURE 4-1`, `Diagram 4`, `Graph 3`, `Chart 1`, `Illustration 4`).
   - Preserves original caption text, figure number, bounding boxes (`bounding_box_json`, `caption_bbox_json`, `page_dimensions_json`), printed page label, chapter, section, association method, and heuristic confidence (`caption_confidence`). Never invents missing captions or figure numbers.
   - Conservative keyword-based `visual_type` classification explicitly labelled `classification_method="caption_heuristic"` (not pixel-level CV).
   - `associate_figures_with_chunks()` links figures to chunks from the same document via explicit cross-page `Figure N` mentions and same-page overlap.
3. **Additive Database Migration & Schema Extension**
   - Added 18 nullable/defaulted columns on `DocumentImage` in [`backend/app/models/db_models.py`](../backend/app/models/db_models.py) and idempotent `PHASE_6_IMAGE_COLUMNS` migration in [`backend/app/core/migrations.py`](../backend/app/core/migrations.py), preserving legacy `caption` into `original_caption` and adding `ix_document_images_content_hash`. Never drops tables or auto-reprocesses existing PDFs on startup.
4. **Isolated Semantic Figure Indexing & Retrieval** — [`backend/app/services/visual_retrieval_service.py`](../backend/app/services/visual_retrieval_service.py)
   - Dedicated ChromaDB collection `textbook_figures` reusing local ONNX `Xenova/all-MiniLM-L6-v2` embeddings (strictly isolated from `textbook_chunks`).
   - **Honesty disclosure:** Embeddings represent **figure text metadata only** (figure number, caption, heuristic visual type, chapter/section, surrounding text) — **not** pixel-level image embeddings.
   - Supports `page_based`, `keyword`, `semantic`, and `combined` (RRF `k=60` over semantic + keyword + cited-page proximity). Returns `[]` when nothing meets relevance criteria.
   - Staged figure vector upsert/stale-ID pruning on reprocess and cleanup on `DELETE /api/documents/{doc_id}`.
5. **Opt-In Multimodal Gemini Figure Explanation** — [`backend/app/services/visual_explanation_service.py`](../backend/app/services/visual_explanation_service.py)
   - User-triggered only (`POST /api/images/{image_id}/explain` enforces `consent_external_transfer=true`, returning HTTP 400 otherwise).
   - Validates MIME (`image/png`, `image/jpeg`, `image/webp`), byte cap (`4 MB`), resizes only an in-memory inference copy (`≤1600 px`, original untouched), caches by `(content_hash, question, context_hash, prompt_version, model)` with 1-hour TTL, uses bounded retries/timeout, and logs neither API keys nor raw image bytes.
   - Returns structured 8-section markdown (`phase6-vision-v1`) distinguishing `[Visible in Diagram]`, `[Textbook Context]`, and `[Interpretation]`, with explicit `visual_verification_note` disclosing that text-only NLI cannot verify image pixels.
6. **External Diagram Attribution & Safety** — [`backend/app/services/image_service.py`](../backend/app/services/image_service.py)
   - Enforces `_is_safe_external_url()` (`http`/`https` only), HTML-unescaped plain text via `_strip_html_plain()`, extracts Wikimedia `extmetadata` (`Artist`, `LicenseShortName`; `None` when missing — never invented), and sets `is_external=True`.
7. **API Endpoints & Mode-Aware Notes Integration**
   - [`backend/app/api/images.py`](../backend/app/api/images.py): Added `GET /api/images/search`, `GET /api/images/{image_id}/details` (including `linked_chunks`), and `POST /api/images/{image_id}/explain`.
   - [`backend/app/api/documents.py`](../backend/app/api/documents.py): Wired `extract_figures_with_intelligence()` and `index_document_figures()` into upload & re-extract, added `POST /api/documents/{doc_id}/figures/reprocess`, and ensured deletion removes `textbook_figures` vectors.
   - [`backend/app/services/notes_service.py`](../backend/app/services/notes_service.py): Mode-aware figure attachment via `combined` RRF (`exam_2` requires strong match `≥0.50` semantic or keyword; other modes attach up to 4 relevant figures without forcing unrelated visuals).
8. **Frontend Gallery & Lightbox**
   - [`frontend/src/services/api.js`](../frontend/src/services/api.js): Added `searchTextbookFigures`, `fetchFigureDetails`, `explainFigure`, `reprocessDocumentFigures`.
   - [`frontend/src/components/DiagramsGalleryView.jsx`](../frontend/src/components/DiagramsGalleryView.jsx): Added caption/metadata diagram search, visual-type filter, **Reprocess Figures** button, duplicate/type/figure-number badges, and clear **From your textbook** vs **External reference illustration** attribution (author + license when returned).
   - [`frontend/src/components/ImageLightboxModal.jsx`](../frontend/src/components/ImageLightboxModal.jsx): Added **Open PDF Page**, **Explain This Diagram** drawer with explicit privacy consent checkbox and `requestIdRef` stale-response protection, pixel-NLI uncertainty disclaimer, and caption/license footer.
9. **Minor Maintenance Fix**
   - Replaced deprecated `import fitz` with `import pymupdf` in [`backend/app/services/pdf_highlight_service.py`](../backend/app/services/pdf_highlight_service.py).

---

## 2. Phase 5 Follow-Up Safeguards & Security Audit

- **NLI Advisory Safeguards:** Local `cross-encoder/nli-deberta-v3-xsmall` remains advisory only (`false_unsupported_rate = 0.45` on Phase 5 synthetic benchmark); neutral predictions are never presented as proof of falsity; unsupported claims are never auto-deleted; verification failures report `verification_unavailable`.
- **npm Security Audit (`npm.cmd audit --json`):**
  - `0` critical, `0` high, `0` moderate, **`4` low** advisories (`katex` `GHSA-238p-pmpm-9mq7`, CVSS `0`, prototype-pollution trust bypass in `katex < 0.18.2`, propagating to `micromark-extension-math`, `rehype-katex`, `remark-math`).
  - Mitigated by `rehypeKatex` options `{ trust: false, strict: 'ignore', throwOnError: false }`.
  - Available npm fix suggests semver-major downgrades (`rehype-katex@1.2.0`, `remark-math@3.0.1`), so `npm audit fix --force` was **not** executed.

---

## 3. Verification & Test Results

| Check | Result | Notes |
| --- | --- | --- |
| Pytest (all 10 suites: `test_phase1`–`test_phase6`) | **80/80 passed** | `41.60s` (`452` third-party deprecation warnings: ChromaDB `EmbeddingFunction.name()`, `asyncio.iscoroutinefunction`, Starlette `HTTP_413`) |
| `comprehensive_qa_suite.py` (offline isolated) | **15/15 passed** | `STUDYCRAFT_DISABLE_DOTENV=1`, `GEMINI_API_KEY=''` |
| Frontend `oxlint` | **0 errors, 22 warnings** | Down from 26 warnings in Phase 4/5 |
| Frontend `vite build` | **Passed** (`1.26s`) | `dist/assets/index-DiJepxZ_.js` `695.04 kB` (KaTeX chunk warning unchanged) |
| `npm.cmd audit --json` | **0 crit / 0 high / 0 mod / 4 low** | Transitive `katex` advisory disclosed above |
| `git check-ignore backend\.env` | **Ignored** | No secrets committed or printed |

---

## 4. Synthetic Visual Retrieval Benchmark (`evaluate_visual_retrieval.py`)

Exported to [`backend/evaluation/results_phase6.json`](../backend/evaluation/results_phase6.json).

**Corpus (synthetic 3-domain PDFs: Computer Networks, Operating Systems, Machine Learning):**
- `30` labelled academic figures (`15` embedded raster + `15` vector-drawn)
- `3` intentional cross-page raster duplicate references
- `10` non-logo decorative inserts (`5` tiny icons + `5` blank images) + `33` repeated header logos
- `30` retrieval queries (`25` answerable + `5` no-relevant)

**Extraction & Filtering:**
- Extraction time: `521.13 ms` | Extracted total: `33` (`18` raster, `15` vector)
- Main figure recall: **`1.000`** (`30/30` — raster `1.000`, vector `1.000`)
- Caption association accuracy: **`1.000`** (`30/30`) | Figure-number accuracy: **`1.000`** (`30/30`)
- Figure-to-chunk association accuracy: **`1.000`** (`33/33`)
- Filtered out: `43` (`repeated_logo_or_watermark`: `33`, `tiny_decorative_image`: `5`, `blank_image`: `5`)
- **Honest duplicate-detection note:** `exact_duplicates_detected = 16` (`3` intentional raster duplicates + `13` distinct vector diagrams sharing the same synthetic geometry template, which rendered identical PNG bytes). All `33` occurrences were preserved with `duplicate_of` flags rather than erroneously deleted — validating why identical-byte flagging does not delete distinct captioned figures.
- Indexing: `1916.11 ms` for `33` figures into isolated `textbook_figures` collection (`110,816` total bytes, `3,358.1` avg bytes/figure, `embedding_basis = figure_text_metadata_only`).

**Retrieval Comparison (25 answerable, 5 no-relevant):**

| Method | P@1 | R@5 | MRR | No-Relevant Rejected | Median Latency | P95 Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `page_based` (unscoped baseline) | `0.08` | `0.20` | `0.1213` | `0/5` (`0.0%`) | `0.06 ms` | `0.12 ms` |
| `keyword` | `0.64` | `0.68` | `0.6533` | `4/5` (`80.0%`) | `1.29 ms` | `1.74 ms` |
| `semantic` (MiniLM metadata) | `0.72` | `0.72` | `0.7200` | **`5/5` (`100.0%`)** | `37.21 ms` | `58.76 ms` |
| `combined` (RRF) | **`0.72`** | **`0.76`** | **`0.7400`** | `4/5` (`80.0%`) | `37.05 ms` | `39.93 ms` |

**Interpretation:** `combined` RRF improved `R@5` (`0.76` vs `0.72`) and `MRR` (`0.7400` vs `0.7200`) over `semantic` alone while keeping median latency essentially identical (`37.05 ms`). However, one no-relevant query matched a weak keyword token under `combined` (`4/5` vs `5/5` rejected under `semantic`), confirming a real precision/recall tradeoff.

---

## 5. Bounded Live Multimodal Gemini Verification (Synthetic Figures Only)

Executed with `python evaluation/evaluate_visual_retrieval.py --live` using `gemini-3.5-flash-lite` on **5 in-memory synthetic diagrams** (zero private user textbooks transmitted):

| Synthetic Figure Type | Status | Latency | Tokens (In / Out / Total) | Output Chars |
| --- | --- | ---: | --- | ---: |
| Network Topology | `ok` | `7854.99 ms` | `1354 / 709 / 2063` | `3204` |
| Flowchart | `ok` | `4018.71 ms` | `1338 / 539 / 1877` | `2479` |
| Operating System | `ok` | `8076.77 ms` | `1344 / 549 / 1893` | `2505` |
| ML Graph | `ok` | `7271.63 ms` | `1346 / 796 / 2142` | `3518` |
| Math Illustration | `ok` | `4946.65 ms` | `1348 / 667 / 2015` | `3021` |

**Result:** `5/5` live multimodal Gemini vision explanations succeeded.

---

## 6. Known Limitations & Remaining Unverified Items

- Figure retrieval uses **text/caption metadata embeddings only** (no pixel-level visual embeddings / CLIP / OCR inside diagrams).
- `visual_type` classification is a deterministic **caption-keyword heuristic** (`caption_heuristic`), not computer vision inference.
- Real scanned textbooks, complex multi-panel academic figures, and real-world vector diagrams have **not** been benchmarked yet.
- Browser end-to-end UI verification of the new gallery filters, **Reprocess Figures** button, and lightbox **Explain This Diagram** flow was **not run** in this session.
- Text-only NLI cannot verify image pixels; multimodal explanations remain advisory and require student inspection of the original figure.
- Synthetic duplicate evaluation included `13` identical vector-template PNG renders alongside `3` intentional raster duplicates; future benchmarks should vary vector geometry per diagram for an unconfounded duplicate precision measurement.
