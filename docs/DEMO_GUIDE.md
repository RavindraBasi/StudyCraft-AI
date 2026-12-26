# StudyCraft AI — 5–8 Minute Demo Guide (Recruiter / Portfolio Walkthrough)

**Target audience:** Engineering recruiters, hiring managers, and technical reviewers.  
**Demo PDF:** Use [`frontend/e2e/sample_e2e.pdf`](../frontend/e2e/sample_e2e.pdf) (synthetic, zero copyright risk) or an openly licensed textbook chapter.

---

## Live Demo Sequence (6–7 Minutes)

1. **Frame the problem (30s):** Generic LLM chatbots hallucinate textbook definitions, omit page citations, and lose mathematical formatting. StudyCraft AI grounds answers strictly in uploaded PDFs using a transparent local-first RAG pipeline.
2. **Upload & process a textbook (45s):** Drag/upload `sample_e2e.pdf`. Point out SHA-256 duplicate detection (re-upload once to show instant dedup warning), metadata extraction, text coverage %, and `Ready` status.
3. **Inspect structure & diagrams (30s):** Expand the textbook card to show chapter/section/chunk/figure counts and **Open PDF**. Briefly switch to **Raw Textbook** to show original extracted text preserved separately from cleaned text.
4. **Generate a 10-Mark or Comparison answer (60s):** Select **Comparison** or **10-Mark** mode and ask *"Compare TCP and UDP"*. Highlight:
   - Grounded Markdown comparison table
   - Rendered KaTeX formula (`trust: false`)
   - Exact source page pills & expandable excerpt drawer
   - Advisory claim-level DeBERTa NLI verification badge (*explain honestly that NLI is advisory only and never deletes student content*)
5. **Show original PDF citation navigation (30s):** Click a source page badge → **Open PDF** / highlight evidence excerpt directly on the textbook page.
6. **Show textbook diagrams & privacy consent (60s):** Open **Diagrams & Visuals**, open a vector/raster figure in the lightbox, point out crisp zoom controls, click **Explain This Diagram**, and show **Generate Explanation** stays disabled until the explicit external-transfer privacy checkbox is checked.
7. **Toggle Advanced Settings (45s):** Show students get a clean **Simple Mode** by default, while engineers can expand **Advanced Settings** to switch between **Hybrid RRF**, **Semantic (MiniLM)**, and **Keyword (BM25)** search, toggle cross-encoder reranking, query/context optimization, and advisory NLI.
8. **Close with evaluation, security & architecture (60s):**
   - Real-textbook Phase 7 benchmark (`Think OS` + `CNP3-2021`): Hybrid RRF MRR **`0.7143`** (`48.91 ms` median), length-bucketed batching **`-27.6%`** embedding time.
   - Quality & security: **`118/118`** single-run backend tests (`85.2%` line / `81.5%` branch), **`15/15`** offline QA, **`2/2`** offline Playwright E2E (`0` console errors), **`0`** High Bandit findings, pinned SHA-256 ONNX model revisions, Docker Compose + Nginx + GitHub Actions CI ready.
   - Honest scope boundary: single-user local release candidate; public multi-user deployment awaits auth, RBAC, tenant isolation, and distributed rate limiting.

## Offline / No-API-Key Fallback Demo *(Clearly Label Mocked Output!)*

If no live `GEMINI_API_KEY` is configured:
1. Run steps 2, 3, 6, and 7 **completely live** (upload, dedup, extraction, figure extraction, dense/sparse/hybrid search, and consent gate require **zero** Gemini key!).
2. Show the saved real screenshots in [`docs/screenshots/`](screenshots/) (`03_notes_table_katex_dark.png`, `04_notes_light_theme.png`, `06_lightbox_consent_gate.png`) and **explicitly state** that the `notes/generate` payload in the Playwright screenshot is **mocked** for deterministic offline testing.
