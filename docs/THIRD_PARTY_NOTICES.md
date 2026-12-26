# Third-Party Notices & Attribution — StudyCraft AI

> **Project Licence Notice:** No `LICENSE` file currently exists in the repository root. This document does **not** select or impose a new project licence; the repository owner must choose one explicitly before public redistribution.

## 1. AI Models (Not Redistributed in This Repository)

Models are downloaded at setup time from Hugging Face into a local cache using pinned immutable commit SHAs (`backend/app/core/config.py`):

| Model Repository | Pinned Revision | License | Attribution / Notes |
| --- | --- | --- | --- |
| `Xenova/all-MiniLM-L6-v2` | `751bff37182d3f1213fa05d7196b954e230abad9` | Apache-2.0 (upstream `sentence-transformers/all-MiniLM-L6-v2`) | ONNX conversion by Xenova; card metadata unverified online during Phase 9.1 |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | `233902d25c440f23af6f7d6e94d2946bac0bee0a` | Apache-2.0 (`card_data`, Phase 3B) | Used for optional CPU cross-encoder reranking |
| `cross-encoder/nli-deberta-v3-xsmall` | `a150876415327c80daeff35ca6f68f5ed8cf5c24` | Apache-2.0 (`card_data`, Phase 5) | Used for advisory claim-level NLI verification |
| Google Gemini API | External cloud API | Google AI Studio / Gemini API Terms of Service | Requires user-supplied `GEMINI_API_KEY`; no model weights stored locally |

## 2. External Diagram Sources

- Optional diagram search (`GET /api/images/web`) queries **Wikipedia** (`en.wikipedia.org`) and **Wikimedia Commons** (`commons.wikimedia.org`).
- Individual diagram licences vary (e.g., CC BY-SA, CC0, Public Domain). Users must verify attribution and licence terms shown on the source page before redistributing any external image.

## 3. Evaluation Textbooks (Not Committed to Git)

Downloaded locally only for Phase 7 offline benchmarking under gitignored `backend/evaluation/real_corpus/`:
- *Think OS* (Allen B. Downey) — CC BY-NC-SA 3.0 (non-commercial, attribution, share-alike).
- *Computer Networking: Principles, Protocols and Practice* (`CNP3-2021`, Olivier Bonaventure) — CC BY-SA.

Do **not** commit or redistribute copyrighted or non-commercial textbooks inside this repository or container images.

## 4. Major Open-Source Software Libraries

- **Frontend:** React (`MIT`), Vite (`MIT`), Lucide React (`ISC`), React Markdown (`MIT`), KaTeX (`MIT`), remark-math / rehype-katex (`MIT`), Axios (`MIT`), Playwright (`Apache-2.0`), Oxlint (`MIT`).
- **Backend:** FastAPI (`MIT`), Uvicorn (`BSD-3-Clause`), SQLAlchemy (`MIT`), Pydantic (`MIT`), ChromaDB (`Apache-2.0`), ONNX Runtime (`MIT`), `tokenizers` (`Apache-2.0`), `huggingface_hub` (`Apache-2.0`), `pypdf` (`BSD-3-Clause`), PyMuPDF (`AGPL-3.0` / commercial — verify obligations if redistributing closed-source!), Pillow (`MIT-CMU`), `google-genai` (`Apache-2.0`).

> **PyMuPDF licence note:** PyMuPDF is dual-licensed under **AGPL-3.0** and commercial terms from Artifex. Review compliance carefully before distributing or offering StudyCraft AI as a hosted network service.

## 5. Fonts & Visual Assets

- Phase 9.1 removed external Google Fonts links (`index.html`). No third-party web font files are redistributed outside KaTeX's bundled math fonts (installed via npm `katex`, MIT licensed).
