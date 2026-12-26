# StudyCraft AI — Phase 8 UX Architecture & Mockup Documentation

> **PRD Dependency Note:** No PRD file was found in the repository (`Get-ChildItem -Filter "*PRD*"` returned zero matches). Rather than inventing claims about missing PRD personas, the concise student profiles below are explicitly labelled **provisional working personas** derived from the application's actual academic workflows.

---

## 1. Provisional Working Personas

| Persona | Primary Goal | Preferred Mode | Key Needs |
| --- | --- | --- | --- |
| **Exam-Focused Undergraduate** | Revise chapters quickly before 2-, 5-, and 10-mark university exams | **Simple Mode** (`hybrid` RRF default) | Distraction-free question entry, crisp Markdown notes, KaTeX equations, printable comparison tables, trustworthy page citations |
| **Technical CS/AI Student** | Verify nuanced concepts, inspect raw chunks, compare ranking strategies | **Advanced Mode** + **Settings Modal** | Hybrid/Dense/Sparse switcher, optional cross-encoder reranking, query/context diagnostics, advisory NLI verification, figure metadata |

---

## 2. Primary Student Journey & Navigation Flow

```text
[Persistent Header]
  ├── Collapse Library Sidebar (PanelLeftClose / PanelLeftOpen)
  ├── StudyCraft AI Brand + Connection Status (Online / Disconnected)
  ├── Refresh · Settings & Privacy Modal · Dark/Light Theme Toggle

[Collapsible Sidebar: Textbook Library]
  ├── PDF Uploader (Drag & drop · Indeterminate Stage Stepper · Duplicate CTA)
  └── Document List (Title/Author/Subject Filter · Status Badges · Details · Open PDF · Reprocess · Figures · 2-step Delete)

[Main Workspace]
  ├── Textbook Scope Dropdown (All Textbooks | Active Textbook)
  ├── View Tabs: Exam Notes | Diagrams & Visuals | Search Results | Raw Textbook
  ├── Multiline Question Textarea (Enter generates, Shift+Enter newline)
  ├── 7 Answer Modes (Standard, 2-Mark, 5-Mark, 10-Mark, Concept, Revision, Comparison)
  ├── Simple Mode default ──► Toggle "Advanced Settings" drawer (Search mode, Reranking, Query opt, Context opt, Verify citations, API key)
  └── Lazy-Loaded Views:
        ├── ExamNotesView (KaTeX, pipe tables, citations, PDF highlight drawer, advisory NLI badges, textbook/web visuals)
        ├── DiagramsGalleryView (Metadata/caption search, visual-type filter, Reprocess Figures, attribution badges)
        ├── SearchResultsView (Passages + expandable Ranking Signals diagnostics)
        └── ExtractedTextViewer (Raw vs Cleaned toggle, chapter/page nav, semantic chunk inspector)
```

---

## 3. Core Screen States

- **Empty Library:** Clean centered welcome card prompting PDF upload from the sidebar (no fabricated sample stats, no hardcoded Suggested Topics).
- **Loading States:** Indeterminate processing stepper (`Validating → Extracting → Chunking → Indexing`) on upload; skeleton placeholders (`ViewSkeleton`) during lazy chunk load; explicit step status during notes generation.
- **Error States:** Clear `role="alert"` banners for backend offline (with exact start command), invalid/empty PDF, duplicate upload (with direct "Open existing" CTA), missing Gemini API key (HTTP `503`), and recoverable timeouts/rate limits.
- **Success States:** Crisp confirmation banners for upload/indexing, figure reprocessing, clipboard copy, and clean deletion.

---

## 4. Design System Tokens

Defined in [`frontend/src/index.css`](../frontend/src/index.css) (preserving existing Dark Ocean Crystal & Light Aquatic Pearl water-droplet branding):

| Category | Dark Theme | Light Theme |
| --- | --- | --- |
| Primary Canvas | `#080C16` (deep ocean gradient) | `#F5F8FC` (aquatic pearl gradient) |
| Primary Text | `#FFFFFF` | `#0F172A` |
| Secondary Text | `#E2E8F0` | `#334155` |
| Primary Accent | `#38BDF8` (cyan-blue) | `#0284C7` |
| Secondary Accent | `#2DD4BF` (teal) | `#0D9488` |
| Radii | `--radius-sm: 8px`, `--radius-md: 12px`, `--radius-lg: 18px` | Same |
| Reading Measure | `--reading-max-width: 78ch` | Same |
| Focus Ring | `2px solid var(--accent-blue)` + `3px` glow (`:focus-visible`) | Same |
| Breakpoints | `360px`, `390px`, `640px`, `768px`, `1024px`, `1440px`, `1920px` | Same |

---

## 5. Accessibility Practices

- Semantic landmarks (`<header>`, `<aside>`, `<main>`, `<section>`, `role="dialog"`, `role="tablist"`, `role="radiogroup"`).
- Keyboard navigation (`Enter`/`Shift+Enter` textarea, `Escape` closes Settings & Lightbox dialogs, `:focus-visible` outlines, skip-to-content link).
- `prefers-reduced-motion: reduce` disables animations/transitions.
- Scrollable containers on wide Markdown tables, `<pre>` code blocks, and `.katex-display` equations prevent horizontal page overflow.
- Status communicated through text + icon + badge (never color alone).

---

## 6. Implementation Screenshots (Captured via Playwright Chromium)

- [`screenshots/01_desktop_dark_home.png`](screenshots/01_desktop_dark_home.png) — Desktop `1440px` Dark theme home (Simple Mode, empty library)
- [`screenshots/02_settings_privacy_modal.png`](screenshots/02_settings_privacy_modal.png) — Settings & Privacy modal (`role="dialog"`)
- [`screenshots/03_notes_table_katex_dark.png`](screenshots/03_notes_table_katex_dark.png) — Dark theme notes view + Advanced Settings drawer
- [`screenshots/04_notes_light_theme.png`](screenshots/04_notes_light_theme.png) — Light theme transition snapshot
- [`screenshots/05_diagrams_gallery_light.png`](screenshots/05_diagrams_gallery_light.png) — Diagrams Gallery (`From your textbook` preserved)
- [`screenshots/06_lightbox_consent_gate.png`](screenshots/06_lightbox_consent_gate.png) — Image Lightbox with privacy consent gate
- [`screenshots/07_mobile_390px.png`](screenshots/07_mobile_390px.png) — Mobile `390px` Light theme layout
- [`screenshots/08_tablet_768px.png`](screenshots/08_tablet_768px.png) — Tablet `768px` responsive layout
