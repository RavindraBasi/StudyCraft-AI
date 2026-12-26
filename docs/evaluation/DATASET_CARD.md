# StudyCraft AI — Phase 7 Dataset Card

**Dataset Version:** `phase7-gold-v1` (synthetic controlled benchmark) + `open_licensed_real_v1` (real open-licensed textbook PDFs)

---

## 1. Real Open-Licensed Textbook Corpus (`open_licensed_real_v1`)

Stored locally inside gitignored `backend/evaluation/real_corpus/` (never committed to Git).

| Textbook | Authors | Edition | Source URL | License / Permission | SHA-256 | Size | Use in Phase 7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| *Think OS: A Brief Introduction to Operating Systems* | Allen B. Downey | 1st (Green Tea Press) | `https://greenteapress.com/thinkos/thinkos.pdf` | **CC BY-NC-SA 3.0** (non-commercial evaluation with attribution) | `a2fc778e3e8bb763d245c9d299e93c88b218cbd891a68b0575e4a5db4b64afc6` | `368,105 B` | Local ingestion, cleaning, structure, chunking, retrieval & figure extraction (no external API transfer) |
| *Computer Networking: Principles, Protocols and Practice* | Olivier Bonaventure | 3rd draft (`CNP3-2021`) | `https://github.com/cnp3/ebook/releases/download/draft-3rd/CNP3-2021.pdf` | **CC BY-SA** (open textbook) | `f0b0d9672bf96c9df45130a3251ebde31a4da141f5dd40d63a54c9221fdd3060` | `7,670,565 B` | First 80 pages evaluated locally (no external API transfer) |

### Restricted / Manifest-Only References (NOT Downloaded or Redistributed)

| Textbook | Authors | License Status | Handling |
| --- | --- | --- | --- |
| *Operating Systems: Three Easy Pieces (OSTEP)* | Remzi & Andrea Arpaci-Dusseau | Standard Copyright (free personal reading online; no redistribution) | User may download locally from `https://pages.cs.wisc.edu/~remzi/OSTEP/` |
| *An Introduction to Statistical Learning (ISLR/ISLP)* | James, Witten, Hastie, Tibshirani | Standard Springer Copyright (free personal digital copy) | User may download locally from `https://www.statlearning.com/` |
| *Dive into Deep Learning (d2l.ai)* | Zhang, Lipton, Li, Smola | CC BY-SA 4.0 (text), modified MIT (code) | Optional `81.4 MB` PDF at `https://d2l.ai/d2l-en.pdf` (skipped in Phase 7 due to size) |

---

## 2. Controlled Gold-Standard Question Dataset (`phase7-gold-v1`)

- **File:** [`backend/evaluation/datasets/gold_dataset.py`](../../backend/evaluation/datasets/gold_dataset.py)
- **Passages:** `54` structured academic passages (`18` Computer Networks, `18` Operating Systems, `18` Machine Learning)
- **Questions:** `156` labelled questions:
  - `30` definitions (`exam_2`)
  - `30` conceptual explanations (`concept`)
  - `20` comparison questions (`comparison`)
  - `20` algorithm/process questions (`exam_5`)
  - `15` mathematical questions (`exam_2` / `exam_5`)
  - `10` diagram-based questions (`exam_2` / `exam_5`)
  - `10` multi-source questions (`exam_5` / `exam_10`)
  - `21` unanswerable / incorrect-premise / partial-evidence questions
- **Label Source:** `programmatically_constructed` — **NOT** human-reviewed ground truth.
- **Splitting & Leakage Control:** Grouped strictly by `paraphrase_group` across `dev` and `test` splits; automated Jaccard overlap checker (`check_split_leakage`, threshold `0.80`) confirms zero shared paraphrase groups or near-duplicate question leakage.

---

## 3. Expanded NLI Evaluation Set (`phase5_120_plus_hard_24`)

- Combines the `120` balanced synthetic Phase 5 claim-evidence pairs (`60 dev / 60 test`) with `24` additional harder academic pairs (`12 dev / 12 test`) covering paraphrases, math expressions, negations, numeric precision, and closely related distractors (`144` total).
- Thresholds tuned on `dev` only; held-out metrics reported on `test` only.
