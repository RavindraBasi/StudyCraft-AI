# Phase 7 Experiment Configurations

All experiments run strictly offline by default (`STUDYCRAFT_DISABLE_DOTENV=1`, `GEMINI_API_KEY=""`, `STUDYCRAFT_DISABLE_MODEL_DOWNLOAD=1`) against isolated temporary SQLite databases and temporary ChromaDB persistent directories.

---

## 1. Retrieval & Ablation Matrix (`evaluate_ablation.py`, seed `42`)

| ID | Label | Strategy | Rerank | Query Opt | Multi-Query | Context Opt | Adaptive Pool | Status |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| `E1` | Gemini without retrieved context | N/A | N/A | N/A | N/A | N/A | N/A | Evaluation-only baseline (`not_run_offline_budget`) |
| `E2` | Dense RAG | `dense` | Off | Off | Off | Off | Off | Executed offline |
| `E3` | Sparse BM25 RAG | `sparse` | Off | Off | Off | Off | Off | Executed offline |
| `E4` | Hybrid RRF RAG (`k=60`) | `hybrid` | Off | Off | Off | Off | Off | Executed offline |
| `E5` | Hybrid + Reranking | `hybrid` | On | Off | Off | Off | Off | Executed offline |
| `E6` | E5 + Query Optimisation | `hybrid` | On | On | On | Off | Off | Executed offline |
| `E7` | E6 + Context Optimisation | `hybrid` | On | On | On | On | On | Executed offline |
| `E8` | E7 + Advisory Citation Verification | `hybrid` | On | On | On | On | On | Decoupled NLI benchmark (`evaluate_nli_comparison.py`) |
| `E9` | Complete Pipeline + Visual Retrieval | `combined` | On | On | On | On | On | Separate visual benchmark (`results_phase6.json` + real PDF smoke) |

## 2. Local Models Verified

| Role | Model | ONNX File | License |
| --- | --- | --- | --- |
| Dense Embeddings | `Xenova/all-MiniLM-L6-v2` | `onnx/model.onnx` (384-dim, 256-tok runtime window) | Apache-2.0 |
| Cross-Encoder Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` | `onnx/model.onnx` (91.0 MB) | Apache-2.0 |
| NLI Baseline | `cross-encoder/nli-deberta-v3-xsmall` | `onnx/model_quint8_avx2.onnx` (87.4 MB) | Apache-2.0 |
| NLI ARM64 Variant | `cross-encoder/nli-deberta-v3-xsmall` | `onnx/model_qint8_arm64.onnx` (87.4 MB) | Apache-2.0 |
| NLI Candidate (Small) | `Xenova/nli-deberta-v3-small` | `onnx/model_int8.onnx` (160.9 MB) | Apache-2.0 |

## 3. Reproducible CLI Commands

```powershell
cd backend
$env:STUDYCRAFT_DISABLE_DOTENV = "1"
$env:GEMINI_API_KEY = ""
.\venv\Scripts\python.exe evaluation\evaluate_rag.py --mode all --seed 42
```

Exports JSON + CSV artifacts into `backend/evaluation/results/` and a static HTML dashboard at `backend/evaluation/results/phase7_dashboard.html`.
