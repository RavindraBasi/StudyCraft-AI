"""
Local ONNX Cross-Encoder Reranking Service (Phase 3B).

Uses `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0, official Sentence-Transformers
ONNX export, `onnx/model.onnx`, ~91 MB, max_position_embeddings=512, outputs raw
relevance logits of shape [batch_size, 1]).

Important notes:
- Raw cross-encoder logits are unbounded real numbers and are NOT calibrated
  probabilities of answer correctness.
- Truncation is explicit and deterministic (preserving the original passage text
  and marking `reranker_truncated=True` when query + passage exceed sequence budget).
- Model loading is lazy and prefers local cached files (`local_files_only=True`).
- On any failure or timeout, reranking fails cleanly so callers can fall back to the
  pre-rerank retrieval ordering without misreporting insufficient textbook evidence.
"""

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
import onnxruntime as ort
import tokenizers
from huggingface_hub import hf_hub_download

from app.core.config import (
    HF_PINNED_REVISIONS,
    RERANKER_BATCH_SIZE,
    RERANKER_MAX_SEQ_LENGTH,
    RERANKER_MODEL,
    RERANKER_ONNX_FILE,
    RERANKER_TIMEOUT,
)

logger = logging.getLogger(__name__)

# Verified empirically on cross-encoder/ms-marco-MiniLM-L6-v2
MODEL_HARD_MAX_SEQ_LENGTH = 512
PAIR_SPECIAL_TOKENS = 3  # [CLS] query [SEP] passage [SEP]

_init_lock = threading.Lock()
_cached_reranker: Optional["OnnxCrossEncoderReranker"] = None
_cached_key: Optional[Tuple[str, str]] = None


def _resolve_hf_file(repo_id: str, filename: str, local_only_fallback: bool = True) -> str:
    """Resolve pinned model file from local Hugging Face cache first, then download if allowed."""
    revision = HF_PINNED_REVISIONS.get(repo_id)
    try:
        return hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            local_files_only=True,
        )
    except Exception:
        if not local_only_fallback:
            raise
        disable_dl = os.getenv("STUDYCRAFT_DISABLE_MODEL_DOWNLOAD", "").strip().lower() in ("1", "true", "yes")
        if disable_dl:
            raise RuntimeError(f"Reranker model file '{repo_id}/{filename}' is not cached locally.")
        return hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)


def _load_no_trunc_tokenizer(repo_id: str) -> tokenizers.Tokenizer:
    """Load tokenizer with truncation disabled so pair budgets are managed explicitly."""
    tok_path = _resolve_hf_file(repo_id=repo_id, filename="tokenizer.json")
    tok = tokenizers.Tokenizer.from_file(tok_path)
    if hasattr(tok, "no_truncation"):
        tok.no_truncation()
        return tok
    tok.truncation = None
    return tok.compile()


class OnnxCrossEncoderReranker:
    """Lightweight CPU ONNX cross-encoder reranker producing raw relevance logits."""

    def __init__(
        self,
        model_name: str = RERANKER_MODEL,
        max_seq_length: int = RERANKER_MAX_SEQ_LENGTH,
        onnx_filename: str = RERANKER_ONNX_FILE,
    ):
        self.model_name = model_name
        self.onnx_filename = onnx_filename or "onnx/model.onnx"
        self.max_seq_length = max(32, min(int(max_seq_length), MODEL_HARD_MAX_SEQ_LENGTH))

        t0 = time.perf_counter()
        self._tokenizer = _load_no_trunc_tokenizer(model_name)
        model_path = _resolve_hf_file(repo_id=model_name, filename=self.onnx_filename)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 4
        self._session = ort.InferenceSession(model_path, sess_options=opts)

        self._cls_id = self._tokenizer.token_to_id("[CLS]")
        self._sep_id = self._tokenizer.token_to_id("[SEP]")
        self._pad_id = self._tokenizer.token_to_id("[PAD]")
        if self._cls_id is None or self._sep_id is None:
            raise ValueError(f"Tokenizer for '{model_name}' is missing required [CLS]/[SEP] tokens.")
        if self._pad_id is None:
            self._pad_id = 0

        self._input_names = {i.name for i in self._session.get_inputs()}
        self.load_duration_ms = round((time.perf_counter() - t0) * 1000, 2)

    def encode_pair(
        self,
        query: str,
        passage: str,
        max_seq_length: Optional[int] = None,
    ) -> Tuple[List[int], List[int], List[int], bool]:
        """
        Deterministically encode (query, passage) as:
          [CLS] query_tokens [SEP] passage_tokens [SEP]
        with token_type_ids = 0 for query segment and 1 for passage segment.

        Truncation policy when total exceeds max_seq_length:
        1. Reserve PAIR_SPECIAL_TOKENS (3) for [CLS], [SEP], [SEP].
        2. Cap query tokens to at most max(16, content_budget // 3) only if needed
           to leave passage room; otherwise keep full query.
        3. Truncate passage tail to fit remaining content budget.
        Returns (input_ids, attention_mask, token_type_ids, was_truncated).
        """
        limit = max(
            32,
            min(
                int(max_seq_length if max_seq_length is not None else self.max_seq_length),
                MODEL_HARD_MAX_SEQ_LENGTH,
            ),
        )
        content_budget = max(2, limit - PAIR_SPECIAL_TOKENS)

        q_ids = self._tokenizer.encode(query or "", add_special_tokens=False).ids
        p_ids = self._tokenizer.encode(passage or "", add_special_tokens=False).ids

        truncated = False
        if len(q_ids) + len(p_ids) > content_budget:
            truncated = True
            max_q = max(16, content_budget // 3)
            if len(q_ids) > max_q and len(p_ids) > (content_budget - max_q):
                q_ids = q_ids[:max_q]
                p_ids = p_ids[: content_budget - len(q_ids)]
            elif len(q_ids) > content_budget - 1:
                q_ids = q_ids[: max(1, content_budget // 2)]
                p_ids = p_ids[: content_budget - len(q_ids)]
            else:
                p_ids = p_ids[: content_budget - len(q_ids)]

        input_ids = [self._cls_id, *q_ids, self._sep_id, *p_ids, self._sep_id]
        attention_mask = [1] * len(input_ids)
        token_type_ids = [0] * (len(q_ids) + 2) + [1] * (len(p_ids) + 1)
        return input_ids, attention_mask, token_type_ids, truncated

    def score_pairs(
        self,
        query: str,
        passages: List[str],
        batch_size: int = RERANKER_BATCH_SIZE,
        max_seq_length: Optional[int] = None,
        timeout_seconds: float = RERANKER_TIMEOUT,
    ) -> Tuple[List[float], List[bool]]:
        """
        Run batched ONNX inference on (query, passage) pairs.
        Returns (raw_logits, truncated_flags).
        Raises TimeoutError if wall-clock elapsed time exceeds timeout_seconds.
        """
        if not passages:
            return [], []

        bs = max(1, int(batch_size))
        deadline = time.perf_counter() + max(0.05, float(timeout_seconds))
        all_scores: List[float] = []
        all_truncated: List[bool] = []

        for start in range(0, len(passages), bs):
            if time.perf_counter() > deadline:
                raise TimeoutError(
                    f"Cross-encoder reranking exceeded timeout of {timeout_seconds:.1f}s."
                )

            batch_passages = passages[start : start + bs]
            encoded = [self.encode_pair(query, p, max_seq_length=max_seq_length) for p in batch_passages]
            max_len = max(len(ids) for ids, _, _, _ in encoded)

            bsz = len(encoded)
            input_ids = np.full((bsz, max_len), self._pad_id, dtype=np.int64)
            attention_mask = np.zeros((bsz, max_len), dtype=np.int64)
            token_type_ids = np.zeros((bsz, max_len), dtype=np.int64)

            for row, (ids, mask, ttypes, trunc) in enumerate(encoded):
                n = len(ids)
                input_ids[row, :n] = ids
                attention_mask[row, :n] = mask
                token_type_ids[row, :n] = ttypes
                all_truncated.append(trunc)

            feed = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = token_type_ids

            outputs = self._session.run(None, feed)
            logits = np.asarray(outputs[0], dtype=np.float32)
            if logits.ndim == 2 and logits.shape[1] >= 1:
                batch_scores = logits[:, 0].tolist()
            elif logits.ndim == 1:
                batch_scores = logits.tolist()
            else:
                raise ValueError(f"Unexpected cross-encoder output shape: {logits.shape}")

            if time.perf_counter() > deadline:
                raise TimeoutError(
                    f"Cross-encoder reranking exceeded timeout of {timeout_seconds:.1f}s."
                )

            all_scores.extend(float(s) for s in batch_scores)

        return all_scores, all_truncated


def get_reranker(
    model_name: str = RERANKER_MODEL,
    max_seq_length: int = RERANKER_MAX_SEQ_LENGTH,
    onnx_filename: str = RERANKER_ONNX_FILE,
) -> OnnxCrossEncoderReranker:
    """Thread-safe lazy singleton accessor for the local ONNX cross-encoder."""
    global _cached_reranker, _cached_key
    key = (model_name, onnx_filename or "onnx/model.onnx")
    with _init_lock:
        if _cached_reranker is None or _cached_key != key:
            _cached_reranker = OnnxCrossEncoderReranker(
                model_name=model_name,
                max_seq_length=max_seq_length,
                onnx_filename=key[1],
            )
            _cached_key = key
        return _cached_reranker


def _deduplicate_candidates(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    deduped: List[Dict[str, Any]] = []
    for c in candidates:
        cid = c.get("chunk_id")
        if cid and cid in seen:
            continue
        if cid:
            seen.add(cid)
        deduped.append(dict(c))
    return deduped


def _format_candidate_text(candidate: Dict[str, Any]) -> str:
    """Include optional chapter/section heading prefix when available without mutating text."""
    text = str(candidate.get("text") or "").strip()
    parts = [p for p in (candidate.get("chapter_title"), candidate.get("section_title")) if p]
    if parts:
        return f"{' — '.join(parts)}: {text}"
    return text


def rerank_candidates(
    query: str,
    candidates: List[Dict[str, Any]],
    model_name: str = RERANKER_MODEL,
    batch_size: int = RERANKER_BATCH_SIZE,
    max_seq_length: int = RERANKER_MAX_SEQ_LENGTH,
    timeout_seconds: float = RERANKER_TIMEOUT,
) -> Dict[str, Any]:
    """
    Rerank retrieved candidate chunks using the local ONNX cross-encoder.

    Always returns a dictionary containing:
    - `results`: reranked (or safely preserved fallback) candidate list
    - `reranking_applied`: bool
    - `reranking_degraded`: bool
    - `reranking_reason`: Optional[str] (safe user-facing message on degradation)
    - `reranker_model`: str
    - `reranking_duration_ms`: float
    - `truncated_count`: int
    """
    deduped = _deduplicate_candidates(candidates)
    for pre_rank, item in enumerate(deduped, start=1):
        item["pre_rerank_rank"] = pre_rank

    if not deduped:
        return {
            "results": [],
            "reranking_applied": False,
            "reranking_degraded": False,
            "reranking_reason": None,
            "reranker_model": model_name,
            "reranking_duration_ms": 0.0,
            "truncated_count": 0,
        }

    if not query or not query.strip():
        return {
            "results": deduped,
            "reranking_applied": False,
            "reranking_degraded": False,
            "reranking_reason": None,
            "reranker_model": model_name,
            "reranking_duration_ms": 0.0,
            "truncated_count": 0,
        }

    t0 = time.perf_counter()
    try:
        valid_indices: List[int] = []
        unique_passages: List[str] = []
        text_to_unique_idx: Dict[str, int] = {}
        index_to_unique_idx: Dict[int, int] = {}
        for idx, item in enumerate(deduped):
            txt = _format_candidate_text(item)
            if txt:
                valid_indices.append(idx)
                if txt not in text_to_unique_idx:
                    text_to_unique_idx[txt] = len(unique_passages)
                    unique_passages.append(txt)
                index_to_unique_idx[idx] = text_to_unique_idx[txt]

        if not valid_indices:
            return {
                "results": deduped,
                "reranking_applied": False,
                "reranking_degraded": True,
                "reranking_reason": "Candidates contained no valid text to rerank; preserved original order.",
                "reranker_model": model_name,
                "reranking_duration_ms": 0.0,
                "truncated_count": 0,
            }

        reranker = get_reranker(model_name=model_name, max_seq_length=max_seq_length)
        u_scores, u_truncated = reranker.score_pairs(
            query=query.strip(),
            passages=unique_passages,
            batch_size=batch_size,
            max_seq_length=max_seq_length,
            timeout_seconds=timeout_seconds,
        )

        # Assign scores back to all candidates (avoiding duplicate identical pair inference)
        scored_items: List[Dict[str, Any]] = []
        unscored_items: List[Dict[str, Any]] = []
        score_map = {
            idx: (u_scores[u_idx], u_truncated[u_idx])
            for idx, u_idx in index_to_unique_idx.items()
        }
        trunc_count = 0
        for idx, item in enumerate(deduped):
            if idx in score_map:
                score_val, is_trunc = score_map[idx]
                item["reranker_score"] = round(float(score_val), 6)
                item["reranker_truncated"] = bool(is_trunc)
                if is_trunc:
                    trunc_count += 1
                scored_items.append(item)
            else:
                item["reranker_score"] = None
                item["reranker_truncated"] = False
                item["reranker_rank"] = None
                unscored_items.append(item)

        # Deterministic tie-breaking: (-reranker_score, pre_rerank_rank, chunk_id)
        scored_items.sort(
            key=lambda x: (
                -float(x["reranker_score"]),
                int(x.get("pre_rerank_rank", 10**9)),
                str(x.get("chunk_id", "")),
            )
        )
        for rank, item in enumerate(scored_items, start=1):
            item["reranker_rank"] = rank

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "results": scored_items + unscored_items,
            "reranking_applied": True,
            "reranking_degraded": False,
            "reranking_reason": None,
            "reranker_model": reranker.model_name,
            "reranking_duration_ms": elapsed_ms,
            "truncated_count": trunc_count,
        }
    except TimeoutError:
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.warning("Cross-encoder reranking timed out after %.2f ms", elapsed_ms)
        return {
            "results": deduped,
            "reranking_applied": False,
            "reranking_degraded": True,
            "reranking_reason": "Reranking timed out; fell back to original retrieval ranking.",
            "reranker_model": model_name,
            "reranking_duration_ms": elapsed_ms,
            "truncated_count": 0,
        }
    except Exception:
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.exception("Cross-encoder reranking failed; preserving original order")
        return {
            "results": deduped,
            "reranking_applied": False,
            "reranking_degraded": True,
            "reranking_reason": "Reranker model was unavailable or failed; fell back to original retrieval ranking.",
            "reranker_model": model_name,
            "reranking_duration_ms": elapsed_ms,
            "truncated_count": 0,
        }
