"""
Local ONNX NLI Claim-Level Citation Verification Service (Phase 5).

Uses `cross-encoder/nli-deberta-v3-xsmall` (Apache-2.0, official Sentence-Transformers
repo, `onnx/model_quint8_avx2.onnx`, ~83.3 MiB, max_position_embeddings=512).

Verified `config.json` label mapping (read dynamically at load time, never assumed):
  0: contradiction
  1: entailment
  2: neutral

Important disclaimers:
- Softmax NLI probabilities are heuristic entailment scores, NOT guaranteed factual
  accuracy percentages.
- `neutral` is NOT equated with `false`.
- Model unavailability or timeout returns `verification_unavailable`, NEVER
  `unsupported` or `contradicted`.
- Identical (premise, hypothesis) pairs are cached within each verification call.
"""

import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
import onnxruntime as ort
import tokenizers
from huggingface_hub import hf_hub_download

from app.core.config import (
    CITATION_VERIFICATION_ENABLED,
    HF_PINNED_REVISIONS,
    MAX_VERIFICATION_CLAIMS,
    NLI_BATCH_SIZE,
    NLI_CONTRADICTION_THRESHOLD,
    NLI_ENTAILMENT_THRESHOLD,
    NLI_MAX_SEQ_LENGTH,
    NLI_MODEL,
    NLI_ONNX_FILE,
    NLI_TIMEOUT,
)
from app.services.claim_extraction_service import extract_claims

logger = logging.getLogger(__name__)

MODEL_HARD_MAX_SEQ_LENGTH = 512
PAIR_SPECIAL_TOKENS = 3  # [CLS] premise [SEP] hypothesis [SEP]

_init_lock = threading.Lock()
_cached_verifier: Optional["OnnxNliVerifier"] = None
_cached_key: Optional[Tuple[str, str]] = None


def _resolve_hf_file(repo_id: str, filename: str) -> str:
    revision = HF_PINNED_REVISIONS.get(repo_id)
    try:
        return hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            local_files_only=True,
        )
    except Exception:
        disable_dl = os.getenv("STUDYCRAFT_DISABLE_MODEL_DOWNLOAD", "").strip().lower() in ("1", "true", "yes")
        if disable_dl:
            raise RuntimeError(f"NLI model file '{repo_id}/{filename}' is not cached locally.")
        return hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class OnnxNliVerifier:
    """CPU ONNX Natural Language Inference verifier for (premise, hypothesis) pairs."""

    def __init__(
        self,
        model_name: str = NLI_MODEL,
        onnx_filename: str = NLI_ONNX_FILE,
        max_seq_length: int = NLI_MAX_SEQ_LENGTH,
    ):
        self.model_name = model_name
        self.onnx_filename = onnx_filename or "onnx/model_quint8_avx2.onnx"
        self.max_seq_length = max(32, min(int(max_seq_length), MODEL_HARD_MAX_SEQ_LENGTH))

        t0 = time.perf_counter()
        cfg_path = _resolve_hf_file(model_name, "config.json")
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)

        # Read label mapping dynamically from official config.json
        raw_id2label = cfg.get("id2label") or {}
        self.id2label: Dict[int, str] = {
            int(k): str(v).strip().lower() for k, v in raw_id2label.items()
        }
        if not self.id2label:
            raise ValueError(f"NLI model '{model_name}' config.json is missing id2label mapping.")
        for needed in ("entailment", "contradiction", "neutral"):
            if needed not in self.id2label.values():
                raise ValueError(f"NLI model '{model_name}' id2label missing '{needed}': {self.id2label}")

        tok_path = _resolve_hf_file(model_name, "tokenizer.json")
        tok = tokenizers.Tokenizer.from_file(tok_path)
        if hasattr(tok, "no_truncation"):
            tok.no_truncation()
        else:
            tok.truncation = None
            tok = tok.compile()
        self._tokenizer = tok

        model_path = _resolve_hf_file(model_name, self.onnx_filename)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 4
        self._session = ort.InferenceSession(model_path, sess_options=opts)
        self._input_names = {i.name for i in self._session.get_inputs()}

        self._cls_id = self._tokenizer.token_to_id("[CLS]")
        self._sep_id = self._tokenizer.token_to_id("[SEP]")
        self._pad_id = self._tokenizer.token_to_id("[PAD]")
        if self._cls_id is None or self._sep_id is None:
            raise ValueError(f"Tokenizer for '{model_name}' missing [CLS]/[SEP] tokens.")
        if self._pad_id is None:
            self._pad_id = 0

        self.load_duration_ms = round((time.perf_counter() - t0) * 1000, 2)

    def encode_pair(
        self,
        premise: str,
        hypothesis: str,
        max_seq_length: Optional[int] = None,
    ) -> Tuple[List[int], List[int], bool]:
        """
        Deterministically encode: [CLS] premise_tokens [SEP] hypothesis_tokens [SEP].
        Truncates premise tail first (preserving hypothesis up to budget/3) when oversized.
        """
        limit = max(
            32,
            min(
                int(max_seq_length if max_seq_length is not None else self.max_seq_length),
                MODEL_HARD_MAX_SEQ_LENGTH,
            ),
        )
        content_budget = max(2, limit - PAIR_SPECIAL_TOKENS)

        p_ids = self._tokenizer.encode(premise or "", add_special_tokens=False).ids
        h_ids = self._tokenizer.encode(hypothesis or "", add_special_tokens=False).ids

        truncated = False
        if len(p_ids) + len(h_ids) > content_budget:
            truncated = True
            max_h = max(16, content_budget // 3)
            if len(h_ids) > max_h and len(p_ids) > (content_budget - max_h):
                h_ids = h_ids[:max_h]
                p_ids = p_ids[: content_budget - len(h_ids)]
            elif len(h_ids) > content_budget - 1:
                h_ids = h_ids[: max(1, content_budget // 2)]
                p_ids = p_ids[: content_budget - len(h_ids)]
            else:
                p_ids = p_ids[: content_budget - len(h_ids)]

        input_ids = [self._cls_id, *p_ids, self._sep_id, *h_ids, self._sep_id]
        attention_mask = [1] * len(input_ids)
        return input_ids, attention_mask, truncated

    def predict_pairs(
        self,
        pairs: List[Tuple[str, str]],
        batch_size: int = NLI_BATCH_SIZE,
        max_seq_length: Optional[int] = None,
        timeout_seconds: float = NLI_TIMEOUT,
    ) -> List[Dict[str, Any]]:
        """
        Batch-score (premise, hypothesis) pairs. Returns per-pair dict with:
          label, probs ({entailment, neutral, contradiction}), truncated.
        """
        if not pairs:
            return []

        bs = max(1, int(batch_size))
        deadline = time.perf_counter() + max(0.05, float(timeout_seconds))
        results: List[Dict[str, Any]] = []

        for start in range(0, len(pairs), bs):
            if time.perf_counter() > deadline:
                raise TimeoutError(f"NLI verification exceeded timeout of {timeout_seconds:.1f}s.")
            batch = pairs[start : start + bs]
            encoded = [self.encode_pair(p, h, max_seq_length=max_seq_length) for p, h in batch]
            max_len = max(len(ids) for ids, _, _ in encoded)
            bsz = len(encoded)

            input_ids = np.full((bsz, max_len), self._pad_id, dtype=np.int64)
            attention_mask = np.zeros((bsz, max_len), dtype=np.int64)
            trunc_flags = []
            for row, (ids, mask, trunc) in enumerate(encoded):
                n = len(ids)
                input_ids[row, :n] = ids
                attention_mask[row, :n] = mask
                trunc_flags.append(trunc)

            feed = {"input_ids": input_ids, "attention_mask": attention_mask}
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = np.zeros((bsz, max_len), dtype=np.int64)

            outputs = self._session.run(None, feed)
            logits = np.asarray(outputs[0], dtype=np.float32)
            probs_batch = _softmax(logits)

            if time.perf_counter() > deadline:
                raise TimeoutError(f"NLI verification exceeded timeout of {timeout_seconds:.1f}s.")

            for row_idx in range(bsz):
                prob_vec = probs_batch[row_idx]
                prob_map = {
                    self.id2label[lbl_i]: round(float(prob_vec[lbl_i]), 4)
                    for lbl_i in range(len(prob_vec))
                    if lbl_i in self.id2label
                }
                pred_idx = int(np.argmax(prob_vec))
                results.append({
                    "label": self.id2label.get(pred_idx, "neutral"),
                    "probs": prob_map,
                    "truncated": trunc_flags[row_idx],
                })
        return results


def get_nli_verifier(
    model_name: str = NLI_MODEL,
    onnx_filename: str = NLI_ONNX_FILE,
    max_seq_length: int = NLI_MAX_SEQ_LENGTH,
) -> OnnxNliVerifier:
    global _cached_verifier, _cached_key
    key = (model_name, onnx_filename or "onnx/model_quint8_avx2.onnx")
    with _init_lock:
        if _cached_verifier is None or _cached_key != key:
            _cached_verifier = OnnxNliVerifier(
                model_name=model_name,
                onnx_filename=key[1],
                max_seq_length=max_seq_length,
            )
            _cached_key = key
        return _cached_verifier


def _map_nli_probs_to_status(
    probs: Dict[str, float],
    entail_threshold: float,
    contra_threshold: float,
) -> str:
    p_ent = float(probs.get("entailment", 0.0))
    p_con = float(probs.get("contradiction", 0.0))
    if p_con >= contra_threshold and p_con > p_ent:
        return "contradicted"
    if p_ent >= entail_threshold and p_ent >= p_con:
        return "supported"
    return "uncertain"


def _aggregate_multi_source_status(
    per_source_results: List[Dict[str, Any]],
    joint_result: Optional[Dict[str, Any]],
    entail_threshold: float,
    contra_threshold: float,
) -> Tuple[str, bool]:
    """
    Combine independent per-citation evaluations and optional joint premise check.
    Exposes conflicts explicitly (`contradicted` with conflict_detected=True) rather
    than silently picking one source.
    """
    statuses = [
        _map_nli_probs_to_status(r["probs"], entail_threshold, contra_threshold)
        for r in per_source_results
    ]
    has_ent = "supported" in statuses
    has_con = "contradicted" in statuses

    if has_ent and has_con:
        return "contradicted", True  # explicit conflicting textbook evidence
    if has_con:
        return "contradicted", False
    if has_ent:
        return "supported", False

    # Check joint premise when individual chunks alone were neutral/uncertain
    if joint_result is not None:
        j_stat = _map_nli_probs_to_status(
            joint_result["probs"], entail_threshold, contra_threshold
        )
        if j_stat == "supported":
            return "partially_supported", False
        if j_stat == "contradicted":
            return "contradicted", False

    # Neutral != false -> report unsupported (lacks sufficient entailment in cited sources)
    max_ent = max((float(r["probs"].get("entailment", 0.0)) for r in per_source_results), default=0.0)
    if max_ent >= max(0.25, entail_threshold * 0.5):
        return "partially_supported", False
    return "unsupported", False


def _student_label_for_status(status: str) -> str:
    if status == "supported":
        return "Supported by retrieved evidence"
    if status == "partially_supported":
        return "Partially supported"
    if status == "contradicted":
        return "Conflicting evidence"
    if status == "missing_citation":
        return "Citation missing"
    if status in ("invalid_citation", "unsupported", "uncertain"):
        return "Needs verification"
    if status == "verification_unavailable":
        return "Verification unavailable"
    return "Not applicable"


def _compute_verification_summary(
    verified_claims: List[Dict[str, Any]],
    extraction_info: Dict[str, Any],
    skipped_limit_count: int = 0,
) -> Dict[str, Any]:
    factual = [c for c in verified_claims if c.get("verifiable")]
    total_factual = len(factual)
    with_cit = sum(1 for c in factual if c.get("cited_source_ids"))
    without_cit = total_factual - with_cit

    valid_cits = 0
    invalid_cits = 0
    status_counts: Dict[str, int] = {
        "supported": 0,
        "partially_supported": 0,
        "unsupported": 0,
        "contradicted": 0,
        "uncertain": 0,
        "missing_citation": 0,
        "invalid_citation": 0,
        "not_applicable": 0,
        "verification_unavailable": 0,
    }
    for c in verified_claims:
        st = c.get("verification_status", "not_applicable")
        status_counts[st] = status_counts.get(st, 0) + 1
        if c.get("verifiable"):
            valid_cits += len(c.get("valid_source_ids") or [])
            invalid_cits += len(c.get("invalid_source_ids") or [])

    total_cits = valid_cits + invalid_cits
    evaluated = (
        status_counts["supported"]
        + status_counts["partially_supported"]
        + status_counts["unsupported"]
        + status_counts["contradicted"]
        + status_counts["uncertain"]
    )

    def _safe_ratio(num: int, den: int) -> Optional[float]:
        return round(num / den, 4) if den > 0 else None

    return {
        "total_extracted_claims": extraction_info["total_extracted_claims"],
        "verifiable_factual_claims": total_factual,
        "unparseable_claims": extraction_info["unparseable_count"],
        "extraction_coverage_pct": extraction_info["extraction_coverage_pct"],
        "claims_with_citations": with_cit,
        "claims_without_citations": without_cit,
        "valid_citation_ids_count": valid_cits,
        "invalid_citation_ids_count": invalid_cits,
        "supported_claims": status_counts["supported"],
        "partially_supported_claims": status_counts["partially_supported"],
        "unsupported_claims": status_counts["unsupported"],
        "contradicted_claims": status_counts["contradicted"],
        "uncertain_claims": status_counts["uncertain"],
        "missing_citation_claims": status_counts["missing_citation"],
        "invalid_citation_claims": status_counts["invalid_citation"],
        "unverifiable_claims": status_counts["not_applicable"],
        "unavailable_claims": status_counts["verification_unavailable"],
        "skipped_due_to_limit": skipped_limit_count,
        # Clearly defined ratios (None when denominator is 0)
        "citation_validity": _safe_ratio(valid_cits, total_cits),
        "citation_completeness": _safe_ratio(with_cit, total_factual),
        "citation_precision": _safe_ratio(
            status_counts["supported"] + status_counts["partially_supported"],
            evaluated,
        ),
        "claim_support_rate": _safe_ratio(status_counts["supported"], evaluated),
        "contradiction_rate": _safe_ratio(status_counts["contradicted"], evaluated),
        "verification_coverage": _safe_ratio(evaluated, total_factual),
        "disclaimer": (
            "Estimated NLI-based entailment metrics over retrieved context; "
            "not guaranteed factual accuracy."
        ),
    }


def verify_generated_answer(
    markdown_text: str,
    context_chunks: List[Dict[str, Any]],
    enabled: Optional[bool] = None,
    entailment_threshold: Optional[float] = None,
    contradiction_threshold: Optional[float] = None,
    max_claims: Optional[int] = None,
    batch_size: int = NLI_BATCH_SIZE,
    timeout_seconds: float = NLI_TIMEOUT,
) -> Dict[str, Any]:
    """
    Run full claim-level grounding & citation verification over a generated answer
    strictly against the budgeted context chunks supplied to Gemini.
    Never modifies or deletes the original generated answer.
    """
    eff_enabled = CITATION_VERIFICATION_ENABLED if enabled is None else bool(enabled)
    eff_ent = float(NLI_ENTAILMENT_THRESHOLD if entailment_threshold is None else entailment_threshold)
    eff_con = float(NLI_CONTRADICTION_THRESHOLD if contradiction_threshold is None else contradiction_threshold)
    eff_max = max(1, int(MAX_VERIFICATION_CLAIMS if max_claims is None else max_claims))

    chunk_map: Dict[str, Dict[str, Any]] = {}
    for c in context_chunks or []:
        cid = str(c.get("chunk_id") or "")
        if cid:
            chunk_map[cid.lower()] = c
    allowed_ids: Set[str] = {str(c.get("chunk_id")) for c in (context_chunks or []) if c.get("chunk_id")}

    extraction = extract_claims(markdown_text, known_source_ids=allowed_ids)
    raw_claims = extraction["claims"]

    if not eff_enabled:
        return {
            "verification_requested": False,
            "verification_applied": False,
            "verification_status": "disabled",
            "verification_reason": None,
            "nli_model": None,
            "verification_duration_ms": 0.0,
            "truncated_pairs_count": 0,
            "claims": [],
            "summary": _compute_verification_summary([], extraction, skipped_limit_count=0),
        }

    t0 = time.perf_counter()
    verified: List[Dict[str, Any]] = []
    skipped_limit = 0
    truncated_pairs = 0
    model_unavailable_reason: Optional[str] = None
    pairs_to_score: List[Tuple[str, str]] = []
    pair_cache: Dict[Tuple[str, str], int] = {}
    # Record which (pair_index) entries feed each claim
    claim_pair_refs: Dict[int, Tuple[List[int], Optional[int]]] = {}

    factual_seen = 0
    for c in raw_claims:
        item = dict(c)
        item["valid_source_ids"] = []
        item["invalid_source_ids"] = []
        item["conflict_detected"] = False
        item["truncated"] = False
        item["nli_scores"] = None
        item["verification_status"] = "not_applicable"
        item["student_label"] = _student_label_for_status("not_applicable")

        if not c["verifiable"]:
            verified.append(item)
            continue

        factual_seen += 1
        if factual_seen > eff_max:
            skipped_limit += 1
            item["verification_status"] = "uncertain"
            item["student_label"] = _student_label_for_status("uncertain")
            item["verification_note"] = f"Skipped (exceeded max verification claim limit of {eff_max})."
            verified.append(item)
            continue

        cited = c.get("cited_source_ids") or []
        valid_ids = [sid for sid in cited if sid.lower() in chunk_map]
        invalid_ids = [sid for sid in cited if sid.lower() not in chunk_map]
        item["valid_source_ids"] = valid_ids
        item["invalid_source_ids"] = invalid_ids

        if not cited:
            item["verification_status"] = "missing_citation"
            item["student_label"] = _student_label_for_status("missing_citation")
            verified.append(item)
            continue
        if not valid_ids:
            item["verification_status"] = "invalid_citation"
            item["student_label"] = _student_label_for_status("invalid_citation")
            verified.append(item)
            continue

        hyp = c.get("hypothesis_text") or c.get("text") or ""
        indiv_indices: List[int] = []
        for sid in valid_ids:
            prem = str(chunk_map[sid.lower()].get("text") or "").strip()
            key = (prem, hyp)
            if key not in pair_cache:
                pair_cache[key] = len(pairs_to_score)
                pairs_to_score.append(key)
            indiv_indices.append(pair_cache[key])

        joint_idx: Optional[int] = None
        if len(valid_ids) > 1:
            joint_prem = " ".join(str(chunk_map[sid.lower()].get("text") or "").strip() for sid in valid_ids)
            j_key = (joint_prem, hyp)
            if j_key not in pair_cache:
                pair_cache[j_key] = len(pairs_to_score)
                pairs_to_score.append(j_key)
            joint_idx = pair_cache[j_key]

        claim_idx = len(verified)
        claim_pair_refs[claim_idx] = (indiv_indices, joint_idx)
        verified.append(item)

    if pairs_to_score:
        try:
            verifier = get_nli_verifier()
            preds = verifier.predict_pairs(
                pairs_to_score,
                batch_size=batch_size,
                timeout_seconds=timeout_seconds,
            )
            for claim_idx, (indiv_indices, joint_idx) in claim_pair_refs.items():
                indiv_preds = [preds[pi] for pi in indiv_indices]
                joint_pred = preds[joint_idx] if joint_idx is not None else None
                any_trunc = any(p["truncated"] for p in indiv_preds) or bool(joint_pred and joint_pred["truncated"])
                if any_trunc:
                    truncated_pairs += 1
                st, conflict = _aggregate_multi_source_status(
                    indiv_preds, joint_pred, entail_threshold=eff_ent, contra_threshold=eff_con
                )
                target = verified[claim_idx]
                target["verification_status"] = st
                target["student_label"] = _student_label_for_status(st)
                target["conflict_detected"] = conflict
                target["truncated"] = any_trunc
                # Expose top entailment & contradiction scores cleanly for expandable diagnostics
                best_pred = max(indiv_preds, key=lambda p: p["probs"].get("entailment", 0.0))
                target["nli_scores"] = best_pred["probs"]
            model_used = verifier.model_name
            applied = True
            overall_status = "completed_partial" if skipped_limit > 0 else "completed"
        except TimeoutError:
            model_used = NLI_MODEL
            applied = False
            overall_status = "timeout"
            model_unavailable_reason = f"Citation verification timed out after {timeout_seconds:.1f}s."
            for claim_idx in claim_pair_refs:
                verified[claim_idx]["verification_status"] = "verification_unavailable"
                verified[claim_idx]["student_label"] = _student_label_for_status("verification_unavailable")
        except Exception:
            logger.exception("Local NLI citation verification failed")
            model_used = NLI_MODEL
            applied = False
            overall_status = "unavailable"
            model_unavailable_reason = "Local NLI verification model was unavailable or failed."
            for claim_idx in claim_pair_refs:
                verified[claim_idx]["verification_status"] = "verification_unavailable"
                verified[claim_idx]["student_label"] = _student_label_for_status("verification_unavailable")
    else:
        model_used = NLI_MODEL
        applied = True
        overall_status = "completed_no_verifiable_citations"

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    summary = _compute_verification_summary(verified, extraction, skipped_limit_count=skipped_limit)
    return {
        "verification_requested": True,
        "verification_applied": applied,
        "verification_status": overall_status,
        "verification_reason": model_unavailable_reason,
        "nli_model": model_used,
        "verification_duration_ms": elapsed_ms,
        "truncated_pairs_count": truncated_pairs,
        "claims": verified,
        "summary": summary,
    }
