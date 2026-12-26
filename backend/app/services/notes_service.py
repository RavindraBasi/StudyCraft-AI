import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from google import genai
from google.genai import types

from app.core.config import (
    DEFAULT_ANSWER_MODE,
    GEMINI_API_KEY,
    GEMINI_FALLBACK_MODELS,
    GEMINI_MAX_OUTPUT_TOKENS,
    GEMINI_MAX_RETRIES,
    GEMINI_MODEL,
    GEMINI_TEMPERATURE,
    GEMINI_TIMEOUT_SECONDS,
)
from app.services.prompt_service import (
    PROMPT_VERSION,
    build_generation_prompt,
    humanize_citation_ids,
    validate_answer_mode,
    validate_generated_output,
)
from app.services.vector_service import search_similar_chunks

logger = logging.getLogger(__name__)


class GeminiServiceError(Exception):
    """Custom exception for Gemini API invocation errors with HTTP status hint."""

    def __init__(self, message: str, status_code: int = 500):
        super().__init__(message)
        self.status_code = status_code

SYSTEM_INSTRUCTION = """You are an expert Academic Tutor and Exam Preparation AI.
Your goal is to generate clear, high-yield, exam-oriented study notes for students strictly based on their supplied textbook material.

GUIDELINES & CONSTRAINTS:
1. Grounding: Primarily use the supplied textbook context to construct the notes. Preserve all technical terminology, definitions, formulas, and notations verbatim from the textbook.
2. Anti-Hallucination: Do NOT invent textbook-specific facts, theorems, or citations that are not supported by the context.
3. Information Gaps: If the supplied textbook chunks do not contain enough details for a specific section (e.g. detailed mathematical derivation or specific numerical example), clearly state: "[Not explicitly covered in the provided textbook excerpt]".
4. Exam Optimization: Format the notes with crystal-clear hierarchy, bullet points, bold key terms, and high-impact takeaways that maximize retention for university/board examinations.

You must structure the generated notes into the following 8 standardized sections:
## 1. Definition
Crisp, formal academic definition of the topic.

## 2. Explanation
Clear, step-by-step breakdown of what it is and why it matters.

## 3. Important Concepts
Key sub-topics, principles, laws, or component elements.

## 4. Working / Process
Step-by-step operational flow or methodology (where applicable).

## 5. Example
Concrete illustrative example from the textbook (or standard pedagogical example if marked as general).

## 6. Important Exam Points
High-yield exam tips, common student mistakes, key distinctions, and formulas.

## 7. Short Revision Summary
A 2-3 sentence rapid recap for last-minute exam revision.

## 8. Source Pages
Explicit list of textbook page numbers where the information originated.
"""

def parse_markdown_sections(md_text: str) -> Dict[str, str]:
    """
    Parses the generated markdown into distinct named sections for modular UI rendering.
    """
    sections = {
        "definition": "",
        "explanation": "",
        "important_concepts": "",
        "working_process": "",
        "example": "",
        "exam_points": "",
        "quick_revision": "",
        "sources": ""
    }

    if not md_text:
        return sections

    patterns = [
        ("definition", r'(?:^##(?!#)\s*(?:1[\.\s]*)?Definition|\*\*1[\.\s]*Definition\*\*)(.*?)(?=(?:^##(?!#)|\*\*2[\.\s]*Explanation\*\*|\*\*3[\.\s]*Important Concepts\*\*|\*\*4[\.\s]*Working|\*\*5[\.\s]*Example\*\*|\*\*6[\.\s]*Important Exam Points\*\*|\*\*7[\.\s]*(?:Short Revision|Quick Revision)|\*\*8[\.\s]*Source Pages\*\*|\Z))'),
        ("explanation", r'(?:^##(?!#)\s*(?:2[\.\s]*)?Explanation|\*\*2[\.\s]*Explanation\*\*)(.*?)(?=(?:^##(?!#)|\*\*3[\.\s]*Important Concepts\*\*|\*\*4[\.\s]*Working|\*\*5[\.\s]*Example\*\*|\*\*6[\.\s]*Important Exam Points\*\*|\*\*7[\.\s]*(?:Short Revision|Quick Revision)|\*\*8[\.\s]*Source Pages\*\*|\Z))'),
        ("important_concepts", r'(?:^##(?!#)\s*(?:3[\.\s]*)?Important Concepts|\*\*3[\.\s]*Important Concepts\*\*)(.*?)(?=(?:^##(?!#)|\*\*4[\.\s]*Working|\*\*5[\.\s]*Example\*\*|\*\*6[\.\s]*Important Exam Points\*\*|\*\*7[\.\s]*(?:Short Revision|Quick Revision)|\*\*8[\.\s]*Source Pages\*\*|\Z))'),
        ("working_process", r'(?:^##(?!#)\s*(?:4[\.\s]*)?Working\s*(?:/|and|\s*)\s*Process|\*\*4[\.\s]*Working\s*(?:/|and|\s*)\s*Process\*\*)(.*?)(?=(?:^##(?!#)|\*\*5[\.\s]*Example\*\*|\*\*6[\.\s]*Important Exam Points\*\*|\*\*7[\.\s]*(?:Short Revision|Quick Revision)|\*\*8[\.\s]*Source Pages\*\*|\Z))'),
        ("example", r'(?:^##(?!#)\s*(?:5[\.\s]*)?Example|\*\*5[\.\s]*Example\*\*)(.*?)(?=(?:^##(?!#)|\*\*6[\.\s]*Important Exam Points\*\*|\*\*7[\.\s]*(?:Short Revision|Quick Revision)|\*\*8[\.\s]*Source Pages\*\*|\Z))'),
        ("exam_points", r'(?:^##(?!#)\s*(?:6[\.\s]*)?Important Exam Points|\*\*6[\.\s]*Important Exam Points\*\*)(.*?)(?=(?:^##(?!#)|\*\*7[\.\s]*(?:Short Revision|Quick Revision)|\*\*8[\.\s]*Source Pages\*\*|\Z))'),
        ("quick_revision", r'(?:^##(?!#)\s*(?:7[\.\s]*)?Short Revision Summary|\*\*7[\.\s]*Short Revision Summary\*\*|^##(?!#)\s*Quick Revision|\*\*Quick Revision\*\*)(.*?)(?=(?:^##(?!#)|\*\*8[\.\s]*Source Pages\*\*|\Z))'),
        ("sources", r'(?:^##(?!#)\s*(?:8[\.\s]*)?Source Pages|\*\*8[\.\s]*Source Pages\*\*)(.*?)(?=(?:^##(?!#)|\Z))'),
    ]

    for key, pattern in patterns:
        match = re.search(pattern, md_text, re.IGNORECASE | re.DOTALL | re.MULTILINE)
        if match:
            sections[key] = match.group(1).strip()

    return sections


def _classify_gemini_error(err: Exception) -> Tuple[str, str, int]:
    """
    Classifies Gemini exceptions into (category, user_message, http_status).
    Categories: 'auth', 'bad_request', 'quota', 'rate_limit', 'model_unavailable',
                'timeout', 'transient', 'unknown'.
    """
    err_str = str(err).lower()
    if any(k in err_str for k in ["api_key_invalid", "api key not valid", "invalid api key", "unauthenticated", "401", "permission_denied", "403"]):
        return (
            "auth",
            "Gemini API credentials are invalid or lack permission. Please verify GEMINI_API_KEY in backend/.env.",
            401,
        )
    if any(k in err_str for k in ["quota", "resource_exhausted", "billing"]):
        return (
            "quota",
            "Gemini API quota has been exhausted. Please check your API quota or retry later.",
            429,
        )
    if any(k in err_str for k in ["429", "rate limit", "too many requests"]):
        return (
            "rate_limit",
            "Gemini API rate limit reached. Please wait a moment and try again.",
            429,
        )
    if any(k in err_str for k in ["timeout", "timed out", "deadline_exceeded", "504"]):
        return (
            "timeout",
            "Gemini API request timed out. Please try again.",
            504,
        )
    if any(k in err_str for k in ["not found", "404", "is not supported", "model_not_found", "deprecated"]):
        return (
            "model_unavailable",
            "The configured Gemini model is unavailable. Please verify GEMINI_MODEL in backend/.env.",
            503,
        )
    if any(k in err_str for k in ["503", "unavailable", "overloaded", "502", "500", "internal", "temporarily", "connection"]):
        return (
            "transient",
            "Gemini API is temporarily unavailable. Please try again shortly.",
            503,
        )
    if any(k in err_str for k in ["400", "invalid_argument", "invalid argument"]):
        return (
            "bad_request",
            "Gemini rejected the generation request parameters.",
            400,
        )
    return (
        "unknown",
        "Failed to generate study notes with Gemini. Please check server logs for details.",
        502,
    )


def _extract_response_text(response: Any) -> str:
    """Safely extracts generated text from a google-genai response object."""
    if response is None:
        raise GeminiServiceError(
            "Gemini returned an empty response. Please try again.",
            status_code=502,
        )

    try:
        text = getattr(response, "text", None)
    except Exception as exc:
        logger.warning("Unexpected response format reading Gemini response.text: %s", type(exc).__name__)
        raise GeminiServiceError(
            "Gemini returned an unexpected response format. Please try again.",
            status_code=502,
        )

    if text is None:
        raise GeminiServiceError(
            "Gemini returned no text content for this topic. Please try rephrasing.",
            status_code=502,
        )
    if not isinstance(text, str):
        raise GeminiServiceError(
            "Gemini returned an unexpected response format. Please try again.",
            status_code=502,
        )
    cleaned = text.strip()
    if not cleaned:
        raise GeminiServiceError(
            "Gemini returned empty study notes. Please try again.",
            status_code=502,
        )
    return cleaned


def _build_gemini_client(api_key: str) -> genai.Client:
    """Create a Gemini client with configured request timeout when supported."""
    timeout_ms = GEMINI_TIMEOUT_SECONDS * 1000
    try:
        http_options = types.HttpOptions(timeout=timeout_ms)
        return genai.Client(api_key=api_key, http_options=http_options)
    except Exception:
        return genai.Client(api_key=api_key)


def _gather_textbook_images_for_notes(
    retrieved_chunks: List[Dict[str, Any]],
    source_pages: List[int],
    document_id: Optional[str],
    topic: str = "",
    answer_mode: str = "standard",
) -> List[Dict[str, Any]]:
    """
    Collect relevant textbook figures using combined RRF retrieval (Phase 6) with
    mode-aware attachment rules so unrelated images are never forced into answers.
    """
    from app.services.image_service import get_document_images_from_db
    from app.services.visual_retrieval_service import search_figures

    candidate_images: List[Dict[str, Any]] = []
    cited_pages_all: Set[int] = set(source_pages or [])

    if document_id:
        candidate_images = get_document_images_from_db(document_id)
    else:
        doc_ids = {c.get("document_id") for c in retrieved_chunks if c.get("document_id")}
        for d_id in sorted(doc_ids):
            candidate_images.extend(get_document_images_from_db(d_id))
        for c in retrieved_chunks:
            if c.get("page_number"):
                cited_pages_all.add(int(c["page_number"]))

    if not candidate_images:
        return []

    if topic.strip():
        visual_cue = bool(
            re.search(
                r"\b(picture|image|diagram|figure|fig|chart|graph|illustration|draw|sketch|architecture|model|layer|layers)\b",
                topic.lower(),
            )
        )
        max_figs = 2 if answer_mode == "exam_2" else (6 if visual_cue else 4)
        ranked = search_figures(
            query=topic.strip(),
            figures=candidate_images,
            top_k=max_figs,
            document_id=document_id,
            cited_pages=cited_pages_all,
            method="combined",
        )
        # Ensure figures sitting directly on cited textbook pages are surfaced even if
        # their caption wording differs slightly from the student's question.
        seen_ids = {str(f.get("id")) for f in ranked}
        page_exact = [f for f in candidate_images if int(f.get("page_number") or 0) in cited_pages_all]
        for pf in page_exact:
            if len(ranked) >= max_figs:
                break
            pfid = str(pf.get("id"))
            if pfid not in seen_ids:
                ranked.append(pf)
                seen_ids.add(pfid)
        if answer_mode == "exam_2":
            # Concise 2-mark answers only attach strongly relevant figures
            return [
                f for f in ranked
                if (f.get("semantic_similarity") or 0.0) >= 0.50
                or (f.get("keyword_score") or 0.0) >= 0.50
            ]
        return ranked

    # Legacy fallback when topic string is absent
    return [f for f in candidate_images if f.get("page_number") in cited_pages_all][:4]


def _extract_usage_metadata(response: Any) -> Optional[Dict[str, Optional[int]]]:
    """Extract provider-reported token usage from google-genai response when available."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None
    prompt_toks = getattr(usage, "prompt_token_count", None)
    output_toks = getattr(usage, "candidates_token_count", None)
    total_toks = getattr(usage, "total_token_count", None)
    if prompt_toks is None and output_toks is None and total_toks is None:
        return None
    return {
        "input_tokens": int(prompt_toks) if prompt_toks is not None else None,
        "output_tokens": int(output_toks) if output_toks is not None else None,
        "total_tokens": int(total_toks) if total_toks is not None else None,
        "source": "provider_reported",
    }


def _detect_partial_evidence(
    topic: str,
    answer_mode: str,
    chunks: List[Dict[str, Any]],
) -> Tuple[bool, Optional[str]]:
    """
    Lightweight check for comparison/dual-concept queries where one decomposed concept
    is absent from all retrieved textbook excerpts.
    """
    if not chunks:
        return False, None
    from app.services.query_processing_service import decompose_multi_concept_query

    dec = decompose_multi_concept_query(topic)
    if not dec.get("decomposition_applied") and answer_mode != "comparison":
        return False, None
    subqueries = dec.get("subqueries") or []
    if len(subqueries) < 2:
        return False, None

    corpus_lower = " ".join(
        f"{c.get('chapter_title', '')} {c.get('section_title', '')} {c.get('text', '')}"
        for c in chunks
    ).lower()
    missing = []
    for sq in subqueries:
        terms = [t for t in re.findall(r"[a-z0-9_]+", sq.lower()) if len(t) >= 2]
        if terms and not any(t in corpus_lower for t in terms):
            missing.append(sq)
    if missing:
        return (
            True,
            f"Retrieved excerpts may lack direct coverage for: {', '.join(missing)}. "
            "Only supported portions will be presented.",
        )
    return False, None


def generate_exam_notes(
    topic: str,
    document_id: Optional[str] = None,
    top_k: int = 6,
    api_key: Optional[str] = None,
    strategy: Optional[str] = None,
    rerank: Optional[bool] = None,
    relevance_filter: Optional[bool] = None,
    relevance_threshold: Optional[float] = None,
    query_optimization: Optional[bool] = None,
    multi_query: Optional[bool] = None,
    context_optimization: Optional[bool] = None,
    mmr: Optional[bool] = None,
    mmr_lambda: Optional[float] = None,
    context_token_budget: Optional[int] = None,
    candidate_k: Optional[int] = None,
    adaptive_candidate_pool: Optional[bool] = None,
    answer_mode: Optional[str] = None,
    verify_citations: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Complete RAG Answer & Notes Generation Pipeline:
    1. Validates answer_mode and API key availability.
    2. Retrieves grounded textbook chunks using configured retrieval/context pipeline.
    3. Builds versioned, mode-specific, prompt-injection-hardened Gemini prompt.
    4. Calls Google Gemini with bounded retries and validates output & source IDs.
    5. Returns backward-compatible Markdown notes, sections, source refs, and diagnostics.
    """
    if not topic or not topic.strip():
        raise ValueError("Topic cannot be empty.")

    eff_mode = validate_answer_mode(answer_mode or DEFAULT_ANSWER_MODE)

    # Mode-aware retrieval depth & context budget so 10-mark answers pull full layered
    # architectures (e.g. all 7 OSI layers across multiple pages) instead of only 6 chunks.
    _MODE_RETRIEVAL_DEFAULTS = {
        "exam_2": (4, 1800),
        "exam_5": (8, 3500),
        "revision": (8, 3500),
        "standard": (10, 4500),
        "concept": (10, 4500),
        "comparison": (10, 4500),
        "exam_10": (14, 6500),
    }
    def_k, def_budget = _MODE_RETRIEVAL_DEFAULTS.get(eff_mode, (top_k, 4000))
    eff_top_k = def_k if (top_k is None or (top_k == 6 and eff_mode != "exam_2")) else top_k
    eff_budget = context_token_budget if context_token_budget is not None else def_budget

    effective_api_key = (api_key or GEMINI_API_KEY or os.getenv("GEMINI_API_KEY", "")).strip()
    if not effective_api_key:
        # Handle the case where backend/.env was created or updated after server startup
        # (never overrides an explicitly set process env var, or when dotenv is disabled in tests).
        disable_dotenv = os.getenv("STUDYCRAFT_DISABLE_DOTENV", "").strip().lower() in ("1", "true", "yes")
        if not disable_dotenv and "GEMINI_API_KEY" not in os.environ:
            from dotenv import load_dotenv
            from app.core.config import BASE_DIR
            load_dotenv(BASE_DIR / ".env", override=False)
            effective_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not effective_api_key:
        raise GeminiServiceError(
            "Gemini API Key is missing. Please set GEMINI_API_KEY in backend/.env or provide it in the API Key settings.",
            status_code=503,
        )

    # Step 1 & 2: Retrieve grounded textbook chunks using configured strategy (hybrid/dense/sparse)
    retrieval_strategy_used = strategy
    retrieval_degraded = False
    retrieval_degraded_reason: Optional[str] = None
    rerank_meta: Dict[str, Any] = {
        "reranking_requested": False,
        "reranking_applied": False,
        "reranking_degraded": False,
        "reranking_reason": None,
        "reranker_model": None,
        "reranking_duration_ms": None,
        "relevance_filter_enabled": False,
        "candidates_before_filter": None,
        "candidates_after_filter": None,
        "filtered_out_count": 0,
        "evidence_status": "sufficient_evidence",
        "evidence_message": None,
    }
    if any(
        opt is not None
        for opt in (
            strategy,
            rerank,
            relevance_filter,
            query_optimization,
            multi_query,
            context_optimization,
            mmr,
            context_token_budget,
            candidate_k,
            adaptive_candidate_pool,
        )
    ):
        from app.services.hybrid_retrieval_service import retrieve_chunks
        ret = retrieve_chunks(
            query=topic.strip(),
            top_k=eff_top_k,
            document_id=document_id,
            strategy=strategy,
            rerank=rerank,
            relevance_filter=relevance_filter,
            relevance_threshold=relevance_threshold,
            query_optimization=query_optimization,
            multi_query=multi_query,
            context_optimization=context_optimization,
            mmr=mmr,
            mmr_lambda=mmr_lambda,
            context_token_budget=eff_budget,
            candidate_k=max(candidate_k or 20, eff_top_k * 2),
            adaptive_candidate_pool=adaptive_candidate_pool,
        )
        retrieved_chunks = ret["results"]
        retrieval_strategy_used = ret["actual_strategy"]
        retrieval_degraded = ret["degraded"]
        retrieval_degraded_reason = ret["degraded_reason"]
        rerank_meta = {
            "reranking_requested": ret.get("reranking_requested", False),
            "reranking_applied": ret.get("reranking_applied", False),
            "reranking_degraded": ret.get("reranking_degraded", False),
            "reranking_reason": ret.get("reranking_reason"),
            "reranker_model": ret.get("reranker_model"),
            "reranking_duration_ms": ret.get("reranking_duration_ms"),
            "relevance_filter_enabled": ret.get("relevance_filter_enabled", False),
            "candidates_before_filter": ret.get("candidates_before_filter"),
            "candidates_after_filter": ret.get("candidates_after_filter"),
            "filtered_out_count": ret.get("filtered_out_count", 0),
            "evidence_status": ret.get("evidence_status"),
            "evidence_message": ret.get("evidence_message"),
            "original_query": ret.get("original_query"),
            "normalized_query": ret.get("normalized_query"),
            "applied_expansions": ret.get("applied_expansions", []),
            "query_variants": ret.get("query_variants", []),
            "decomposition_applied": ret.get("decomposition_applied", False),
            "duplicate_removed_count": ret.get("duplicate_removed_count", 0),
            "selected_context_count": ret.get("selected_context_count"),
            "excluded_context_count": ret.get("excluded_context_count", 0),
            "estimated_context_tokens": ret.get("estimated_context_tokens"),
            "context_budget_tokens": ret.get("context_budget_tokens"),
            "token_count_method": ret.get("token_count_method"),
            "mmr_applied": ret.get("mmr_applied", False),
            "context_selection_duration_ms": ret.get("context_selection_duration_ms"),
        }
        # If validated relevance filter rejected all candidates, return structured
        # insufficient-evidence response WITHOUT calling Gemini.
        if (
            rerank_meta["evidence_status"] == "insufficient_evidence"
            and rerank_meta["filtered_out_count"] > 0
        ):
            return {
                "topic": topic.strip(),
                "answer_mode": eff_mode,
                "prompt_version": PROMPT_VERSION,
                "document_id": document_id,
                "document_name": "Selected Textbooks",
                "source_pages": [],
                "source_references": [],
                "retrieved_chunks_count": 0,
                "notes_markdown": "",
                "sections": None,
                "retrieved_chunks": [],
                "textbook_images": [],
                "web_images": [],
                "retrieval_strategy": retrieval_strategy_used,
                "degraded": retrieval_degraded,
                "degraded_reason": retrieval_degraded_reason,
                "model_used": None,
                "generation_duration_ms": 0.0,
                "word_count": 0,
                "token_usage": None,
                "validation_status": "skipped_insufficient_evidence",
                "validation_warnings": [],
                "invalid_source_ids": [],
                "cited_source_ids": [],
                "partial_evidence": False,
                "partial_evidence_warning": None,
                "injection_warning": False,
                "citation_verification": None,
                **rerank_meta,
            }
    else:
        retrieved_chunks = search_similar_chunks(
            query=topic.strip(),
            top_k=top_k,
            document_id=document_id
        )
        retrieval_strategy_used = "dense"

    # Filter out any documents that are not in an eligible indexed state
    if retrieved_chunks:
        try:
            from app.core.database import SessionLocal
            from app.models.db_models import Document

            doc_ids = {c.get("document_id") for c in retrieved_chunks if c.get("document_id")}
            if doc_ids:
                db = SessionLocal()
                try:
                    eligible_ids = {
                        row[0]
                        for row in db.query(Document.id)
                        .filter(
                            Document.id.in_(doc_ids),
                            Document.status.in_(("ready", "extracted")),
                            Document.indexing_status != "failed",
                        )
                        .all()
                    }
                    # Keep chunks whose doc is verified eligible (or synthetic mocked ids not in DB)
                    known_ids = {
                        row[0]
                        for row in db.query(Document.id).filter(Document.id.in_(doc_ids)).all()
                    }
                    retrieved_chunks = [
                        c for c in retrieved_chunks
                        if not c.get("document_id")
                        or c["document_id"] not in known_ids
                        or c["document_id"] in eligible_ids
                    ]
                finally:
                    db.close()
        except Exception:
            logger.debug("Eligibility filter skipped during notes retrieval")

    # Self-healing: if no chunks returned and document_id is specified, ensure DB chunks are indexed into ChromaDB
    if not retrieved_chunks and document_id:
        from app.core.database import SessionLocal
        from app.models.db_models import DocumentChunk, DocumentPage, Document
        from app.services.chunking_service import chunk_document_pages
        from app.services.vector_service import index_chunks

        db = SessionLocal()
        try:
            db_chunks = db.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).all()
            if not db_chunks:
                # Generate chunks from pages if not yet chunked
                pages = db.query(DocumentPage).filter(DocumentPage.document_id == document_id).order_by(DocumentPage.page_number.asc()).all()
                doc = db.query(Document).filter(Document.id == document_id).first()
                if pages and doc:
                    pages_data = [{"page_number": p.page_number, "text_content": p.text_content, "is_empty": p.is_empty} for p in pages]
                    chunks_data = chunk_document_pages(pages_data, document_name=doc.filename, doc_id=doc.id)
                    for c in chunks_data:
                        c["document_id"] = doc.id
                        chunk_rec = DocumentChunk(
                            id=c["chunk_id"],
                            document_id=doc.id,
                            document_name=c["document_name"],
                            page_number=c["page_number"],
                            chunk_index=c["chunk_index"],
                            char_count=c["char_count"],
                            word_count=c["word_count"],
                            text_content=c["text"]
                        )
                        db.add(chunk_rec)
                    db.commit()
                    index_chunks(chunks_data)
            else:
                chunks_to_index = [
                    {
                        "chunk_id": c.id,
                        "document_id": c.document_id,
                        "document_name": c.document_name,
                        "page_number": c.page_number,
                        "chunk_index": c.chunk_index,
                        "text": c.text_content,
                        "char_count": c.char_count,
                        "word_count": c.word_count
                    }
                    for c in db_chunks
                ]
                index_chunks(chunks_to_index)

            retrieved_chunks = search_similar_chunks(
                query=topic.strip(),
                top_k=top_k,
                document_id=document_id
            )
        finally:
            db.close()

    if not retrieved_chunks:
        raise GeminiServiceError(
            f"No relevant textbook content found in vector database for topic '{topic}'. "
            "Please ensure the textbook contains text and is indexed.",
            status_code=404,
        )

    # Step 3: Build Versioned, Grounded, Mode-Specific Prompt
    partial_ev, partial_ev_warning = _detect_partial_evidence(topic.strip(), eff_mode, retrieved_chunks)
    prompt_bundle = build_generation_prompt(
        topic=topic.strip(),
        chunks=retrieved_chunks,
        answer_mode=eff_mode,
        partial_evidence_warning=partial_ev_warning,
    )
    source_pages = prompt_bundle["source_pages"]
    doc_names = sorted(list({c["document_name"] for c in retrieved_chunks}))
    primary_doc_name = doc_names[0] if doc_names else "Textbook"
    mode_spec = prompt_bundle["mode_spec"]
    eff_temperature = mode_spec.get("temperature", GEMINI_TEMPERATURE)
    eff_max_out = min(GEMINI_MAX_OUTPUT_TOKENS, int(mode_spec.get("max_output_tokens", GEMINI_MAX_OUTPUT_TOKENS)))

    # Step 4: Call Gemini API using configurable primary + fallback models
    model_candidates = [GEMINI_MODEL or "gemini-3.5-flash-lite", *GEMINI_FALLBACK_MODELS]
    seen: Set[str] = set()
    models_to_try = [m for m in model_candidates if m and not (m in seen or seen.add(m))]

    last_user_message = "Failed to generate study notes with Gemini."
    last_status_code = 502
    client = _build_gemini_client(effective_api_key)

    for current_model in models_to_try:
        max_attempts = 1 + max(0, GEMINI_MAX_RETRIES)
        for attempt in range(max_attempts):
            t_gen0 = time.perf_counter()
            try:
                response = client.models.generate_content(
                    model=current_model,
                    contents=prompt_bundle["user_prompt"],
                    config=types.GenerateContentConfig(
                        system_instruction=prompt_bundle["system_instruction"],
                        temperature=eff_temperature,
                        top_p=0.95,
                        max_output_tokens=eff_max_out,
                    )
                )
                gen_duration_ms = round((time.perf_counter() - t_gen0) * 1000, 2)

                notes_markdown_raw = _extract_response_text(response)
                usage_meta = _extract_usage_metadata(response)
                val = validate_generated_output(
                    text=notes_markdown_raw,
                    answer_mode=eff_mode,
                    allowed_source_ids=prompt_bundle["allowed_source_ids"],
                    word_range=mode_spec.get("word_range"),
                )
                val_warnings = list(val["validation_warnings"])
                if prompt_bundle["injection_warning"]:
                    val_warnings.append(
                        "Potential prompt-injection text was detected inside a textbook excerpt and isolated as untrusted data."
                    )

                # Step 5: Optional Phase 5 Claim-Level NLI Citation Verification (uses raw IDs if any)
                from app.services.citation_verification_service import verify_generated_answer
                citation_verification = verify_generated_answer(
                    markdown_text=notes_markdown_raw,
                    context_chunks=retrieved_chunks,
                    enabled=verify_citations,
                )

                # Phase 10.1 UX fix: strip/humanize any raw chunk hash IDs into clean `[p. N]` tags
                # for student-facing Markdown, sections, and Copy All output.
                notes_markdown = humanize_citation_ids(notes_markdown_raw, prompt_bundle["source_references"])
                parsed_sections = parse_markdown_sections(notes_markdown) if eff_mode == "standard" else None

                # Step 6: Gather Textbook Images & Web Educational Diagrams
                textbook_images = _gather_textbook_images_for_notes(
                    retrieved_chunks=retrieved_chunks,
                    source_pages=source_pages,
                    document_id=document_id,
                    topic=topic.strip(),
                    answer_mode=eff_mode,
                )

                from app.services.image_service import fetch_web_educational_images
                web_images = []
                try:
                    web_images = fetch_web_educational_images(topic.strip(), limit=6)
                except Exception:
                    logger.warning("Web diagram fetch failed for topic=%r", topic.strip())

                return {
                    "topic": topic.strip(),
                    "answer_mode": eff_mode,
                    "prompt_version": prompt_bundle["prompt_version"],
                    "document_id": document_id,
                    "document_name": primary_doc_name,
                    "source_pages": source_pages,
                    "source_references": prompt_bundle["source_references"],
                    "retrieved_chunks_count": len(retrieved_chunks),
                    "notes_markdown": notes_markdown,
                    "sections": parsed_sections,
                    "retrieved_chunks": retrieved_chunks,
                    "textbook_images": textbook_images,
                    "web_images": web_images,
                    "retrieval_strategy": retrieval_strategy_used,
                    "degraded": retrieval_degraded,
                    "degraded_reason": retrieval_degraded_reason,
                    "model_used": current_model,
                    "generation_duration_ms": gen_duration_ms,
                    "word_count": val["word_count"],
                    "token_usage": usage_meta,
                    "validation_status": "warning" if val_warnings else val["validation_status"],
                    "validation_warnings": val_warnings,
                    "invalid_source_ids": val["invalid_source_ids"],
                    "cited_source_ids": val["cited_source_ids"],
                    "partial_evidence": partial_ev,
                    "partial_evidence_warning": partial_ev_warning,
                    "injection_warning": prompt_bundle["injection_warning"],
                    "citation_verification": citation_verification,
                    **rerank_meta,
                }
            except GeminiServiceError:
                raise
            except Exception as e:
                category, user_msg, status_code = _classify_gemini_error(e)
                last_user_message = user_msg
                last_status_code = status_code
                logger.warning(
                    "Gemini call failed (model=%s, attempt=%d/%d, category=%s)",
                    current_model, attempt + 1, max_attempts, category
                )

                # Never retry permanent configuration or credential errors
                if category in ("auth", "bad_request", "quota"):
                    raise GeminiServiceError(user_msg, status_code=status_code)

                # Move straight to next fallback model if this model is unavailable
                if category == "model_unavailable":
                    break

                # Retry bounded times for transient errors / rate limits / timeouts
                if category in ("transient", "rate_limit", "timeout") and attempt + 1 < max_attempts:
                    time.sleep(0.5 * (attempt + 1))
                    continue

                # Exhausted retries for this model: try fallback only on transient/timeout errors
                if category in ("transient", "timeout"):
                    break

                raise GeminiServiceError(user_msg, status_code=status_code)

    raise GeminiServiceError(last_user_message, status_code=last_status_code)


