import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from google import genai
from google.genai import types

from app.core.config import (
    GEMINI_API_KEY,
    GEMINI_FALLBACK_MODELS,
    GEMINI_MAX_RETRIES,
    GEMINI_MODEL,
    GEMINI_TIMEOUT_SECONDS,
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
) -> List[Dict[str, Any]]:
    """Collect textbook images from cited pages across single or multi-document scopes."""
    from app.services.image_service import get_document_images_from_db

    textbook_images: List[Dict[str, Any]] = []
    if document_id:
        for page_num in source_pages:
            textbook_images.extend(get_document_images_from_db(document_id, page_number=page_num))
        if not textbook_images:
            textbook_images = get_document_images_from_db(document_id)[:4]
    else:
        matched_pages_by_doc: Dict[str, Set[int]] = {}
        for chunk in retrieved_chunks:
            d_id = chunk.get("document_id")
            if d_id:
                matched_pages_by_doc.setdefault(d_id, set()).add(chunk["page_number"])
        for d_id, pages in matched_pages_by_doc.items():
            for page_num in sorted(pages):
                textbook_images.extend(get_document_images_from_db(d_id, page_number=page_num))
    return textbook_images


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
) -> Dict[str, Any]:
    """
    Complete RAG Notes Generation Pipeline:
    1. Runs semantic search on ChromaDB vector database for the topic.
    2. Retrieves top relevant textbook chunks with page provenance.
    3. Prompts Google Gemini with strict grounding instructions.
    4. Produces structured exam-oriented study notes with source page references.
    """
    if not topic or not topic.strip():
        raise ValueError("Topic cannot be empty.")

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
            top_k=top_k,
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
            context_token_budget=context_token_budget,
            candidate_k=candidate_k,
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
                "document_id": document_id,
                "document_name": "Selected Textbooks",
                "source_pages": [],
                "retrieved_chunks_count": 0,
                "notes_markdown": "",
                "sections": None,
                "retrieved_chunks": [],
                "textbook_images": [],
                "web_images": [],
                "retrieval_strategy": retrieval_strategy_used,
                "degraded": retrieval_degraded,
                "degraded_reason": retrieval_degraded_reason,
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

    # Extract unique source pages (including all pages from cross-page chunks) & document names
    source_pages = sorted(
        list({
            p
            for c in retrieved_chunks
            for p in (c.get("source_pages") or [c["page_number"]])
        })
    )
    doc_names = sorted(list({c["document_name"] for c in retrieved_chunks}))
    primary_doc_name = doc_names[0] if doc_names else "Textbook"


    # Step 3: Build Grounded Context Prompt
    context_blocks = []
    for i, c in enumerate(retrieved_chunks, 1):
        context_blocks.append(
            f"--- [EXCERPT {i} | Document: {c['document_name']} | Page: {c['page_number']} | Relevance: {c['relevance_percentage']}] ---\n"
            f"{c['text']}\n"
        )

    full_context_str = "\n".join(context_blocks)
    source_pages_str = ", ".join(f"Page {p}" for p in source_pages)

    user_prompt = f"""Generate comprehensive, exam-oriented study notes for the following topic:

TOPIC TO STUDY:
"{topic.strip()}"

SOURCE TEXTBOOK EXCERPTS:
{full_context_str}

SOURCE PAGES IDENTIFIED:
{source_pages_str}

Please generate the complete study notes following the 8 required sections (Definition, Explanation, Important Concepts, Working/Process, Example, Important Exam Points, Short Revision Summary, Source Pages)."""

    # Step 4: Call Gemini API using configurable primary + fallback models
    model_candidates = [GEMINI_MODEL or "gemini-flash-latest", *GEMINI_FALLBACK_MODELS]
    seen: Set[str] = set()
    models_to_try = [m for m in model_candidates if m and not (m in seen or seen.add(m))]

    last_user_message = "Failed to generate study notes with Gemini."
    last_status_code = 502
    client = _build_gemini_client(effective_api_key)

    for current_model in models_to_try:
        max_attempts = 1 + max(0, GEMINI_MAX_RETRIES)
        for attempt in range(max_attempts):
            try:
                response = client.models.generate_content(
                    model=current_model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.2,  # Low temperature for factual precision
                        top_p=0.95
                    )
                )

                notes_markdown = _extract_response_text(response)
                parsed_sections = parse_markdown_sections(notes_markdown)

                # Step 5: Gather Textbook Images & Web Educational Diagrams
                textbook_images = _gather_textbook_images_for_notes(
                    retrieved_chunks=retrieved_chunks,
                    source_pages=source_pages,
                    document_id=document_id,
                )

                from app.services.image_service import fetch_web_educational_images
                web_images = []
                try:
                    web_images = fetch_web_educational_images(topic.strip(), limit=6)
                except Exception:
                    logger.warning("Web diagram fetch failed for topic=%r", topic.strip())

                return {
                    "topic": topic.strip(),
                    "document_id": document_id,
                    "document_name": primary_doc_name,
                    "source_pages": source_pages,
                    "retrieved_chunks_count": len(retrieved_chunks),
                    "notes_markdown": notes_markdown,
                    "sections": parsed_sections,
                    "retrieved_chunks": retrieved_chunks,
                    "textbook_images": textbook_images,
                    "web_images": web_images,
                    "retrieval_strategy": retrieval_strategy_used,
                    "degraded": retrieval_degraded,
                    "degraded_reason": retrieval_degraded_reason,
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


