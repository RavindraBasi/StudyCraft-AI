import logging
from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.core.config import RATE_LIMIT_NOTES_PER_MIN
from app.core.database import get_db
from app.core.security import enforce_rate_limit, redact_secrets
from app.models.schemas import GenerateNotesRequestSchema, GenerateNotesResponseSchema
from app.services.notes_service import GeminiServiceError, generate_exam_notes

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/notes", tags=["notes"])


@router.post("/generate", response_model=GenerateNotesResponseSchema, status_code=status.HTTP_200_OK)
def generate_notes_endpoint(
    req: GenerateNotesRequestSchema,
    request: Request,
    db: Session = Depends(get_db)
):
    """
    RAG-powered Exam Notes Generation:
    1. Retrieves relevant textbook chunks from ChromaDB for the user topic.
    2. Sends grounded textbook context + topic to Google Gemini.
    3. Returns structured, exam-oriented study notes with exact source page citations.
    """
    enforce_rate_limit(request, "notes_generate", RATE_LIMIT_NOTES_PER_MIN)
    try:
        notes_data = generate_exam_notes(
            topic=req.topic,
            document_id=req.document_id,
            top_k=req.top_k,
            api_key=req.api_key,
            strategy=req.strategy,
            rerank=req.rerank,
            relevance_filter=req.relevance_filter,
            relevance_threshold=req.relevance_threshold,
            query_optimization=req.query_optimization,
            multi_query=req.multi_query,
            context_optimization=req.context_optimization,
            mmr=req.mmr,
            mmr_lambda=req.mmr_lambda,
            context_token_budget=req.context_token_budget,
            candidate_k=req.candidate_k,
            adaptive_candidate_pool=req.adaptive_candidate_pool,
            answer_mode=req.answer_mode,
            verify_citations=req.verify_citations,
        )
        return notes_data
    except GeminiServiceError as e:
        raise HTTPException(
            status_code=getattr(e, "status_code", status.HTTP_500_INTERNAL_SERVER_ERROR),
            detail=redact_secrets(str(e))
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=redact_secrets(str(e))
        )
    except Exception:
        # Phase 9: never log raw student questions or API keys in error traces
        logger.exception("Unexpected error during note generation")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred during note generation. Please try again."
        )
