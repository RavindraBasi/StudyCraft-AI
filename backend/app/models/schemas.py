import json
from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, computed_field


def _safe_json_list(raw: Optional[str]) -> List[Any]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


class StructureHeadingSchema(BaseModel):
    type: str
    level: int
    number: Optional[str] = None
    title: str
    raw_heading: Optional[str] = None
    page_number: int
    printed_page_label: Optional[str] = None
    detection_method: str
    confidence: str


class PageSchema(BaseModel):
    id: Optional[int] = None
    page_number: int = Field(..., alias="page_number")
    char_count: int = 0
    word_count: int = 0
    text_content: str = Field(..., alias="text_content")
    is_empty: bool = False

    # Phase 2B: Processed text, printed page label & heading context
    cleaned_text: Optional[str] = None
    cleaned_char_count: Optional[int] = None
    printed_page_label: Optional[str] = None
    extraction_method: Optional[str] = None
    processing_version: Optional[str] = None
    cleaning_warnings_json: Optional[str] = Field(default=None, exclude=True)
    chapter_title: Optional[str] = None
    section_title: Optional[str] = None

    @computed_field
    @property
    def page(self) -> int:
        return self.page_number

    @computed_field
    @property
    def text(self) -> str:
        return self.text_content

    @computed_field
    @property
    def raw_text(self) -> str:
        return self.text_content

    @computed_field
    @property
    def raw_char_count(self) -> int:
        return self.char_count

    @computed_field
    @property
    def cleaning_warnings(self) -> List[str]:
        return [str(w) for w in _safe_json_list(self.cleaning_warnings_json)]

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)


class PagePreviewSchema(BaseModel):
    page: int
    text_snippet: str
    is_empty: bool = False


class ChunkSchema(BaseModel):
    id: str
    document_name: str
    page_number: int
    chunk_index: int
    char_count: int
    word_count: int
    text_content: str

    # Phase 2C: Token, structure, content-type, and cross-page metadata
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    source_pages_json: Optional[str] = Field(default=None, exclude=True)
    printed_page_labels_json: Optional[str] = Field(default=None, exclude=True)
    token_count: Optional[int] = None
    overlap_tokens: Optional[int] = 0
    chapter_title: Optional[str] = None
    section_title: Optional[str] = None
    content_type: Optional[str] = None
    chunking_strategy: Optional[str] = None
    chunking_version: Optional[str] = None

    @computed_field
    @property
    def chunk_id(self) -> str:
        return self.id

    @computed_field
    @property
    def text(self) -> str:
        return self.text_content

    @computed_field
    @property
    def source_pages(self) -> List[int]:
        parsed = _safe_json_list(self.source_pages_json)
        pages = [int(p) for p in parsed if isinstance(p, (int, float)) or (isinstance(p, str) and p.isdigit())]
        return sorted(set(pages)) if pages else [self.page_number]

    @computed_field
    @property
    def printed_page_labels(self) -> List[str]:
        return [str(lbl) for lbl in _safe_json_list(self.printed_page_labels_json) if lbl]

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)


class ChunkingResponseSchema(BaseModel):
    document_id: str
    document_name: str
    total_chunks: int
    chunking_strategy: Optional[str] = None
    chunking_version: Optional[str] = None
    avg_chunk_tokens: Optional[float] = None
    min_chunk_tokens: Optional[int] = None
    max_chunk_tokens: Optional[int] = None
    vector_count: Optional[int] = None
    chunks: List[ChunkSchema]


class DocumentImageSchema(BaseModel):
    id: str
    document_id: str
    page_number: int
    image_index: int = 1
    image_type: str = "embedded"
    file_path: str
    image_url: Optional[str] = None
    width: int = 0
    height: int = 0
    format: str = "png"
    size_bytes: int = 0
    caption: Optional[str] = None
    # Phase 6: Figure intelligence metadata
    figure_number: Optional[str] = None
    original_caption: Optional[str] = None
    printed_page_label: Optional[str] = None
    chapter_title: Optional[str] = None
    section_title: Optional[str] = None
    visual_type: Optional[str] = None
    classification_method: Optional[str] = None
    extraction_method: Optional[str] = None
    content_hash: Optional[str] = None
    caption_association_method: Optional[str] = None
    caption_confidence: Optional[float] = None
    processing_version: Optional[str] = None
    indexing_status: Optional[str] = None
    duplicate_of: Optional[str] = None
    retrieval_method: Optional[str] = None
    rrf_score: Optional[float] = None
    semantic_similarity: Optional[float] = None
    keyword_score: Optional[float] = None

    model_config = ConfigDict(from_attributes=True)


class WebImageSchema(BaseModel):
    id: str
    title: str
    image_url: str
    thumbnail_url: str
    source_url: Optional[str] = None
    source_name: str = "Wikimedia Commons"
    description: Optional[str] = None
    width: int = 0
    height: int = 0
    author: Optional[str] = None
    license: Optional[str] = None
    is_external: bool = True


class ExplainFigureRequestSchema(BaseModel):
    question: str = Field(
        default="Explain this diagram clearly for exam preparation.",
        min_length=1,
        max_length=500,
    )
    api_key: Optional[str] = None
    use_cache: bool = True
    consent_external_transfer: bool = Field(
        default=False,
        description="Explicit user consent to send this single textbook figure to Gemini.",
    )


class WebImageSearchResponseSchema(BaseModel):
    query: str
    total_results: int
    results: List[WebImageSchema]


class DocumentSchema(BaseModel):
    id: str
    filename: str
    file_size: int
    page_count: int
    status: str
    processing_stage: Optional[str] = None
    indexing_status: str = "pending"
    error_message: Optional[str] = None
    created_at: datetime
    last_processed_at: Optional[datetime] = None

    # Phase 2A: Deduplication & metadata
    content_hash: Optional[str] = None
    display_title: Optional[str] = None
    pdf_title: Optional[str] = None
    author: Optional[str] = None
    subject: Optional[str] = None
    keywords: Optional[str] = None

    # Phase 2A: Extraction quality summary
    total_chars: int = 0
    extracted_pages_count: int = 0
    empty_pages_count: int = 0
    image_count: int = 0
    chunk_count: int = 0
    text_coverage_pct: float = 0.0

    # Phase 2B: Cleaning & structure summary
    raw_char_count: int = 0
    cleaned_char_count: int = 0
    removed_hf_count: int = 0
    chapter_count: int = 0
    section_count: int = 0
    extraction_method: Optional[str] = None
    structure_detection_method: Optional[str] = None
    processing_version: Optional[str] = None
    processing_duration_ms: Optional[int] = None
    cleaning_warnings_json: Optional[str] = Field(default=None, exclude=True)

    # Phase 2C: Chunking & vector indexing summary
    chunking_strategy: Optional[str] = None
    chunking_version: Optional[str] = None
    avg_chunk_tokens: Optional[float] = None
    min_chunk_tokens: Optional[int] = None
    max_chunk_tokens: Optional[int] = None
    vector_count: int = 0

    @computed_field
    @property
    def text_reduction_pct(self) -> float:
        raw_c = self.raw_char_count or self.total_chars or 0
        clean_c = self.cleaned_char_count or 0
        if raw_c > 0 and clean_c > 0:
            return round(max(0.0, ((raw_c - clean_c) / raw_c) * 100.0), 1)
        return 0.0

    @computed_field
    @property
    def cleaning_warnings(self) -> List[str]:
        return [str(w) for w in _safe_json_list(self.cleaning_warnings_json)]

    @computed_field
    @property
    def avg_chars_per_page(self) -> float:
        if self.page_count and self.page_count > 0:
            return round((self.total_chars or 0) / self.page_count, 1)
        return 0.0

    @computed_field
    @property
    def extraction_warnings(self) -> List[str]:
        from app.services.metadata_service import build_extraction_warnings
        return build_extraction_warnings(
            total_pages=self.page_count or 0,
            extracted_pages_count=self.extracted_pages_count or 0,
            empty_pages_count=self.empty_pages_count or 0,
            status=self.status or "",
            indexing_status=self.indexing_status or "",
        )

    model_config = ConfigDict(from_attributes=True)


class DocumentDetailSchema(DocumentSchema):
    pages: List[PageSchema] = []
    images: List[DocumentImageSchema] = []
    structure_json: Optional[str] = Field(default=None, exclude=True)

    @computed_field
    @property
    def structure(self) -> List[Dict[str, Any]]:
        return _safe_json_list(self.structure_json)


class DocumentUploadResponseSchema(DocumentDetailSchema):
    is_duplicate: bool = False
    duplicate_message: Optional[str] = None
    existing_document_id: Optional[str] = None


class ExtractionResultSchema(BaseModel):
    document_id: str
    filename: str
    display_title: Optional[str] = None
    total_pages: int
    extracted_pages_count: int
    empty_pages_count: int
    total_chars: int = 0
    avg_chars_per_page: float = 0.0
    text_coverage_pct: float = 0.0
    total_images_count: int = 0
    chunk_count: int = 0
    status: str
    indexing_status: str = "pending"
    error_message: Optional[str] = None
    extraction_warnings: List[str] = []
    raw_char_count: int = 0
    cleaned_char_count: int = 0
    text_reduction_pct: float = 0.0
    removed_hf_count: int = 0
    chapter_count: int = 0
    section_count: int = 0
    extraction_method: Optional[str] = None
    structure_detection_method: Optional[str] = None
    processing_version: Optional[str] = None
    processing_duration_ms: Optional[int] = None
    cleaning_warnings: List[str] = []
    structure: List[Dict[str, Any]] = []
    pages: List[PageSchema]
    preview: List[PagePreviewSchema]
    images: List[DocumentImageSchema] = []

class ErrorResponse(BaseModel):
    detail: str

class SearchResultChunkSchema(BaseModel):
    chunk_id: str
    document_name: str
    document_title: Optional[str] = None
    document_id: Optional[str] = None
    page_number: int
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    source_pages: List[int] = []
    printed_page_labels: List[str] = []
    chunk_index: int
    text: str
    char_count: int
    word_count: int
    token_count: Optional[int] = None
    chapter_title: Optional[str] = None
    section_title: Optional[str] = None
    content_type: Optional[str] = None
    chunking_strategy: Optional[str] = None
    chunking_version: Optional[str] = None
    distance: float = 0.0
    similarity_score: float = 0.0
    relevance_percentage: str = ""
    # Phase 3A: Retrieval diagnostics (clearly separated score scales)
    dense_rank: Optional[int] = None
    dense_similarity: Optional[float] = None
    sparse_rank: Optional[int] = None
    sparse_score: Optional[float] = None
    rrf_score: Optional[float] = None
    retrieval_strategy: Optional[str] = None
    retrieval_sources: List[str] = []
    # Phase 3B: Cross-encoder reranking & relevance filtering diagnostics
    pre_rerank_rank: Optional[int] = None
    reranker_rank: Optional[int] = None
    reranker_score: Optional[float] = None
    reranker_truncated: bool = False
    filtered_out: bool = False


class SearchRequestSchema(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000, description="Topic or question to search for in textbooks")
    top_k: int = Field(5, ge=1, le=20, description="Number of relevant chunks to retrieve")
    document_id: Optional[str] = Field(None, description="Optional document ID to restrict search scope")
    strategy: Optional[str] = Field(
        None,
        pattern="^(dense|sparse|hybrid)$",
        description="Retrieval strategy: dense, sparse, or hybrid (RRF)",
    )
    rerank: Optional[bool] = Field(None, description="Enable/disable cross-encoder reranking")
    relevance_filter: Optional[bool] = Field(None, description="Enable/disable logit relevance filtering")
    relevance_threshold: Optional[float] = Field(None, description="Optional override for logit threshold")
    # Phase 3C: Query & context optimisation controls
    query_optimization: Optional[bool] = Field(None, description="Enable query normalisation and acronym expansion")
    multi_query: Optional[bool] = Field(None, description="Enable controlled multi-query variant retrieval")
    context_optimization: Optional[bool] = Field(None, description="Enable duplicate/near-duplicate removal")
    mmr: Optional[bool] = Field(None, description="Enable Maximal Marginal Relevance diversity selection")
    mmr_lambda: Optional[float] = Field(None, ge=0.0, le=1.0, description="MMR relevance/diversity trade-off")
    context_token_budget: Optional[int] = Field(None, ge=128, le=16000, description="Estimated context token budget")
    candidate_k: Optional[int] = Field(None, ge=1, le=50, description="Optional reranker candidate pool size")
    adaptive_candidate_pool: Optional[bool] = Field(None, description="Enable adaptive candidate pool sizing")


class SearchResponseSchema(BaseModel):
    query: str
    total_results: int
    results: List[SearchResultChunkSchema]
    textbook_images: List[DocumentImageSchema] = []
    # Phase 3A: Diagnostics
    requested_strategy: Optional[str] = None
    actual_strategy: Optional[str] = None
    degraded: bool = False
    degraded_reason: Optional[str] = None
    rrf_k: Optional[int] = None
    search_duration_ms: Optional[float] = None
    # Phase 3B: Reranking & evidence diagnostics
    reranking_requested: bool = False
    reranking_applied: bool = False
    reranking_degraded: bool = False
    reranking_reason: Optional[str] = None
    reranker_model: Optional[str] = None
    reranking_duration_ms: Optional[float] = None
    relevance_filter_enabled: bool = False
    relevance_threshold: Optional[float] = None
    candidates_before_filter: Optional[int] = None
    candidates_after_filter: Optional[int] = None
    filtered_out_count: int = 0
    evidence_status: Optional[str] = None
    evidence_message: Optional[str] = None
    # Phase 3C: Query & context diagnostics
    original_query: Optional[str] = None
    normalized_query: Optional[str] = None
    applied_expansions: List[Dict[str, str]] = []
    query_variants: List[str] = []
    decomposition_applied: bool = False
    query_optimization_enabled: bool = False
    multi_query_enabled: bool = False
    candidate_pool_size_used: Optional[int] = None
    context_optimization_enabled: bool = False
    mmr_applied: bool = False
    mmr_lambda: Optional[float] = None
    duplicate_removed_count: int = 0
    selected_context_count: Optional[int] = None
    excluded_context_count: int = 0
    estimated_context_tokens: Optional[int] = None
    context_budget_tokens: Optional[int] = None
    token_count_method: Optional[str] = None
    avg_pairwise_similarity: Optional[float] = None
    context_selection_duration_ms: Optional[float] = None


class GenerateNotesRequestSchema(BaseModel):
    topic: str = Field(..., min_length=1, max_length=1000, description="Topic to generate exam notes for")
    document_id: Optional[str] = Field(None, description="Optional document ID to restrict textbook retrieval")
    top_k: int = Field(6, ge=1, le=15, description="Number of textbook chunks to use as context")
    api_key: Optional[str] = Field(None, max_length=256, description="Optional Gemini API key override")
    strategy: Optional[str] = Field(
        None,
        pattern="^(dense|sparse|hybrid)$",
        description="Retrieval strategy: dense, sparse, or hybrid (RRF)",
    )
    rerank: Optional[bool] = Field(None, description="Enable/disable cross-encoder reranking")
    relevance_filter: Optional[bool] = Field(None, description="Enable/disable logit relevance filtering")
    relevance_threshold: Optional[float] = Field(None, description="Optional override for logit threshold")
    # Phase 3C: Query & context optimisation controls
    query_optimization: Optional[bool] = None
    multi_query: Optional[bool] = None
    context_optimization: Optional[bool] = None
    mmr: Optional[bool] = None
    mmr_lambda: Optional[float] = Field(None, ge=0.0, le=1.0)
    context_token_budget: Optional[int] = Field(None, ge=128, le=16000)
    candidate_k: Optional[int] = Field(None, ge=1, le=50)
    adaptive_candidate_pool: Optional[bool] = None
    # Phase 4: Answer generation mode
    answer_mode: Optional[str] = Field(
        None,
        pattern="^(standard|exam_2|exam_5|exam_10|concept|revision|comparison)$",
        description="Answer mode: standard, exam_2, exam_5, exam_10, concept, revision, comparison",
    )
    # Phase 5: Optional claim-level NLI citation verification
    verify_citations: Optional[bool] = Field(
        None,
        description="Enable/disable local ONNX NLI claim-level citation verification",
    )


class SourceReferenceSchema(BaseModel):
    chunk_id: str
    document_id: Optional[str] = None
    document_name: str
    page_number: int
    source_pages: List[int] = []
    printed_page_labels: List[str] = []
    chapter_title: Optional[str] = None
    section_title: Optional[str] = None


class GenerateNotesResponseSchema(BaseModel):
    topic: str
    document_id: Optional[str] = None
    document_name: str
    source_pages: List[int]
    retrieved_chunks_count: int
    notes_markdown: str
    sections: Optional[dict] = None
    retrieved_chunks: List[SearchResultChunkSchema]
    textbook_images: List[DocumentImageSchema] = []
    web_images: List[WebImageSchema] = []
    retrieval_strategy: Optional[str] = None
    degraded: bool = False
    degraded_reason: Optional[str] = None
    # Phase 3B: Reranking & evidence status
    reranking_requested: bool = False
    reranking_applied: bool = False
    reranking_degraded: bool = False
    reranking_reason: Optional[str] = None
    reranker_model: Optional[str] = None
    reranking_duration_ms: Optional[float] = None
    relevance_filter_enabled: bool = False
    candidates_before_filter: Optional[int] = None
    candidates_after_filter: Optional[int] = None
    filtered_out_count: int = 0
    evidence_status: Optional[str] = None
    evidence_message: Optional[str] = None
    # Phase 3C: Query & context diagnostics
    original_query: Optional[str] = None
    normalized_query: Optional[str] = None
    applied_expansions: List[Dict[str, str]] = []
    query_variants: List[str] = []
    decomposition_applied: bool = False
    duplicate_removed_count: int = 0
    selected_context_count: Optional[int] = None
    excluded_context_count: int = 0
    estimated_context_tokens: Optional[int] = None
    context_budget_tokens: Optional[int] = None
    token_count_method: Optional[str] = None
    mmr_applied: bool = False
    context_selection_duration_ms: Optional[float] = None
    # Phase 4: Answer generation mode & validation diagnostics
    answer_mode: Optional[str] = None
    prompt_version: Optional[str] = None
    source_references: List[SourceReferenceSchema] = []
    model_used: Optional[str] = None
    generation_duration_ms: Optional[float] = None
    word_count: Optional[int] = None
    token_usage: Optional[Dict[str, Any]] = None
    validation_status: Optional[str] = None
    validation_warnings: List[str] = []
    invalid_source_ids: List[str] = []
    cited_source_ids: List[str] = []
    partial_evidence: bool = False
    partial_evidence_warning: Optional[str] = None
    injection_warning: bool = False
    # Phase 5: Claim-level citation verification results
    citation_verification: Optional[Dict[str, Any]] = None




