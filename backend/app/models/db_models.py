import uuid
from datetime import datetime, timezone
from sqlalchemy import Column, String, Integer, Float, DateTime, ForeignKey, Text, Boolean, Index, text
from sqlalchemy.orm import relationship
from app.core.database import Base

ACTIVE_DOCUMENT_STATUSES = (
    "uploading",
    "validating",
    "extracting",
    "chunking",
    "indexing",
    "ready",
    "extracted",
    "empty",
    "processing",
)


def generate_uuid():
    return str(uuid.uuid4())


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        Index(
            "uq_documents_active_content_hash",
            "content_hash",
            unique=True,
            sqlite_where=text(
                "content_hash IS NOT NULL AND status IN ("
                + ", ".join(f"'{s}'" for s in ACTIVE_DOCUMENT_STATUSES)
                + ")"
            ),
        ),
    )

    id = Column(String, primary_key=True, default=generate_uuid)
    filename = Column(String, nullable=False)
    file_size = Column(Integer, nullable=False)
    page_count = Column(Integer, default=0)
    # Lifecycle status: uploading, validating, extracting, chunking, indexing, ready, empty, failed
    # (Legacy 'processing' / 'extracted' values remain readable for backward compatibility.)
    status = Column(String, default="uploading")
    processing_stage = Column(String, nullable=True)
    indexing_status = Column(String, default="pending")  # pending, indexing, indexed, failed, not_applicable
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    last_processed_at = Column(DateTime, nullable=True)

    # Phase 2A: Content-based deduplication & extracted textbook metadata
    content_hash = Column(String(64), nullable=True, index=True)
    display_title = Column(String, nullable=True)
    pdf_title = Column(String, nullable=True)
    author = Column(String, nullable=True)
    subject = Column(String, nullable=True)
    keywords = Column(String, nullable=True)

    # Phase 2A: Persisted extraction quality summary (avoids N+1 queries on library listing)
    total_chars = Column(Integer, default=0)
    extracted_pages_count = Column(Integer, default=0)
    empty_pages_count = Column(Integer, default=0)
    image_count = Column(Integer, default=0)
    chunk_count = Column(Integer, default=0)
    text_coverage_pct = Column(Float, default=0.0)

    # Phase 2B: Cleaning & textbook structure summary
    raw_char_count = Column(Integer, default=0)
    cleaned_char_count = Column(Integer, default=0)
    removed_hf_count = Column(Integer, default=0)
    chapter_count = Column(Integer, default=0)
    section_count = Column(Integer, default=0)
    extraction_method = Column(String, nullable=True)
    structure_detection_method = Column(String, nullable=True)
    processing_version = Column(String, nullable=True)
    processing_duration_ms = Column(Integer, nullable=True)
    structure_json = Column(Text, nullable=True)
    cleaning_warnings_json = Column(Text, nullable=True)

    # Phase 2C: Chunking & vector indexing summary
    chunking_strategy = Column(String, nullable=True)
    chunking_version = Column(String, nullable=True)
    avg_chunk_tokens = Column(Float, nullable=True)
    min_chunk_tokens = Column(Integer, nullable=True)
    max_chunk_tokens = Column(Integer, nullable=True)
    vector_count = Column(Integer, default=0)

    pages = relationship("DocumentPage", back_populates="document", cascade="all, delete-orphan")
    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")
    images = relationship("DocumentImage", back_populates="document", cascade="all, delete-orphan")


class DocumentPage(Base):
    __tablename__ = "document_pages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(String, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    page_number = Column(Integer, nullable=False)
    char_count = Column(Integer, default=0)
    word_count = Column(Integer, default=0)
    # Original raw extracted text (always preserved unmodified for citations & debugging)
    text_content = Column(Text, nullable=False, default="")
    is_empty = Column(Boolean, default=False)

    # Phase 2B: Processed text, printed page label, and nearest detected heading context
    cleaned_text = Column(Text, nullable=True)
    cleaned_char_count = Column(Integer, nullable=True)
    printed_page_label = Column(String, nullable=True)
    extraction_method = Column(String, nullable=True)
    processing_version = Column(String, nullable=True)
    cleaning_warnings_json = Column(Text, nullable=True)
    chapter_title = Column(String, nullable=True)
    section_title = Column(String, nullable=True)

    document = relationship("Document", back_populates="pages")

class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(String, primary_key=True)
    document_id = Column(String, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    document_name = Column(String, nullable=False)
    page_number = Column(Integer, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    char_count = Column(Integer, default=0)
    word_count = Column(Integer, default=0)
    text_content = Column(Text, nullable=False)

    # Phase 2C: Structure-aware, token-aware metadata & cross-page traceability
    page_start = Column(Integer, nullable=True)
    page_end = Column(Integer, nullable=True)
    source_pages_json = Column(Text, nullable=True)
    printed_page_labels_json = Column(Text, nullable=True)
    token_count = Column(Integer, nullable=True)
    overlap_tokens = Column(Integer, default=0)
    chapter_title = Column(String, nullable=True)
    section_title = Column(String, nullable=True)
    content_type = Column(String, nullable=True)
    chunking_strategy = Column(String, nullable=True)
    chunking_version = Column(String, nullable=True)

    document = relationship("Document", back_populates="chunks")

class DocumentImage(Base):
    __tablename__ = "document_images"

    id = Column(String, primary_key=True, default=generate_uuid)
    document_id = Column(String, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    page_number = Column(Integer, nullable=False)
    image_index = Column(Integer, nullable=False, default=1)
    image_type = Column(String, default="embedded")  # embedded | page_diagram
    file_path = Column(String, nullable=False)
    width = Column(Integer, default=0)
    height = Column(Integer, default=0)
    format = Column(String, default="png")
    size_bytes = Column(Integer, default=0)
    caption = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    # Phase 6: Figure intelligence, spatial captioning, classification & indexing metadata
    figure_number = Column(String, nullable=True)
    original_caption = Column(Text, nullable=True)
    printed_page_label = Column(String, nullable=True)
    chapter_title = Column(String, nullable=True)
    section_title = Column(String, nullable=True)
    visual_type = Column(String, nullable=True)
    classification_method = Column(String, nullable=True)
    extraction_method = Column(String, nullable=True)
    bounding_box_json = Column(Text, nullable=True)
    caption_bbox_json = Column(Text, nullable=True)
    page_dimensions_json = Column(Text, nullable=True)
    content_hash = Column(String(64), nullable=True)
    surrounding_text = Column(Text, nullable=True)
    caption_association_method = Column(String, nullable=True)
    caption_confidence = Column(Float, nullable=True)
    processing_version = Column(String, nullable=True)
    indexing_status = Column(String, default="pending")
    duplicate_of = Column(String, nullable=True)

    document = relationship("Document", back_populates="images")
