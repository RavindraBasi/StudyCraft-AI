import logging
import os

# Disable symlink warnings on Windows before importing huggingface_hub
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import onnxruntime as ort
import tokenizers
from huggingface_hub import hf_hub_download

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.config import Settings

from app.core.config import CHROMA_DIR, EMBEDDING_MAX_SEQ_LENGTH, HF_PINNED_REVISIONS

logger = logging.getLogger(__name__)

# Verified empirically on Xenova/all-MiniLM-L6-v2 ONNX graph:
# seq_len=512 succeeds -> (1, 512, 384); seq_len=513 fails with broadcast error.
MODEL_HARD_MAX_SEQ_LENGTH = 512
EMBEDDING_DIMENSION = 384
SPECIAL_TOKENS_COUNT = 2  # [CLS] + [SEP]


def _resolve_hf_file(repo_id: str, filename: str) -> str:
    """Prefer locally cached pinned model files to avoid slow network checks on startup."""
    revision = HF_PINNED_REVISIONS.get(repo_id)
    try:
        return hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            local_files_only=True,
        )
    except Exception:
        return hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)


def _load_compiled_tokenizer(max_length: Optional[int] = None):
    """
    Load Xenova/all-MiniLM-L6-v2 tokenizer compatible with both tokenizers <1.0 and >=1.0.
    When max_length is None, truncation is disabled so true token length can be measured.
    """
    tokenizer_path = _resolve_hf_file(
        repo_id="Xenova/all-MiniLM-L6-v2",
        filename="tokenizer.json",
    )
    tokenizer = tokenizers.Tokenizer.from_file(tokenizer_path)
    if hasattr(tokenizer, "enable_truncation"):
        # tokenizers < 1.0 API
        if max_length is None:
            tokenizer.no_truncation()
        else:
            tokenizer.enable_truncation(max_length=max_length)
        return tokenizer
    # tokenizers >= 1.0 API
    tokenizer.truncation = (
        None if max_length is None else tokenizers.Truncation(max_length=max_length)
    )
    return tokenizer.compile()


_counting_tokenizer = None


def get_counting_tokenizer():
    """Return cached non-truncating tokenizer matching the embedding model."""
    global _counting_tokenizer
    if _counting_tokenizer is None:
        _counting_tokenizer = _load_compiled_tokenizer(max_length=None)
    return _counting_tokenizer


def count_embedding_tokens(text: str, include_special_tokens: bool = True) -> int:
    """
    Measure the exact MiniLM token count (excluding [PAD] tokens) without truncation.
    When include_special_tokens=True, includes [CLS] and [SEP] so the count matches
    the exact sequence length submitted to the ONNX model.
    """
    if not text:
        return SPECIAL_TOKENS_COUNT if include_special_tokens else 0
    tok = get_counting_tokenizer()
    enc = tok.encode(text)
    total_non_pad = sum(enc.attention_mask)
    if include_special_tokens:
        return int(total_non_pad)
    return max(0, int(total_non_pad) - SPECIAL_TOKENS_COUNT)


def validate_texts_for_embedding(
    texts: List[str],
    max_seq_length: int = EMBEDDING_MAX_SEQ_LENGTH,
) -> List[int]:
    """
    Verify that every text fits within the configured embedding token budget
    (including [CLS] and [SEP]) so no chunk is silently truncated.
    Raises ValueError on empty text or token-budget overflow.
    """
    effective_limit = min(int(max_seq_length), MODEL_HARD_MAX_SEQ_LENGTH)
    counts: List[int] = []
    for idx, text in enumerate(texts):
        if not text or not str(text).strip():
            raise ValueError(f"Chunk at index {idx} is empty and cannot be embedded.")
        tok_len = count_embedding_tokens(text, include_special_tokens=True)
        if tok_len > effective_limit:
            raise ValueError(
                f"Chunk at index {idx} exceeds embedding token budget "
                f"({tok_len} > {effective_limit} tokens including special tokens)."
            )
        counts.append(tok_len)
    return counts


class FastMiniLMEmbeddingFunction(EmbeddingFunction[Documents]):
    """
    High-performance, local ONNX embedding engine using sentence-transformers 'all-MiniLM-L6-v2'.
    Produces 384-dimensional dense semantic vectors with fast CPU inference.
    """
    def __init__(self, max_seq_length: int = EMBEDDING_MAX_SEQ_LENGTH):
        self._max_seq_length = min(int(max_seq_length), MODEL_HARD_MAX_SEQ_LENGTH)
        self._model_path = _resolve_hf_file(
            repo_id="Xenova/all-MiniLM-L6-v2",
            filename="onnx/model.onnx",
        )
        self._tokenizer = _load_compiled_tokenizer(max_length=self._max_seq_length)

        # Initialize ONNX runtime session with optimized thread count
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 4
        self._session = ort.InferenceSession(self._model_path, sess_options=opts)

    @staticmethod
    def name() -> str:
        return "studycraft_minilm_onnx"

    def get_config(self) -> Dict[str, Any]:
        return {"max_seq_length": self._max_seq_length}

    @staticmethod
    def build_from_config(config: Dict[str, Any]) -> "FastMiniLMEmbeddingFunction":
        return FastMiniLMEmbeddingFunction(
            max_seq_length=int(config.get("max_seq_length", EMBEDDING_MAX_SEQ_LENGTH))
        )

    def __call__(self, input: Documents) -> Embeddings:
        if not input:
            return []

        batch_size = 32
        encodings = self._tokenizer.encode_batch(list(input))
        n_items = len(encodings)

        # Length-bucket batches so one long chunk never pads 31 shorter chunks unnecessarily
        order = sorted(range(n_items), key=lambda idx: len(encodings[idx].ids))
        all_embeddings: List[Optional[List[float]]] = [None] * n_items

        for i in range(0, n_items, batch_size):
            bucket_indices = order[i : i + batch_size]
            bucket_encs = [encodings[idx] for idx in bucket_indices]

            # Determine maximum token length for this tightly grouped bucket
            max_len = max((len(e.ids) for e in bucket_encs), default=1)

            # Pad explicitly to create uniform 2D numpy arrays
            input_ids = np.zeros((len(bucket_encs), max_len), dtype=np.int64)
            attention_mask = np.zeros((len(bucket_encs), max_len), dtype=np.int64)
            token_type_ids = np.zeros((len(bucket_encs), max_len), dtype=np.int64)

            for row, e in enumerate(bucket_encs):
                seq_len = len(e.ids)
                input_ids[row, :seq_len] = e.ids
                attention_mask[row, :seq_len] = e.attention_mask
                token_type_ids[row, :seq_len] = e.type_ids

            # Run ONNX model inference
            outputs = self._session.run(None, {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            })

            # Mean pooling with attention mask
            token_embeddings = outputs[0]  # Shape: (batch_size, seq_len, 384)
            input_mask_expanded = np.expand_dims(attention_mask, -1).astype(float)
            sum_embeddings = np.sum(token_embeddings * input_mask_expanded, axis=1)
            sum_mask = np.clip(input_mask_expanded.sum(axis=1), a_min=1e-9, a_max=None)
            pooled = sum_embeddings / sum_mask

            # L2 normalize vectors for cosine similarity computation
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            normalized = pooled / np.clip(norms, a_min=1e-12, a_max=None)

            for orig_idx, vec in zip(bucket_indices, normalized.tolist()):
                all_embeddings[orig_idx] = vec

        return all_embeddings  # type: ignore[return-value]


# Singletons
_chroma_client: Optional[chromadb.PersistentClient] = None
_embedding_function: Optional[FastMiniLMEmbeddingFunction] = None


def get_embedding_function() -> FastMiniLMEmbeddingFunction:
    """Returns the cached FastMiniLM embedding function singleton."""
    global _embedding_function
    if _embedding_function is None:
        _embedding_function = FastMiniLMEmbeddingFunction()
    return _embedding_function


def get_chroma_client() -> chromadb.PersistentClient:
    """Initializes and returns a persistent ChromaDB client."""
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
    return _chroma_client


def get_chunks_collection(collection_name: str = "textbook_chunks"):
    """
    Retrieves or creates the target ChromaDB vector collection.
    Configured with cosine distance metric.
    """
    client = get_chroma_client()
    ef = get_embedding_function()
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )


def _format_chunk_metadata(c: Dict[str, Any], chunk_id: str, text: str) -> Dict[str, Any]:
    """Build ChromaDB-compatible flat scalar metadata without inventing missing fields."""
    source_pages = c.get("source_pages")
    if isinstance(source_pages, list) and source_pages:
        source_pages_str = ",".join(str(int(p)) for p in source_pages)
    else:
        source_pages_str = str(int(c.get("page_number", 1)))

    printed_labels = c.get("printed_page_labels")
    if isinstance(printed_labels, list):
        printed_str = ",".join(str(lbl) for lbl in printed_labels if lbl)
    else:
        printed_str = str(printed_labels or "")

    return {
        "chunk_id": chunk_id,
        "document_name": str(c.get("document_name", "Unknown Document")),
        "document_title": str(c.get("document_title") or ""),
        "document_id": str(c.get("document_id", "")),
        "page_number": int(c.get("page_number", 1)),
        "page_start": int(c.get("page_start") or c.get("page_number", 1)),
        "page_end": int(c.get("page_end") or c.get("page_number", 1)),
        "source_pages": source_pages_str,
        "printed_page_labels": printed_str,
        "chunk_index": int(c.get("chunk_index", 0)),
        "char_count": int(c.get("char_count", len(text))),
        "word_count": int(c.get("word_count", len(text.split()))),
        "token_count": int(c.get("token_count") or count_embedding_tokens(text, include_special_tokens=True)),
        "overlap_tokens": int(c.get("overlap_tokens") or 0),
        "chapter_title": str(c.get("chapter_title") or ""),
        "section_title": str(c.get("section_title") or ""),
        "content_type": str(c.get("content_type") or "general"),
        "chunking_strategy": str(c.get("chunking_strategy") or "char_sentence"),
        "chunking_version": str(c.get("chunking_version") or "legacy"),
    }


def _prepare_chunk_batch(chunks: List[Dict[str, Any]]) -> Tuple[List[str], List[str], List[Dict[str, Any]]]:
    ids: List[str] = []
    documents: List[str] = []
    metadatas: List[Dict[str, Any]] = []

    for c in chunks:
        chunk_id = str(c.get("chunk_id") or c.get("id") or "")
        text = str(c.get("text") or c.get("text_content") or "").strip()
        if not text or not chunk_id:
            continue
        ids.append(chunk_id)
        documents.append(text)
        metadatas.append(_format_chunk_metadata(c, chunk_id, text))

    return ids, documents, metadatas


def index_chunks(
    chunks: List[Dict[str, Any]],
    collection_name: str = "textbook_chunks",
    validate_tokens: bool = True,
) -> int:
    """
    Indexes textbook chunks into ChromaDB with dense embeddings and metadata.
    When validate_tokens=True, verifies each chunk fits within the embedding token budget.
    """
    if not chunks:
        return 0

    ids, documents, metadatas = _prepare_chunk_batch(chunks)
    if not ids:
        return 0

    if validate_tokens:
        validate_texts_for_embedding(documents, max_seq_length=EMBEDDING_MAX_SEQ_LENGTH)

    collection = get_chunks_collection(collection_name)

    BATCH_SIZE = 1000
    total_indexed = 0
    for i in range(0, len(ids), BATCH_SIZE):
        collection.upsert(
            ids=ids[i : i + BATCH_SIZE],
            documents=documents[i : i + BATCH_SIZE],
            metadatas=metadatas[i : i + BATCH_SIZE],
        )
        total_indexed += len(ids[i : i + BATCH_SIZE])

    return total_indexed


def replace_document_vectors(
    document_id: str,
    new_chunks: List[Dict[str, Any]],
    collection_name: str = "textbook_chunks",
    validate_tokens: bool = True,
) -> Dict[str, int]:
    """
    Safe staged re-indexing for a document:
    1. Validate all replacement chunks fit the embedding token budget.
    2. Record existing vector IDs belonging to document_id.
    3. Upsert all new chunks FIRST (old valid vectors stay intact during write).
    4. Verify all new chunk IDs exist in ChromaDB.
    5. Only after verification succeeds, remove stale old IDs.
    On failure during upsert/verification, clean up only newly-inserted partial IDs.
    """
    ids, documents, metadatas = _prepare_chunk_batch(new_chunks)
    if validate_tokens and documents:
        validate_texts_for_embedding(documents, max_seq_length=EMBEDDING_MAX_SEQ_LENGTH)

    collection = get_chunks_collection(collection_name)
    existing = collection.get(where={"document_id": document_id}, include=[])
    old_ids: Set[str] = set(existing.get("ids") or [])
    new_id_set: Set[str] = set(ids)
    added_only_ids: Set[str] = new_id_set - old_ids

    if not ids:
        if old_ids:
            collection.delete(ids=sorted(old_ids))
        return {"indexed": 0, "deleted_stale": len(old_ids), "verified_total": 0}

    try:
        BATCH_SIZE = 1000
        for i in range(0, len(ids), BATCH_SIZE):
            collection.upsert(
                ids=ids[i : i + BATCH_SIZE],
                documents=documents[i : i + BATCH_SIZE],
                metadatas=metadatas[i : i + BATCH_SIZE],
            )

        after = collection.get(where={"document_id": document_id}, include=[])
        after_ids: Set[str] = set(after.get("ids") or [])
        missing = new_id_set - after_ids
        if missing:
            raise RuntimeError(f"Vector verification failed: {len(missing)} chunk(s) missing after upsert.")
    except Exception:
        if added_only_ids:
            try:
                collection.delete(ids=sorted(added_only_ids))
            except Exception:
                logger.warning("Compensating cleanup failed for doc_id=%s", document_id)
        raise

    stale_ids = old_ids - new_id_set
    if stale_ids:
        collection.delete(ids=sorted(stale_ids))

    return {
        "indexed": len(ids),
        "deleted_stale": len(stale_ids),
        "verified_total": len(new_id_set),
    }


def get_document_vector_count(document_id: str, collection_name: str = "textbook_chunks") -> int:
    """Return the exact number of ChromaDB vectors currently stored for document_id."""
    collection = get_chunks_collection(collection_name)
    try:
        res = collection.get(where={"document_id": document_id}, include=[])
        return len(res.get("ids") or [])
    except Exception:
        logger.warning("Failed to count vectors for document_id=%s", document_id)
        return 0


def _parse_source_pages_meta(meta: Dict[str, Any], fallback_page: int) -> List[int]:
    raw = meta.get("source_pages")
    if isinstance(raw, str) and raw.strip():
        pages = []
        for part in raw.split(","):
            part = part.strip()
            if part.isdigit():
                pages.append(int(part))
        if pages:
            return sorted(set(pages))
    return [fallback_page]


def _parse_printed_labels_meta(meta: Dict[str, Any]) -> List[str]:
    raw = meta.get("printed_page_labels")
    if isinstance(raw, str) and raw.strip():
        return [p.strip() for p in raw.split(",") if p.strip()]
    return []


def search_similar_chunks(
    query: str,
    top_k: int = 5,
    document_id: Optional[str] = None,
    collection_name: str = "textbook_chunks",
) -> List[Dict[str, Any]]:
    """Performs semantic vector search over textbook chunks in ChromaDB."""
    if not query or not query.strip():
        return []

    collection = get_chunks_collection(collection_name)

    total_count = collection.count()
    if total_count == 0:
        return []

    n_results = min(top_k, total_count)
    where_clause = {"document_id": document_id} if document_id else None

    results = collection.query(
        query_texts=[query.strip()],
        n_results=n_results,
        where=where_clause,
    )

    formatted_results: List[Dict[str, Any]] = []

    if not results or not results["ids"] or not results["ids"][0]:
        return []

    ids_list = results["ids"][0]
    docs_list = results["documents"][0] if results.get("documents") else []
    metas_list = results["metadatas"][0] if results.get("metadatas") else []
    dists_list = results["distances"][0] if results.get("distances") else []

    for i in range(len(ids_list)):
        chunk_id = ids_list[i]
        text = docs_list[i] if i < len(docs_list) else ""
        meta = metas_list[i] if i < len(metas_list) else {}
        distance = float(dists_list[i]) if i < len(dists_list) else 0.0

        similarity_score = max(0.0, min(1.0, 1.0 - distance))
        relevance_pct = round(similarity_score * 100, 1)
        page_num = int(meta.get("page_number", 1))
        page_start = int(meta.get("page_start") or page_num)
        page_end = int(meta.get("page_end") or page_num)

        formatted_results.append({
            "chunk_id": chunk_id,
            "document_name": meta.get("document_name", "Unknown Document"),
            "document_title": meta.get("document_title") or None,
            "document_id": meta.get("document_id", ""),
            "page_number": page_num,
            "page_start": page_start,
            "page_end": page_end,
            "source_pages": _parse_source_pages_meta(meta, page_num),
            "printed_page_labels": _parse_printed_labels_meta(meta),
            "chunk_index": int(meta.get("chunk_index", 0)),
            "text": text,
            "char_count": int(meta.get("char_count", len(text))),
            "word_count": int(meta.get("word_count", len(text.split()))),
            "token_count": int(meta["token_count"]) if meta.get("token_count") is not None else None,
            "chapter_title": meta.get("chapter_title") or None,
            "section_title": meta.get("section_title") or None,
            "content_type": meta.get("content_type") or None,
            "chunking_strategy": meta.get("chunking_strategy") or None,
            "chunking_version": meta.get("chunking_version") or None,
            "distance": round(distance, 4),
            "similarity_score": round(similarity_score, 4),
            "relevance_percentage": f"{relevance_pct}%",
        })

    return formatted_results


def delete_document_vectors(document_id: str, collection_name: str = "textbook_chunks") -> int:
    """Deletes all vector embeddings associated with a given document ID."""
    collection = get_chunks_collection(collection_name)
    try:
        matches = collection.get(where={"document_id": document_id}, include=[])
        if matches and matches["ids"]:
            collection.delete(ids=matches["ids"])
            return len(matches["ids"])
    except Exception:
        logger.warning("Failed to delete ChromaDB vectors for document_id=%s", document_id)
    return 0
