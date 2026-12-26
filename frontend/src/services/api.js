const RAW_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').trim().replace(/\/+$/, '');

// Accept either backend origin (http://localhost:8000) or full /api URL (http://localhost:8000/api)
export const BACKEND_ORIGIN = RAW_BASE_URL.endsWith('/api')
  ? RAW_BASE_URL.slice(0, -4)
  : RAW_BASE_URL;

export const API_BASE_URL = `${BACKEND_ORIGIN}/api`;

/**
 * Resolves a backend-relative asset path (e.g. /storage/images/...) against the
 * configured backend origin while leaving absolute HTTP(S)/data URLs untouched.
 */
export function resolveAssetUrl(rawUrl) {
  if (!rawUrl || typeof rawUrl !== 'string') return '';
  const trimmed = rawUrl.trim();
  if (!trimmed) return '';
  if (/^(https?:|data:|blob:)/i.test(trimmed)) {
    return trimmed;
  }
  const normalizedPath = trimmed.startsWith('/') ? trimmed : `/${trimmed}`;
  return `${BACKEND_ORIGIN}${normalizedPath}`;
}

async function parseErrorDetail(response, fallbackMessage) {
  try {
    const contentType = response.headers.get('content-type') || '';
    if (contentType.includes('application/json')) {
      const errorData = await response.json();
      if (errorData && typeof errorData.detail === 'string' && errorData.detail.trim()) {
        return errorData.detail;
      }
    } else {
      const text = await response.text();
      if (text && text.length < 300) {
        return text;
      }
    }
  } catch {
    // Fall back to generic message when body cannot be parsed
  }
  return `${fallbackMessage} (status ${response.status})`;
}

async function parseJsonResponse(response, errorContext) {
  try {
    return await response.json();
  } catch {
    throw new Error(`${errorContext}: received an invalid response from the server.`);
  }
}

export async function checkBackendHealth() {
  const response = await fetch(`${API_BASE_URL}/health`);
  if (!response.ok) {
    throw new Error(`Health check failed with status ${response.status}`);
  }
  return parseJsonResponse(response, 'Health check failed');
}

export async function uploadPdf(file) {
  const formData = new FormData();
  formData.append('file', file);

  const response = await fetch(`${API_BASE_URL}/documents/upload`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, 'Upload failed'));
  }

  return parseJsonResponse(response, 'Upload response error');
}

export async function extractDocumentText(docId) {
  const response = await fetch(`${API_BASE_URL}/documents/${docId}/extract`, {
    method: 'POST',
  });

  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, 'Extraction failed'));
  }

  return parseJsonResponse(response, 'Extraction response error');
}

export async function fetchDocuments() {
  const response = await fetch(`${API_BASE_URL}/documents`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, 'Failed to fetch document list'));
  }
  const data = await parseJsonResponse(response, 'Document list response error');
  return Array.isArray(data) ? data : [];
}

export async function fetchDocumentDetail(docId) {
  const response = await fetch(`${API_BASE_URL}/documents/${docId}`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, 'Failed to fetch document details'));
  }
  return parseJsonResponse(response, 'Document detail response error');
}

export async function deleteDocument(docId) {
  const response = await fetch(`${API_BASE_URL}/documents/${docId}`, {
    method: 'DELETE',
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, 'Failed to delete document'));
  }
  return true;
}

export async function chunkDocument(
  docId,
  targetChunkSize = 500,
  chunkOverlap = 60,
  options = {}
) {
  const params = new URLSearchParams({
    target_chunk_size: String(targetChunkSize),
    chunk_overlap: String(chunkOverlap),
  });
  if (options.strategy) params.set('strategy', options.strategy);
  if (options.targetTokens != null) params.set('target_tokens', String(options.targetTokens));
  if (options.maxTokens != null) params.set('max_tokens', String(options.maxTokens));
  if (options.overlapTokens != null) params.set('overlap_tokens', String(options.overlapTokens));
  const response = await fetch(`${API_BASE_URL}/documents/${docId}/chunk?${params.toString()}`, {
    method: 'POST',
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, 'Chunking failed'));
  }
  return parseJsonResponse(response, 'Chunking response error');
}

export async function fetchDocumentChunks(docId) {
  const response = await fetch(`${API_BASE_URL}/documents/${docId}/chunks`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, 'Failed to fetch document chunks'));
  }
  return parseJsonResponse(response, 'Document chunks response error');
}

export async function searchSemanticChunks(
  query,
  topK = 5,
  documentId = null,
  strategy = null,
  options = {}
) {
  const payload = {
    query,
    top_k: topK,
    document_id: documentId || null,
  };
  if (strategy) {
    payload.strategy = strategy;
  }
  if (typeof options.rerank === 'boolean') {
    payload.rerank = options.rerank;
  }
  if (typeof options.relevanceFilter === 'boolean') {
    payload.relevance_filter = options.relevanceFilter;
  }
  if (options.relevanceThreshold != null) {
    payload.relevance_threshold = options.relevanceThreshold;
  }
  if (typeof options.queryOptimization === 'boolean') {
    payload.query_optimization = options.queryOptimization;
  }
  if (typeof options.multiQuery === 'boolean') {
    payload.multi_query = options.multiQuery;
  }
  if (typeof options.contextOptimization === 'boolean') {
    payload.context_optimization = options.contextOptimization;
  }
  if (typeof options.mmr === 'boolean') {
    payload.mmr = options.mmr;
  }
  if (options.contextTokenBudget != null) {
    payload.context_token_budget = options.contextTokenBudget;
  }

  const response = await fetch(`${API_BASE_URL}/documents/search`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, 'Search failed'));
  }

  return parseJsonResponse(response, 'Search response error');
}

export async function generateExamNotes(
  topic,
  documentId = null,
  topK = 6,
  apiKey = null,
  strategy = null,
  options = {}
) {
  const payload = {
    topic,
    document_id: documentId || null,
    top_k: topK,
    api_key: apiKey || null,
  };
  if (strategy) {
    payload.strategy = strategy;
  }
  if (typeof options.rerank === 'boolean') {
    payload.rerank = options.rerank;
  }
  if (typeof options.relevanceFilter === 'boolean') {
    payload.relevance_filter = options.relevanceFilter;
  }
  if (options.relevanceThreshold != null) {
    payload.relevance_threshold = options.relevanceThreshold;
  }
  if (typeof options.queryOptimization === 'boolean') {
    payload.query_optimization = options.queryOptimization;
  }
  if (typeof options.multiQuery === 'boolean') {
    payload.multi_query = options.multiQuery;
  }
  if (typeof options.contextOptimization === 'boolean') {
    payload.context_optimization = options.contextOptimization;
  }
  if (typeof options.mmr === 'boolean') {
    payload.mmr = options.mmr;
  }
  if (options.contextTokenBudget != null) {
    payload.context_token_budget = options.contextTokenBudget;
  }
  if (options.answerMode) {
    payload.answer_mode = options.answerMode;
  }
  if (typeof options.verifyCitations === 'boolean') {
    payload.verify_citations = options.verifyCitations;
  }

  const response = await fetch(`${API_BASE_URL}/notes/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, 'Note generation failed'));
  }

  return parseJsonResponse(response, 'Note generation response error');
}

export function getDocumentPdfUrl(docId, pageNumber = null) {
  if (!docId) return '';
  const base = `${API_BASE_URL}/documents/${encodeURIComponent(docId)}/pdf`;
  return pageNumber ? `${base}#page=${encodeURIComponent(pageNumber)}` : base;
}

export async function fetchPageHighlight(docId, pageNumber, text) {
  const params = new URLSearchParams({ text: (text || '').slice(0, 500) });
  const response = await fetch(
    `${API_BASE_URL}/documents/${encodeURIComponent(docId)}/pages/${encodeURIComponent(pageNumber)}/highlight?${params.toString()}`
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, 'Failed to locate source highlight'));
  }
  return parseJsonResponse(response, 'Highlight response error');
}

export async function fetchWebImages(query, limit = 8) {
  const params = new URLSearchParams({
    query,
    limit: String(limit),
  });
  const response = await fetch(`${API_BASE_URL}/images/web?${params.toString()}`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, 'Failed to search web images'));
  }
  return parseJsonResponse(response, 'Web image search response error');
}

export async function fetchDocumentImages(docId, pageNumber = null, visualType = null) {
  let url = `${API_BASE_URL}/images/document/${docId}`;
  const params = new URLSearchParams();
  if (pageNumber !== null && pageNumber !== undefined) {
    params.set('page_number', String(pageNumber));
  }
  if (visualType && visualType !== 'all') {
    params.set('visual_type', visualType);
  }
  const qs = params.toString();
  if (qs) url += `?${qs}`;
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, 'Failed to fetch document images'));
  }
  const data = await parseJsonResponse(response, 'Document images response error');
  return Array.isArray(data) ? data : [];
}

export async function searchTextbookFigures(
  query,
  documentId = null,
  visualType = null,
  method = 'combined',
  topK = 12
) {
  const params = new URLSearchParams({
    query: query.trim(),
    method,
    top_k: String(topK),
  });
  if (documentId) params.set('document_id', documentId);
  if (visualType && visualType !== 'all') params.set('visual_type', visualType);
  const response = await fetch(`${API_BASE_URL}/images/search?${params.toString()}`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, 'Figure search failed'));
  }
  return parseJsonResponse(response, 'Figure search response error');
}

export async function fetchFigureDetails(imageId) {
  const response = await fetch(`${API_BASE_URL}/images/${encodeURIComponent(imageId)}/details`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, 'Failed to fetch figure details'));
  }
  return parseJsonResponse(response, 'Figure details response error');
}

export async function explainFigure(
  imageId,
  { question = 'Explain this diagram clearly for exam preparation.', apiKey = null, consentExternalTransfer = false, useCache = true } = {}
) {
  const response = await fetch(`${API_BASE_URL}/images/${encodeURIComponent(imageId)}/explain`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      api_key: apiKey || null,
      use_cache: useCache,
      consent_external_transfer: consentExternalTransfer,
    }),
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, 'Diagram explanation failed'));
  }
  return parseJsonResponse(response, 'Diagram explanation response error');
}

export async function reprocessDocumentFigures(docId, enableVectorExtraction = true) {
  const params = new URLSearchParams({
    enable_vector_extraction: String(Boolean(enableVectorExtraction)),
  });
  const response = await fetch(
    `${API_BASE_URL}/documents/${encodeURIComponent(docId)}/figures/reprocess?${params.toString()}`,
    { method: 'POST' }
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, 'Failed to reprocess figures'));
  }
  return parseJsonResponse(response, 'Reprocess figures response error');
}
