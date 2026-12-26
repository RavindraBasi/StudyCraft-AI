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

export async function chunkDocument(docId, targetChunkSize = 500, chunkOverlap = 60) {
  const params = new URLSearchParams({
    target_chunk_size: String(targetChunkSize),
    chunk_overlap: String(chunkOverlap),
  });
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

export async function searchSemanticChunks(query, topK = 5, documentId = null) {
  const payload = {
    query,
    top_k: topK,
    document_id: documentId || null,
  };

  const response = await fetch(`${API_BASE_URL}/documents/search`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, 'Semantic search failed'));
  }

  return parseJsonResponse(response, 'Semantic search response error');
}

export async function generateExamNotes(topic, documentId = null, topK = 6, apiKey = null) {
  const payload = {
    topic,
    document_id: documentId || null,
    top_k: topK,
    api_key: apiKey || null,
  };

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

export async function fetchDocumentImages(docId, pageNumber = null) {
  let url = `${API_BASE_URL}/images/document/${docId}`;
  if (pageNumber !== null && pageNumber !== undefined) {
    const params = new URLSearchParams({ page_number: String(pageNumber) });
    url += `?${params.toString()}`;
  }
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, 'Failed to fetch document images'));
  }
  const data = await parseJsonResponse(response, 'Document images response error');
  return Array.isArray(data) ? data : [];
}
