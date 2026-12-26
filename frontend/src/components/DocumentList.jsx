import React, { useMemo, useState } from 'react';
import {
  BookOpen,
  Trash2,
  CheckCircle2,
  AlertTriangle,
  AlertCircle,
  Clock,
  Info,
  RotateCw,
  ChevronUp,
  Search,
  ExternalLink,
  Image as ImageIcon,
} from 'lucide-react';
import { getDocumentPdfUrl } from '../services/api';

export default function DocumentList({
  documents,
  selectedDocId,
  onSelectDoc,
  onDeleteDoc,
  onReprocessDoc,
  onReprocessFigures,
  reprocessingDocId = null,
  reprocessingFiguresId = null,
}) {
  const [expandedDocId, setExpandedDocId] = useState(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const [libraryFilter, setLibraryFilter] = useState('');

  const filteredDocuments = useMemo(() => {
    const q = libraryFilter.trim().toLowerCase();
    if (!q) return documents;
    return documents.filter((d) =>
      [d.display_title, d.filename, d.author, d.subject]
        .filter(Boolean)
        .some((val) => String(val).toLowerCase().includes(q))
    );
  }, [documents, libraryFilter]);

  const formatBytes = (bytes) => {
    if (!bytes) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
  };

  const formatDate = (iso) => {
    if (!iso) return '—';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return '—';
    return d.toLocaleDateString(undefined, {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
    });
  };

  const renderStatusBadge = (doc) => {
    if (reprocessingDocId === doc.id) {
      return (
        <span className="badge badge-processing">
          <RotateCw size={11} className="animate-spin" /> Reprocessing
        </span>
      );
    }

    switch (doc.status) {
      case 'ready':
        return (
          <span className="badge badge-extracted">
            <CheckCircle2 size={12} /> Ready
          </span>
        );
      case 'extracted':
        return (
          <span className="badge badge-extracted">
            <CheckCircle2 size={12} /> {doc.page_count} Pages Extracted
          </span>
        );
      case 'empty':
        return (
          <span className="badge badge-empty">
            <AlertTriangle size={12} /> No Selectable Text
          </span>
        );
      case 'failed':
        return (
          <span className="badge badge-failed">
            <AlertCircle size={12} /> Failed
          </span>
        );
      case 'uploading':
      case 'validating':
      case 'extracting':
      case 'chunking':
      case 'indexing':
        return (
          <span className="badge badge-processing">
            <Clock size={12} /> {doc.status.charAt(0).toUpperCase() + doc.status.slice(1)}
          </span>
        );
      default:
        return (
          <span className="badge badge-processing">
            <Clock size={12} /> Processing
          </span>
        );
    }
  };

  const toggleDetails = (e, docId) => {
    e.stopPropagation();
    setExpandedDocId((prev) => (prev === docId ? null : docId));
  };

  const handleRequestDelete = (e, docId) => {
    e.stopPropagation();
    setConfirmDeleteId(docId);
  };

  const handleConfirmDelete = (e, docId) => {
    e.stopPropagation();
    setConfirmDeleteId(null);
    if (expandedDocId === docId) setExpandedDocId(null);
    onDeleteDoc(docId);
  };

  const handleCancelDelete = (e) => {
    e.stopPropagation();
    setConfirmDeleteId(null);
  };

  const handleRetry = (e, docId) => {
    e.stopPropagation();
    if (onReprocessDoc) onReprocessDoc(docId);
  };

  const handleFigures = (e, docId) => {
    e.stopPropagation();
    if (onReprocessFigures) onReprocessFigures(docId);
  };

  return (
    <div className="card">
      <h3 className="card-title">
        <BookOpen size={18} /> Uploaded Textbooks ({documents.length})
      </h3>

      {documents.length > 0 && (
        <div className="doc-search-wrap">
          <Search size={14} className="doc-search-icon" aria-hidden="true" />
          <input
            type="search"
            className="doc-search-input"
            aria-label="Filter textbooks"
            placeholder="Filter by title, author, subject..."
            value={libraryFilter}
            onChange={(e) => setLibraryFilter(e.target.value)}
          />
        </div>
      )}

      {documents.length === 0 ? (
        <p style={{ color: 'var(--text-tertiary)', fontSize: '0.875rem', fontStyle: 'italic' }}>
          No documents uploaded yet. Upload a PDF above to start studying.
        </p>
      ) : filteredDocuments.length === 0 ? (
        <p style={{ color: 'var(--text-tertiary)', fontSize: '0.85rem' }}>
          No textbooks match &ldquo;{libraryFilter}&rdquo;.
        </p>
      ) : (
        <div className="doc-list">
          {filteredDocuments.map((doc) => {
            const title = doc.display_title || doc.filename;
            const isExpanded = expandedDocId === doc.id;
            const isConfirming = confirmDeleteId === doc.id;
            const isReprocessing = reprocessingDocId === doc.id;
            const isReprocessingFigs = reprocessingFiguresId === doc.id;
            const coverage =
              typeof doc.text_coverage_pct === 'number'
                ? `${doc.text_coverage_pct}%`
                : '—';
            const warnings = Array.isArray(doc.extraction_warnings)
              ? doc.extraction_warnings
              : [];

            return (
              <div
                key={doc.id}
                className={`doc-item-wrap ${selectedDocId === doc.id ? 'selected' : ''}`}
              >
                <div
                  className={`doc-item ${selectedDocId === doc.id ? 'selected' : ''}`}
                  onClick={() => onSelectDoc(doc.id)}
                  role="button"
                  tabIndex={0}
                  aria-pressed={selectedDocId === doc.id}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      onSelectDoc(doc.id);
                    }
                  }}
                >
                  <div className="doc-info">
                    <span className="doc-name" title={title}>
                      {title}
                    </span>
                    <div className="doc-sub">
                      <span>{formatBytes(doc.file_size)}</span>
                      <span>•</span>
                      <span>{doc.page_count ?? 0} pages</span>
                      <span>•</span>
                      {renderStatusBadge(doc)}
                    </div>
                  </div>

                  <div className="doc-actions" onClick={(e) => e.stopPropagation()}>
                    <button
                      type="button"
                      className="btn-icon doc-meta-toggle"
                      title={isExpanded ? 'Hide textbook details' : 'Show textbook details'}
                      aria-expanded={isExpanded}
                      aria-label={`Toggle details for ${title}`}
                      onClick={(e) => toggleDetails(e, doc.id)}
                    >
                      {isExpanded ? <ChevronUp size={15} /> : <Info size={15} />}
                    </button>

                    {!isConfirming ? (
                      <button
                        type="button"
                        className="btn btn-danger"
                        title="Delete document"
                        aria-label={`Delete ${title}`}
                        onClick={(e) => handleRequestDelete(e, doc.id)}
                      >
                        <Trash2 size={15} />
                      </button>
                    ) : (
                      <div className="doc-delete-confirm">
                        <button
                          type="button"
                          className="btn btn-danger btn-sm"
                          onClick={(e) => handleConfirmDelete(e, doc.id)}
                          aria-label={`Confirm delete ${title}`}
                        >
                          Delete
                        </button>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={handleCancelDelete}
                          aria-label="Cancel delete"
                        >
                          Cancel
                        </button>
                      </div>
                    )}
                  </div>
                </div>

                {isExpanded && (
                  <div className="doc-details-panel">
                    <dl className="doc-meta-grid">
                      <dt>Filename</dt>
                      <dd title={doc.filename}>{doc.filename}</dd>

                      {doc.author && (
                        <>
                          <dt>Author</dt>
                          <dd>{doc.author}</dd>
                        </>
                      )}

                      {doc.subject && (
                        <>
                          <dt>Subject</dt>
                          <dd>{doc.subject}</dd>
                        </>
                      )}

                      <dt>Uploaded</dt>
                      <dd>{formatDate(doc.created_at)}</dd>

                      <dt>Text coverage</dt>
                      <dd>
                        {coverage} ({doc.extracted_pages_count ?? 0}/{doc.page_count ?? 0} pages)
                      </dd>

                      <dt>Figures</dt>
                      <dd>{doc.image_count ?? 0}</dd>

                      <dt>Chunks</dt>
                      <dd>{doc.chunk_count ?? 0}</dd>

                      {(doc.chapter_count > 0 || doc.section_count > 0) && (
                        <>
                          <dt>Structure</dt>
                          <dd>
                            {doc.chapter_count ?? 0} chapters, {doc.section_count ?? 0} sections
                          </dd>
                        </>
                      )}

                      {doc.cleaned_char_count > 0 && (
                        <>
                          <dt>Text chars</dt>
                          <dd>
                            {(doc.raw_char_count || doc.total_chars || 0).toLocaleString()} raw /{' '}
                            {doc.cleaned_char_count.toLocaleString()} cleaned
                          </dd>
                        </>
                      )}

                      <dt>Indexing</dt>
                      <dd className="doc-indexing-val">{doc.indexing_status || 'pending'}</dd>
                    </dl>

                    {doc.error_message && (
                      <p className="doc-detail-error">{doc.error_message}</p>
                    )}

                    {!doc.error_message && warnings.length > 0 && (
                      <p className="doc-detail-note">{warnings[0]}</p>
                    )}

                    <div className="doc-detail-actions">
                      <a
                        href={getDocumentPdfUrl(doc.id)}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="btn btn-secondary btn-sm"
                        title="Open original PDF in a new tab"
                      >
                        <ExternalLink size={13} /> Open PDF
                      </a>

                      {onReprocessDoc && (
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          disabled={isReprocessing}
                          onClick={(e) => handleRetry(e, doc.id)}
                        >
                          <RotateCw size={13} className={isReprocessing ? 'animate-spin' : ''} />
                          {doc.status === 'failed' ? 'Retry Processing' : 'Reprocess'}
                        </button>
                      )}

                      {onReprocessFigures && (
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          disabled={isReprocessingFigs}
                          onClick={(e) => handleFigures(e, doc.id)}
                        >
                          <ImageIcon size={13} className={isReprocessingFigs ? 'animate-spin' : ''} />
                          {isReprocessingFigs ? 'Updating...' : 'Reprocess Figures'}
                        </button>
                      )}
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
