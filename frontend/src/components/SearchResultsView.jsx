import React, { useState } from 'react';
import { Search, Sparkles, Image as ImageIcon, ZoomIn } from 'lucide-react';
import ImageLightboxModal from './ImageLightboxModal';
import { resolveAssetUrl } from '../services/api';

export default function SearchResultsView({ searchData, isSearching, onGenerateNotesForTopic }) {
  const [activeLightboxImage, setActiveLightboxImage] = useState(null);

  if (isSearching) {
    return (
      <div className="card empty-state" role="status" aria-live="polite" style={{ padding: '3.5rem 2rem' }}>
        <div className="loading-spinner-ring" />
        <h3 style={{ fontSize: '1.15rem', color: 'var(--text-primary)', marginTop: '1.25rem' }}>
          Searching Textbook Library...
        </h3>
        <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginTop: '0.35rem' }}>
          Finding relevant passages and page citations...
        </p>
      </div>
    );
  }

  if (!searchData) return null;

  const {
    query,
    total_results,
    results = [],
    textbook_images = [],
    requested_strategy,
    actual_strategy,
    degraded,
    degraded_reason,
    rrf_k,
    search_duration_ms,
    reranking_requested,
    reranking_applied,
    reranking_degraded,
    reranking_reason,
    reranking_duration_ms,
    candidates_before_filter,
    candidates_after_filter,
    filtered_out_count = 0,
    evidence_status,
    evidence_message,
    original_query,
    applied_expansions = [],
    query_variants = [],
    decomposition_applied,
    duplicate_removed_count = 0,
    selected_context_count,
    excluded_context_count = 0,
    estimated_context_tokens,
    context_budget_tokens,
    mmr_applied,
  } = searchData;

  const strategyLabel = (s) => {
    if (s === 'hybrid') return 'Hybrid (RRF)';
    if (s === 'sparse') return 'Keyword (BM25)';
    if (s === 'dense') return 'Semantic (Dense)';
    return s || 'Search';
  };

  return (
    <div className="search-results-container">
      {activeLightboxImage && (
        <ImageLightboxModal
          image={activeLightboxImage}
          onClose={() => setActiveLightboxImage(null)}
        />
      )}

      <div
        className="card"
        style={{
          padding: '1.25rem 1.5rem',
          marginBottom: '1.25rem',
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: '0.75rem',
        }}
      >
        <div>
          <span
            style={{
              fontSize: '0.75rem',
              fontWeight: 700,
              color: 'var(--accent-blue)',
              textTransform: 'uppercase',
              letterSpacing: '0.05em',
            }}
          >
            {strategyLabel(actual_strategy || requested_strategy)} Results
            {reranking_applied ? ' · Reranked' : reranking_requested && reranking_degraded ? ' · Rerank Fallback' : ''}
            {typeof search_duration_ms === 'number' ? ` · ${search_duration_ms} ms` : ''}
          </span>
          <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '0.2rem' }}>
            {total_results} matching excerpt{total_results === 1 ? '' : 's'} for &ldquo;{query}&rdquo;
          </h3>

          {(rrf_k ||
            query_variants.length > 1 ||
            applied_expansions.length > 0 ||
            duplicate_removed_count > 0 ||
            estimated_context_tokens != null ||
            filtered_out_count > 0) && (
            <details className="search-diagnostics-details">
              <summary>Advanced retrieval diagnostics</summary>
              <div className="search-diagnostics-body">
                {original_query && (
                  <span>Original query: <strong>{original_query}</strong></span>
                )}
                {rrf_k && <span>RRF k={rrf_k}</span>}
                {typeof reranking_duration_ms === 'number' && reranking_applied && (
                  <span>Rerank: {reranking_duration_ms} ms</span>
                )}
                {typeof candidates_before_filter === 'number' && filtered_out_count > 0 && (
                  <span>
                    Kept {candidates_after_filter ?? results.length}/{candidates_before_filter} ({filtered_out_count} filtered)
                  </span>
                )}
                {applied_expansions.length > 0 && (
                  <span>
                    Expansions: {applied_expansions.map((e) => `${e.acronym} → ${e.expansion}`).join(', ')}
                  </span>
                )}
                {query_variants.length > 1 && (
                  <span>
                    Variants ({query_variants.length}{decomposition_applied ? ', decomposed' : ''}): {query_variants.join(' | ')}
                  </span>
                )}
                <span>
                  Selected: {selected_context_count ?? results.length} · Excluded: {excluded_context_count} · Duplicates removed: {duplicate_removed_count}
                  {mmr_applied ? ' · MMR' : ''}
                  {estimated_context_tokens != null ? ` · Est. context: ~${estimated_context_tokens}${context_budget_tokens ? `/${context_budget_tokens}` : ''} tok` : ''}
                </span>
              </div>
            </details>
          )}
        </div>

        {results.length > 0 && (
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => onGenerateNotesForTopic && onGenerateNotesForTopic(query)}
          >
            <Sparkles size={14} /> Generate Notes for this Topic
          </button>
        )}
      </div>

      {(degraded && degraded_reason) || (reranking_degraded && reranking_reason) ? (
        <div className="warning-banner" role="status" style={{ marginTop: 0, marginBottom: '1.25rem' }}>
          <div>
            <strong>Degraded Search Mode ({strategyLabel(actual_strategy)})</strong>
            <p>{degraded_reason || reranking_reason}</p>
          </div>
        </div>
      ) : null}

      {evidence_status === 'insufficient_evidence' && (
        <div className="warning-banner" role="status" style={{ marginTop: 0, marginBottom: '1.25rem' }}>
          <div>
            <strong>Insufficient Textbook Evidence</strong>
            <p>
              {evidence_message || 'The selected textbooks do not contain sufficient relevant information for this topic.'}{' '}
              Try uploading a relevant textbook or refining your query.
            </p>
          </div>
        </div>
      )}

      {textbook_images.length > 0 && (
        <div className="card" style={{ padding: '1.25rem', marginBottom: '1.25rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.9rem' }}>
            <ImageIcon size={16} style={{ color: 'var(--accent-blue)' }} />
            <h4 style={{ fontSize: '0.95rem', fontWeight: 700, color: 'var(--text-primary)', margin: 0 }}>
              Textbook Figures on Matching Pages ({textbook_images.length})
            </h4>
          </div>
          <div className="note-visuals-row">
            {textbook_images.map((img) => {
              const fullSrc = resolveAssetUrl(img.image_url);
              return (
                <div
                  key={img.id}
                  className="note-visual-item"
                  onClick={() => setActiveLightboxImage(img)}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      setActiveLightboxImage(img);
                    }
                  }}
                >
                  <div className="note-visual-img-wrap">
                    <img
                      src={fullSrc}
                      alt={img.caption || `Page ${img.page_number} Figure`}
                      className="note-visual-img"
                      loading="lazy"
                      onError={(e) => {
                        e.currentTarget.style.visibility = 'hidden';
                      }}
                    />
                    <div className="note-visual-overlay">
                      <ZoomIn size={18} />
                      <span>Zoom</span>
                    </div>
                    <span className="badge badge-page-tag note-visual-badge">
                      Page {img.page_number}
                    </span>
                  </div>
                  <div className="note-visual-info">
                    <span className="note-visual-caption">
                      {img.original_caption || img.caption || `Figure on Page ${img.page_number}`}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {results.length === 0 ? (
        <div className="card empty-state" style={{ padding: '3rem 2rem' }}>
          <Search size={36} className="text-secondary" />
          <h4 style={{ fontSize: '1.1rem', color: 'var(--text-primary)', marginTop: '0.75rem' }}>
            No Matching Passages Found
          </h4>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.875rem', marginTop: '0.25rem' }}>
            Try rephrasing your question or selecting another textbook.
          </p>
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          {results.map((r, idx) => (
            <div key={r.chunk_id || idx} className="card source-chunk-item" style={{ padding: '1.25rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.55rem', flexWrap: 'wrap', gap: '0.5rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
                  <span className="badge badge-page-tag">
                    {r.page_start && r.page_end && r.page_start !== r.page_end
                      ? `Pages ${r.page_start}–${r.page_end}`
                      : `Page ${r.page_number}`}
                  </span>
                  {r.chapter_title && (
                    <span className="p2b-context-tag" title={r.chapter_title}>
                      {r.chapter_title}
                    </span>
                  )}
                  <span style={{ fontSize: '0.84rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                    {r.document_name}
                  </span>
                </div>
                <span style={{ fontSize: '0.74rem', color: 'var(--text-tertiary)' }}>
                  Rank #{idx + 1} · {strategyLabel(actual_strategy || requested_strategy)}
                </span>
              </div>

              <p style={{ fontSize: '0.92rem', lineHeight: '1.65', color: 'var(--text-secondary)', margin: 0 }}>
                {r.text}
              </p>

              <details className="search-diagnostics-details">
                <summary>Ranking signals &amp; chunk metadata</summary>
                <div className="search-diagnostics-body">
                  {r.reranker_score != null && (
                    <span>Rerank logit: <strong>{r.reranker_score.toFixed(2)}</strong>{r.reranker_rank != null ? ` (#${r.reranker_rank})` : ''}</span>
                  )}
                  {r.reranker_truncated && <span>truncated</span>}
                  {r.rrf_score != null && (
                    <span>RRF: <strong>{r.rrf_score.toFixed(4)}</strong></span>
                  )}
                  {r.dense_similarity != null && (
                    <span>Cosine: <strong>{r.dense_similarity.toFixed(3)}</strong>{r.dense_rank != null ? ` (#${r.dense_rank})` : ''}</span>
                  )}
                  {r.sparse_score != null && (
                    <span>BM25: <strong>{r.sparse_score.toFixed(2)}</strong>{r.sparse_rank != null ? ` (#${r.sparse_rank})` : ''}</span>
                  )}
                  <span style={{ fontFamily: 'var(--font-mono)' }}>{r.chunk_id}</span>
                  <span style={{ width: '100%', fontStyle: 'italic' }}>
                    Note: These are ranking signals used to order passages, not factual accuracy percentages.
                  </span>
                </div>
              </details>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
