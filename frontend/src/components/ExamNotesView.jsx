import React, { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import {
  BookOpen, Sparkles, Copy, Check, ChevronDown, ChevronUp,
  FileText, Lightbulb, Workflow, Target, Zap, Bookmark, AlertCircle, Layers,
  Image as ImageIcon, ZoomIn, Globe, ExternalLink
} from 'lucide-react';
import ImageLightboxModal from './ImageLightboxModal';
import { fetchPageHighlight, getDocumentPdfUrl, resolveAssetUrl } from '../services/api';

const REMARK_PLUGINS = [[remarkMath, { singleDollarTextMath: true }]];
const REHYPE_PLUGINS = [[rehypeKatex, { trust: false, strict: 'ignore', throwOnError: false }]];

const MODE_LABELS = {
  standard: 'EXAM STUDY GUIDE',
  exam_2: '2-MARK EXAM ANSWER',
  exam_5: '5-MARK EXAM ANSWER',
  exam_10: '10-MARK EXAM ANSWER',
  concept: 'CONCEPT EXPLANATION',
  revision: 'QUICK REVISION',
  comparison: 'COMPARISON ANSWER',
};

function parseMarkdownBlocks(markdown) {
  if (!markdown) return [];
  const lines = markdown.split(/\r?\n/);
  const blocks = [];
  let buf = [];
  let i = 0;

  const isTableSep = (line) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(line);
  const splitRow = (line) =>
    line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());

  const flushText = () => {
    if (buf.length > 0) {
      blocks.push({ type: 'md', content: buf.join('\n') });
      buf = [];
    }
  };

  while (i < lines.length) {
    if (
      i + 1 < lines.length &&
      lines[i].includes('|') &&
      isTableSep(lines[i + 1]) &&
      !lines[i].trim().startsWith('```')
    ) {
      flushText();
      const headers = splitRow(lines[i]);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes('|') && lines[i].trim() !== '') {
        rows.push(splitRow(lines[i]));
        i += 1;
      }
      blocks.push({ type: 'table', headers, rows });
    } else {
      buf.push(lines[i]);
      i += 1;
    }
  }
  flushText();
  return blocks;
}

function SafeMarkdownContent({ content }) {
  const blocks = parseMarkdownBlocks(content || '');
  return (
    <>
      {blocks.map((blk, idx) =>
        blk.type === 'table' ? (
          <div key={idx} style={{ overflowX: 'auto', margin: '0.75rem 0' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.88rem' }}>
              <thead>
                <tr>
                  {blk.headers.map((h, hi) => (
                    <th
                      key={hi}
                      style={{
                        textAlign: 'left',
                        padding: '0.55rem 0.7rem',
                        borderBottom: '1px solid var(--border-color, rgba(148,163,184,0.35))',
                        color: 'var(--text-primary)',
                        fontWeight: 700,
                      }}
                    >
                      <ReactMarkdown
                        remarkPlugins={REMARK_PLUGINS}
                        rehypePlugins={REHYPE_PLUGINS}
                        components={{ p: ({ children }) => <>{children}</> }}
                      >
                        {h}
                      </ReactMarkdown>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {blk.rows.map((row, ri) => (
                  <tr key={ri}>
                    {row.map((cell, ci) => (
                      <td
                        key={ci}
                        style={{
                          padding: '0.5rem 0.7rem',
                          borderBottom: '1px solid rgba(148,163,184,0.18)',
                          verticalAlign: 'top',
                          color: 'var(--text-secondary)',
                        }}
                      >
                        <ReactMarkdown
                          remarkPlugins={REMARK_PLUGINS}
                          rehypePlugins={REHYPE_PLUGINS}
                          components={{ p: ({ children }) => <>{children}</> }}
                        >
                          {cell}
                        </ReactMarkdown>
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <ReactMarkdown
            key={idx}
            remarkPlugins={REMARK_PLUGINS}
            rehypePlugins={REHYPE_PLUGINS}
          >
            {blk.content}
          </ReactMarkdown>
        )
      )}
    </>
  );
}

export default function ExamNotesView({ notesData, isGenerating, onGenerateAgain }) {
  const [copiedAll, setCopiedAll] = useState(false);
  const [copiedSection, setCopiedSection] = useState(null);
  const [showSourcesDrawer, setShowSourcesDrawer] = useState(false);
  const [showVerificationDrawer, setShowVerificationDrawer] = useState(false);
  const [selectedEvidence, setSelectedEvidence] = useState(null);
  const [highlightState, setHighlightState] = useState(null);
  const [activeLightboxImage, setActiveLightboxImage] = useState(null);
  const [visualTab, setVisualTab] = useState('all'); // 'all' | 'textbook' | 'web'

  if (isGenerating) {
    return (
      <div className="card empty-state" style={{ padding: '4rem 2rem' }}>
        <div className="loading-spinner-ring" />
        <h3 style={{ fontSize: '1.25rem', marginTop: '1.5rem', marginBottom: '0.5rem', color: 'var(--text-primary)' }}>
          Synthesizing Exam Notes...
        </h3>
        <div style={{ maxWidth: '420px', textAlign: 'left', margin: '1rem auto 0', fontSize: '0.875rem', color: 'var(--text-secondary)' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.5rem' }}>
            <span style={{ color: 'var(--status-success-text)' }}>✓</span>
            <span>1. Searched ChromaDB Vector Database</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.5rem' }}>
            <span style={{ color: 'var(--status-success-text)' }}>✓</span>
            <span>2. Retrieved matching textbook chunks & page numbers</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontWeight: 600, color: 'var(--accent-primary)' }}>
            <span className="animate-spin">⟳</span>
            <span>3. Generating grounded exam notes with Gemini...</span>
          </div>
        </div>
      </div>
    );
  }

  if (!notesData) {
    return null;
  }

  const {
    document_name,
    source_pages = [],
    retrieved_chunks_count,
    notes_markdown,
    sections,
    retrieved_chunks = [],
    textbook_images = [],
    web_images = [],
    evidence_status,
    evidence_message,
    degraded,
    degraded_reason,
    reranking_applied,
    reranking_degraded,
    reranking_reason,
    duplicate_removed_count = 0,
    estimated_context_tokens,
    context_budget_tokens,
    query_variants = [],
    answer_mode = 'standard',
    prompt_version,
    model_used,
    generation_duration_ms,
    word_count,
    token_usage,
    validation_status,
    validation_warnings = [],
    partial_evidence,
    partial_evidence_warning,
    source_references = [],
    citation_verification = null,
  } = notesData;

  const handleOpenCitation = async (sourceId) => {
    const chunk = retrieved_chunks.find(
      (c) => String(c.chunk_id || '').toLowerCase() === String(sourceId || '').toLowerCase()
    );
    if (!chunk) return;
    setSelectedEvidence(chunk);
    setHighlightState({ loading: true });
    if (chunk.document_id && chunk.page_number) {
      try {
        const hl = await fetchPageHighlight(chunk.document_id, chunk.page_number, chunk.text);
        setHighlightState({ loading: false, ...hl });
      } catch {
        setHighlightState({ loading: false, highlight_status: 'unavailable', reason: 'Source highlight lookup failed.' });
      }
    } else {
      setHighlightState({ loading: false, highlight_status: 'unavailable', reason: 'No PDF page reference available.' });
    }
  };

  const verSummary = citation_verification?.summary || null;
  const verClaims = citation_verification?.claims || [];
  const badgeColorForClaim = (status) => {
    if (status === 'supported') return 'var(--status-success-text)';
    if (status === 'contradicted' || status === 'invalid_citation') return '#ef4444';
    if (status === 'missing_citation' || status === 'partially_supported' || status === 'unsupported') return '#f59e0b';
    return 'var(--text-tertiary)';
  };

  if (evidence_status === 'insufficient_evidence' && (!notes_markdown || !notes_markdown.trim())) {
    return (
      <div className="card empty-state" role="status" style={{ padding: '3rem 2rem' }}>
        <AlertCircle size={36} style={{ color: 'var(--accent-primary)' }} />
        <h3 style={{ fontSize: '1.15rem', color: 'var(--text-primary)', marginTop: '0.85rem' }}>
          Insufficient Textbook Evidence
        </h3>
        <p style={{ maxWidth: '480px', margin: '0.5rem auto 0', color: 'var(--text-secondary)', fontSize: '0.9rem', lineHeight: '1.6' }}>
          {evidence_message || 'The selected textbooks do not contain sufficient relevant information for this topic.'}
        </p>
        <p style={{ maxWidth: '460px', margin: '0.45rem auto 0', color: 'var(--text-tertiary)', fontSize: '0.82rem' }}>
          No AI notes were generated to avoid unsupported claims. Try uploading a relevant textbook, switching to all textbooks, or refining your topic.
        </p>
      </div>
    );
  }

  const totalVisualsCount = textbook_images.length + web_images.length;
  const filteredVisuals = visualTab === 'textbook'
    ? textbook_images
    : visualTab === 'web'
    ? web_images
    : [...textbook_images, ...web_images];

  const handleCopyAll = () => {
    navigator.clipboard.writeText(notes_markdown);
    setCopiedAll(true);
    setTimeout(() => setCopiedAll(false), 2000);
  };

  const handleCopyText = (text, sectionName) => {
    navigator.clipboard.writeText(text);
    setCopiedSection(sectionName);
    setTimeout(() => setCopiedSection(null), 2000);
  };

  // Section definition config for pure Apple glass card layout
  const sectionCards = [
    {
      id: 'definition',
      title: 'Definition',
      icon: <BookOpen size={18} className="section-icon" />,
      content: sections?.definition,
    },
    {
      id: 'explanation',
      title: 'Explanation',
      icon: <Lightbulb size={18} className="section-icon" />,
      content: sections?.explanation,
    },
    {
      id: 'important_concepts',
      title: 'Important Concepts',
      icon: <Layers size={18} className="section-icon" />,
      content: sections?.important_concepts,
    },
    {
      id: 'working_process',
      title: 'Working / Process',
      icon: <Workflow size={18} className="section-icon" />,
      content: sections?.working_process,
    },
    {
      id: 'example',
      title: 'Example',
      icon: <Bookmark size={18} className="section-icon" />,
      content: sections?.example,
    },
    {
      id: 'exam_points',
      title: 'Important Exam Points',
      icon: <Target size={18} className="section-icon" />,
      content: sections?.exam_points,
    },
    {
      id: 'quick_revision',
      title: 'Quick Revision Summary',
      icon: <Zap size={18} className="section-icon" />,
      content: sections?.quick_revision,
      highlightCard: true
    },
    {
      id: 'sources',
      title: 'Source Pages',
      icon: <FileText size={18} className="section-icon" />,
      content: sections?.sources || (source_pages.length > 0 ? `Information sourced from: ${source_pages.map(p => `**Page ${p}**`).join(', ')} of \`${document_name}\`.` : ''),
    }
  ];

  const hasParsedSections = sections && Object.values(sections).some(s => s && s.trim().length > 0);

  return (
    <div className="notes-container">
      {/* Lightbox Modal */}
      {activeLightboxImage && (
        <ImageLightboxModal
          image={activeLightboxImage}
          onClose={() => setActiveLightboxImage(null)}
        />
      )}

      {/* Degraded Retrieval / Reranker Warning */}
      {(degraded && degraded_reason) || (reranking_degraded && reranking_reason) ? (
        <div className="warning-banner" role="status" style={{ marginTop: 0, marginBottom: '1.25rem' }}>
          <div>
            <strong>Retrieval Notice</strong>
            <p>{degraded_reason || reranking_reason}</p>
          </div>
        </div>
      ) : null}

      {/* Partial Evidence or Validation Warnings */}
      {partial_evidence && partial_evidence_warning && (
        <div className="warning-banner" role="status" style={{ marginTop: 0, marginBottom: '1rem' }}>
          <div>
            <strong>Partial Textbook Evidence</strong>
            <p>{partial_evidence_warning}</p>
          </div>
        </div>
      )}

      {validation_warnings.length > 0 && (
        <div className="warning-banner" role="status" style={{ marginTop: 0, marginBottom: '1rem' }}>
          <div>
            <strong>Output Notice</strong>
            <p>{validation_warnings.join(' ')}</p>
          </div>
        </div>
      )}

      {/* Top Notes Meta & Actions Banner */}
      <div className="notes-hero-card">
        <div className="notes-hero-left">
          <span className="badge badge-primary-subtle">{MODE_LABELS[answer_mode] || 'EXAM STUDY GUIDE'}</span>
          <h2 className="notes-topic-title">{notesData.topic}</h2>
          <div className="notes-meta-row">
            <span className="notes-meta-item">
              <FileText size={14} /> Textbook: <strong>{document_name}</strong>
            </span>
            <span className="meta-dot">•</span>
            <span className="notes-meta-item">
              Pages Cited:{' '}
              {source_pages.map((p) => (
                <span key={p} className="badge badge-page-tag">
                  Page {p}
                </span>
              ))}
            </span>
            <span className="meta-dot">•</span>
            <span className="notes-meta-item">
              {retrieved_chunks_count} chunks analyzed
              {reranking_applied ? ' (reranked)' : ''}
            </span>
            {typeof word_count === 'number' && word_count > 0 && (
              <>
                <span className="meta-dot">•</span>
                <span className="notes-meta-item">{word_count} words</span>
              </>
            )}
            {totalVisualsCount > 0 && (
              <>
                <span className="meta-dot">•</span>
                <span className="notes-meta-item" style={{ color: 'var(--accent-primary)', fontWeight: 600 }}>
                  <ImageIcon size={14} /> {totalVisualsCount} diagrams attached
                </span>
              </>
            )}
          </div>
          {(model_used || prompt_version || generation_duration_ms != null || token_usage) && (
            <details style={{ marginTop: '0.45rem', fontSize: '0.75rem', color: 'var(--text-tertiary)' }}>
              <summary style={{ cursor: 'pointer', fontWeight: 600 }}>Generation diagnostics</summary>
              <div style={{ marginTop: '0.3rem', display: 'flex', flexWrap: 'wrap', gap: '0.75rem' }}>
                {prompt_version && <span>Prompt: {prompt_version}</span>}
                {model_used && <span>Model: {model_used}</span>}
                {generation_duration_ms != null && <span>Latency: {generation_duration_ms} ms</span>}
                {validation_status && <span>Validation: {validation_status}</span>}
                {token_usage && (
                  <span>
                    Tokens (provider): in={token_usage.input_tokens ?? '?'} / out={token_usage.output_tokens ?? '?'} / total={token_usage.total_tokens ?? '?'}
                  </span>
                )}
                {source_references.length > 0 && (
                  <span>Sources: {source_references.length} verified excerpt(s)</span>
                )}
              </div>
            </details>
          )}
        </div>

        <div className="notes-hero-actions">
          {onGenerateAgain && (
            <button
              className="btn btn-secondary btn-sm"
              onClick={onGenerateAgain}
              disabled={isGenerating}
            >
              <Sparkles size={14} /> Regenerate
            </button>
          )}
          <button
            className="btn btn-secondary btn-sm"
            onClick={() => setShowSourcesDrawer(!showSourcesDrawer)}
          >
            {showSourcesDrawer ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
            {showSourcesDrawer ? 'Hide Excerpts' : 'View Excerpts'}
          </button>

          <button className="btn btn-primary btn-sm" onClick={handleCopyAll}>
            {copiedAll ? <Check size={14} /> : <Copy size={14} />}
            {copiedAll ? 'Copied Notes' : 'Copy All'}
          </button>
        </div>
      </div>

      {/* Source Evidence & PDF Highlight Drawer */}
      {selectedEvidence && (
        <div className="card" style={{ padding: '1.1rem 1.25rem', marginBottom: '1rem', border: '1px solid var(--accent-blue)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '0.75rem', flexWrap: 'wrap' }}>
            <div>
              <span className="badge badge-page-tag">
                Physical PDF Page {selectedEvidence.page_number}
                {selectedEvidence.printed_page_labels?.length > 0
                  ? ` · Printed: ${selectedEvidence.printed_page_labels.join(', ')}`
                  : ''}
              </span>
              <strong style={{ marginLeft: '0.5rem', color: 'var(--text-primary)' }}>
                {selectedEvidence.document_name}
              </strong>
              {(selectedEvidence.chapter_title || selectedEvidence.section_title) && (
                <div style={{ fontSize: '0.78rem', color: 'var(--text-tertiary)', marginTop: '0.25rem' }}>
                  {[selectedEvidence.chapter_title, selectedEvidence.section_title].filter(Boolean).join(' › ')}
                </div>
              )}
            </div>
            <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
              {selectedEvidence.document_id && (
                <a
                  href={getDocumentPdfUrl(selectedEvidence.document_id, selectedEvidence.page_number)}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn btn-primary btn-sm"
                >
                  <ExternalLink size={13} /> Open PDF Page
                </a>
              )}
              <button className="btn btn-secondary btn-sm" onClick={() => setSelectedEvidence(null)}>
                Close
              </button>
            </div>
          </div>
          <p style={{ marginTop: '0.65rem', marginBottom: '0.45rem', fontSize: '0.88rem', lineHeight: 1.6, color: 'var(--text-secondary)' }}>
            {selectedEvidence.text}
          </p>
          <div style={{ fontSize: '0.75rem', color: 'var(--text-tertiary)' }}>
            ID: <code>{selectedEvidence.chunk_id}</code>
            {' · '}
            Highlight:{' '}
            {highlightState?.loading
              ? 'locating coordinates...'
              : highlightState?.highlight_status === 'exact_match'
              ? `Exact match (${highlightState.rects?.length || 0} region(s))`
              : highlightState?.highlight_status === 'approximate_match'
              ? `Approximate match (${highlightState.rects?.length || 0} region(s))`
              : `Unavailable (${highlightState?.reason || 'showing source text fallback'})`}
          </div>
        </div>
      )}

      {/* Claim-Level Citation Verification Summary & Drawer */}
      {citation_verification && citation_verification.verification_requested && verSummary && (
        <div className="card" style={{ padding: '0.9rem 1.2rem', marginBottom: '1rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.5rem' }}>
            <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
              <strong style={{ color: 'var(--text-primary)' }}>
                {citation_verification.verification_status === 'unavailable' || citation_verification.verification_status === 'timeout'
                  ? 'Verification unavailable'
                  : 'Claim-level evidence check'}
              </strong>
              {' · '}
              <span style={{ color: 'var(--status-success-text)', fontWeight: 600 }}>
                {verSummary.supported_claims} supported
              </span>
              {verSummary.partially_supported_claims > 0 && ` · ${verSummary.partially_supported_claims} partial`}
              {verSummary.contradicted_claims > 0 && (
                <span style={{ color: '#ef4444', fontWeight: 600 }}>
                  {` · ${verSummary.contradicted_claims} conflicting`}
                </span>
              )}
              {(verSummary.unsupported_claims + verSummary.uncertain_claims + verSummary.invalid_citation_claims) > 0 &&
                ` · ${verSummary.unsupported_claims + verSummary.uncertain_claims + verSummary.invalid_citation_claims} need verification`}
              {verSummary.missing_citation_claims > 0 && ` · ${verSummary.missing_citation_claims} missing citation`}
              {citation_verification.verification_duration_ms != null && ` · ${citation_verification.verification_duration_ms} ms`}
            </div>
            <button
              className="btn btn-secondary btn-sm"
              onClick={() => setShowVerificationDrawer(!showVerificationDrawer)}
            >
              {showVerificationDrawer ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
              {showVerificationDrawer ? 'Hide Claims' : `Inspect Claims (${verClaims.length})`}
            </button>
          </div>
          {citation_verification.verification_reason && (
            <div style={{ fontSize: '0.78rem', color: '#f59e0b', marginTop: '0.35rem' }}>
              {citation_verification.verification_reason}
            </div>
          )}
          <div style={{ fontSize: '0.72rem', color: 'var(--text-tertiary)', marginTop: '0.3rem' }}>
            {verSummary.disclaimer}
          </div>
          {showVerificationDrawer && (
            <div style={{ marginTop: '0.75rem', display: 'flex', flexDirection: 'column', gap: '0.55rem' }}>
              {verClaims.map((clm) => (
                <div key={clm.claim_id} className="source-chunk-item" style={{ padding: '0.65rem 0.85rem' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap', marginBottom: '0.25rem' }}>
                    <span style={{ fontSize: '0.74rem', fontWeight: 700, color: badgeColorForClaim(clm.verification_status) }}>
                      {clm.student_label}
                    </span>
                    <div style={{ display: 'flex', gap: '0.35rem', flexWrap: 'wrap' }}>
                      {(clm.valid_source_ids || []).map((sid) => {
                        const ref = retrieved_chunks.find(
                          (c) => String(c.chunk_id || '').toLowerCase() === String(sid || '').toLowerCase()
                        );
                        const pageLabel = ref?.source_pages?.length > 1
                          ? `pp. ${Math.min(...ref.source_pages)}–${Math.max(...ref.source_pages)}`
                          : ref?.page_number
                          ? `p. ${ref.page_number}`
                          : sid;
                        return (
                          <button
                            key={sid}
                            type="button"
                            className="badge badge-page-tag"
                            style={{ cursor: 'pointer', border: 'none' }}
                            onClick={() => handleOpenCitation(sid)}
                            title={`Open textbook source (${sid})`}
                          >
                            {pageLabel}
                          </button>
                        );
                      })}
                      {(clm.invalid_source_ids || []).map((sid) => (
                        <span key={sid} style={{ fontSize: '0.7rem', color: '#ef4444' }}>
                          invalid: {sid}
                        </span>
                      ))}
                    </div>
                  </div>
                  <div style={{ fontSize: '0.84rem', color: 'var(--text-secondary)' }}>{clm.text}</div>
                  {clm.nli_scores && (
                    <details style={{ marginTop: '0.25rem', fontSize: '0.7rem', color: 'var(--text-tertiary)' }}>
                      <summary style={{ cursor: 'pointer' }}>NLI diagnostics</summary>
                      <span>
                        entailment={clm.nli_scores.entailment} · neutral={clm.nli_scores.neutral} · contradiction={clm.nli_scores.contradiction}
                        {clm.truncated ? ' · truncated' : ''}
                        {clm.conflict_detected ? ' · conflict detected' : ''}
                      </span>
                    </details>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Collapsible Source Chunks Drawer */}
      {showSourcesDrawer && retrieved_chunks && (
        <div className="sources-drawer card">
          <div className="sources-drawer-header">
            <h4 style={{ fontSize: '0.9rem', color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
              <FileText size={16} /> Verified Textbook Grounding Chunks ({retrieved_chunks.length})
            </h4>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-tertiary)' }}>
              {duplicate_removed_count > 0 ? `${duplicate_removed_count} duplicate(s) removed · ` : ''}
              {estimated_context_tokens != null ? `Est. ~${estimated_context_tokens}${context_budget_tokens ? `/${context_budget_tokens}` : ''} tok · ` : ''}
              {query_variants.length > 1 ? `${query_variants.length} query variants` : 'Retrieved from textbook index'}
            </span>
          </div>
          <div className="sources-chunks-list">
            {retrieved_chunks.map((c, i) => (
              <div key={i} className="source-chunk-item">
                <div className="source-chunk-meta">
                  <span className="badge badge-page-tag">Page {c.page_number}</span>
                  <span className="source-relevance">Relevance: {c.relevance_percentage}</span>
                  {c.section_title && <span className="source-chunk-id">{c.section_title}</span>}
                </div>
                <p className="source-chunk-text">{c.text}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Visual Learning & Diagram Carousel Card */}
      {totalVisualsCount > 0 && (
        <div className="card note-visual-card">
          <div className="note-visual-header">
            <div className="note-visual-title-group">
              <div className="note-visual-icon-wrap">
                <ImageIcon size={20} />
              </div>
              <div>
                <h3 style={{ fontSize: '1.05rem', fontWeight: 700, color: 'var(--text-primary)', margin: 0 }}>
                  Illustrative Diagrams & Visuals
                </h3>
                <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                  Visual representations from textbook cited pages & web educational repositories
                </span>
              </div>
            </div>

            {/* Visuals Filter Pills */}
            <div className="visuals-filter-pills">
              <button
                className={`filter-pill ${visualTab === 'all' ? 'active' : ''}`}
                onClick={() => setVisualTab('all')}
              >
                All ({totalVisualsCount})
              </button>
              {textbook_images.length > 0 && (
                <button
                  className={`filter-pill ${visualTab === 'textbook' ? 'active' : ''}`}
                  onClick={() => setVisualTab('textbook')}
                >
                  <BookOpen size={12} /> Textbook ({textbook_images.length})
                </button>
              )}
              {web_images.length > 0 && (
                <button
                  className={`filter-pill ${visualTab === 'web' ? 'active' : ''}`}
                  onClick={() => setVisualTab('web')}
                >
                  <Globe size={12} /> Web ({web_images.length})
                </button>
              )}
            </div>
          </div>

          <div className="note-visuals-row">
            {filteredVisuals.map((vImg) => {
              const isTb = Boolean(vImg.document_id || vImg.page_number);
              const rawSrc = vImg.thumbnail_url || vImg.image_url || '';
              const fullSrc = resolveAssetUrl(rawSrc);

              return (
                <div
                  key={vImg.id}
                  className="note-visual-item"
                  onClick={() => setActiveLightboxImage(vImg)}
                >
                  <div className="note-visual-img-wrap">
                    <img
                      src={fullSrc}
                      alt={vImg.title || vImg.caption || 'Diagram'}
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
                    <span className={`badge ${isTb ? 'badge-page-tag' : 'badge-primary-subtle'} note-visual-badge`}>
                      {isTb ? `Page ${vImg.page_number}` : (vImg.source_name || 'Web')}
                    </span>
                  </div>
                  <div className="note-visual-info">
                    <span className="note-visual-caption">
                      {vImg.title || vImg.caption || `Diagram on Page ${vImg.page_number}`}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Render Distinct Section Cards */}
      {hasParsedSections ? (
        <div className="notes-sections-grid">
          {sectionCards
            .filter((sc) => sc.content && sc.content.trim().length > 0)
            .map((sc) => (
              <div
                key={sc.id}
                className={`note-section-card ${sc.highlightCard ? 'highlight-section' : ''}`}
                id={`section-${sc.id}`}
              >
                <div className="note-section-header">
                  <div className="note-section-title-group">
                    {sc.icon}
                    <h3>{sc.title}</h3>
                  </div>

                  <button
                    className="btn-icon"
                    onClick={() => handleCopyText(sc.content, sc.id)}
                    title={`Copy ${sc.title}`}
                  >
                    {copiedSection === sc.id ? <Check size={14} className="text-success" /> : <Copy size={14} />}
                  </button>
                </div>

                <div className="markdown-body note-section-content">
                  <SafeMarkdownContent content={sc.content} />
                </div>
              </div>
            ))}
        </div>
      ) : (
        /* Mode-specific or fallback single card supporting Markdown pipe tables safely */
        <div className="card note-single-card">
          <div className="markdown-body">
            <SafeMarkdownContent content={notes_markdown} />
          </div>
        </div>
      )}
    </div>
  );
}
