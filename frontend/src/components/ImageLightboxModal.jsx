import React, { useState, useEffect, useRef } from 'react';
import ReactMarkdown from 'react-markdown';
import {
  X, ZoomIn, ZoomOut, RotateCcw, ExternalLink, Download,
  Copy, Check, BookOpen, Globe, Info, AlertCircle, Sparkles, ShieldAlert
} from 'lucide-react';
import { resolveAssetUrl, getDocumentPdfUrl, explainFigure } from '../services/api';

export default function ImageLightboxModal({ image, onClose }) {
  const [zoomLevel, setZoomLevel] = useState(1);
  const [copiedUrl, setCopiedUrl] = useState(false);
  const [imageError, setImageError] = useState(false);

  // Phase 6: Explicit user-triggered multimodal diagram explanation
  const [showExplainPanel, setShowExplainPanel] = useState(false);
  const [explainConsent, setExplainConsent] = useState(false);
  const [explaining, setExplaining] = useState(false);
  const [explanation, setExplanation] = useState(null);
  const [explainError, setExplainError] = useState(null);
  const requestIdRef = useRef(0);
  const closeBtnRef = useRef(null);

  useEffect(() => {
    if (image) {
      closeBtnRef.current?.focus();
    }
  }, [image]);

  useEffect(() => {
    requestIdRef.current += 1;
    setImageError(false);
    setZoomLevel(1);
    setShowExplainPanel(false);
    setExplainConsent(false);
    setExplaining(false);
    setExplanation(null);
    setExplainError(null);
  }, [image?.id, image?.image_url, image?.thumbnail_url]);

  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [onClose]);

  if (!image) return null;

  const isTextbookImage = Boolean(image.document_id || image.page_number) && !image.is_external;
  const rawUrl = image.image_url || image.thumbnail_url || '';
  const fullSrc = resolveAssetUrl(rawUrl);
  const pdfPageUrl = isTextbookImage && image.document_id
    ? getDocumentPdfUrl(image.document_id, image.page_number)
    : null;

  const handleZoomIn = () => setZoomLevel((prev) => Math.min(prev + 0.3, 3));
  const handleZoomOut = () => setZoomLevel((prev) => Math.max(prev - 0.3, 0.5));
  const handleResetZoom = () => setZoomLevel(1);

  const handleCopyLink = () => {
    navigator.clipboard.writeText(fullSrc);
    setCopiedUrl(true);
    setTimeout(() => setCopiedUrl(false), 2000);
  };

  const handleDownload = () => {
    const link = document.createElement('a');
    link.href = fullSrc;
    link.download = `diagram_${image.title || 'textbook_figure'}.png`;
    link.target = '_blank';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const handleExplainFigure = async () => {
    if (!image.id || !explainConsent || explaining) return;
    const reqId = ++requestIdRef.current;
    setExplaining(true);
    setExplainError(null);
    try {
      const res = await explainFigure(image.id, {
        consentExternalTransfer: true,
      });
      if (reqId === requestIdRef.current) {
        setExplanation(res);
      }
    } catch (err) {
      if (reqId === requestIdRef.current) {
        setExplainError(err.message || 'Failed to explain diagram.');
      }
    } finally {
      if (reqId === requestIdRef.current) {
        setExplaining(false);
      }
    }
  };

  const captionText = image.original_caption || image.caption || image.description || '';

  return (
    <div className="lightbox-overlay" onClick={onClose} role="presentation">
      <div
        className="lightbox-container"
        role="dialog"
        aria-modal="true"
        aria-label={image.title || (isTextbookImage ? `Textbook Figure Page ${image.page_number}` : 'Educational Visual')}
        onClick={(e) => e.stopPropagation()}
        style={{ maxHeight: '92vh', display: 'flex', flexDirection: 'column' }}
      >
        {/* Header Bar */}
        <div className="lightbox-header">
          <div className="lightbox-title-wrap">
            <span className={`badge ${isTextbookImage ? 'badge-active-book' : 'badge-primary-subtle'}`}>
              {isTextbookImage ? (
                <>
                  <BookOpen size={12} /> From your textbook • Page {image.page_number}
                  {image.figure_number ? ` • Fig. ${image.figure_number}` : ''}
                </>
              ) : (
                <>
                  <Globe size={12} /> External reference • {image.source_name || 'Web Visual'}
                </>
              )}
            </span>
            <h3 className="lightbox-title">
              {image.title || (isTextbookImage ? `Textbook Figure (Page ${image.page_number})` : 'Educational Visual')}
            </h3>
          </div>

          <div className="lightbox-actions">
            {isTextbookImage && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setShowExplainPanel((v) => !v)}
                title="Explain this single diagram using Gemini vision (opt-in)"
              >
                <Sparkles size={14} /> Explain This Diagram
              </button>
            )}

            {pdfPageUrl && (
              <a
                href={pdfPageUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="btn btn-secondary btn-sm"
                title="Open original PDF page"
              >
                <ExternalLink size={14} /> Open PDF Page
              </a>
            )}

            {/* Zoom Controls */}
            <div className="lightbox-zoom-group">
              <button
                className="btn-icon"
                onClick={handleZoomOut}
                disabled={zoomLevel <= 0.5}
                title="Zoom Out"
              >
                <ZoomOut size={16} />
              </button>
              <span className="lightbox-zoom-label">{Math.round(zoomLevel * 100)}%</span>
              <button
                className="btn-icon"
                onClick={handleZoomIn}
                disabled={zoomLevel >= 3}
                title="Zoom In"
              >
                <ZoomIn size={16} />
              </button>
              {zoomLevel !== 1 && (
                <button
                  className="btn-icon"
                  onClick={handleResetZoom}
                  title="Reset Zoom"
                >
                  <RotateCcw size={15} />
                </button>
              )}
            </div>

            <button
              className="btn-icon"
              onClick={handleCopyLink}
              title="Copy Image Link"
            >
              {copiedUrl ? <Check size={16} className="text-success" /> : <Copy size={16} />}
            </button>

            <button
              className="btn-icon"
              onClick={handleDownload}
              title="Download Image"
            >
              <Download size={16} />
            </button>

            {image.source_url && /^https?:\/\//i.test(image.source_url) && (
              <a
                href={image.source_url}
                target="_blank"
                rel="noopener noreferrer"
                className="btn-icon"
                title="Open Source in New Tab"
              >
                <ExternalLink size={16} />
              </a>
            )}

            <button
              ref={closeBtnRef}
              className="btn-icon btn-close-modal"
              onClick={onClose}
              aria-label="Close figure preview"
              title="Close (Esc)"
            >
              <X size={18} />
            </button>
          </div>
        </div>

        {/* Main Image Stage */}
        <div className="lightbox-stage" style={{ flex: 1, minHeight: '220px', overflow: 'auto' }}>
          {imageError || !fullSrc ? (
            <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '0.6rem', color: 'var(--text-secondary)', padding: '2rem', textAlign: 'center' }}>
              <AlertCircle size={32} />
              <p style={{ margin: 0, fontSize: '0.95rem' }}>Unable to load this image. The source may be unavailable.</p>
            </div>
          ) : (
            <div
              className="lightbox-image-wrapper"
              style={{
                transform: `scale(${zoomLevel})`,
                transition: 'transform 0.2s cubic-bezier(0.16, 1, 0.3, 1)'
              }}
            >
              <img
                src={fullSrc}
                alt={image.title || captionText || 'Diagram'}
                className="lightbox-img"
                loading="eager"
                onError={() => setImageError(true)}
              />
            </div>
          )}
        </div>

        {/* Optional Multimodal Explanation Drawer */}
        {isTextbookImage && showExplainPanel && (
          <div style={{
            borderTop: '1px solid var(--border-color)',
            padding: '0.85rem 1.2rem',
            background: 'var(--bg-surface)',
            maxHeight: '34vh',
            overflowY: 'auto',
          }}>
            {!explanation ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
                <div style={{ display: 'flex', alignItems: 'flex-start', gap: '0.5rem', fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                  <ShieldAlert size={16} style={{ flexShrink: 0, marginTop: '2px', color: 'var(--warning, #d97706)' }} />
                  <span>
                    Privacy notice: Explaining this diagram transmits only this single figure image and brief page context to Google Gemini. No other textbook pages are sent.
                  </span>
                </div>
                <label style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.84rem', color: 'var(--text-primary)', cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={explainConsent}
                    onChange={(e) => setExplainConsent(e.target.checked)}
                  />
                  I consent to sending this single figure to Gemini for explanation.
                </label>
                {explainError && (
                  <div className="error-banner" style={{ margin: 0, padding: '0.5rem 0.75rem', fontSize: '0.82rem' }}>
                    <AlertCircle size={15} style={{ flexShrink: 0 }} />
                    <span>{explainError}</span>
                  </div>
                )}
                <div>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    disabled={!explainConsent || explaining}
                    onClick={handleExplainFigure}
                  >
                    <Sparkles size={14} />
                    {explaining ? 'Analysing Diagram...' : 'Generate Explanation'}
                  </button>
                </div>
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.4rem' }}>
                  <span style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--accent-primary)' }}>
                    Gemini Visual Explanation ({explanation.model_used}{explanation.cache_hit ? ' • cached' : ''})
                  </span>
                  <span style={{ fontSize: '0.74rem', color: 'var(--text-tertiary)' }}>
                    {explanation.visual_verification_note}
                  </span>
                </div>
                <div style={{ fontSize: '0.86rem', lineHeight: 1.55, color: 'var(--text-primary)' }}>
                  <ReactMarkdown>{explanation.explanation_markdown || ''}</ReactMarkdown>
                </div>
              </div>
            )}
          </div>
        )}

        {/* Footer / Caption & Attribution Bar */}
        {(captionText || image.author || image.license || image.visual_type) && (
          <div className="lightbox-footer" style={{ flexWrap: 'wrap', gap: '0.4rem 0.8rem' }}>
            <Info size={16} className="lightbox-info-icon" />
            <p className="lightbox-desc" style={{ flex: 1, minWidth: '220px' }}>
              {captionText || (isTextbookImage ? 'No original caption detected.' : '')}
            </p>
            <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', fontSize: '0.76rem', color: 'var(--text-tertiary)' }}>
              {isTextbookImage && image.visual_type && image.visual_type !== 'unknown' && (
                <span>Type: {image.visual_type.replace(/_/g, ' ')} ({image.classification_method || 'caption_heuristic'})</span>
              )}
              {!isTextbookImage && image.author && <span>Author: {image.author}</span>}
              {!isTextbookImage && image.license && <span>License: {image.license}</span>}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
