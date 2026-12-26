import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  BookOpen, Globe, Search, Sparkles, Image as ImageIcon,
  ZoomIn, Filter, AlertCircle, RefreshCw, X
} from 'lucide-react';
import ImageLightboxModal from './ImageLightboxModal';
import {
  fetchWebImages,
  fetchDocumentImages,
  searchTextbookFigures,
  reprocessDocumentFigures,
  resolveAssetUrl
} from '../services/api';

const QUICK_DIAGRAM_TOPICS = [
  'Photosynthesis Diagram',
  'Mitochondria Structure',
  'TCP 3-Way Handshake',
  'Database ER Diagram',
  'B-Tree Index Structure',
  'Neural Network Architecture',
  'DNA Replication Fork',
  'OSI 7-Layer Model'
];

const VISUAL_TYPE_OPTIONS = [
  { value: 'all', label: 'All Types' },
  { value: 'diagram', label: 'Diagram' },
  { value: 'flowchart', label: 'Flowchart' },
  { value: 'network_topology', label: 'Network Topology' },
  { value: 'architecture', label: 'Architecture' },
  { value: 'graph', label: 'Graph' },
  { value: 'chart', label: 'Chart' },
  { value: 'mathematical_illustration', label: 'Math Illustration' },
  { value: 'screenshot', label: 'Screenshot' },
  { value: 'unknown', label: 'Unclassified' },
];

export default function DiagramsGalleryView({
  selectedDocId,
  selectedDocDetail,
  defaultQuery = '',
  onStudyTopic
}) {
  const [activeTab, setActiveTab] = useState('textbook'); // 'textbook' | 'web'
  const [textbookImages, setTextbookImages] = useState([]);
  const [loadingTextbookImages, setLoadingTextbookImages] = useState(false);
  const [selectedPageFilter, setSelectedPageFilter] = useState('all');
  const [selectedTypeFilter, setSelectedTypeFilter] = useState('all');
  const [figureQuery, setFigureQuery] = useState('');
  const [figureSearchActive, setFigureSearchActive] = useState(false);
  const [reprocessing, setReprocessing] = useState(false);
  const [reprocessStatus, setReprocessStatus] = useState(null);
  const [figureError, setFigureError] = useState(null);

  const [webQuery, setWebQuery] = useState(defaultQuery || '');
  const [webImages, setWebImages] = useState([]);
  const [loadingWebImages, setLoadingWebImages] = useState(false);
  const [webSearchError, setWebSearchError] = useState(null);

  const [activeLightboxImage, setActiveLightboxImage] = useState(null);
  const searchReqRef = useRef(0);

  // Load textbook images when selected document changes
  useEffect(() => {
    setSelectedPageFilter('all');
    setSelectedTypeFilter('all');
    setFigureQuery('');
    setFigureSearchActive(false);
    setReprocessStatus(null);
    setFigureError(null);
    if (!selectedDocId) {
      setTextbookImages([]);
      return;
    }
    const loadImages = async () => {
      setLoadingTextbookImages(true);
      try {
        const imgs = await fetchDocumentImages(selectedDocId);
        setTextbookImages(imgs || []);
      } catch (err) {
        console.error('Failed to load textbook images:', err);
        setFigureError(err.message || 'Failed to load textbook figures.');
      } finally {
        setLoadingTextbookImages(false);
      }
    };
    loadImages();
  }, [selectedDocId]);

  const handleSearchTextbookFigures = async (e) => {
    if (e) e.preventDefault();
    const q = figureQuery.trim();
    if (!q) {
      handleResetTextbookSearch();
      return;
    }
    const reqId = ++searchReqRef.current;
    setLoadingTextbookImages(true);
    setFigureError(null);
    setFigureSearchActive(true);
    try {
      const resp = await searchTextbookFigures(
        q,
        selectedDocId || null,
        selectedTypeFilter !== 'all' ? selectedTypeFilter : null,
        'combined',
        16
      );
      if (reqId === searchReqRef.current) {
        setTextbookImages(resp.results || []);
      }
    } catch (err) {
      if (reqId === searchReqRef.current) {
        setFigureError(err.message || 'Figure search failed.');
      }
    } finally {
      if (reqId === searchReqRef.current) {
        setLoadingTextbookImages(false);
      }
    }
  };

  const handleResetTextbookSearch = async () => {
    searchReqRef.current += 1;
    setFigureQuery('');
    setFigureSearchActive(false);
    setFigureError(null);
    if (!selectedDocId) {
      setTextbookImages([]);
      return;
    }
    setLoadingTextbookImages(true);
    try {
      const imgs = await fetchDocumentImages(selectedDocId);
      setTextbookImages(imgs || []);
    } catch (err) {
      setFigureError(err.message || 'Failed to reload textbook figures.');
    } finally {
      setLoadingTextbookImages(false);
    }
  };

  const handleReprocessFigures = async () => {
    if (!selectedDocId || reprocessing) return;
    setReprocessing(true);
    setFigureError(null);
    setReprocessStatus(null);
    try {
      const res = await reprocessDocumentFigures(selectedDocId, true);
      setTextbookImages(res.figures || []);
      setFigureSearchActive(false);
      setFigureQuery('');
      const st = res.stats || {};
      setReprocessStatus(
        `Extracted ${st.extracted ?? 0} figure(s) (${st.raster ?? 0} raster, ${st.vector ?? 0} vector; ${st.filtered ?? 0} filtered, ${st.exact_duplicates ?? 0} duplicate mark(s)). Vector index: ${res.indexing_status}.`
      );
    } catch (err) {
      setFigureError(err.message || 'Figure reprocessing failed.');
    } finally {
      setReprocessing(false);
    }
  };

  // Execute web search
  const handleSearchWeb = useCallback(async (queryToSearch) => {
    const q = (queryToSearch !== undefined ? queryToSearch : webQuery).trim();
    if (!q) return;

    setLoadingWebImages(true);
    setWebSearchError(null);
    setActiveTab('web');

    try {
      const resp = await fetchWebImages(q, 10);
      setWebImages(resp.results || []);
    } catch (err) {
      setWebSearchError(err.message || 'Failed to search educational diagrams.');
    } finally {
      setLoadingWebImages(false);
    }
  }, [webQuery]);

  const lastDefaultQueryRef = useRef('');
  // Sync defaultQuery into the web search box WITHOUT overriding the Textbook Figures tab
  // or auto-triggering external Wikimedia requests before the student chooses Web Diagrams.
  useEffect(() => {
    const dq = (defaultQuery || '').trim();
    if (!dq || dq === lastDefaultQueryRef.current) return;
    lastDefaultQueryRef.current = dq;
    setWebQuery(dq);
  }, [defaultQuery]);

  // Unique pages with images for filter dropdown
  const uniquePages = Array.from(new Set(textbookImages.map((img) => img.page_number))).sort((a, b) => a - b);

  const filteredTextbookImages = textbookImages.filter((img) => {
    if (selectedPageFilter !== 'all' && img.page_number !== Number(selectedPageFilter)) return false;
    if (selectedTypeFilter !== 'all' && (img.visual_type || 'unknown') !== selectedTypeFilter) return false;
    return true;
  });

  return (
    <div className="diagrams-gallery-view">
      {/* Lightbox Modal */}
      {activeLightboxImage && (
        <ImageLightboxModal
          image={activeLightboxImage}
          onClose={() => setActiveLightboxImage(null)}
        />
      )}

      {/* Top Gallery Header & Sub-Tabs */}
      <div className="card gallery-header-card">
        <div className="gallery-header-top">
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
              <span className="badge badge-primary-subtle">
                <ImageIcon size={13} /> VISUAL LEARNING
              </span>
              <span style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
                Textbook Diagrams & External Reference Illustrations
              </span>
            </div>
            <h2 style={{ fontSize: '1.3rem', fontWeight: 700, margin: '0.4rem 0 0', color: 'var(--text-primary)' }}>
              Diagrams & Visual Explorer
            </h2>
          </div>

          {/* Sub Tab Switcher */}
          <div className="gallery-tab-toggle">
            <button
              className={`gallery-tab-btn ${activeTab === 'textbook' ? 'active' : ''}`}
              onClick={() => setActiveTab('textbook')}
            >
              <BookOpen size={15} />
              <span>Textbook Figures ({textbookImages.length})</span>
            </button>
            <button
              className={`gallery-tab-btn ${activeTab === 'web' ? 'active' : ''}`}
              onClick={() => {
                setActiveTab('web');
                if (webImages.length === 0 && !loadingWebImages) {
                  handleSearchWeb(webQuery || 'Photosynthesis');
                }
              }}
            >
              <Globe size={15} />
              <span>Web Diagrams ({webImages.length})</span>
            </button>
          </div>
        </div>

        {/* Web Search Bar when Web Tab is active */}
        {activeTab === 'web' && (
          <div className="web-search-bar-row" style={{ marginTop: '1rem' }}>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleSearchWeb();
              }}
              style={{ display: 'flex', gap: '0.5rem', width: '100%' }}
            >
              <div className="search-bar-wrapper" style={{ flex: 1 }}>
                <Search size={18} className="search-bar-icon" />
                <input
                  type="text"
                  className="topic-main-input"
                  placeholder="Search educational diagrams (e.g. TCP 3-Way Handshake, Mitochondria, Neural Networks)..."
                  value={webQuery}
                  onChange={(e) => setWebQuery(e.target.value)}
                />
                <button
                  type="submit"
                  className="btn btn-primary btn-sm"
                  disabled={loadingWebImages || !webQuery.trim()}
                  style={{ height: '40px', padding: '0 1.25rem', whiteSpace: 'nowrap' }}
                >
                  <Search size={14} className={loadingWebImages ? 'animate-spin' : ''} />
                  {loadingWebImages ? 'Searching...' : 'Search Diagrams'}
                </button>
              </div>
            </form>

            {/* Quick Diagram Suggestion Chips */}
            <div className="quick-topics-row" style={{ marginTop: '0.6rem' }}>
              <span className="quick-label">Try searching:</span>
              <div className="chips-container">
                {QUICK_DIAGRAM_TOPICS.map((chip, i) => (
                  <button
                    key={i}
                    type="button"
                    className="topic-chip"
                    onClick={() => {
                      setWebQuery(chip);
                      handleSearchWeb(chip);
                    }}
                  >
                    {chip}
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* Textbook Search & Filter Bar when Textbook Tab is active */}
        {activeTab === 'textbook' && (
          <div style={{ marginTop: '0.85rem', display: 'flex', flexDirection: 'column', gap: '0.7rem' }}>
            <form onSubmit={handleSearchTextbookFigures} style={{ display: 'flex', gap: '0.5rem', width: '100%' }}>
              <div className="search-bar-wrapper" style={{ flex: 1 }}>
                <Search size={16} className="search-bar-icon" />
                <input
                  type="text"
                  className="topic-main-input"
                  placeholder="Search textbook figures by caption or concept (uses caption/metadata embeddings)..."
                  value={figureQuery}
                  onChange={(e) => setFigureQuery(e.target.value)}
                />
                {figureSearchActive && (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={handleResetTextbookSearch}
                    title="Clear figure search"
                    style={{ height: '38px', padding: '0 0.7rem' }}
                  >
                    <X size={14} /> Clear
                  </button>
                )}
                <button
                  type="submit"
                  className="btn btn-primary btn-sm"
                  disabled={loadingTextbookImages}
                  style={{ height: '38px', padding: '0 1rem', whiteSpace: 'nowrap' }}
                >
                  <Search size={14} /> Search Figures
                </button>
              </div>
            </form>

            <div className="textbook-filter-row" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.6rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
                <span style={{ fontSize: '0.85rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
                  {selectedDocDetail ? selectedDocDetail.filename : 'Active Textbook'}:
                </span>
                <span className="badge badge-active-book">
                  {filteredTextbookImages.length} shown
                </span>
                {figureSearchActive && (
                  <span className="badge badge-primary-subtle" style={{ fontSize: '0.72rem' }}>
                    Metadata/Caption Search
                  </span>
                )}
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
                <Filter size={14} style={{ color: 'var(--text-tertiary)' }} />
                <select
                  aria-label="Filter by visual type"
                  className="select-dropdown"
                  value={selectedTypeFilter}
                  onChange={(e) => setSelectedTypeFilter(e.target.value)}
                  style={{
                    padding: '0.25rem 0.6rem',
                    fontSize: '0.82rem',
                    borderRadius: 'var(--radius-sm)',
                    border: '1px solid var(--border-color)',
                    background: 'var(--bg-surface)',
                    color: 'var(--text-primary)'
                  }}
                >
                  {VISUAL_TYPE_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>{opt.label}</option>
                  ))}
                </select>

                {uniquePages.length > 0 && (
                  <select
                    aria-label="Filter by page"
                    className="select-dropdown"
                    value={selectedPageFilter}
                    onChange={(e) => setSelectedPageFilter(e.target.value)}
                    style={{
                      padding: '0.25rem 0.6rem',
                      fontSize: '0.82rem',
                      borderRadius: 'var(--radius-sm)',
                      border: '1px solid var(--border-color)',
                      background: 'var(--bg-surface)',
                      color: 'var(--text-primary)'
                    }}
                  >
                    <option value="all">All Pages ({textbookImages.length})</option>
                    {uniquePages.map((p) => (
                      <option key={p} value={p}>
                        Page {p} ({textbookImages.filter((img) => img.page_number === p).length})
                      </option>
                    ))}
                  </select>
                )}

                {selectedDocId && (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={handleReprocessFigures}
                    disabled={reprocessing}
                    title="Re-extract raster & vector figures, captions, and rebuild figure search index"
                  >
                    <RefreshCw size={13} className={reprocessing ? 'animate-spin' : ''} />
                    {reprocessing ? 'Reprocessing...' : 'Reprocess Figures'}
                  </button>
                )}
              </div>
            </div>

            {reprocessStatus && (
              <div style={{
                fontSize: '0.8rem',
                color: 'var(--text-secondary)',
                padding: '0.45rem 0.7rem',
                borderRadius: 'var(--radius-sm)',
                background: 'var(--bg-surface-hover)',
                border: '1px solid var(--border-color)',
              }}>
                {reprocessStatus}
              </div>
            )}
            {figureError && (
              <div className="error-banner" style={{ marginTop: 0 }}>
                <AlertCircle size={16} style={{ flexShrink: 0 }} />
                <span>{figureError}</span>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Grid Content Area */}
      {activeTab === 'textbook' ? (
        loadingTextbookImages ? (
          <div className="card empty-state" style={{ padding: '3.5rem 2rem' }}>
            <div className="loading-spinner-ring" />
            <h3 style={{ marginTop: '1rem', fontSize: '1.1rem', color: 'var(--text-primary)' }}>
              Loading Textbook Figures...
            </h3>
          </div>
        ) : filteredTextbookImages.length > 0 ? (
          <div className="diagrams-grid">
            {filteredTextbookImages.map((img) => {
              const fullSrc = resolveAssetUrl(img.image_url);
              const displayType = img.visual_type && img.visual_type !== 'unknown'
                ? img.visual_type.replace(/_/g, ' ')
                : null;
              return (
                <div
                  key={img.id}
                  className="diagram-card"
                  onClick={() => setActiveLightboxImage(img)}
                >
                  <div className="diagram-thumb-wrap">
                    <img
                      src={fullSrc}
                      alt={img.original_caption || img.caption || `Page ${img.page_number} Figure`}
                      className="diagram-thumb"
                      loading="lazy"
                      onError={(e) => {
                        e.currentTarget.style.visibility = 'hidden';
                      }}
                    />
                    <div className="diagram-overlay-action">
                      <ZoomIn size={20} />
                      <span>Inspect Figure</span>
                    </div>
                    <span className="badge badge-page-tag diagram-page-badge">
                      Page {img.page_number}{img.printed_page_label ? ` (${img.printed_page_label})` : ''}
                    </span>
                  </div>

                  <div className="diagram-meta-card">
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.3rem', marginBottom: '0.35rem' }}>
                      <span className="badge badge-active-book" style={{ fontSize: '0.68rem' }}>
                        From your textbook
                      </span>
                      {img.figure_number && (
                        <span className="badge badge-primary-subtle" style={{ fontSize: '0.68rem' }}>
                          Fig. {img.figure_number}
                        </span>
                      )}
                      {displayType && (
                        <span
                          className="badge"
                          title={`Classification method: ${img.classification_method || 'caption_heuristic'}`}
                          style={{ fontSize: '0.68rem', textTransform: 'capitalize', background: 'var(--bg-surface-hover)', color: 'var(--text-secondary)' }}
                        >
                          {displayType}
                        </span>
                      )}
                      {img.duplicate_of && (
                        <span className="badge" style={{ fontSize: '0.66rem', background: 'rgba(245, 158, 11, 0.14)', color: 'var(--warning, #b45309)' }}>
                          Duplicate bytes
                        </span>
                      )}
                    </div>
                    <h4 className="diagram-title">
                      {img.original_caption || img.caption
                        ? (img.original_caption || img.caption).slice(0, 80)
                        : `Figure on Page ${img.page_number}`}
                    </h4>
                    <div className="diagram-subtext">
                      <span>{img.width} × {img.height} px</span>
                      <span>•</span>
                      <span>{(img.format || 'png').toUpperCase()}</span>
                      {img.extraction_method && (
                        <>
                          <span>•</span>
                          <span>{img.extraction_method === 'vector_region' ? 'vector' : 'raster'}</span>
                        </>
                      )}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <div className="card empty-state" style={{ padding: '3.5rem 2rem' }}>
            <div className="empty-logo-wrapper" style={{ display: 'flex', justifyContent: 'center', marginBottom: '1rem' }}>
              <ImageIcon size={48} style={{ opacity: 0.5, color: 'var(--accent-primary)' }} />
            </div>
            <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--text-primary)' }}>
              {figureSearchActive ? 'No Matching Textbook Figures Found' : 'No Figures Detected in this Textbook'}
            </h3>
            <p style={{ maxWidth: '460px', margin: '0.4rem auto 1.25rem', color: 'var(--text-secondary)', fontSize: '0.9rem', lineHeight: '1.6' }}>
              {figureSearchActive
                ? 'No extracted figures matched your query and filters. Clear the search or try another concept.'
                : 'Try Reprocess Figures to run vector-region & caption extraction, or explore Web Diagrams for external reference illustrations.'}
            </p>
            <div style={{ display: 'flex', gap: '0.5rem', justifyContent: 'center', flexWrap: 'wrap' }}>
              {figureSearchActive ? (
                <button className="btn btn-secondary btn-sm" onClick={handleResetTextbookSearch}>
                  Show All Figures
                </button>
              ) : selectedDocId ? (
                <button className="btn btn-secondary btn-sm" onClick={handleReprocessFigures} disabled={reprocessing}>
                  <RefreshCw size={14} className={reprocessing ? 'animate-spin' : ''} /> Reprocess Figures
                </button>
              ) : null}
              <button
                className="btn btn-primary btn-sm"
                onClick={() => {
                  setActiveTab('web');
                  handleSearchWeb(webQuery || 'Photosynthesis');
                }}
              >
                <Globe size={14} /> Search External Reference Illustrations
              </button>
            </div>
          </div>
        )
      ) : (
        /* Web Diagrams Tab */
        loadingWebImages ? (
          <div className="card empty-state" style={{ padding: '3.5rem 2rem' }}>
            <div className="loading-spinner-ring" />
            <h3 style={{ marginTop: '1rem', fontSize: '1.1rem', color: 'var(--text-primary)' }}>
              Fetching External Reference Illustrations...
            </h3>
            <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginTop: '0.3rem' }}>
              Searching Wikipedia and Wikimedia Commons repository
            </p>
          </div>
        ) : webSearchError ? (
          <div className="error-banner" style={{ marginTop: '0.5rem' }}>
            <AlertCircle size={20} style={{ flexShrink: 0 }} />
            <div>
              <strong>Diagram Search Error</strong>
              <p style={{ margin: '0.2rem 0 0' }}>{webSearchError}</p>
            </div>
          </div>
        ) : webImages.length > 0 ? (
          <div className="diagrams-grid">
            {webImages.map((wImg) => (
              <div
                key={wImg.id}
                className="diagram-card"
                onClick={() => setActiveLightboxImage({ ...wImg, is_external: true })}
              >
                <div className="diagram-thumb-wrap">
                  <img
                    src={resolveAssetUrl(wImg.thumbnail_url || wImg.image_url)}
                    alt={wImg.title}
                    className="diagram-thumb"
                    loading="lazy"
                    onError={(e) => {
                      e.currentTarget.style.visibility = 'hidden';
                    }}
                  />
                  <div className="diagram-overlay-action">
                    <ZoomIn size={20} />
                    <span>Enlarge Visual</span>
                  </div>
                  <span className="badge badge-primary-subtle diagram-page-badge" style={{ fontSize: '0.7rem' }}>
                    {wImg.source_name}
                  </span>
                </div>

                <div className="diagram-meta-card">
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.3rem', marginBottom: '0.35rem' }}>
                    <span className="badge badge-primary-subtle" style={{ fontSize: '0.68rem' }}>
                      External reference illustration
                    </span>
                  </div>
                  <h4 className="diagram-title">{wImg.title}</h4>
                  {wImg.description && (
                    <p className="diagram-caption-text">{wImg.description}</p>
                  )}
                  {(wImg.author || wImg.license) && (
                    <div className="diagram-subtext" style={{ marginTop: '0.35rem' }}>
                      {wImg.author && <span>By {wImg.author}</span>}
                      {wImg.author && wImg.license && <span>•</span>}
                      {wImg.license && <span>{wImg.license}</span>}
                    </div>
                  )}
                  {onStudyTopic && (
                    <div style={{ marginTop: '0.6rem' }}>
                      <button
                        className="btn btn-secondary btn-sm"
                        style={{ width: '100%', fontSize: '0.78rem', padding: '0.25rem 0.5rem' }}
                        onClick={(e) => {
                          e.stopPropagation();
                          onStudyTopic(wImg.title);
                        }}
                      >
                        <Sparkles size={12} /> Generate Notes for This Topic
                      </button>
                    </div>
                  )}
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="card empty-state" style={{ padding: '3.5rem 2rem' }}>
            <div className="empty-logo-wrapper" style={{ display: 'flex', justifyContent: 'center', marginBottom: '1rem' }}>
              <Search size={48} style={{ opacity: 0.5, color: 'var(--accent-primary)' }} />
            </div>
            <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--text-primary)' }}>
              Search for Any Concept or Diagram
            </h3>
            <p style={{ maxWidth: '440px', margin: '0.4rem auto 0', color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
              Type an academic topic in the search bar above to fetch external reference diagrams, illustrations, and flowcharts.
            </p>
          </div>
        )
      )}
    </div>
  );
}
