import React, { Suspense, lazy, useRef, useState } from 'react';
import {
  Sparkles,
  Search,
  AlertTriangle,
  Key,
  FileText,
  SlidersHorizontal,
  Image as ImageIcon,
} from 'lucide-react';
import StudyCraftLogo from './StudyCraftLogo';
import { generateExamNotes, searchSemanticChunks } from '../services/api';

// Code-split heavy views (KaTeX, Markdown, Gallery, Raw Textbook) for faster initial load
const ExamNotesView = lazy(() => import('./ExamNotesView'));
const SearchResultsView = lazy(() => import('./SearchResultsView'));
const ExtractedTextViewer = lazy(() => import('./ExtractedTextViewer'));
const DiagramsGalleryView = lazy(() => import('./DiagramsGalleryView'));

const RETRIEVAL_STRATEGIES = [
  {
    id: 'hybrid',
    label: 'Hybrid Search',
    hint: 'Combines semantic similarity and BM25 keywords using Reciprocal Rank Fusion (RRF). Recommended.',
  },
  {
    id: 'dense',
    label: 'Semantic Search',
    hint: 'Finds conceptually similar passages using MiniLM vector embeddings.',
  },
  {
    id: 'sparse',
    label: 'Keyword Search',
    hint: 'Matches exact terms, acronyms, identifiers, and numbers using BM25.',
  },
];

const ANSWER_MODES = [
  { id: 'standard', label: 'Standard Notes', hint: 'Classic 8-section structured exam study guide.' },
  { id: 'exam_2', label: '2-Mark', hint: 'Short exam-ready definition + 1–2 key points (~30–70 words).' },
  { id: 'exam_5', label: '5-Mark', hint: 'Balanced explanation with concepts, working & example (~120–250 words).' },
  { id: 'exam_10', label: '10-Mark', hint: 'Detailed explanation with algorithm, pros/cons & conclusion (~300–600 words).' },
  { id: 'concept', label: 'Concept Explain', hint: 'Intuitive-to-technical walkthrough with labelled analogy & example.' },
  { id: 'revision', label: 'Quick Revision', hint: 'Concise definitions, formulas, differences & exam facts.' },
  { id: 'comparison', label: 'Comparison', hint: 'Structured comparison table with similarities & differences.' },
];

function ViewSkeleton({ label }) {
  return (
    <div className="card" role="status" aria-live="polite" style={{ padding: '2rem' }}>
      <p style={{ fontSize: '0.85rem', color: 'var(--text-tertiary)', marginBottom: '1rem' }}>
        Loading {label}...
      </p>
      <div className="skeleton-line" style={{ width: '48%' }} />
      <div className="skeleton-line" style={{ width: '92%' }} />
      <div className="skeleton-line" style={{ width: '84%' }} />
      <div className="skeleton-line" style={{ width: '68%' }} />
    </div>
  );
}

export default function StudyPanel({
  documents = [],
  selectedDocId,
  selectedDocDetail,
  onSelectDoc,
  studyUiMode = 'simple',
  onChangeStudyUiMode,
  retrievalStrategy = 'hybrid',
  onChangeRetrievalStrategy,
  rerankingEnabled = false,
  onChangeRerankingEnabled,
  queryOptEnabled = false,
  onChangeQueryOptEnabled,
  contextOptEnabled = true,
  onChangeContextOptEnabled,
  verifyCitationsEnabled = true,
  onChangeVerifyCitationsEnabled,
  apiKeyOverride = '',
  onChangeApiKeyOverride,
}) {
  const [topic, setTopic] = useState('');
  const [answerMode, setAnswerMode] = useState('standard');
  const [isGenerating, setIsGenerating] = useState(false);
  const [isSearching, setIsSearching] = useState(false);
  const [notesData, setNotesData] = useState(null);
  const [searchData, setSearchData] = useState(null);
  const [errorMessage, setErrorMessage] = useState(null);
  const [showApiKeyModal, setShowApiKeyModal] = useState(false);
  const [activeTab, setActiveTab] = useState('notes'); // 'notes' | 'diagrams' | 'search' | 'raw_pages'
  const notesRequestIdRef = useRef(0);
  const searchRequestIdRef = useRef(0);

  const isAdvanced = studyUiMode === 'advanced';

  const handleGenerateNotes = async (topicToGenerate) => {
    const finalTopic = (topicToGenerate || topic).trim();
    if (!finalTopic || isGenerating) return;

    const reqId = ++notesRequestIdRef.current;
    setIsGenerating(true);
    setErrorMessage(null);
    setActiveTab('notes');

    const modeTopK = answerMode === 'exam_10' ? 14 : answerMode === 'exam_2' ? 4 : answerMode === 'exam_5' || answerMode === 'revision' ? 8 : 10;

    try {
      const response = await generateExamNotes(
        finalTopic,
        selectedDocId || null,
        modeTopK,
        apiKeyOverride.trim() || null,
        retrievalStrategy,
        {
          rerank: rerankingEnabled,
          queryOptimization: queryOptEnabled,
          multiQuery: queryOptEnabled,
          contextOptimization: contextOptEnabled,
          answerMode,
          verifyCitations: verifyCitationsEnabled,
        }
      );
      if (reqId === notesRequestIdRef.current) {
        setNotesData(response);
      }
    } catch (err) {
      if (reqId === notesRequestIdRef.current) {
        setErrorMessage(err.message || 'Failed to generate study notes.');
      }
    } finally {
      if (reqId === notesRequestIdRef.current) {
        setIsGenerating(false);
      }
    }
  };

  const handleSearchChunks = async (topicToSearch) => {
    const finalQuery = (topicToSearch || topic).trim();
    if (!finalQuery || isSearching) return;

    const reqId = ++searchRequestIdRef.current;
    setIsSearching(true);
    setErrorMessage(null);
    setActiveTab('search');

    try {
      const response = await searchSemanticChunks(
        finalQuery,
        6,
        selectedDocId || null,
        retrievalStrategy,
        {
          rerank: rerankingEnabled,
          queryOptimization: queryOptEnabled,
          multiQuery: queryOptEnabled,
          contextOptimization: contextOptEnabled,
        }
      );
      if (reqId === searchRequestIdRef.current) {
        setSearchData(response);
      }
    } catch (err) {
      if (reqId === searchRequestIdRef.current) {
        setErrorMessage(err.message || 'Failed to search textbook database.');
      }
    } finally {
      if (reqId === searchRequestIdRef.current) {
        setIsSearching(false);
      }
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleGenerateNotes();
    }
  };

  const activeModeSpec = ANSWER_MODES.find((m) => m.id === answerMode);

  return (
    <div className="study-panel">
      {/* Top Question & Mode Card */}
      <div className="topic-input-card card">
        <div className="topic-card-header">
          <div className="active-doc-info">
            <label htmlFor="scope-select" className="badge badge-active-book">
              {selectedDocDetail ? 'ACTIVE TEXTBOOK' : 'LIBRARY SCOPE'}
            </label>
            <select
              id="scope-select"
              className="select-dropdown settings-select"
              value={selectedDocId || ''}
              onChange={(e) => onSelectDoc(e.target.value || null)}
            >
              <option value="">All Uploaded Textbooks ({documents.length})</option>
              {documents.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.display_title || d.filename} ({d.page_count} pages)
                </option>
              ))}
            </select>
          </div>

          <div className="view-mode-toggle" role="tablist" aria-label="Workspace views">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'notes'}
              className={`btn btn-sm ${activeTab === 'notes' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setActiveTab('notes')}
            >
              <Sparkles size={14} /> Exam Notes
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'diagrams'}
              className={`btn btn-sm ${activeTab === 'diagrams' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setActiveTab('diagrams')}
            >
              <ImageIcon size={14} /> Diagrams &amp; Visuals
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'search'}
              className={`btn btn-sm ${activeTab === 'search' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setActiveTab('search')}
            >
              <Search size={14} /> Search Results
            </button>
            {selectedDocDetail && (
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === 'raw_pages'}
                className={`btn btn-sm ${activeTab === 'raw_pages' ? 'btn-primary' : 'btn-secondary'}`}
                onClick={() => setActiveTab('raw_pages')}
              >
                <FileText size={14} /> Raw Textbook
              </button>
            )}
          </div>
        </div>

        {/* Multiline Student Question Form */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleGenerateNotes();
          }}
          className="topic-form"
        >
          <div className="search-bar-wrapper multiline">
            <Search size={18} className="search-bar-icon" aria-hidden="true" />
            <textarea
              id="study-question-input"
              aria-label="Ask a question or enter a study topic"
              rows={2}
              className="topic-main-textarea"
              placeholder="Ask a question or enter a topic (Enter to generate notes, Shift+Enter for a new line)..."
              value={topic}
              onChange={(e) => setTopic(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={isGenerating || isSearching}
            />

            <div className="search-actions-group">
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => handleSearchChunks()}
                disabled={isSearching || isGenerating || !topic.trim()}
                title="Find matching textbook passages and page numbers"
              >
                <Search size={15} /> {isSearching ? 'Searching...' : 'Search'}
              </button>

              <button
                type="submit"
                className="btn btn-primary generate-btn"
                disabled={isGenerating || isSearching || !topic.trim()}
                title="Generate grounded academic study notes"
              >
                <Sparkles size={16} className={isGenerating ? 'animate-spin' : ''} />
                {isGenerating ? 'Generating...' : 'Generate Notes'}
              </button>
            </div>
          </div>

          {/* Simple Mode: Answer Mode + Clean Toggle to Advanced Settings */}
          <div className="study-toolbar-row">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.55rem', flexWrap: 'wrap', flex: 1 }}>
            <span className="quick-label" style={{ fontWeight: 600 }}>Answer mode</span>
            <div className="chips-container" role="radiogroup" aria-label="Answer mode">
              {ANSWER_MODES.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  role="radio"
                  aria-checked={answerMode === m.id}
                  className="topic-chip"
                  style={
                    answerMode === m.id
                      ? {
                          borderColor: 'var(--accent-blue)',
                          background: 'rgba(56, 189, 248, 0.16)',
                          color: 'var(--text-primary)',
                          fontWeight: 600,
                        }
                        : undefined
                    }
                    onClick={() => setAnswerMode(m.id)}
                    title={m.hint}
                    disabled={isGenerating || isSearching}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            </div>

            <button
              type="button"
              className="btn btn-secondary btn-sm"
              aria-expanded={isAdvanced}
              onClick={() =>
                onChangeStudyUiMode && onChangeStudyUiMode(isAdvanced ? 'simple' : 'advanced')
              }
            >
              <SlidersHorizontal size={13} />
              {isAdvanced ? 'Hide Advanced' : 'Advanced Settings'}
            </button>
          </div>

          {activeModeSpec && (
            <p style={{ fontSize: '0.76rem', color: 'var(--text-tertiary)', margin: '0.4rem 0 0' }}>
              <strong>{activeModeSpec.label}:</strong> {activeModeSpec.hint}
              {notesData && notesData.answer_mode !== answerMode && (
                <span style={{ color: 'var(--accent-primary)', fontWeight: 600, marginLeft: '0.5rem' }}>
                  — Click &ldquo;Generate Notes&rdquo; to regenerate in {activeModeSpec.label} mode.
                </span>
              )}
            </p>
          )}

          {/* Collapsible Advanced RAG Controls */}
          {isAdvanced && (
            <div className="advanced-controls-drawer">
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', flexWrap: 'wrap' }}>
                <span className="quick-label" style={{ minWidth: '88px', fontWeight: 600 }}>Search mode</span>
                <div className="chips-container" role="radiogroup" aria-label="Retrieval strategy" style={{ flex: 1 }}>
                  {RETRIEVAL_STRATEGIES.map((s) => (
                    <button
                      key={s.id}
                      type="button"
                      role="radio"
                      aria-checked={retrievalStrategy === s.id}
                      className={`topic-chip ${retrievalStrategy === s.id ? 'active-strategy' : ''}`}
                      style={
                        retrievalStrategy === s.id
                          ? {
                              borderColor: 'var(--accent-blue)',
                              background: 'rgba(56, 189, 248, 0.16)',
                              color: 'var(--text-primary)',
                              fontWeight: 600,
                            }
                          : undefined
                      }
                      onClick={() => onChangeRetrievalStrategy && onChangeRetrievalStrategy(s.id)}
                      title={s.hint}
                      disabled={isGenerating || isSearching}
                    >
                      {s.label}
                    </button>
                  ))}
                </div>
              </div>

              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  flexWrap: 'wrap',
                  gap: '0.75rem',
                  paddingTop: '0.5rem',
                  borderTop: 'var(--glass-border-subtle)',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
                  <label className="settings-toggle-item" style={{ alignItems: 'center', fontSize: '0.79rem' }}>
                    <input
                      type="checkbox"
                      checked={rerankingEnabled}
                      onChange={(e) => onChangeRerankingEnabled && onChangeRerankingEnabled(e.target.checked)}
                      disabled={isGenerating || isSearching}
                    />
                    Reranking (optional)
                  </label>
                  <label className="settings-toggle-item" style={{ alignItems: 'center', fontSize: '0.79rem' }}>
                    <input
                      type="checkbox"
                      checked={queryOptEnabled}
                      onChange={(e) => onChangeQueryOptEnabled && onChangeQueryOptEnabled(e.target.checked)}
                      disabled={isGenerating || isSearching}
                    />
                    Query optimisation
                  </label>
                  <label className="settings-toggle-item" style={{ alignItems: 'center', fontSize: '0.79rem' }}>
                    <input
                      type="checkbox"
                      checked={contextOptEnabled}
                      onChange={(e) => onChangeContextOptEnabled && onChangeContextOptEnabled(e.target.checked)}
                      disabled={isGenerating || isSearching}
                    />
                    Context optimisation
                  </label>
                  <label className="settings-toggle-item" style={{ alignItems: 'center', fontSize: '0.79rem' }}>
                    <input
                      type="checkbox"
                      checked={verifyCitationsEnabled}
                      onChange={(e) =>
                        onChangeVerifyCitationsEnabled && onChangeVerifyCitationsEnabled(e.target.checked)
                      }
                      disabled={isGenerating || isSearching}
                    />
                    Verify citations (advisory)
                  </label>
                </div>

                <button
                  type="button"
                  className="btn-link"
                  onClick={() => setShowApiKeyModal((v) => !v)}
                >
                  <Key size={12} /> {showApiKeyModal ? 'Hide API Key' : 'API Key settings'}
                </button>
              </div>

              {showApiKeyModal && (
                <div className="api-key-inline-input" style={{ paddingTop: '0.35rem' }}>
                  <input
                    type="password"
                    autoComplete="off"
                    aria-label="Custom Gemini API key"
                    placeholder="Custom GEMINI_API_KEY (session memory only)"
                    value={apiKeyOverride}
                    onChange={(e) => onChangeApiKeyOverride && onChangeApiKeyOverride(e.target.value)}
                    className="settings-key-input"
                    style={{ maxWidth: '300px', marginTop: 0 }}
                  />
                  <span style={{ fontSize: '0.75rem', color: 'var(--text-tertiary)' }}>
                    Blank uses backend/.env; never saved to browser storage.
                  </span>
                </div>
              )}
            </div>
          )}
        </form>
      </div>

      {/* Error Notice */}
      {errorMessage && (
        <div className="error-banner" role="alert" style={{ marginTop: '1rem' }}>
          <AlertTriangle size={20} style={{ flexShrink: 0 }} />
          <div>
            <strong>Notice</strong>
            <p>{errorMessage}</p>
          </div>
        </div>
      )}

      {/* Lazy-Loaded Main Workspace Content */}
      <div className="study-content-area" style={{ marginTop: '1.15rem' }}>
        {activeTab === 'notes' &&
          (!notesData && !isGenerating ? (
            <div className="card empty-state" style={{ padding: '3.25rem 2rem' }}>
              <div className="empty-logo-wrapper" style={{ display: 'flex', justifyContent: 'center', marginBottom: '1rem' }}>
                <StudyCraftLogo size={64} />
              </div>
              <h3 style={{ fontSize: '1.2rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '0.4rem' }}>
                Ask a Question from Your Textbooks
              </h3>
              <p style={{ maxWidth: '500px', margin: '0.5rem auto 0', color: 'var(--text-secondary)', fontSize: '0.92rem', lineHeight: '1.6' }}>
                Enter any topic above and choose an exam answer mode. StudyCraft AI grounds every response in your uploaded PDF pages with citations and relevant figures.
              </p>
              {documents.length === 0 && (
                <div style={{ marginTop: '1.1rem', padding: '0.75rem 1.1rem', background: 'var(--glass-bg-elevated)', border: 'var(--glass-border)', borderRadius: 'var(--radius-md)', fontSize: '0.85rem', color: 'var(--text-primary)', maxWidth: '420px', marginLeft: 'auto', marginRight: 'auto' }}>
                  Upload a PDF textbook from the library sidebar to begin.
                </div>
              )}
            </div>
          ) : (
            <Suspense fallback={<ViewSkeleton label="study notes" />}>
              <ExamNotesView
                notesData={notesData}
                isGenerating={isGenerating}
                onGenerateAgain={() => handleGenerateNotes()}
              />
            </Suspense>
          ))}

        {activeTab === 'diagrams' && (
          <Suspense fallback={<ViewSkeleton label="diagrams gallery" />}>
            <DiagramsGalleryView
              selectedDocId={selectedDocId}
              selectedDocDetail={selectedDocDetail}
              defaultQuery={topic}
              onStudyTopic={(t) => {
                setTopic(t);
                handleGenerateNotes(t);
              }}
            />
          </Suspense>
        )}

        {activeTab === 'search' && (
          <Suspense fallback={<ViewSkeleton label="search results" />}>
            <SearchResultsView
              searchData={searchData}
              isSearching={isSearching}
              onGenerateNotesForTopic={(t) => {
                setTopic(t);
                handleGenerateNotes(t);
              }}
            />
          </Suspense>
        )}

        {activeTab === 'raw_pages' && selectedDocDetail && (
          <Suspense fallback={<ViewSkeleton label="raw textbook viewer" />}>
            <ExtractedTextViewer documentDetail={selectedDocDetail} />
          </Suspense>
        )}
      </div>
    </div>
  );
}
