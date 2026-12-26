import React, { useEffect, useRef } from 'react';
import { X, Sun, Moon, ShieldCheck, Key, SlidersHorizontal, Sparkles } from 'lucide-react';

export default function SettingsModal({
  isOpen,
  onClose,
  theme,
  onToggleTheme,
  studyUiMode,
  onChangeStudyUiMode,
  retrievalStrategy,
  onChangeRetrievalStrategy,
  rerankingEnabled,
  onChangeRerankingEnabled,
  queryOptEnabled,
  onChangeQueryOptEnabled,
  contextOptEnabled,
  onChangeContextOptEnabled,
  verifyCitationsEnabled,
  onChangeVerifyCitationsEnabled,
  apiKeyOverride,
  onChangeApiKeyOverride,
}) {
  const closeBtnRef = useRef(null);

  useEffect(() => {
    if (!isOpen) return;
    closeBtnRef.current?.focus();
    const onKeyDown = (e) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  return (
    <div
      className="settings-modal-overlay"
      onClick={onClose}
      role="presentation"
    >
      <div
        className="settings-modal-card card"
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-modal-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="settings-modal-header">
          <div>
            <h2 id="settings-modal-title" className="settings-modal-title">
              Settings &amp; Privacy
            </h2>
            <p className="settings-modal-subtitle">
              Configure appearance, study experience, retrieval, and API options.
            </p>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            className="btn-icon"
            onClick={onClose}
            aria-label="Close settings"
            title="Close (Esc)"
          >
            <X size={18} />
          </button>
        </div>

        <div className="settings-modal-body">
          {/* Appearance */}
          <section className="settings-section">
            <h3 className="settings-section-title">
              {theme === 'dark' ? <Moon size={15} /> : <Sun size={15} />} Appearance
            </h3>
            <div className="settings-row">
              <div>
                <div className="settings-label">Color Theme</div>
                <div className="settings-hint">Choose between Dark Ocean Crystal and Light Aquatic Pearl.</div>
              </div>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={onToggleTheme}
              >
                {theme === 'dark' ? <Sun size={14} /> : <Moon size={14} />}
                Switch to {theme === 'dark' ? 'Light' : 'Dark'}
              </button>
            </div>
          </section>

          {/* Study Experience */}
          <section className="settings-section">
            <h3 className="settings-section-title">
              <Sparkles size={15} /> Study Mode
            </h3>
            <div className="settings-row">
              <div>
                <div className="settings-label">Interface Complexity</div>
                <div className="settings-hint">
                  Simple hides technical RAG controls for distraction-free studying.
                </div>
              </div>
              <div className="settings-segmented" role="radiogroup" aria-label="Interface mode">
                <button
                  type="button"
                  role="radio"
                  aria-checked={studyUiMode === 'simple'}
                  className={`btn btn-sm ${studyUiMode === 'simple' ? 'btn-primary' : 'btn-secondary'}`}
                  onClick={() => onChangeStudyUiMode('simple')}
                >
                  Simple
                </button>
                <button
                  type="button"
                  role="radio"
                  aria-checked={studyUiMode === 'advanced'}
                  className={`btn btn-sm ${studyUiMode === 'advanced' ? 'btn-primary' : 'btn-secondary'}`}
                  onClick={() => onChangeStudyUiMode('advanced')}
                >
                  Advanced
                </button>
              </div>
            </div>
          </section>

          {/* Retrieval & Verification */}
          <section className="settings-section">
            <h3 className="settings-section-title">
              <SlidersHorizontal size={15} /> Retrieval &amp; Citation Verification
            </h3>
            <div className="settings-row">
              <div>
                <label htmlFor="settings-strategy-select" className="settings-label">
                  Default Retrieval Strategy
                </label>
                <div className="settings-hint">
                  Hybrid RRF is recommended based on Phase 7 real-textbook evaluation (MRR 0.7143, ~49 ms).
                </div>
              </div>
              <select
                id="settings-strategy-select"
                className="select-dropdown settings-select"
                value={retrievalStrategy}
                onChange={(e) => onChangeRetrievalStrategy(e.target.value)}
              >
                <option value="hybrid">Hybrid (RRF) — Recommended</option>
                <option value="dense">Semantic (Dense MiniLM)</option>
                <option value="sparse">Keyword (BM25 FTS5)</option>
              </select>
            </div>

            <div className="settings-toggle-list">
              <label className="settings-toggle-item">
                <input
                  type="checkbox"
                  checked={rerankingEnabled}
                  onChange={(e) => onChangeRerankingEnabled(e.target.checked)}
                />
                <span>
                  <strong>Cross-encoder reranking (optional)</strong>
                  <small>Higher precision on tough queries, but adds ~0.4–1.0 s CPU latency on real PDF chunks.</small>
                </span>
              </label>

              <label className="settings-toggle-item">
                <input
                  type="checkbox"
                  checked={queryOptEnabled}
                  onChange={(e) => onChangeQueryOptEnabled(e.target.checked)}
                />
                <span>
                  <strong>Query optimisation &amp; multi-query</strong>
                  <small>Normalises query text, expands known acronyms conservatively, and splits comparison queries.</small>
                </span>
              </label>

              <label className="settings-toggle-item">
                <input
                  type="checkbox"
                  checked={contextOptEnabled}
                  onChange={(e) => onChangeContextOptEnabled(e.target.checked)}
                />
                <span>
                  <strong>Context deduplication &amp; token budgeting</strong>
                  <small>Removes duplicate passages and applies conservative token budgeting before generation.</small>
                </span>
              </label>

              <label className="settings-toggle-item">
                <input
                  type="checkbox"
                  checked={verifyCitationsEnabled}
                  onChange={(e) => onChangeVerifyCitationsEnabled(e.target.checked)}
                />
                <span>
                  <strong>Advisory citation verification (local NLI)</strong>
                  <small>Checks claims against cited excerpts locally using DeBERTa-v3-xsmall. Advisory only — neutral does not prove a claim is false.</small>
                </span>
              </label>
            </div>
          </section>

          {/* API Configuration */}
          <section className="settings-section">
            <h3 className="settings-section-title">
              <Key size={15} /> Gemini API Configuration
            </h3>
            <label htmlFor="settings-api-key" className="settings-label">
              Custom API Key (Session Memory Only)
            </label>
            <input
              id="settings-api-key"
              type="password"
              autoComplete="off"
              className="settings-key-input"
              placeholder="Leave blank to use server-side backend/.env"
              value={apiKeyOverride}
              onChange={(e) => onChangeApiKeyOverride(e.target.value)}
            />
            <p className="settings-hint" style={{ marginTop: '0.35rem' }}>
              Your key is masked, kept only in memory for this tab, and never saved to localStorage or sessionStorage.
            </p>
          </section>

          {/* Privacy Disclosure */}
          <section className="settings-section settings-privacy-box">
            <h3 className="settings-section-title">
              <ShieldCheck size={15} /> Privacy &amp; Local Processing
            </h3>
            <ul className="settings-privacy-list">
              <li><strong>Local processing:</strong> PDF extraction, text cleaning, chunking, embeddings, BM25/ChromaDB indexing, reranking, and NLI verification run locally on your machine.</li>
              <li><strong>Text sent externally:</strong> Only your question and selected retrieved textbook excerpts are sent to Google Gemini when you click <em>Generate Notes</em>.</li>
              <li><strong>Images sent externally:</strong> Textbook figures are sent to Gemini <em>only</em> after you explicitly check the consent box and click <em>Generate Explanation</em>.</li>
            </ul>
          </section>
        </div>
      </div>
    </div>
  );
}
