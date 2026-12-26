import React, { useCallback, useEffect, useState } from 'react';
import {
  RefreshCw,
  WifiOff,
  Sun,
  Moon,
  Settings,
  PanelLeftClose,
  PanelLeftOpen,
} from 'lucide-react';
import StudyCraftLogo from './components/StudyCraftLogo';
import PdfUploader from './components/PdfUploader';
import DocumentList from './components/DocumentList';
import StudyPanel from './components/StudyPanel';
import SettingsModal from './components/SettingsModal';
import {
  BACKEND_ORIGIN,
  fetchDocuments,
  fetchDocumentDetail,
  deleteDocument,
  extractDocumentText,
  reprocessDocumentFigures,
} from './services/api';

export default function App() {
  const [documents, setDocuments] = useState([]);
  const [selectedDocId, setSelectedDocId] = useState(null);
  const [selectedDocDetail, setSelectedDocDetail] = useState(null);
  const [loadingDocs, setLoadingDocs] = useState(false);
  const [reprocessingDocId, setReprocessingDocId] = useState(null);
  const [reprocessingFiguresId, setReprocessingFiguresId] = useState(null);
  const [backendError, setBackendError] = useState(null);
  const [actionError, setActionError] = useState(null);
  const [actionSuccess, setActionSuccess] = useState(null);

  // Layout & Settings state
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [studyUiMode, setStudyUiMode] = useState('simple'); // 'simple' | 'advanced'

  // Retrieval defaults aligned with Phase 7 real-textbook evaluation:
  // Hybrid RRF default (MRR 0.7143, ~49 ms), reranking opt-in, NLI advisory on.
  const [retrievalStrategy, setRetrievalStrategy] = useState('hybrid');
  const [rerankingEnabled, setRerankingEnabled] = useState(false);
  const [queryOptEnabled, setQueryOptEnabled] = useState(false);
  const [contextOptEnabled, setContextOptEnabled] = useState(true);
  const [verifyCitationsEnabled, setVerifyCitationsEnabled] = useState(true);
  // Strictly in-memory ONLY — never persisted to localStorage or sessionStorage.
  const [apiKeyOverride, setApiKeyOverride] = useState('');

  // Theme State: 'dark' | 'light'
  const [theme, setTheme] = useState(() => {
    return localStorage.getItem('studycraft_theme') || 'dark';
  });

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('studycraft_theme', theme);
  }, [theme]);

  const toggleTheme = () => {
    setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));
  };

  const handleSelectDoc = useCallback(async (docId) => {
    if (!docId) {
      setSelectedDocId(null);
      setSelectedDocDetail(null);
      return;
    }
    setSelectedDocId(docId);
    try {
      const detail = await fetchDocumentDetail(docId);
      setSelectedDocDetail(detail);
    } catch (err) {
      console.error('Failed to load document details:', err);
    }
  }, []);

  const loadDocuments = useCallback(async () => {
    setLoadingDocs(true);
    setBackendError(null);
    try {
      const docs = await fetchDocuments();
      setDocuments(docs);
      if (docs.length > 0) {
        setSelectedDocId((prevId) => {
          if (!prevId || !docs.some((d) => d.id === prevId)) {
            handleSelectDoc(docs[0].id);
            return docs[0].id;
          }
          return prevId;
        });
      } else {
        setSelectedDocId(null);
        setSelectedDocDetail(null);
      }
    } catch (err) {
      console.error('Failed to load documents:', err);
      setBackendError(`Could not connect to FastAPI backend at ${BACKEND_ORIGIN}. Please ensure the backend server is running.`);
    } finally {
      setLoadingDocs(false);
    }
  }, [handleSelectDoc]);

  useEffect(() => {
    loadDocuments();
  }, [loadDocuments]);

  const handleUploadSuccess = async (newDoc) => {
    await loadDocuments();
    if (newDoc && newDoc.id) {
      handleSelectDoc(newDoc.id);
    }
  };

  const handleOpenExistingDoc = async (docId) => {
    await loadDocuments();
    if (docId) {
      handleSelectDoc(docId);
    }
  };

  const handleReprocessDoc = async (docId) => {
    setActionError(null);
    setActionSuccess(null);
    setReprocessingDocId(docId);
    try {
      await extractDocumentText(docId);
      await loadDocuments();
      if (selectedDocId === docId) {
        await handleSelectDoc(docId);
      }
      setActionSuccess('Textbook reprocessed successfully.');
    } catch (err) {
      console.error('Failed to reprocess document:', err);
      setActionError(err.message || 'Failed to reprocess document.');
      await loadDocuments();
    } finally {
      setReprocessingDocId(null);
    }
  };

  const handleReprocessFigures = async (docId) => {
    setActionError(null);
    setActionSuccess(null);
    setReprocessingFiguresId(docId);
    try {
      const res = await reprocessDocumentFigures(docId, true);
      await loadDocuments();
      if (selectedDocId === docId) {
        await handleSelectDoc(docId);
      }
      const st = res?.stats || {};
      setActionSuccess(
        `Figures updated: ${st.extracted ?? 0} extracted (${st.raster ?? 0} raster, ${st.vector ?? 0} vector; ${st.filtered ?? 0} filtered).`
      );
    } catch (err) {
      console.error('Failed to reprocess figures:', err);
      setActionError(err.message || 'Failed to reprocess figures.');
    } finally {
      setReprocessingFiguresId(null);
    }
  };

  const handleDeleteDoc = async (docId) => {
    setActionError(null);
    setActionSuccess(null);
    try {
      await deleteDocument(docId);
      const updatedDocs = documents.filter((d) => d.id !== docId);
      setDocuments(updatedDocs);
      if (selectedDocId === docId) {
        if (updatedDocs.length > 0) {
          handleSelectDoc(updatedDocs[0].id);
        } else {
          setSelectedDocId(null);
          setSelectedDocDetail(null);
        }
      }
    } catch (err) {
      console.error('Failed to delete document:', err);
      setActionError(err.message || 'Failed to delete document.');
    }
  };

  return (
    <div className="app-container">
      <a href="#main-workspace" className="skip-link">
        Skip to study workspace
      </a>

      {/* Ambient Water Droplet Light/Dark Mesh Elements */}
      <div className="water-droplet-glow glow-1" aria-hidden="true" />
      <div className="water-droplet-glow glow-2" aria-hidden="true" />
      <div className="water-droplet-glow glow-3" aria-hidden="true" />

      <SettingsModal
        isOpen={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        theme={theme}
        onToggleTheme={toggleTheme}
        studyUiMode={studyUiMode}
        onChangeStudyUiMode={setStudyUiMode}
        retrievalStrategy={retrievalStrategy}
        onChangeRetrievalStrategy={setRetrievalStrategy}
        rerankingEnabled={rerankingEnabled}
        onChangeRerankingEnabled={setRerankingEnabled}
        queryOptEnabled={queryOptEnabled}
        onChangeQueryOptEnabled={setQueryOptEnabled}
        contextOptEnabled={contextOptEnabled}
        onChangeContextOptEnabled={setContextOptEnabled}
        verifyCitationsEnabled={verifyCitationsEnabled}
        onChangeVerifyCitationsEnabled={setVerifyCitationsEnabled}
        apiKeyOverride={apiKeyOverride}
        onChangeApiKeyOverride={setApiKeyOverride}
      />

      {/* Header Island */}
      <header className="app-header">
        <div className="header-left-group">
          <button
            type="button"
            className="btn-icon"
            onClick={() => setSidebarOpen((v) => !v)}
            aria-expanded={sidebarOpen}
            aria-controls="library-sidebar"
            aria-label={sidebarOpen ? 'Collapse textbook library' : 'Expand textbook library'}
            title={sidebarOpen ? 'Hide textbook library' : 'Show textbook library'}
          >
            {sidebarOpen ? <PanelLeftClose size={18} /> : <PanelLeftOpen size={18} />}
          </button>

          <div className="brand">
            <div className="brand-logo-wrap" style={{ display: 'flex', alignItems: 'center' }}>
              <StudyCraftLogo size={36} />
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.55rem', flexWrap: 'wrap' }}>
              <span className="brand-title">StudyCraft AI</span>
              <span className="brand-tag">Academic Assistant</span>
            </div>
          </div>
        </div>

        <div className="header-meta">
          {backendError ? (
            <span className="badge badge-conn-error" role="status">
              <WifiOff size={13} /> Disconnected
            </span>
          ) : (
            <span className="badge badge-conn-online" role="status" title={`Connected to ${BACKEND_ORIGIN}`}>
              <span className="pulse-dot" /> Online
            </span>
          )}

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={loadDocuments}
            title="Refresh Document List"
            disabled={loadingDocs}
          >
            <RefreshCw size={13} className={loadingDocs ? 'animate-spin' : ''} /> Refresh
          </button>

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => setSettingsOpen(true)}
            aria-label="Open settings and privacy"
            title="Settings & Privacy"
          >
            <Settings size={14} /> Settings
          </button>

          {/* Theme Toggle Button Pill */}
          <button
            type="button"
            className="theme-toggle-btn"
            onClick={toggleTheme}
            title={`Switch to ${theme === 'dark' ? 'Light' : 'Dark'} Mode`}
            aria-label={`Switch to ${theme === 'dark' ? 'Light' : 'Dark'} Mode`}
          >
            <div className={`theme-pill-thumb ${theme}`}>
              {theme === 'dark' ? <Moon size={14} /> : <Sun size={14} />}
            </div>
            <span className="theme-toggle-label">
              {theme === 'dark' ? 'Dark' : 'Light'}
            </span>
          </button>
        </div>
      </header>

      {/* Backend Error Banner */}
      {backendError && (
        <div className="error-banner" role="alert" style={{ margin: '1rem 1.5rem 0' }}>
          <WifiOff size={20} style={{ flexShrink: 0 }} />
          <div style={{ flex: 1 }}>
            <strong>Backend Connection Offline</strong>
            <p style={{ margin: '0.2rem 0 0.5rem' }}>{backendError}</p>
            <p style={{ fontSize: '0.8rem', margin: 0, opacity: 0.9 }}>
              Start backend:{' '}
              <code style={{ background: 'rgba(255,255,255,0.12)', padding: '0.1rem 0.4rem', borderRadius: '4px' }}>
                cd backend; .\venv\Scripts\uvicorn.exe app.main:app --reload
              </code>
            </p>
          </div>
          <button type="button" className="btn btn-secondary btn-sm" onClick={loadDocuments}>
            Retry Connection
          </button>
        </div>
      )}

      {/* Action Error Banner */}
      {actionError && !backendError && (
        <div className="error-banner" role="alert" style={{ margin: '1rem 1.5rem 0' }}>
          <WifiOff size={20} style={{ flexShrink: 0 }} />
          <div style={{ flex: 1 }}>
            <strong>Operation Error</strong>
            <p style={{ margin: '0.2rem 0 0' }}>{actionError}</p>
          </div>
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => setActionError(null)}>
            Dismiss
          </button>
        </div>
      )}

      {actionSuccess && !backendError && (
        <div className="success-banner" role="status" style={{ margin: '1rem 1.5rem 0' }}>
          <div style={{ flex: 1 }}>
            <strong>Done</strong>
            <p style={{ margin: '0.15rem 0 0' }}>{actionSuccess}</p>
          </div>
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => setActionSuccess(null)}>
            Dismiss
          </button>
        </div>
      )}

      {/* Main Grid View */}
      <main className={`main-layout ${sidebarOpen ? '' : 'sidebar-collapsed'}`}>
        {/* Left Column: Upload & Textbook Selection */}
        <aside id="library-sidebar" className="sidebar" aria-label="Textbook library">
          <PdfUploader
            onUploadSuccess={handleUploadSuccess}
            onOpenExisting={handleOpenExistingDoc}
          />
          <DocumentList
            documents={documents}
            selectedDocId={selectedDocId}
            onSelectDoc={handleSelectDoc}
            onDeleteDoc={handleDeleteDoc}
            onReprocessDoc={handleReprocessDoc}
            onReprocessFigures={handleReprocessFigures}
            reprocessingDocId={reprocessingDocId}
            reprocessingFiguresId={reprocessingFiguresId}
          />
        </aside>

        {/* Right Column: Interactive Study & Notes Area */}
        <section id="main-workspace" className="content-panel" aria-label="Study workspace">
          <StudyPanel
            documents={documents}
            selectedDocId={selectedDocId}
            selectedDocDetail={selectedDocDetail}
            onSelectDoc={handleSelectDoc}
            studyUiMode={studyUiMode}
            onChangeStudyUiMode={setStudyUiMode}
            retrievalStrategy={retrievalStrategy}
            onChangeRetrievalStrategy={setRetrievalStrategy}
            rerankingEnabled={rerankingEnabled}
            onChangeRerankingEnabled={setRerankingEnabled}
            queryOptEnabled={queryOptEnabled}
            onChangeQueryOptEnabled={setQueryOptEnabled}
            contextOptEnabled={contextOptEnabled}
            onChangeContextOptEnabled={setContextOptEnabled}
            verifyCitationsEnabled={verifyCitationsEnabled}
            onChangeVerifyCitationsEnabled={setVerifyCitationsEnabled}
            apiKeyOverride={apiKeyOverride}
            onChangeApiKeyOverride={setApiKeyOverride}
          />
        </section>
      </main>
    </div>
  );
}
