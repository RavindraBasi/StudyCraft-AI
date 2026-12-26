import React, { useState, useRef } from 'react';
import { Upload, FileText, AlertCircle, CheckCircle2, Loader2, X, Info, ExternalLink } from 'lucide-react';
import { BACKEND_ORIGIN, uploadPdf } from '../services/api';

export default function PdfUploader({ onUploadSuccess, onOpenExisting }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState(null);
  const [successMsg, setSuccessMsg] = useState(null);
  const [duplicateInfo, setDuplicateInfo] = useState(null);
  const [warningMsg, setWarningMsg] = useState(null);
  const fileInputRef = useRef(null);

  const resetMessages = () => {
    setError(null);
    setSuccessMsg(null);
    setDuplicateInfo(null);
    setWarningMsg(null);
  };

  const handleFileSelect = (file) => {
    resetMessages();

    if (!file) return;

    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setError(`"${file.name}" is not a valid PDF file. Only .pdf files are accepted.`);
      setSelectedFile(null);
      return;
    }

    if (file.size === 0) {
      setError(`"${file.name}" is empty (0 bytes). Please select a valid PDF document.`);
      setSelectedFile(null);
      return;
    }

    setSelectedFile(file);
  };

  const handleUpload = async () => {
    if (!selectedFile || isUploading) return;

    resetMessages();
    setIsUploading(true);

    try {
      const docData = await uploadPdf(selectedFile);
      setIsUploading(false);

      const title = docData.display_title || docData.filename || selectedFile.name;

      if (docData.is_duplicate) {
        setDuplicateInfo({
          docId: docData.existing_document_id || docData.id,
          title,
          message:
            docData.duplicate_message ||
            'This textbook is already in your library. You can open the existing document.',
        });
        setSelectedFile(null);
        if (fileInputRef.current) fileInputRef.current.value = '';
        return;
      }

      if (docData.status === 'empty') {
        setWarningMsg(
          `"${title}" was added, but contains no selectable text. This document may contain scanned or image-only pages.`
        );
        setSelectedFile(null);
        if (fileInputRef.current) fileInputRef.current.value = '';
        if (onUploadSuccess) onUploadSuccess(docData);
      } else if (docData.status === 'failed') {
        setError(
          `Processing failed for "${title}": ${docData.error_message || 'Could not finish processing PDF content.'} You can retry from the library.`
        );
        setSelectedFile(null);
        if (fileInputRef.current) fileInputRef.current.value = '';
        if (onUploadSuccess) onUploadSuccess(docData);
      } else {
        const coverage =
          typeof docData.text_coverage_pct === 'number'
            ? ` Text coverage: ${docData.text_coverage_pct}%.`
            : '';
        setSuccessMsg(
          `"${title}" uploaded & indexed! ${docData.page_count ?? 0} pages ready for search.${coverage}`
        );
        if (docData.empty_pages_count > 0) {
          setWarningMsg(
            `${docData.empty_pages_count} of ${docData.page_count} page(s) contain no extractable text; this document may contain scanned pages.`
          );
        }
        setSelectedFile(null);
        if (fileInputRef.current) fileInputRef.current.value = '';
        if (onUploadSuccess) onUploadSuccess(docData);
      }
    } catch (err) {
      setIsUploading(false);
      const isNetworkErr =
        err.message &&
        (err.message.includes('Failed to fetch') || err.message.includes('NetworkError'));
      if (isNetworkErr) {
        setError(
          `Cannot connect to backend server at ${BACKEND_ORIGIN}. Please ensure the backend is running.`
        );
      } else {
        setError(err.message || 'Failed to upload PDF file.');
      }
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelect(e.dataTransfer.files[0]);
    }
  };

  const handleChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFileSelect(e.target.files[0]);
    }
  };

  const clearSelectedFile = () => {
    setSelectedFile(null);
    resetMessages();
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleOpenExistingClick = () => {
    if (duplicateInfo && onOpenExisting) {
      onOpenExisting(duplicateInfo.docId);
      setDuplicateInfo(null);
    }
  };

  return (
    <div className="card">
      <h3 className="card-title">
        <Upload size={18} /> Upload PDF Textbook
      </h3>

      <div
        className={`upload-zone ${isDragging ? 'dragging' : ''}`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={() => !selectedFile && !isUploading && fileInputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if ((e.key === 'Enter' || e.key === ' ') && !selectedFile && !isUploading) {
            e.preventDefault();
            fileInputRef.current?.click();
          }
        }}
        aria-label="Upload PDF Textbook"
      >
        <input
          type="file"
          ref={fileInputRef}
          onChange={handleChange}
          accept=".pdf,application/pdf"
          style={{ display: 'none' }}
        />

        {isUploading ? (
          <>
            <Loader2 className="upload-icon animate-spin" size={36} />
            <p className="upload-text">Processing PDF Textbook...</p>
            <p className="upload-hint">Indeterminate progress — exact step duration depends on PDF size</p>
            <div className="upload-stage-stepper" role="status" aria-live="polite">
              <span className="upload-stage-pill active">Validating</span>
              <span className="upload-stage-pill active">Extracting</span>
              <span className="upload-stage-pill active">Chunking</span>
              <span className="upload-stage-pill active">Indexing</span>
            </div>
          </>
        ) : selectedFile ? (
          <div className="selected-file-box" onClick={(e) => e.stopPropagation()}>
            <FileText className="upload-icon" size={36} />
            <div className="file-meta">
              <span className="selected-filename" title={selectedFile.name}>
                {selectedFile.name}
              </span>
              <span className="selected-filesize">
                {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB
              </span>
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={clearSelectedFile}
              title="Remove selected file"
              aria-label="Remove selected file"
            >
              <X size={16} />
            </button>
          </div>
        ) : (
          <>
            <FileText className="upload-icon" size={36} />
            <p className="upload-text">Click or Drag &amp; Drop PDF here</p>
            <p className="upload-hint">Supports PDF documents up to 50MB</p>
          </>
        )}
      </div>

      {selectedFile && !isUploading && (
        <button
          className="btn btn-primary w-full"
          style={{ marginTop: '1rem', width: '100%' }}
          onClick={handleUpload}
        >
          <Upload size={16} /> Upload Selected PDF
        </button>
      )}

      {duplicateInfo && (
        <div className="duplicate-banner" role="status">
          <Info size={20} style={{ flexShrink: 0 }} />
          <div style={{ flex: 1, minWidth: 0 }}>
            <strong>Duplicate Textbook Detected</strong>
            <p>{duplicateInfo.message}</p>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              style={{ marginTop: '0.5rem' }}
              onClick={handleOpenExistingClick}
            >
              <ExternalLink size={13} /> Open &ldquo;{duplicateInfo.title}&rdquo;
            </button>
          </div>
        </div>
      )}

      {successMsg && (
        <div className="success-banner" role="status">
          <CheckCircle2 size={20} style={{ flexShrink: 0 }} />
          <div>
            <strong>Upload Success</strong>
            <p>{successMsg}</p>
          </div>
        </div>
      )}

      {warningMsg && (
        <div className="warning-banner" role="status">
          <AlertCircle size={20} style={{ flexShrink: 0 }} />
          <div>
            <strong>Extraction Notice</strong>
            <p>{warningMsg}</p>
          </div>
        </div>
      )}

      {error && (
        <div className="error-banner" role="alert">
          <AlertCircle size={20} style={{ flexShrink: 0 }} />
          <div>
            <strong>Upload Error</strong>
            <p>{error}</p>
          </div>
        </div>
      )}
    </div>
  );
}
