import React, { useState } from 'react';

const API_URL = "http://127.0.0.1:8000/verify";

export default function App() {
  const [refFile, setRefFile] = useState(null);
  const [refPreview, setRefPreview] = useState(null);
  
  const [questFile, setQuestFile] = useState(null);
  const [questPreview, setQuestPreview] = useState(null);

  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  // File Handlers
  const handleRefSelect = (e) => {
    const file = e.target.files[0];
    if (file) {
      setRefFile(file);
      setRefPreview(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  };

  const handleQuestSelect = (e) => {
    const file = e.target.files[0];
    if (file) {
      setQuestFile(file);
      setQuestPreview(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  };

  const clearRef = () => {
    setRefFile(null);
    setRefPreview(null);
    setResult(null);
  };

  const clearQuest = () => {
    setQuestFile(null);
    setQuestPreview(null);
    setResult(null);
  };

  // Helper to load demo sample images into state
  const loadDemoPreset = async (isGenuineSample) => {
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      // Create canvas generated sample signatures for instant offline demo
      const createCanvasBlob = (text, isForged = false) => {
        return new Promise((resolve) => {
          const canvas = document.createElement('canvas');
          canvas.width = 300;
          canvas.height = 150;
          const ctx = canvas.getContext('2d');
          
          ctx.fillStyle = '#ffffff';
          ctx.fillRect(0, 0, 300, 150);
          
          ctx.font = isForged ? 'italic 32px cursive' : '36px cursive';
          ctx.fillStyle = '#1e293b';
          ctx.lineWidth = isForged ? 2 : 3;
          ctx.strokeStyle = '#0f172a';
          
          ctx.beginPath();
          ctx.moveTo(30, 80);
          ctx.quadraticCurveTo(100, isForged ? 30 : 20, 150, 80);
          ctx.quadraticCurveTo(200, isForged ? 130 : 120, 270, 70);
          ctx.stroke();
          
          ctx.fillText(text, 50, 90);
          
          canvas.toBlob((blob) => {
            resolve(new File([blob], `${text}.png`, { type: 'image/png' }));
          }, 'image/png');
        });
      };

      const file1 = await createCanvasBlob("Signature_Ref", false);
      const file2 = isGenuineSample 
        ? await createCanvasBlob("Signature_Ref", false) 
        : await createCanvasBlob("Forged_Sign", true);

      setRefFile(file1);
      setRefPreview(URL.createObjectURL(file1));
      
      setQuestFile(file2);
      setQuestPreview(URL.createObjectURL(file2));

    } catch (err) {
      setError("Failed to load demo preset images.");
    } finally {
      setLoading(false);
    }
  };

  // API Submission
  const handleVerify = async () => {
    if (!refFile || !questFile) {
      setError("Please select both a reference signature and a questioned signature.");
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("reference", refFile);
      formData.append("questioned", questFile);

      const response = await fetch(API_URL, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || `Server returned error status ${response.status}`);
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message || "Failed to communicate with verification backend.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      {/* Header */}
      <header className="header">
        <div className="badge-pill">
          <span>AI Screening System</span>
        </div>
        <h1>AI-Based Cheque Signature Verification</h1>
        <p>Offline Signature Verification for Cheque Fraud Screening</p>
      </header>

      {/* Demo Preset Bar */}
      <div className="demo-preset-bar">
        <span className="demo-preset-label">Quick Demo Presets:</span>
        <button type="button" className="btn-demo" onClick={() => loadDemoPreset(true)}>
          ✓ Sample Genuine Pair
        </button>
        <button type="button" className="btn-demo" onClick={() => loadDemoPreset(false)}>
          ⚠ Sample Forged Pair
        </button>
      </div>

      {/* Error Banner */}
      {error && (
        <div className="error-banner">
          <span>⚠️ {error}</span>
        </div>
      )}

      {/* Upload Grid */}
      <div className="upload-grid">
        {/* Card 1: Reference Signature */}
        <div className="card">
          <div className="card-title">
            <span>1. Reference Signature</span>
            <span style={{ fontSize: '0.75rem', color: '#16a34a', background: '#dcfce7', padding: '2px 8px', borderRadius: '4px' }}>Genuine</span>
          </div>
          <div className="card-subtitle">Upload known genuine signature from account file</div>

          {refPreview ? (
            <div className="preview-container">
              <img src={refPreview} alt="Reference Signature" className="preview-image" />
              <button type="button" className="btn-remove-img" onClick={clearRef} title="Remove image">✕</button>
            </div>
          ) : (
            <label className="dropzone">
              <input type="file" accept="image/*" className="file-input" onChange={handleRefSelect} />
              <svg className="dropzone-icon" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.5" d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z"></path>
              </svg>
              <span className="dropzone-text">Click or drop reference signature</span>
              <span className="dropzone-subtext">PNG, JPG, BMP up to 10MB</span>
            </label>
          )}
        </div>

        {/* Card 2: Questioned Signature */}
        <div className="card">
          <div className="card-title">
            <span>2. Signature to Verify</span>
            <span style={{ fontSize: '0.75rem', color: '#2563eb', background: '#dbeafe', padding: '2px 8px', borderRadius: '4px' }}>Questioned</span>
          </div>
          <div className="card-subtitle">Upload signature from cheque needing verification</div>

          {questPreview ? (
            <div className="preview-container">
              <img src={questPreview} alt="Questioned Signature" className="preview-image" />
              <button type="button" className="btn-remove-img" onClick={clearQuest} title="Remove image">✕</button>
            </div>
          ) : (
            <label className="dropzone">
              <input type="file" accept="image/*" className="file-input" onChange={handleQuestSelect} />
              <svg className="dropzone-icon" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.5" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"></path>
              </svg>
              <span className="dropzone-text">Click or drop signature to verify</span>
              <span className="dropzone-subtext">PNG, JPG, BMP up to 10MB</span>
            </label>
          )}
        </div>
      </div>

      {/* Action Button */}
      <div className="action-area">
        <button
          type="button"
          className="btn-verify"
          onClick={handleVerify}
          disabled={loading || !refFile || !questFile}
        >
          {loading ? (
            <>
              <div className="spinner"></div>
              <span>Processing Signature Comparison...</span>
            </>
          ) : (
            <span>Verify Signature</span>
          )}
        </button>
      </div>

      {/* Verification Result Card */}
      {result && (
        <div className="result-card">
          <div className={`result-header ${result.is_genuine ? 'genuine' : 'forged'}`}>
            <div className="prediction-badge">
              <span>{result.is_genuine ? '✓' : '⚠️'}</span>
              <span>{result.prediction}</span>
            </div>
          </div>

          <div className="result-body">
            <div className="metrics-grid">
              {/* Metric 1: Similarity Score */}
              <div className="metric-box">
                <div className="metric-label">Similarity Score</div>
                <div className="metric-value">{result.similarity_pct.toFixed(2)}%</div>
                <div className="progress-bar-bg">
                  <div 
                    className="progress-bar-fill" 
                    style={{ 
                      width: `${result.similarity_pct}%`,
                      background: result.is_genuine ? '#16a34a' : '#dc2626'
                    }}
                  ></div>
                </div>
              </div>

              {/* Metric 2: Euclidean Distance */}
              <div className="metric-box">
                <div className="metric-label">Euclidean Distance</div>
                <div className="metric-value">{result.distance.toFixed(4)}</div>
              </div>

              {/* Metric 3: Threshold */}
              <div className="metric-box">
                <div className="metric-label">Cutoff Threshold</div>
                <div className="metric-value">{result.threshold.toFixed(4)}</div>
              </div>
            </div>

            {/* Note Disclaimer */}
            <div className="result-note">
              <strong>Note:</strong> {result.note || "Result is an AI-based screening prediction and should not be treated as definitive proof of fraud."}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
