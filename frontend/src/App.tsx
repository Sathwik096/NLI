import React, { useState } from 'react';
import axios from 'axios';
import './App.css';

interface PredictionResult {
  prediction: string;
  confidence: number;
  label_idx: number;
}

const App: React.FC = () => {
  const [premise, setPremise] = useState<string>('');
  const [hypothesis, setHypothesis] = useState<string>('');
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const handleInference = async () => {
    if (!premise || !hypothesis) {
      setError('Please provide both premise and hypothesis');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await axios.post<PredictionResult>('http://localhost:8000/predict', {
        premise,
        hypothesis
      });
      setResult(response.data);
    } catch (err: any) {
      console.error(err);
      setError(err.response?.data?.detail || 'Failed to connect to the inference server. Make sure the backend is running.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <div className="glass-card">
        <h1>Indic NLI Inference</h1>
        <p className="subtitle">Multilingual Natural Language Inference (en, hi, mr, gu)</p>

        <div className="input-group">
          <label htmlFor="premise">Premise Statement</label>
          <textarea
            id="premise"
            rows={3}
            placeholder="e.g., The cat sat on the mat."
            value={premise}
            onChange={(e) => setPremise(e.target.value)}
          />
        </div>

        <div className="input-group">
          <label htmlFor="hypothesis">Hypothesis Statement</label>
          <textarea
            id="hypothesis"
            rows={3}
            placeholder="e.g., The cat is on the mat."
            value={hypothesis}
            onChange={(e) => setHypothesis(e.target.value)}
          />
        </div>

        <button 
          className="btn-predict" 
          onClick={handleInference}
          disabled={loading}
        >
          {loading ? <span className="loading-dots">Analyzing</span> : 'Predict Inference'}
        </button>

        {error && (
          <div className="result-area" style={{ borderColor: '#ef4444', background: 'rgba(239, 68, 68, 0.05)' }}>
            <p style={{ color: '#ef4444' }}>{error}</p>
          </div>
        )}

        {result && (
          <div className={`result-area ${result ? 'visible' : ''}`}>
            <p className="result-label">Inference Result</p>
            <p className="result-value">
              {result.prediction === 'entailment' ? '✅ Entailment' : '❌ Not Entailment'}
            </p>
            <p className="result-label">Confidence: {(result.confidence * 100).toFixed(2)}%</p>
            <div className="confidence-bar">
              <div 
                className="confidence-fill" 
                style={{ 
                  width: `${result.confidence * 100}%`,
                  backgroundColor: result.prediction === 'entailment' ? '#10b981' : '#f59e0b'
                }}
              ></div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
