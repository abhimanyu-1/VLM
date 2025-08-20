import React, { useState, useRef, useEffect } from 'react';
import { Upload, ImageIcon, Loader2, Shield, AlertTriangle, CheckCircle, AlertCircle, Eye, Search } from 'lucide-react';

const DamageDetectionApp = () => {
  const [selectedImage, setSelectedImage] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [detectionResult, setDetectionResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [backendStatus, setBackendStatus] = useState('checking');
  const fileInputRef = useRef(null);

  const API_BASE_URL = 'http://localhost:5000/api';

  // Check backend health
  useEffect(() => {
    checkBackendHealth();
  }, []);

  const checkBackendHealth = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/health`);
      const data = await response.json();
      
      if (data.status === 'healthy') {
        setBackendStatus(data.model_loaded ? 'ready' : 'loading_model');
      } else {
        setBackendStatus('error');
      }
    } catch (error) {
      console.error('Backend health check failed:', error);
      setBackendStatus('offline');
    }
  };

  const handleImageUpload = (event) => {
    const file = event.target.files[0];
    if (file && file.type.startsWith('image/')) {
      // Check file size (10MB limit)
      if (file.size > 10 * 1024 * 1024) {
        setError('File size too large. Maximum size is 10MB.');
        return;
      }

      setSelectedImage(file);
      setError(null);
      setDetectionResult(null);
      
      const reader = new FileReader();
      reader.onload = (e) => {
        setImagePreview(e.target.result);
      };
      reader.readAsDataURL(file);
    } else {
      setError('Please select a valid image file.');
    }
  };

  const detectDamage = async () => {
    if (!selectedImage || backendStatus !== 'ready') return;
    
    setLoading(true);
    setError(null);
    setDetectionResult(null);
    
    try {
      const formData = new FormData();
      formData.append('image', selectedImage);
      
      const response = await fetch(`${API_BASE_URL}/detect-damage`, {
        method: 'POST',
        body: formData,
      });
      
      const data = await response.json();
      
      if (data.success) {
        setDetectionResult(data);
      } else {
        setError(data.error || 'Failed to detect damage');
      }
    } catch (error) {
      console.error('Error detecting damage:', error);
      setError('Failed to connect to the server. Please make sure the backend is running.');
    } finally {
      setLoading(false);
    }
  };

  const getStatusMessage = () => {
    switch (backendStatus) {
      case 'checking': return { text: 'Checking backend status...', color: 'text-yellow-600', icon: <Loader2 className="w-4 h-4 animate-spin" /> };
      case 'ready': return { text: 'System ready for damage detection', color: 'text-green-600', icon: <CheckCircle className="w-4 h-4" /> };
      case 'loading_model': return { text: 'Loading AI model...', color: 'text-yellow-600', icon: <Loader2 className="w-4 h-4 animate-spin" /> };
      case 'error': return { text: 'Backend error', color: 'text-red-600', icon: <AlertCircle className="w-4 h-4" /> };
      case 'offline': return { text: 'Backend offline', color: 'text-red-600', icon: <AlertCircle className="w-4 h-4" /> };
      default: return { text: 'Unknown status', color: 'text-gray-600', icon: <AlertCircle className="w-4 h-4" /> };
    }
  };

  const statusInfo = getStatusMessage();

  return (
    <div className="min-h-screen bg-gradient-to-br from-gray-50 to-slate-100 p-4">
      <div className="max-w-6xl mx-auto">
        {/* Header */}
        <div className="text-center mb-8">
          <h1 className="text-4xl font-bold text-gray-800 mb-2 flex items-center justify-center gap-3">
            <Shield className="w-10 h-10 text-blue-600" />
            AI Damage Detection System
          </h1>
          <p className="text-gray-600 text-lg mb-4">
            Advanced AI-powered damage and defect detection
          </p>
          
          {/* Backend Status */}
          <div className={`inline-flex items-center gap-2 px-3 py-1 rounded-full text-sm font-medium ${statusInfo.color} bg-white shadow-sm border`}>
            {statusInfo.icon}
            {statusInfo.text}
          </div>
        </div>

        {/* Error Message */}
        {error && (
          <div className="mb-6 bg-red-50 border border-red-200 rounded-xl p-4 flex items-center gap-3">
            <AlertCircle className="w-5 h-5 text-red-600" />
            <p className="text-red-700">{error}</p>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          {/* Left Panel - Image Upload & Preview */}
          <div className="space-y-6">
            {/* Upload Area */}
            <div className="bg-white rounded-xl shadow-lg p-6">
              <h2 className="text-2xl font-semibold text-gray-800 mb-4 flex items-center gap-2">
                <Upload className="w-6 h-6 text-blue-600" />
                Upload Image for Inspection
              </h2>
              
              <div 
                className="border-2 border-dashed border-blue-300 rounded-lg p-8 text-center hover:border-blue-400 transition-colors cursor-pointer"
                onClick={() => fileInputRef.current?.click()}
              >
                <ImageIcon className="w-12 h-12 text-blue-400 mx-auto mb-4" />
                <p className="text-gray-600 text-lg mb-2">
                  Click to upload an image for damage detection
                </p>
                <p className="text-gray-400 text-sm">
                  Supports JPG, PNG, GIF, and other image formats (max 10MB)
                </p>
              </div>
              
              <input
                type="file"
                ref={fileInputRef}
                onChange={handleImageUpload}
                accept="image/*"
                className="hidden"
              />
            </div>

            {/* Image Preview */}
            {imagePreview && (
              <div className="bg-white rounded-xl shadow-lg p-6">
                <h3 className="text-xl font-semibold text-gray-800 mb-4">Image Preview</h3>
                <div className="rounded-lg overflow-hidden border border-gray-200">
                  <img
                    src={imagePreview}
                    alt="Preview"
                    className="w-full h-auto max-h-96 object-contain"
                  />
                </div>
                <p className="text-gray-500 text-sm mt-2">
                  File: {selectedImage?.name} ({Math.round(selectedImage?.size / 1024)}KB)
                </p>
              </div>
            )}
          </div>

          {/* Right Panel - Detection Controls & Results */}
          <div className="space-y-6">
            {/* Detection Controls */}
            <div className="bg-white rounded-xl shadow-lg p-6">
              <h2 className="text-2xl font-semibold text-gray-800 mb-4 flex items-center gap-2">
                <Search className="w-6 h-6 text-blue-600" />
                Damage Detection
              </h2>
              
              <p className="text-gray-600 mb-6">
                Our AI system will analyze your image for any signs of damage, defects, or anomalies and provide detailed findings.
              </p>

              <button
                onClick={detectDamage}
                disabled={!selectedImage || loading || backendStatus !== 'ready'}
                className="w-full bg-blue-600 text-white py-3 px-6 rounded-lg font-medium hover:bg-blue-700 disabled:bg-gray-400 disabled:cursor-not-allowed transition-colors flex items-center justify-center gap-2"
              >
                {loading ? (
                  <Loader2 className="w-5 h-5 animate-spin" />
                ) : (
                  <Eye className="w-5 h-5" />
                )}
                {loading ? 'Analyzing Image...' : 'Start Damage Detection'}
              </button>
            </div>

            {/* Results */}
            {detectionResult && (
              <div className="bg-white rounded-xl shadow-lg p-6">
                <h2 className="text-2xl font-semibold text-gray-800 mb-4">
                  Detection Results
                </h2>
                
                {detectionResult.damage_detected ? (
                  <div className="space-y-4">
                    {/* Damage Found */}
                    <div className="bg-red-50 border border-red-200 rounded-lg p-4">
                      <div className="flex items-center gap-3 mb-3">
                        <AlertTriangle className="w-6 h-6 text-red-600" />
                        <h3 className="text-lg font-semibold text-red-800">Damage Detected</h3>
                      </div>
                      <div className="space-y-3">
                        <div>
                          <h4 className="font-medium text-gray-800 mb-1">Damage Summary:</h4>
                          <p className="text-gray-700">{detectionResult.damage_summary}</p>
                        </div>
                        <div>
                          <h4 className="font-medium text-gray-800 mb-1">Detailed Analysis:</h4>
                          <p className="text-gray-700 leading-relaxed">{detectionResult.detailed_description}</p>
                        </div>
                        <div className="flex items-center gap-2">
                          <span className="text-sm font-medium text-gray-600">Confidence:</span>
                          <span className="text-sm font-bold text-red-600">{detectionResult.confidence}%</span>
                        </div>
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="bg-green-50 border border-green-200 rounded-lg p-6">
                    <div className="flex items-center gap-3 mb-3">
                      <CheckCircle className="w-6 h-6 text-green-600" />
                      <h3 className="text-lg font-semibold text-green-800">No Damage Detected</h3>
                    </div>
                    <p className="text-green-700 mb-3">
                      ✅ Great news! Our AI analysis found no visible damage or defects in the uploaded image.
                    </p>
                    <p className="text-gray-600 text-sm">
                      The image appears to be in good condition with no signs of structural damage, cracks, dents, or other defects.
                    </p>
                    <div className="flex items-center gap-2 mt-3">
                      <span className="text-sm font-medium text-gray-600">Analysis Confidence:</span>
                      <span className="text-sm font-bold text-green-600">{detectionResult.confidence}%</span>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Status Messages */}
            {!selectedImage && backendStatus === 'ready' && (
              <div className="bg-yellow-50 border border-yellow-200 rounded-xl p-6 text-center">
                <Shield className="w-8 h-8 text-yellow-600 mx-auto mb-2" />
                <p className="text-yellow-700">
                  Please upload an image to begin damage detection analysis.
                </p>
              </div>
            )}

            {backendStatus !== 'ready' && (
              <div className="bg-blue-50 border border-blue-200 rounded-xl p-6 text-center">
                <p className="text-blue-700">
                  {backendStatus === 'offline' 
                    ? 'Backend server is not running. Please start the Flask server.' 
                    : backendStatus === 'loading_model'
                    ? 'AI model is loading. This may take a few minutes on first startup.'
                    : 'Connecting to backend server...'}
                </p>
              </div>
            )}
          </div>
        </div>

        {/* Footer */}
        <div className="text-center mt-12 text-gray-500">
          <p>
            Powered by Microsoft Florence-2 Large Model for Damage Detection
            <br />
            <span className="text-sm">
              Backend: Flask API • Frontend: React • AI: Transformers + PyTorch
            </span>
          </p>
        </div>
      </div>
    </div>
  );
};

export default DamageDetectionApp;