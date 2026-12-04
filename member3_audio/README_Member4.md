# 🎙️ Audio Deepfake Detection Model (Member 3)

## 📊 Model Overview
This module detects fake or manipulated audio using a robust Transfer Learning architecture. 
- **Base Feature Extractor:** Facebook's `wav2vec2-base` (Frozen).
- **Classifier:** Lightweight 3-layer MLP with BatchNorm and Dropout (0.5).
- **Training Data:** 10,820 diverse audio clips (YouTube, WhatsApp, TikTok compression).
- **Validation Strategy:** Strict Speaker-ID splitting to prevent data leakage.

### 🏆 Final Performance Metrics
- **Accuracy:** 99.36%
- **Precision:** 99.76%
- **Recall:** 100.00%
- **F1-Score:** 99.38%
- **ROC-AUC:** 99.99%

---

## 🛠️ Integration Guide for Backend (Member 4)

### 1. Required Dependencies
Ensure the backend environment has the following installed:
```bash
pip install torch transformers librosa numpy
