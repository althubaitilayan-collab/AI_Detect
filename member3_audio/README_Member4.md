# 🎙️ Audio Deepfake Detection Module (Member 3)

## ⚠️ CRITICAL ARCHITECTURE NOTE
The file `robust_audio_classifier_head.pth` contains **only the lightweight classifier weights**, NOT the Wav2Vec2 model. You MUST define the exact `AudioClassifier` architecture below before calling `torch.load()`, or the backend will crash.

## 📊 Model Overview
- **Base Feature Extractor:** Facebook `wav2vec2-base` (frozen)
- **Classifier:** 3‑layer MLP with BatchNorm + Dropout(0.5)
- **Training Data:** 10,820 diverse clips (YouTube / WhatsApp / TikTok compression)
- **Validation:** Strict Speaker‑ID split (70/15/15) to prevent leakage

### 🏆 Final Performance Metrics
- Accuracy: 99.36% | Precision: 99.76% | Recall: 100.00% | F1: 99.38% | ROC‑AUC: 99.99%

---

## 🛠️ Backend Integration (Member 4)

### Step 0 — Dependencies
```bash
pip install torch transformers librosa numpy soundfile
