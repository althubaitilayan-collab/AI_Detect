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



import torch
import torch.nn as nn

class AudioClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(768, 256), 
            nn.BatchNorm1d(256), 
            nn.ReLU(), 
            nn.Dropout(0.5),
            nn.Linear(256, 64), 
            nn.ReLU(), 
            nn.Dropout(0.3),
            nn.Linear(64, 1), 
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)



from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor
import os

# 1. Set device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Load the frozen Wav2Vec2 feature extractor (Downloads ~350MB on first run)
WAV2VEC_MODEL = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").to(DEVICE)
WAV2VEC_MODEL.eval() # Set to evaluation mode
FEATURE_EXTRACTOR = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base")

# 3. Initialize and load your trained classifier
AUDIO_CLASSIFIER = AudioClassifier().to(DEVICE)

# Path to the weights file in this folder
WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "robust_audio_classifier_head.pth")

# Load weights (map_location ensures it works even if trained on GPU and run on CPU)
AUDIO_CLASSIFIER.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
AUDIO_CLASSIFIER.eval()

print("✅ Audio Model loaded successfully!")



import librosa
import numpy as np

def predict_audio_file(file_path: str) -> dict:
    """
    Analyzes an audio file and returns a fake probability score.
    
    Args:
        file_path (str): Path to the uploaded audio file.
        
    Returns:
        dict: Contains 'score' (0.0 to 1.0) and 'verdict' (string).
    """
    try:
        # Load audio at 16kHz mono (Required for Wav2Vec2)
        waveform, sr = librosa.load(file_path, sr=16000, mono=True)
        
        chunk_size = 16000 * 5  # 5 seconds in samples
        scores = []
        
        with torch.no_grad():
            # Process audio in 5-second chunks
            for i in range(0, len(waveform), chunk_size):
                chunk = waveform[i:i + chunk_size]
                
                # Skip chunks that are too short to be meaningful
                if len(chunk) < 16000: 
                    continue
                    
                # Pad or crop chunk to exactly 5 seconds (80,000 samples)
                if len(chunk) > 80000:
                    chunk = chunk[:80000]
                else:
                    chunk = np.pad(chunk, (0, 80000 - len(chunk)))
                    
                # Extract Wav2Vec2 embeddings
                inputs = FEATURE_EXTRACTOR(
                    chunk, sampling_rate=16000, return_tensors="pt", padding=True
                ).input_values.to(DEVICE)
                
                outputs = WAV2VEC_MODEL(inputs).last_hidden_state
                pooled = torch.mean(outputs, dim=1) # Mean pooling
                
                # Get prediction from the classifier
                pred = AUDIO_CLASSIFIER(pooled).item()
                scores.append(pred)
                
        # Calculate average score across all chunks
        final_score = float(np.mean(scores)) if scores else 0.0
        
        # Determine verdict based on thresholds
        if final_score < 0.50:
            verdict = "Real"
        elif final_score < 0.70:
            verdict = "Suspicious"
        else:
            verdict = "Fake"
            
        return {
            "score": round(final_score, 4),
            "verdict": verdict,
            "status": "success"
        }
        
    except Exception as e:
        return {
            "score": 0.0,
            "verdict": "Error",
            "status": "error",
            "message": str(e)
        }



