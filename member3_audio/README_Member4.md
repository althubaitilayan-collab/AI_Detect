# 🎧 Audio Model Integration Guide (For Member 4)

Hi! Here is exactly how to navigate the repository and integrate my trained audio model (`wav2vec 2.0`) into the FastAPI backend. All specifications below strictly follow our approved **Phase 1 Report (AI_Detect.pdf)**.

## 📂 1. Locate Your Files
All audio-related assets are isolated in the `member3_audio/` folder to prevent conflicts with other modalities.
* **Trained Weights:** `member3_audio/robust_audio_classifier_head.pth` (~1 MB)
* **Integration Code & Thresholds:** `member3_audio/README_Member4.md` (This file)
* **Training Notebook:** `member3_audio/audio.ipynb` (Reference only; do not run in production)

## ⚙️ 2. Install Dependencies
Add these libraries to your FastAPI environment. They are required for raw waveform processing and inference:
```bash
pip install torch transformers librosa numpy

import torch
import torch.nn as nn
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load Frozen Backbone (Section 2.5 of AI_Detect.pdf)
backbone = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
backbone.eval()
for param in backbone.parameters():
    param.requires_grad = False

# 2. Define Head EXACTLY as trained (Algorithm 1, Line 19-28)
audio_head = nn.Sequential(
    nn.Linear(768, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.4),
    nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(64, 1), nn.Sigmoid()
)
audio_head.load_state_dict(torch.load("member3_audio/robust_audio_classifier_head.pth", map_location=device))
audio_head.eval()

# 3. Preprocessor (Section 4.2.2 of AI_Detect.pdf)
fe = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base")




import librosa

async def predict_audio(audio_path: str) -> float:
    # Section 4.2.2: Resample to 16kHz and convert to raw waveform tensor
    waveform, sr = librosa.load(audio_path, sr=16000, mono=True)
    
    inputs = fe(waveform, sampling_rate=16000, return_tensors="pt", padding=True)
    input_values = inputs.input_values.to(device)
    
    with torch.no_grad():
        hidden_states = backbone(input_values).last_hidden_state
        pooled = torch.mean(hidden_states, dim=1)
        score = audio_head(pooled).item()
        
    return round(score, 4)



def determine_verdict(visual_score: float, audio_score: float) -> str:
    """Implements FR4: Highest-Threat-First Logic"""
    Thigh = 0.7  # Likely Fake threshold
    Tmid = 0.5   # Suspicious threshold
    
    if visual_score >= Thigh or audio_score >= Thigh:
        return "Likely Fake"
    elif visual_score >= Tmid or audio_score >= Tmid:
        return "Suspicious"
    else:
        return "Likely Authentic"
