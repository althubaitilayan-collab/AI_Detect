# 🎧 Audio Model Integration Guide (For Member 4)

> **⚠️ IMPORTANT UPDATE (Nov 23):**
> The audio model was retrained using corrected dataset labels.
> **New Performance:** 97.01% Accuracy | 98.21% Recall | 0.9972 ROC-AUC.
> The backend aggregation logic (0.7 / 0.5 thresholds) remains unchanged.

## 💻 1. Model Initialization
```python
import torch, torch.nn as nn
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
backbone = Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base')
backbone.eval()
for param in backbone.parameters(): param.requires_grad = False

# Head EXACTLY as trained (Dropout 0.5)
audio_head = nn.Sequential(
    nn.Linear(768, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.5),
    nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(64, 1), nn.Sigmoid()
)
audio_head.load_state_dict(torch.load('member3_audio/robust_audio_classifier_head.pth', map_location=device))
audio_head.eval()
fe = Wav2Vec2FeatureExtractor.from_pretrained('facebook/wav2vec2-base')
```

## 🔊 2. Async Inference
```python
import librosa
async def predict_audio(audio_path: str) -> float:
    waveform, sr = librosa.load(audio_path, sr=16000, mono=True)
    inputs = fe(waveform, sampling_rate=16000, return_tensors='pt', padding=True)
    with torch.no_grad():
        hidden_states = backbone(inputs.input_values.to(device)).last_hidden_state
        pooled = torch.mean(hidden_states, dim=1)
        return round(audio_head(pooled).item(), 4)
```

## ⚖️ 3. Aggregation Logic (FR4)
> **⚠️ CRITICAL:** Although 0.57 is optimal for binary analysis, you MUST use 0.5 and 0.7 in production to avoid data leakage.
```python
def determine_verdict(v_score, a_score):
    if v_score >= 0.7 or a_score >= 0.7: return 'Likely Fake'
    elif v_score >= 0.5 or a_score >= 0.5: return 'Suspicious'
    else: return 'Likely Authentic'
```

## ⚠️ Constraints
1. Do NOT unfreeze the backbone.
2. 16 kHz resampling is non-negotiable.
3. Run predict_audio concurrently with predict_visual using asyncio.gather().