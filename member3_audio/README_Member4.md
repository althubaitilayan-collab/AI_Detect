# 🎧 Audio Model Integration Guide (For Member 4)

This document contains the exact code and logic required to integrate the Audio Model (wav2vec 2.0) into the FastAPI backend.

## 💻 3. Initialize the Model at Startup
Load the frozen backbone and the trained classification head **once** when the FastAPI server starts. Do not reload this per request.

```python
import torch
import torch.nn as nn
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load Frozen Backbone (Section 2.5 of AI_Detect.pdf)
backbone = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
backbone.eval()
for param in backbone.parameters():
    param.requires_grad = False

# 2. Define Head EXACTLY as trained (Algorithm 1)
audio_head = nn.Sequential(
    nn.Linear(768, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.4),
    nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(64, 1), nn.Sigmoid()
)
audio_head.load_state_dict(torch.load("member3_audio/robust_audio_classifier_head.pth", map_location=device))
audio_head.eval()

# 3. Preprocessor (Section 4.2.2)
fe = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base")
