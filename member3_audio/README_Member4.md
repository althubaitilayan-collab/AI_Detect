
#  Audio Model Integration Guide (For Member 4)
   > **⚠️ IMPORTANT UPDATE (Nov 23):** 
   > The audio model was retrained using corrected dataset labels. 
   > **New Performance:** 97.01% Accuracy | 98.21% Recall | 0.9972 ROC-AUC.
   > The backend aggregation logic (0.7 / 0.5 thresholds) remains unchanged and is fully compatible with these improved weights.
> 
This document provides the exact specifications, code, and logic required to integrate the Audio Modality (`wav2vec 2.0`) into the FastAPI backend. All implementations below strictly adhere to **Algorithm 2** and **FR4** defined in the approved Phase 1 Report (`AI_Detect.pdf`).

## 📂 1. Repository Navigation & Assets
All audio-related assets are isolated in the `member3_audio/` directory to prevent conflicts with visual or backend modules.

| File | Description | Reference in AI_Detect.pdf |
| :--- | :--- | :--- |
| `robust_audio_classifier_head.pth` | Trained binary classification head weights (~1 MB). Only this head is trainable; backbone is frozen. | Sec 2.5, Alg 1 (Line 18-29) |
| `audio.ipynb` | Complete Colab notebook showing training pipeline, augmentation, and evaluation. | Sec 4.4.1, Alg 1 |
| `README_Member4.md` | This integration guide. | N/A |

## ⚙️ 2. Environment Setup
Install the following dependencies in your FastAPI environment. These are required for raw waveform processing and model inference:

```bash
pip install torch transformers librosa numpy
```

## 💻 3. Model Initialization (Startup Only)
Load the frozen backbone and trained classification head **once** when the FastAPI server starts. Do not reload per request to maintain sub-second latency as specified in Section 2.5.

```python
import torch
import torch.nn as nn
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load Frozen Backbone (Sec 2.5: Lightweight Design)
backbone = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
backbone.eval()
for param in backbone.parameters():
    param.requires_grad = False

# 2. Define Head EXACTLY as trained (Alg 1, Lines 19-28)
audio_head = nn.Sequential(
    nn.Linear(768, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.4),
    nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(64, 1), nn.Sigmoid()
)
audio_head.load_state_dict(
    torch.load("member3_audio/robust_audio_classifier_head.pth", map_location=device)
)
audio_head.eval()

# 3. Preprocessor (Sec 4.2.2: Media Preprocessing)
fe = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base")
```

## 🔊 4. Async Inference Function
Use this function inside `asyncio.gather()` alongside Member 2's visual prediction. Note the mandatory **16 kHz resampling** requirement from Section 4.2.2.

```python
import librosa

async def predict_audio(audio_path: str) -> float:
    """
    Processes audio track and returns fake confidence score [0.0 - 1.0].
    Implements Sec 4.2.2 and Alg 2 (Lines 7-8).
    """
    # Resample to 16kHz and convert to raw waveform tensor
    waveform, sr = librosa.load(audio_path, sr=16000, mono=True)
    
    inputs = fe(waveform, sampling_rate=16000, return_tensors="pt", padding=True)
    input_values = inputs.input_values.to(device)
    
    with torch.no_grad():
        hidden_states = backbone(input_values).last_hidden_state
        pooled = torch.mean(hidden_states, dim=1)
        score = audio_head(pooled).item()
        
    return round(score, 4)
```

## ⚖️ 5. Aggregation Logic (FR4 Implementation)
When combining the audio score with the visual score, you **must** use the thresholds defined in **Table 3.1 (Page 12)** and **Algorithm 2 (Page 20)**. Do not use arbitrary values.

```python
def determine_verdict(visual_score: float, audio_score: float) -> str:
    """
    Implements FR4: Highest-Threat-First Logic (Table 3.1, Page 12)
    Thigh = 0.7, Tmid = 0.5
    """
    Thigh = 0.7  # Likely Fake threshold
    Tmid = 0.5   # Suspicious threshold
    
    if visual_score >= Thigh or audio_score >= Thigh:
        return "Likely Fake"
    elif visual_score >= Tmid or audio_score >= Tmid:
        return "Suspicious"
    else:
        return "Likely Authentic"
```

## ⚠️ Critical Constraints from Phase 1 Report

1.  **Do NOT unfreeze the backbone:** My saved weights are *only* for the classification head. The backbone must remain frozen to maintain the lightweight performance target outlined in Section 2.5.
2.  **16 kHz is non-negotiable:** `wav2vec 2.0` was pre-trained exclusively on 16 kHz audio. Feeding it 44.1 kHz or 48 kHz will produce garbage scores (Section 4.2.2).
3.  **Memory Management:** The backbone is ~360MB. If deploying on consumer hardware without a dedicated GPU, set `device = "cpu"` and expect slightly higher latency (Appendix A, Table A.1).
4.  **Threshold Justification:** During evaluation, my model achieved 82.5% accuracy with 100% Recall. The 0.7/0.5 thresholds were specifically chosen to preserve this high sensitivity while managing false positives. Changing them will break the security guarantees outlined in Section 4.2.4 ("minimising false authentic predictions").
5.  **Parallel Execution:** Ensure `predict_audio` runs concurrently with `predict_visual` using `asyncio.gather()`. Sequential execution will double latency and violate the real-time design goal (Section 2.5, Point 2).
