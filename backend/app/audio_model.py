
import asyncio
from pathlib import Path

import librosa
import torch
import torch.nn as nn
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HEAD_PATH = (
    Path(__file__).resolve().parents[2]
    / "member3_audio"
    / "robust_audio_classifier_head.pth"
)

backbone = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").to(device).eval()
fe = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base")

head = nn.Sequential(
    nn.Linear(768, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.5),
    nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(64, 1), nn.Sigmoid(),
)
state = torch.load(HEAD_PATH, map_location=device)
state = {k[4:] if k.startswith('net.') else k: v for k, v in state.items()}
head.load_state_dict(state)
head.to(device).eval()


def _predict_sync(audio_path: str):
    wav, _ = librosa.load(audio_path, sr=16000, mono=True)
    if len(wav) < 8000:  # shorter than 0.5 s
        return None
    x = fe(wav, sampling_rate=16000, return_tensors="pt").input_values.to(device)
    with torch.no_grad():
        pooled = backbone(x).last_hidden_state.mean(dim=1)
        return round(head(pooled).item(), 4)


async def predict_audio(audio_path):
    if audio_path is None:
        return None
    return await asyncio.to_thread(_predict_sync, audio_path)
