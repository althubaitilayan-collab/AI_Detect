import asyncio
import os
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn as nn
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

ROOT = Path(__file__).resolve().parents[2]
AUDIO_DIR = ROOT / "member3_audio"
# "v1": one head, whole clip.  "v4": three heads, 4 s windows (Member 3, v4_robust).
VERSION = os.getenv("AI_AUDIO_VERSION", "v1").lower()
SR = 16000
WIN = 4 * SR

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
backbone = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").to(device).eval()
fe = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base")


def _new_head():
    return nn.Sequential(
        nn.Linear(768, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(64, 1), nn.Sigmoid(),
    )


def _load_head(path):
    state = torch.load(path, map_location=device)
    state = {k[4:] if k.startswith("net.") else k: v for k, v in state.items()}
    head = _new_head()
    head.load_state_dict(state)
    return head.to(device).eval()


def _v1_path():
    p = AUDIO_DIR / "audio_head_v1.pth"
    return p if p.exists() else AUDIO_DIR / "robust_audio_classifier_head.pth"


_HEADS = {}


def get_heads(version):
    if version not in _HEADS:
        if version == "v1":
            _HEADS[version] = [_load_head(_v1_path())]
        elif version == "v4":
            files = sorted(AUDIO_DIR.rglob("robust_audio_classifier_head_v4_seed*.pth"))
            if len(files) != 3:
                raise FileNotFoundError(f"expected 3 v4 heads under {AUDIO_DIR}, found {len(files)}")
            _HEADS[version] = [_load_head(f) for f in files]
        else:
            raise ValueError("audio version must be 'v1' or 'v4'")
    return _HEADS[version]



def _windows(wav):
    """Use all complete non-overlapping 4-second windows; tile short clips with wrap."""
    if len(wav) < WIN:
        return np.pad(
            wav,
            (0, WIN - len(wav)),
            mode="wrap"
        )[None, :]

    starts = range(0, len(wav) - WIN + 1, WIN)

    return np.stack([
        wav[start:start + WIN]
        for start in starts
    ]).astype(np.float32)


def _embed(arrays):
    inputs = fe([np.asarray(a, dtype=np.float32) for a in arrays], sampling_rate=SR,
                return_tensors="pt", padding=True).input_values.to(device)
    return backbone(inputs).last_hidden_state.mean(dim=1)


def score_wave(wav, version=VERSION):
    """Fake probability for a 16 kHz mono waveform. v1: whole clip, one head. v4: windows, mean of 3 heads."""
    heads = get_heads(version)
    with torch.no_grad():
        emb = _embed([wav]) if version == "v1" else _embed(_windows(wav))
        per_head = [h(emb).squeeze(1).mean().item() for h in heads]
    return round(float(np.mean(per_head)), 4)


def _predict_sync(audio_path, version=VERSION):
    wav, _ = librosa.load(audio_path, sr=SR, mono=True)
    if len(wav) < SR // 2:  # shorter than 0.5 s: no usable audio
        return None
    return score_wave(wav, version)


async def predict_audio(audio_path):
    if audio_path is None:
        return None
    return await asyncio.to_thread(_predict_sync, audio_path)


get_heads(VERSION)  # fail fast at start-up if the weights are missing
