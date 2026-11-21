"""
Ready-to-use PyTorch Datasets for Member 2 (frames) and Member 3 (audio).

    from data_pipeline.datasets import FrameDataset, AudioDataset
    from torch.utils.data import DataLoader

    train_ds = FrameDataset("data", split="train")            # augmentation ON
    test_ds  = FrameDataset("data", split="test")             # augmentation OFF
    loader   = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=2)
    for x, y in loader:   # x: (B, 3, 380, 380) float in [0,1]   y: (B,) float 0=real 1=fake
        ...

    audio_ds = AudioDataset("data", split="train", max_seconds=4.0)
    for wav, y in DataLoader(audio_ds, batch_size=16):  # wav: (B, 64000) float32 @16 kHz
        ...
"""
from __future__ import annotations

import glob
import os
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .augment import frame_transforms, time_mask
from .preprocessing import SAMPLE_RATE, fix_length

CLASSES = {"real": 0, "fake": 1}


class FrameDataset(Dataset):
    """Frame-level dataset reading data/frames/<split>/<real|fake>/<video_id>/*.jpg"""

    def __init__(self, data_root: str = "data", split: str = "train", train: Optional[bool] = None,
                 transform=None, imagenet_norm: bool = False, return_video_id: bool = False):
        train = (split == "train") if train is None else train
        self.transform = transform or frame_transforms(train=train, imagenet_norm=imagenet_norm)
        self.return_video_id = return_video_id
        self.samples = []
        for cls, lbl in CLASSES.items():
            for p in sorted(glob.glob(os.path.join(data_root, "frames", split, cls, "*", "*.jpg"))):
                self.samples.append((p, lbl, os.path.basename(os.path.dirname(p))))
        if not self.samples:
            raise FileNotFoundError(f"No frames found in {data_root}/frames/{split}/ - run the pipeline first.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label, vid = self.samples[i]
        img = Image.open(path).convert("RGB")
        x = self.transform(img)
        y = torch.tensor(label, dtype=torch.float32)
        return (x, y, vid) if self.return_video_id else (x, y)


class AudioDataset(Dataset):
    """Waveform dataset reading data/audio/<split>/<real|fake>/<video_id>.npy (16 kHz mono)."""

    def __init__(self, data_root: str = "data", split: str = "train", train: Optional[bool] = None,
                 max_seconds: float = 4.0, augment_time_mask: bool = True, seed: Optional[int] = None):
        self.train = (split == "train") if train is None else train
        self.num_samples = int(max_seconds * SAMPLE_RATE)
        self.augment = augment_time_mask and self.train
        self.rng = np.random.default_rng(seed)
        self.samples = []
        for cls, lbl in CLASSES.items():
            for p in sorted(glob.glob(os.path.join(data_root, "audio", split, cls, "*.npy"))):
                self.samples.append((p, lbl))
        if not self.samples:
            raise FileNotFoundError(f"No audio found in {data_root}/audio/{split}/ - run the pipeline first.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        wav = np.load(path).astype(np.float32)
        # random crop for training, center crop for testing, zero-pad if too short
        wav = fix_length(wav, self.num_samples, random_offset=self.train, rng=self.rng)
        if self.augment:
            wav = time_mask(wav, rng=self.rng)
        return torch.from_numpy(np.ascontiguousarray(wav)), torch.tensor(label, dtype=torch.float32)
