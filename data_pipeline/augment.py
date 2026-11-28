"""
Augmentation (TRAINING SET ONLY - never applied to the test set).

Frames : random crop, random horizontal flip, brightness jitter   (torchvision.transforms)
Audio  : time masking (zero out random time segments)             (numpy, no extra deps)
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .preprocessing import FRAME_SIZE

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def frame_transforms(train: bool, size: int = FRAME_SIZE, imagenet_norm: bool = False):
    """
    Returns a torchvision transform: PIL image -> float tensor (3, size, size) in [0, 1].

    imagenet_norm=False keeps the [0, 1] range stated in the report. Member 2 may set it to
    True (ImageNet mean/std) because EfficientNet's pretrained weights were trained that way -
    whatever is chosen, Member 4 must use the SAME setting at inference.
    """
    from torchvision import transforms as T

    if train:
        tf = [
            T.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),  # random crop
            T.RandomHorizontalFlip(p=0.5),                                  # horizontal flip
            T.ColorJitter(brightness=0.2),                                  # brightness jitter
        ]
    else:
        tf = [T.Resize((size, size))]
    tf.append(T.ToTensor())                                                 # -> [0, 1]
    if imagenet_norm:
        tf.append(T.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return T.Compose(tf)


def time_mask(wav: np.ndarray, max_mask_ratio: float = 0.1, num_masks: int = 2,
              rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """
    Zero out `num_masks` random time segments, each up to `max_mask_ratio` of the clip length.
    Returns a new array (input is not modified).
    """
    rng = rng or np.random.default_rng()
    out = wav.copy()
    n = len(out)
    max_len = int(n * max_mask_ratio)
    if max_len < 1:
        return out
    for _ in range(num_masks):
        L = int(rng.integers(1, max_len + 1))
        start = int(rng.integers(0, n - L + 1))
        out[start:start + L] = 0.0
    return out
