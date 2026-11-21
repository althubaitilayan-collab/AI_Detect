"""AI-Detector data pipeline (Member 1).

Modules:
    preprocessing - frame/audio extraction (shared with the backend)
    manifest      - scan raw datasets, labels, balancing
    split         - 80/20 video-level split
    augment       - training-only augmentation
    datasets      - PyTorch FrameDataset / AudioDataset (requires torch)
"""
__version__ = "0.1.0"
