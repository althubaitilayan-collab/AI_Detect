"""Member 2 EfficientNet-B4 visual inference, CPU, no training.

Inputs: PIL Image, uint8 RGB NumPy array, or file path.
BGR arrays from OpenCV MUST be converted to RGB first.
"""
from pathlib import Path
from typing import Iterable
import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "member2_efficientnet_b4_state_dict.pth"

class VisualDeepfakeDetector:
    def __init__(self, weights_path=None):
        path = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS
        if not path.is_file():
            raise FileNotFoundError(f"Visual model weights not found: {path}")
        self.device = torch.device("cpu")
        self.model = timm.create_model("efficientnet_b4", pretrained=False, num_classes=1)
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(state_dict, dict):
            raise ValueError("Expected model state_dict")
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()
        cfg = timm.data.resolve_model_data_config(self.model)
        self.transform = transforms.Compose([
            transforms.Resize((380, 380)),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg["mean"], std=cfg["std"]),
        ])

    def _rgb(self, value):
        if isinstance(value, (str, Path)):
            with Image.open(value) as image:
                return image.convert("RGB")
        if isinstance(value, Image.Image):
            return value.convert("RGB")
        if isinstance(value, np.ndarray):
            if value.dtype != np.uint8 or value.ndim != 3 or value.shape[-1] != 3:
                raise ValueError("Frame must be a uint8 RGB array, shape (H,W,3)")
            return Image.fromarray(value, mode="RGB")
        raise TypeError(f"Unsupported frame type: {type(value).__name__}")

    @torch.inference_mode()
    def predict_image(self, frame) -> float:
        tensor = self.transform(self._rgb(frame)).unsqueeze(0).to(self.device)
        return float(torch.sigmoid(self.model(tensor).reshape(-1))[0].item())

    @torch.inference_mode()
    def predict_video_frames(self, frames: Iterable, max_frames: int = 16) -> dict:
        if max_frames < 1:
            raise ValueError("max_frames must be >= 1")
        probabilities = []
        for frame in frames:
            if len(probabilities) >= max_frames:
                break
            probabilities.append(self.predict_image(frame))
        if not probabilities:
            raise ValueError("At least one frame is required")
        p = float(np.mean(probabilities))
        return {
            "fake_probability": p,
            "visual_label_0_5": "fake" if p >= .5 else "real",
            "threshold": .5,
            "n_frames": len(probabilities),
            "frame_probabilities": probabilities,
        }
