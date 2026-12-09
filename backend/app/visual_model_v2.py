import asyncio
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms

from data_pipeline.frames import sample_frames


ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_PATH = (
    ROOT
    / "models"
    / "visual"
    / "member2_v2_facecrop"
    / "efficientnet_weights_v2.pth"
)

MAX_FRAMES = 16
IMAGE_SIZE = 380

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class VisualDeepfakeDetectorV2:
    def __init__(self, weights_path=WEIGHTS_PATH):
        weights_path = Path(weights_path)

        if not weights_path.is_file():
            raise FileNotFoundError(
                f"V2 visual weights not found: {weights_path}"
            )

        self.device = torch.device("cpu")

        checkpoint = torch.load(
            weights_path,
            map_location="cpu",
            weights_only=True,
        )

        if not isinstance(checkpoint, dict):
            raise ValueError("Invalid V2 checkpoint")

        if "model_state_dict" not in checkpoint:
            raise ValueError("Checkpoint has no model_state_dict")

        self.model = timm.create_model(
            "efficientnet_b4",
            pretrained=False,
            num_classes=1,
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ])

        self.threshold = float(checkpoint.get("threshold", 0.5))

    @torch.inference_mode()
    def predict_image(self, frame: np.ndarray) -> float:
        if not isinstance(frame, np.ndarray):
            raise TypeError("Frame must be a NumPy array")

        if frame.dtype != np.uint8:
            raise ValueError("Frame must have uint8 dtype")

        if frame.ndim != 3 or frame.shape[-1] != 3:
            raise ValueError("Frame must have RGB shape (H, W, 3)")

        image = Image.fromarray(frame, mode="RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        logits = self.model(tensor).reshape(-1)
        probability = torch.sigmoid(logits)[0].item()

        return float(probability)

    @torch.inference_mode()
    def predict_video(self, video_path: str) -> dict:
        stats = {}

        frames = sample_frames(
            video_path,
            n_frames=MAX_FRAMES,
            mode="spread",
            face_crop=True,
            size=IMAGE_SIZE,
            fps=1.0,
            stats=stats,
        )

        if not frames:
            raise ValueError("No frames could be extracted from video")

        probabilities = [
            self.predict_image(frame)
            for frame in frames
        ]

        fake_probability = float(np.mean(probabilities))

        return {
            "fake_probability": round(fake_probability, 4),
            "visual_label_0_5": (
                "fake" if fake_probability >= self.threshold else "real"
            ),
            "threshold": self.threshold,
            "n_frames": len(probabilities),
            "faces_detected": stats.get("faces", 0),
            "frame_probabilities": probabilities,
        }


detector_v2 = VisualDeepfakeDetectorV2()


def _predict_sync(video_path: str) -> dict:
    return detector_v2.predict_video(video_path)


async def predict_visual_v2(video_path: str) -> dict:
    return await asyncio.to_thread(_predict_sync, video_path)
