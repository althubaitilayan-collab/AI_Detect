import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VISUAL_DIR = ROOT / "models" / "visual" / "member2_final"
sys.path.insert(0, str(VISUAL_DIR))

from member2_visual_inference import VisualDeepfakeDetector  # noqa: E402

MAX_FRAMES = 16
detector = VisualDeepfakeDetector(VISUAL_DIR / "member2_efficientnet_b4_state_dict.pth")


def _pick_frames(frames_dir: str):
    # training used the first 16 sampled frames (1 fps) of each video
    return sorted(Path(frames_dir).glob("*.jpg"))[:MAX_FRAMES]


def _predict_sync(frames_dir: str) -> float:
    result = detector.predict_video_frames(_pick_frames(frames_dir), max_frames=MAX_FRAMES)
    return round(result["fake_probability"], 4)


async def predict_visual(frames_dir: str) -> float:
    return await asyncio.to_thread(_predict_sync, frames_dir)
