"""
AI-Detector v2 — shared frame sampling (used by training AND by the backend).

Two sampling modes:
  * "first"  — legacy v1: 1 frame per second from the start, first N frames
               (what Member 2's v1 model was trained on; keep it for that model).
  * "spread" — v2: N frames spread evenly over the WHOLE video, so a manipulation
               in the middle or at the end is not missed.

Optional face crop (v2): the largest face is cropped with a margin before resizing,
so the face fills the 380x380 input instead of being a small part of the frame.
Detector: YuNet (OpenCV, bundled ONNX, MIT) with Haar-cascade fallback. If no face is
found, a centre square crop is used so every video still gives N frames.

    from data_pipeline.frames import sample_frames
    frames = sample_frames("clip.mp4", n_frames=16, mode="spread", face_crop=True)
    # -> list of RGB uint8 arrays, 380x380
"""
from __future__ import annotations

import os
from typing import List, Optional, Tuple

import cv2
import numpy as np

FRAME_SIZE = 380
_ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
_YUNET_PATH = os.path.join(_ASSETS, "face_detection_yunet_2023mar.onnx")
_YUNET = None
_HAAR = None
MAX_CANDIDATES = 240          # cap on decoded candidate frames (memory bound)


# ------------------------------------------------------------------ face detection
def _yunet():
    global _YUNET
    if _YUNET is None and os.path.exists(_YUNET_PATH) and hasattr(cv2, "FaceDetectorYN"):
        try:
            _YUNET = cv2.FaceDetectorYN.create(_YUNET_PATH, "", (320, 320), 0.7, 0.3, 50)
        except cv2.error:
            _YUNET = False
    return _YUNET or None


def _haar():
    global _HAAR
    if _HAAR is None:
        try:
            c = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
            _HAAR = c if not c.empty() else False
        except Exception:                      # some OpenCV builds ship without the cascade files
            _HAAR = False
    return _HAAR or None


def detect_largest_face(rgb: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Return (x, y, w, h) of the largest face, or None."""
    h, w = rgb.shape[:2]
    det = _yunet()
    if det is not None:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        det.setInputSize((w, h))
        _, faces = det.detect(bgr)
        if faces is not None and len(faces):
            x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])[:4]
            return int(x), int(y), int(fw), int(fh)
    haar = _haar()
    if haar is None:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces):
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        return int(x), int(y), int(fw), int(fh)
    return None


def square_crop(rgb: np.ndarray, box: Optional[Tuple[int, int, int, int]], margin: float = 0.35) -> np.ndarray:
    """Square crop around box (with margin) or, if box is None, the centre square."""
    H, W = rgb.shape[:2]
    if box is None:
        side = min(H, W)
        cx, cy = W / 2, H / 2
    else:
        x, y, w, h = box
        side = int(max(w, h) * (1 + 2 * margin))
        side = min(side, max(H, W))
        cx, cy = x + w / 2, y + h / 2
    x0 = int(round(min(max(0, cx - side / 2), max(0, W - side))))
    y0 = int(round(min(max(0, cy - side / 2), max(0, H - side))))
    return rgb[y0:y0 + side, x0:x0 + side]


# ------------------------------------------------------------------ sampling
def _read_candidates(video_path: str, fps_target: float, first_only: Optional[int]) -> Tuple[List[np.ndarray], bool]:
    """Decode frames at ~fps_target (bounded). Returns (frames, opened_ok)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], False
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 0 or fps > 240:
        fps = 25.0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    step = max(1, int(round(fps / fps_target)))
    if not first_only and total and total > 0 and total == total:
        step = max(step, int(np.ceil(total / MAX_CANDIDATES)))      # long video: sample sparser
    frames, idx = [], 0
    while True:
        if not cap.grab():
            break
        if idx % step == 0:
            ok, bgr = cap.retrieve()
            if ok and bgr is not None:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                if first_only and len(frames) >= first_only:
                    break
                if len(frames) >= MAX_CANDIDATES * 2:                 # unknown length: thin out
                    frames = frames[::2]
                    step *= 2
        idx += 1
    cap.release()
    return frames, True


def evenly_spaced(items: list, n: int) -> list:
    if len(items) <= n:
        return list(items)
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[i] for i in idx]


def sample_frames(video_path: str, n_frames: int = 16, mode: str = "spread", face_crop: bool = False,
                  size: int = FRAME_SIZE, fps: float = 1.0, stats: Optional[dict] = None) -> List[np.ndarray]:
    """
    Sample up to n_frames RGB uint8 frames (size x size).

    mode="first": 1 fps from the start, first n_frames (v1 behaviour).
    mode="spread": candidates at `fps`, then n_frames evenly over the whole video;
                   very short videos fall back to denser sampling so they still give frames.
    stats: optional dict, filled with {"frames": n, "faces": n_frames_with_a_detected_face}.
    """
    if mode not in ("first", "spread"):
        raise ValueError("mode must be 'first' or 'spread'")
    if mode == "first":
        cands, ok = _read_candidates(video_path, fps, first_only=n_frames)
    else:
        cands, ok = _read_candidates(video_path, fps, first_only=None)
        if ok and len(cands) < n_frames:                              # short clip: sample denser
            dense, _ = _read_candidates(video_path, fps * 4, first_only=None)
            if len(dense) > len(cands):
                cands = dense
        cands = evenly_spaced(cands, n_frames)
    out, faces = [], 0
    for rgb in cands:
        if face_crop:
            box = detect_largest_face(rgb)
            faces += box is not None
            rgb = square_crop(rgb, box)
        out.append(cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA))
    if stats is not None:
        stats["frames"], stats["faces"] = len(out), faces
    return out


def save_frames(frames: List[np.ndarray], out_dir: str, quality: int = 95) -> int:
    """Write frames as 0000.jpg ... (same JPEG settings as Member 1 / Member 4)."""
    os.makedirs(out_dir, exist_ok=True)
    for i, fr in enumerate(frames):
        cv2.imwrite(os.path.join(out_dir, f"{i:04d}.jpg"), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, quality])
    return len(frames)
