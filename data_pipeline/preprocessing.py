"""
Core preprocessing functions shared by the dataset pipeline (Member 1)
and the inference backend (Member 4).

IMPORTANT: Member 4 should import these same functions in the FastAPI
backend so training-time and inference-time preprocessing are identical.

    from data_pipeline.preprocessing import extract_frames, extract_audio, frames_to_tensor_array

Conventions
-----------
* Frames  : RGB, uint8, shape (380, 380, 3). Normalised to float32 [0, 1]
            only at load time (see `normalize_frame`) to keep files small.
* Audio   : mono, 16 kHz, float32 waveform in [-1, 1], shape (num_samples,).
* Labels  : 0 = real, 1 = fake.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from typing import List, Optional

import cv2
import numpy as np

FRAME_SIZE = 380          # EfficientNet-B4 input size
SAMPLE_RATE = 16_000      # wav2vec 2.0 expected sample rate

_FACE_CASCADE = None


# --------------------------------------------------------------------------- #
# Visual stream
# --------------------------------------------------------------------------- #
def _get_face_cascade():
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        _FACE_CASCADE = cv2.CascadeClassifier(path)
    return _FACE_CASCADE


def crop_largest_face(frame_rgb: np.ndarray, margin: float = 0.3) -> Optional[np.ndarray]:
    """Return a square crop around the largest detected face, or None if no face."""
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    faces = _get_face_cascade().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    cx, cy = x + w / 2, y + h / 2
    side = int(max(w, h) * (1 + margin))
    H, W = frame_rgb.shape[:2]
    x0 = int(max(0, cx - side / 2)); y0 = int(max(0, cy - side / 2))
    x1 = int(min(W, cx + side / 2)); y1 = int(min(H, cy + side / 2))
    return frame_rgb[y0:y1, x0:x1]


def extract_frames(
    video_path: str,
    frames_per_second: float = 1.0,
    max_frames: Optional[int] = 16,
    size: int = FRAME_SIZE,
    face_crop: bool = False,
) -> List[np.ndarray]:
    """
    Read a video with OpenCV and return sampled frames as RGB uint8 arrays (size x size x 3).

    * Samples `frames_per_second` frames per second of video (not every frame).
    * Stops after `max_frames` frames so long videos don't dominate the dataset.
    * If `face_crop` is True, crops the largest face first (frames with no face are skipped).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 0:      # NaN / 0 guard
        fps = 25.0
    step = max(1, int(round(fps / frames_per_second)))

    frames: List[np.ndarray] = []
    idx = 0
    while True:
        ok = cap.grab()                          # grab is faster than read for skipped frames
        if not ok:
            break
        if idx % step == 0:
            ok, bgr = cap.retrieve()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if face_crop:
                    rgb = crop_largest_face(rgb)
                if rgb is not None and rgb.size > 0:
                    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
                    frames.append(rgb)
                    if max_frames and len(frames) >= max_frames:
                        break
        idx += 1
    cap.release()
    return frames


def normalize_frame(frame_uint8: np.ndarray) -> np.ndarray:
    """uint8 [0, 255] -> float32 [0, 1]  (the normalisation required by the report)."""
    return frame_uint8.astype(np.float32) / 255.0


def frames_to_tensor_array(frames: List[np.ndarray]) -> np.ndarray:
    """List of HxWx3 uint8 frames -> float32 array (N, 3, H, W) in [0, 1], ready for torch.from_numpy."""
    if not frames:
        return np.zeros((0, 3, FRAME_SIZE, FRAME_SIZE), dtype=np.float32)
    arr = np.stack([normalize_frame(f) for f in frames])     # N,H,W,3
    return np.ascontiguousarray(arr.transpose(0, 3, 1, 2))   # N,3,H,W


# --------------------------------------------------------------------------- #
# Audio stream
# --------------------------------------------------------------------------- #
def get_ffmpeg() -> str:
    """
    Path to an ffmpeg executable: system ffmpeg if on PATH, otherwise the copy bundled
    with the `imageio-ffmpeg` pip package (easiest option on Windows).
    """
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise EnvironmentError(
            "ffmpeg not found. Fix with ONE of:\n"
            "  pip install imageio-ffmpeg        (easiest)\n"
            "  winget install ffmpeg             (Windows, then restart the terminal)"
        )


def has_audio_stream(video_path: str) -> bool:
    """True if the file contains at least one audio stream (parsed from `ffmpeg -i`)."""
    out = subprocess.run([get_ffmpeg(), "-hide_banner", "-i", video_path],
                         capture_output=True, text=True, errors="ignore")
    return "Audio:" in out.stderr


def extract_audio(video_path: str, sr: int = SAMPLE_RATE) -> Optional[np.ndarray]:
    """
    Demux the audio track and return a mono float32 waveform at `sr` Hz, or None if the
    video has no audio.

    Uses ffmpeg to demux to a temporary 16 kHz mono WAV, then librosa.load(sr=16000).
    (If librosa is not installed it falls back to reading the WAV with scipy - same result.)
    """
    ffmpeg = get_ffmpeg()
    if not has_audio_stream(video_path):
        return None

    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        cmd = [ffmpeg, "-y", "-v", "error", "-i", video_path, "-vn",
               "-ac", "1", "-ar", str(sr), "-acodec", "pcm_s16le", wav_path]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or os.path.getsize(wav_path) <= 44:
            return None
        try:
            import librosa
            wav, _ = librosa.load(wav_path, sr=sr, mono=True)
        except ImportError:
            from scipy.io import wavfile
            _, data = wavfile.read(wav_path)
            wav = data.astype(np.float32) / 32768.0
        return wav.astype(np.float32)
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


def fix_length(wav: np.ndarray, num_samples: int, random_offset: bool = False,
               rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Crop (center or random) or zero-pad a waveform to exactly `num_samples`."""
    n = len(wav)
    if n == num_samples:
        return wav
    if n < num_samples:
        return np.pad(wav, (0, num_samples - n)).astype(np.float32)
    if random_offset:
        rng = rng or np.random.default_rng()
        start = int(rng.integers(0, n - num_samples + 1))
    else:
        start = (n - num_samples) // 2
    return wav[start:start + num_samples]
