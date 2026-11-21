import asyncio
import os
import subprocess

import cv2

FRAME_SIZE = 380
FRAMES_PER_SECOND = 1.0
MAX_FRAMES = 16
JPEG_QUALITY = 95  # set from the quantization table measured on Member 1's frames


def _extract_frames_sync(video_path: str, frames_dir: str) -> int:
    """Same logic as Member 1's extract_frames: 1 fps, first 16 frames, INTER_AREA resize, JPEG."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 0:
        fps = 25.0
    step = max(1, int(round(fps / FRAMES_PER_SECOND)))

    n, idx = 0, 0
    while True:
        if not cap.grab():
            break
        if idx % step == 0:
            ok, bgr = cap.retrieve()
            if ok and bgr is not None:
                small = cv2.resize(bgr, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA)
                ok2, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                if ok2:
                    with open(os.path.join(frames_dir, f"{n:04d}.jpg"), "wb") as f:
                        f.write(buf.tobytes())
                    n += 1
                    if n >= MAX_FRAMES:
                        break
        idx += 1
    cap.release()
    return n


async def _run_ffmpeg(*args):
    def _go():
        try:
            p = subprocess.run(
                ["ffmpeg", "-nostdin", *args],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=60,
            )
            return p.returncode, p.stderr[-400:]
        except subprocess.TimeoutExpired:
            return 1, "ffmpeg timed out"
        except FileNotFoundError:
            return 1, "ffmpeg not found in PATH"
    return await asyncio.to_thread(_go)


async def extract_media(video_path: str, work_dir: str):
    frames_dir = os.path.join(work_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    audio_path = os.path.join(work_dir, "audio.wav")

    n = await asyncio.to_thread(_extract_frames_sync, video_path, frames_dir)
    if n == 0:
        raise RuntimeError("no frames could be read from the video")

    # audio: mono, 16 kHz, 16-bit PCM wav (same as Member 1)
    rc, _ = await _run_ffmpeg("-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000",
                              "-acodec", "pcm_s16le", audio_path)
    if rc != 0 or not os.path.exists(audio_path):
        audio_path = None

    return frames_dir, audio_path
