
import asyncio
import os
import subprocess

import cv2


def _validate_video_sync(video_path: str):
    """Verify that the uploaded file contains a readable video frame."""
    cap = cv2.VideoCapture(video_path)

    try:
        if not cap.isOpened():
            raise RuntimeError("cannot open video")

        ok, frame = cap.read()

        if not ok or frame is None or frame.size == 0:
            raise RuntimeError("no readable video frames")

    finally:
        cap.release()


async def _run_ffmpeg(*args):
    def _go():
        try:
            process = subprocess.run(
                ["ffmpeg", "-nostdin", *args],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=60,
            )
            return process.returncode, process.stderr[-400:]

        except subprocess.TimeoutExpired:
            return 1, "ffmpeg timed out"

        except FileNotFoundError:
            return 1, "ffmpeg not found in PATH"

    return await asyncio.to_thread(_go)


async def extract_media(video_path: str, work_dir: str):
    """
    Validate the video, then extract audio only.
    V2 handles frame sampling and face cropping.
    """
    await asyncio.to_thread(_validate_video_sync, video_path)

    audio_path = os.path.join(work_dir, "audio.wav")

    return_code, _ = await _run_ffmpeg(
        "-y",
        "-i", video_path,
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-acodec", "pcm_s16le",
        audio_path,
    )

    if (
        return_code != 0
        or not os.path.isfile(audio_path)
        or os.path.getsize(audio_path) == 0
    ):
        return None, None

    return None, audio_path
