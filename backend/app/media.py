
import asyncio
import os
import subprocess


async def _run(*args):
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

    rc, err = await _run("-y", "-i", video_path,
                         "-vf", "fps=1,scale=380:380",
                         os.path.join(frames_dir, "%04d.png"))
    if rc != 0 or not os.listdir(frames_dir):
        raise RuntimeError(err)

    rc, _ = await _run("-y", "-i", video_path, "-vn",
                       "-ac", "1", "-ar", "16000", audio_path)
    if rc != 0 or not os.path.exists(audio_path):
        audio_path = None

    return frames_dir, audio_path
