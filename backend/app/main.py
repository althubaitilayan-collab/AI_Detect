import asyncio, hashlib, os, random, shutil, tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from app.media import extract_media
from app.audio_model import predict_audio

MAX_SIZE = 10 * 1024 * 1024  # 10MB
THIGH, TMID = 0.7, 0.5

app = FastAPI(title="AI Detect")
cache: dict[str, dict] = {}


def determine_verdict(visual: float, audio: float | None) -> str:
    scores = [s for s in (visual, audio) if s is not None]
    if any(s >= THIGH for s in scores):
        return "Likely Fake"
    if any(s >= TMID for s in scores):
        return "Suspicious"
    return "Likely Authentic"


async def predict_visual(frames_dir: str) -> float:
    await asyncio.sleep(0.5)          
    return round(random.random(), 4)





@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    work_dir = tempfile.mkdtemp()
    try:
        path = os.path.join(work_dir, "upload.mp4")
        sha, size = hashlib.sha256(), 0
        with open(path, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_SIZE:
                    raise HTTPException(413, "File exceeds 10 MB limit")
                sha.update(chunk)
                f.write(chunk)

        key = sha.hexdigest()
        if key in cache:
            return {**cache[key], "cached": True}

        try:
            frames_dir, audio_path = await extract_media(path, work_dir)

        except RuntimeError as e:
            raise HTTPException(422, f"Invalid or corrupted video file: {e}")
        visual, audio = await asyncio.gather(
            predict_visual(frames_dir), predict_audio(audio_path)
        )
        result = {
            "verdict": determine_verdict(visual, audio),
            "visual_score": visual,
            "audio_score": audio,
        }
        cache[key] = result
        return {**result, "cached": False}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)   