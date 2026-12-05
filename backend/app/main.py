
import asyncio
import hashlib
import os
import shutil
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.audio_model import predict_audio
from app.media import extract_media
from app.visual_model import predict_visual

MAX_SIZE = 10 * 1024 * 1024  # 10 MB
THIGH, TMID = 0.7, 0.5

app = FastAPI(title="AI Detect")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

cache: dict[str, dict] = {}


def determine_verdict(visual, audio) -> str:
    scores = [s for s in (visual, audio) if s is not None]

    if not scores:
        raise ValueError("No valid prediction scores")

    if any(s >= THIGH for s in scores):
        return "Likely Fake"

    if any(s >= TMID for s in scores):
        return "Suspicious"

    return "Likely Authentic"


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    work_dir = tempfile.mkdtemp()

    try:
        path = os.path.join(work_dir, "upload.mp4")
        sha = hashlib.sha256()
        size = 0

        # Save upload and enforce the 10 MB limit
        with open(path, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)

                if size > MAX_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds 10 MB limit",
                    )

                sha.update(chunk)
                f.write(chunk)

        key = sha.hexdigest()

        # Return cached result when available
        if key in cache:
            return {**cache[key], "cached": True}

        # Extract video frames and audio
        try:
            frames_dir, audio_path = await extract_media(path, work_dir)
        except RuntimeError as e:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid or corrupted video file: {e}",
            )

        # Run both models concurrently and isolate failures
        visual_result, audio_result = await asyncio.gather(
            predict_visual(frames_dir),
            predict_audio(audio_path),
            return_exceptions=True,
        )

        visual_failed = isinstance(visual_result, Exception)
        audio_failed = isinstance(audio_result, Exception)

        visual_score = None if visual_failed else visual_result
        audio_score = None if audio_failed else audio_result

        # Collect warnings for unavailable modalities
        warnings = []

        if visual_failed:
            visual_score = None
            warnings.append("Visual analysis failed.")

        if audio_failed:
            audio_score = None
            warnings.append("Audio analysis failed.")
        elif audio_score is None:
            warnings.append("Audio analysis was unavailable or no usable audio was found.")

        if visual_score is None and not visual_failed:
            warnings.append("Visual analysis returned no usable result.")

        # Never classify a video when both modalities are unavailable
        if visual_score is None and audio_score is None:
            raise HTTPException(
                status_code=503,
                detail="Both visual and audio analysis failed or were unavailable.",
            )

        result = {
            "verdict": determine_verdict(visual_score, audio_score),
            "visual_score": visual_score,
            "audio_score": audio_score,
        }

        if warnings:
            result["analysis_warnings"] = warnings

        # Cache only when neither model raised an exception
        if not visual_failed and not audio_failed:
            cache[key] = result

        return {**result, "cached": False}

    finally:
        try:
            await file.close()
        finally:
            # Always remove temporary files
            shutil.rmtree(work_dir, ignore_errors=True)
