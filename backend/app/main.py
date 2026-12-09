
import asyncio
import hashlib
import math
import os
import shutil
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.audio_model import predict_audio
from app.media import extract_media
from app.visual_model_v2 import predict_visual_v2


MAX_SIZE = 10 * 1024 * 1024

# Separate thresholds for each model
VISUAL_THRESHOLD = 0.5

# V4 audio thresholds
AUDIO_THIGH = 0.769
AUDIO_TMID = 0.364

app = FastAPI(title="AI Detect")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

cache: dict[str, dict] = {}


def valid_score(value):
    return (
        isinstance(value, (int, float))
        and math.isfinite(value)
        and 0.0 <= value <= 1.0
    )


def determine_verdict(visual, audio):
    available = []

    if visual is not None:
        if not valid_score(visual):
            raise ValueError("Invalid visual score")
        available.append(
            ("visual", visual, VISUAL_THRESHOLD, VISUAL_THRESHOLD)
        )

    if audio is not None:
        if not valid_score(audio):
            raise ValueError("Invalid audio score")
        available.append(
            ("audio", audio, AUDIO_THIGH, AUDIO_TMID)
        )

    if not available:
        raise ValueError("No valid prediction scores")

    if any(score >= high for _, score, high, _ in available):
        return "Likely Fake"

    if any(score >= mid for _, score, _, mid in available):
        return "Suspicious"

    return "Likely Authentic"


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    work_dir = tempfile.mkdtemp()

    try:
        path = os.path.join(work_dir, "upload.mp4")
        sha = hashlib.sha256()
        size = 0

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

        if key in cache:
            return {**cache[key], "cached": True}

        #  Extract media, then run V2 visual and V4 audio concurrently.
        try:
            frames_dir, audio_path = await extract_media(
                path, work_dir
            )
        except RuntimeError as e:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid or corrupted video file: {e}",
            )

        visual_result, audio_result = await asyncio.gather(
            predict_visual_v2(path),
            predict_audio(audio_path),
            return_exceptions=True,
        )

        warnings = []

        # V2 returns a dictionary, not a numeric score.
        if isinstance(visual_result, Exception):
            visual_score = None
            warnings.append("Visual analysis failed.")

        elif isinstance(visual_result, dict):
            visual_score = visual_result.get("fake_probability")

            if not valid_score(visual_score):
                visual_score = None
                warnings.append(
                    "Visual analysis returned no usable score."
                )

        else:
            visual_score = None
            warnings.append(
                "Visual analysis returned an invalid response."
            )
        if isinstance(audio_result, Exception):
            audio_score = None
            warnings.append("Audio analysis failed.")
        else:
            audio_score = audio_result

            if audio_score is None:
                warnings.append(
                    "Audio analysis was unavailable or no usable audio was found."
                )
            elif not valid_score(audio_score):
                audio_score = None
                warnings.append(
                    "Audio analysis returned an invalid score."
                )

        if visual_score is None and audio_score is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Both visual and audio analysis failed "
                    "or were unavailable."
                ),
            )

        try:
            verdict = determine_verdict(
                visual_score, audio_score
            )
        except ValueError as e:
            raise HTTPException(status_code=503, detail=str(e))

        result = {
            "verdict": verdict,
            "visual_score": visual_score,
            "audio_score": audio_score,
        }

        if warnings:
            result["analysis_warnings"] = warnings

        # Cache only when neither model raised an exception
        if (
            not isinstance(visual_result, Exception)
            and not isinstance(audio_result, Exception)
        ):
            cache[key] = result

        return {**result, "cached": False}

    finally:
        try:
            await file.close()
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
