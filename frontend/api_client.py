"""
AI-Detect frontend: client for the backend API (Member 5).

Talks to `POST /analyze` exactly as described in Member 4's handover guide
(backend/README_MEMBER5.md) and turns every outcome (success, 413, 422, 503, 500,
backend offline, timeout) into a dict the UI can
show directly. It never raises, so the UI can never crash on a bad request.

    from api_client import analyze
    res = analyze("http://localhost:8000", "clip.mp4", video_bytes, "video/mp4")
    if res["ok"]:
        print(res["result"]["verdict"])
    else:
        print(res["message"])
"""
from __future__ import annotations

import time
from typing import Optional

import requests

MAX_BYTES = 10 * 1024 * 1024          # 10 MB, same limit as the backend
TIMEOUT_S = 120                       # handover guide: at least 120 s

VERDICTS = ("Likely Authentic", "Suspicious", "Likely Fake")
# verdict -> (background colour, text colour, icon)
VERDICT_STYLE = {
    "Likely Authentic": ("#1e8e3e", "#ffffff", "✅"),
    "Suspicious":       ("#f29900", "#1f1f1f", "⚠️"),
    "Likely Fake":      ("#d93025", "#ffffff", "⛔"),
}

MSG = {
    "too_big":   "Please upload a video smaller than 10 MB.",
    "invalid":   "Invalid video. Please upload a valid video file.",
    "server":    "Something went wrong. Please try again.",
    "offline":   "Cannot reach the backend. Is it running?",
    "timeout":   "The analysis took too long. Please try again.",
    "bad_reply": "The backend sent an unexpected response.",
    "empty":     "The selected file is empty.",
    "models":    "The AI models could not analyse this video. Please try another video.",
}

# Same thresholds as determine_verdict() in backend/app/main.py (Member 4):
#   visual (Member 2, v2 face-crop model): one threshold 0.5
#   audio  (Member 3, v4 robust model):    0.364 (suspicious) and 0.769 (fake)
THRESHOLDS = {"visual": (0.5, 0.5), "audio": (0.364, 0.769)}      # (mid, high)


def _fail(message: str, status: Optional[int] = None, elapsed: float = 0.0) -> dict:
    return {"ok": False, "message": message, "status": status, "elapsed": round(elapsed, 2)}


def analyze(api_url: str, filename: str, data: bytes, mime: Optional[str] = None,
            timeout: float = TIMEOUT_S) -> dict:
    """Upload one video to the backend and return a UI-ready result."""
    if not data:
        return _fail(MSG["empty"])
    if len(data) > MAX_BYTES:                       # check before uploading (guide §6)
        return _fail(MSG["too_big"], 413)

    url = api_url.rstrip("/") + "/analyze"
    t0 = time.perf_counter()
    try:
        r = requests.post(url, files={"file": (filename, data, mime or "video/mp4")},
                          timeout=timeout)
    except requests.exceptions.Timeout:
        return _fail(MSG["timeout"], None, time.perf_counter() - t0)
    except requests.exceptions.RequestException:
        return _fail(MSG["offline"], None, time.perf_counter() - t0)
    elapsed = time.perf_counter() - t0

    if r.status_code == 200:
        try:
            res = r.json()
        except ValueError:
            return _fail(MSG["bad_reply"], 200, elapsed)
        if res.get("verdict") not in VERDICTS or "visual_score" not in res:
            return _fail(MSG["bad_reply"], 200, elapsed)
        res.setdefault("audio_score", None)
        res.setdefault("cached", False)
        res.setdefault("analysis_warnings", [])
        return {"ok": True, "result": res, "status": 200, "elapsed": round(elapsed, 2)}
    if r.status_code == 413:
        return _fail(MSG["too_big"], 413, elapsed)
    if r.status_code in (400, 415, 422):            # never show the technical `detail`
        return _fail(MSG["invalid"], r.status_code, elapsed)
    if r.status_code == 503:                        # both models failed on this video
        return _fail(MSG["models"], 503, elapsed)
    return _fail(MSG["server"], r.status_code, elapsed)


def backend_alive(api_url: str, timeout: float = 3) -> bool:
    """True if the backend answers (uses the /docs page, which FastAPI always serves)."""
    for path in ("/docs", "/openapi.json"):
        try:
            if requests.get(api_url.rstrip("/") + path, timeout=timeout).status_code == 200:
                return True
        except requests.exceptions.RequestException:
            pass
    return False


def modality_level(score: Optional[float], kind: str = "visual") -> str:
    """FR6: independent indicator per modality, same thresholds as the backend verdict."""
    if score is None:
        return "No audio analysed" if kind == "audio" else "Not analysed"
    mid, high = THRESHOLDS.get(kind, THRESHOLDS["visual"])
    if score >= high:
        return "High"
    if score >= mid:
        return "Medium"
    return "Low"


def format_score(score: Optional[float], kind: str = "audio") -> str:
    """0.8536 -> '85.4%'; None -> 'No audio analysed' / 'Not analysed'."""
    if score is None:
        return "No audio analysed" if kind == "audio" else "Not analysed"
    return f"{float(score) * 100:.1f}%"
