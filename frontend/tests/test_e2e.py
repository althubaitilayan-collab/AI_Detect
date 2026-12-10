"""
End-to-end tests against the REAL running backend (the 6 cases in Member 4's handover guide).

    # terminal 1: start the backend (backend/README_MEMBER5.md), with the v4 audio model:
    #   $env:AI_AUDIO_VERSION = "v4"; uvicorn app.main:app
    # terminal 2:
    cd frontend
    pytest tests/test_e2e.py -v

Optional:  $env:AI_DETECT_API = "http://localhost:8000"
           $env:DEMO_DIR = "C:\\path\\to\\demo_videos"   (real FakeAVCeleb clips for case 1)

Every test video is generated fresh with ffmpeg and carries a random tag, so the cache
test is valid without restarting the backend. If the backend is not running, the backend
tests are skipped (not failed) and only the "offline" test runs.
"""
import glob
import os
import shutil
import subprocess
import sys
import time
import uuid

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from api_client import MSG, VERDICTS, analyze, backend_alive  # noqa: E402

API = os.environ.get("AI_DETECT_API", "http://localhost:8000")
DEMO_DIR = os.environ.get("DEMO_DIR", "")
needs_backend = pytest.mark.skipif(not backend_alive(API), reason=f"backend not running at {API}")


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pytest.skip("ffmpeg not found (install FFmpeg or: pip install imageio-ffmpeg)")


def make_video(tmp_path, with_audio=True, seconds=3):
    """Small unique MP4 (H.264, + AAC audio if requested)."""
    out = tmp_path / f"clip_{uuid.uuid4().hex[:8]}.mp4"
    cmd = [ffmpeg_exe(), "-y", "-v", "error",
           "-f", "lavfi", "-i", f"testsrc=size=640x360:rate=25:duration={seconds}"]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-metadata", f"comment={uuid.uuid4()}", str(out)]
    subprocess.run(cmd, check=True)
    return out


def send(path):
    with open(path, "rb") as f:
        return analyze(API, os.path.basename(path), f.read(), "video/mp4")


def check_result(res):
    assert res["ok"], res
    r = res["result"]
    assert r["verdict"] in VERDICTS
    assert r["visual_score"] is None or 0.0 <= r["visual_score"] <= 1.0
    assert r["visual_score"] is not None or r["audio_score"] is not None
    assert r["audio_score"] is None or 0.0 <= r["audio_score"] <= 1.0
    return r


@needs_backend
def test_1_valid_video(tmp_path):
    demo = sorted(glob.glob(os.path.join(DEMO_DIR, "RealVideo-RealAudio*.mp4"))) if DEMO_DIR else []
    path = demo[0] if demo else make_video(tmp_path)
    r = check_result(send(path))
    if demo:
        assert r["audio_score"] is not None, "FakeAVCeleb clips have a sound track"


@needs_backend
def test_2_cache_hit(tmp_path):
    path = make_video(tmp_path)
    first, second = send(path), send(path)
    check_result(first), check_result(second)
    assert first["result"]["cached"] is False
    assert second["result"]["cached"] is True
    assert second["elapsed"] < first["elapsed"], (first["elapsed"], second["elapsed"])
    assert second["result"]["verdict"] == first["result"]["verdict"]


@needs_backend
def test_3_oversized_file_rejected_by_backend(tmp_path):
    """Bypass the frontend size check to make sure the BACKEND also returns 413."""
    import requests
    big = os.urandom(11 * 1024 * 1024)
    r = requests.post(API.rstrip("/") + "/analyze", files={"file": ("big.mp4", big, "video/mp4")}, timeout=120)
    assert r.status_code == 413


@needs_backend
def test_3b_oversized_file_friendly_message():
    res = analyze(API, "big.mp4", os.urandom(11 * 1024 * 1024))
    assert not res["ok"] and res["message"] == MSG["too_big"]


@needs_backend
def test_4_corrupt_file(tmp_path):
    fake = tmp_path / "not_a_video.mp4"
    fake.write_text("this is just text pretending to be a video " * 50)
    res = send(fake)
    assert not res["ok"] and res["status"] == 422 and res["message"] == MSG["invalid"]
    assert backend_alive(API), "backend must still be running after a corrupt upload"


@needs_backend
def test_5_video_without_audio(tmp_path):
    r = check_result(send(make_video(tmp_path, with_audio=False)))
    assert r["audio_score"] is None


def test_6_backend_offline():
    """Port 9 (discard) is never an AI-Detect server -> friendly message, no exception."""
    res = analyze("http://127.0.0.1:9", "a.mp4", b"123", timeout=3)
    assert not res["ok"] and res["message"] == MSG["offline"]


@needs_backend
def test_7_response_time(tmp_path):
    """Guide: a new video takes about 3-6 s on a CPU laptop. Allow generous headroom."""
    res = send(make_video(tmp_path))
    check_result(res)
    assert res["elapsed"] < 60, f"took {res['elapsed']} s"
