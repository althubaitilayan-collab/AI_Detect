from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app, cache

client = TestClient(app)
FILES = Path(__file__).resolve().parents[1] / "test_files"
SAMPLE = FILES / "RealVideo-RealAudio_00001.mp4"


@pytest.fixture(autouse=True)
def clear_cache():
    cache.clear()


def _post_video(path):
    with open(path, "rb") as f:
        return client.post("/analyze", files={"file": (path.name, f, "video/mp4")})


@pytest.mark.skipif(not SAMPLE.exists(), reason="sample video missing")
def test_valid_video_returns_scores():
    r = _post_video(SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] in {"Likely Fake", "Suspicious", "Likely Authentic"}
    assert 0.0 <= body["visual_score"] <= 1.0
    assert body["cached"] is False


@pytest.mark.skipif(not SAMPLE.exists(), reason="sample video missing")
def test_second_upload_hits_cache():
    first = _post_video(SAMPLE).json()
    second = _post_video(SAMPLE).json()
    assert second["cached"] is True
    assert second["audio_score"] == first["audio_score"]
    assert second["verdict"] == first["verdict"]


def test_oversized_file_rejected_413():
    big = b"\0" * (11 * 1024 * 1024)
    r = client.post("/analyze", files={"file": ("big.mp4", big, "video/mp4")})
    assert r.status_code == 413


def test_non_video_rejected_422():
    r = client.post("/analyze", files={"file": ("fake.mp4", b"hello", "video/mp4")})
    assert r.status_code == 422
