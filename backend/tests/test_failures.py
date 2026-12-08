import os

import pytest
from fastapi.testclient import TestClient

import app.main as m

client = TestClient(m.app)


@pytest.fixture(autouse=True)
def clear_cache():
    m.cache.clear()


def patch_models(monkeypatch, visual, audio):
    async def fake_extract(path, work_dir):
        return work_dir, None

    async def fake_visual(frames_dir):
        if isinstance(visual, Exception):
            raise visual
        return visual

    async def fake_audio(audio_path):
        if isinstance(audio, Exception):
            raise audio
        return audio

    monkeypatch.setattr(m, "extract_media", fake_extract)
    monkeypatch.setattr(m, "predict_visual", fake_visual)
    monkeypatch.setattr(m, "predict_audio", fake_audio)


def post(data=b"fake video bytes"):
    return client.post("/analyze", files={"file": ("a.mp4", data, "video/mp4")})


def test_verdict_uses_highest_score(monkeypatch):
    patch_models(monkeypatch, 0.2, 0.9)
    body = post().json()
    assert body["verdict"] == "Likely Fake"
    assert body["cached"] is False


def test_no_audio_uses_visual_only(monkeypatch):
    patch_models(monkeypatch, 0.6, None)
    r = post()
    assert r.status_code == 200
    assert r.json()["audio_score"] is None
    assert r.json()["verdict"] == "Suspicious"


def test_visual_failure_still_answers_from_audio(monkeypatch):
    patch_models(monkeypatch, RuntimeError("boom"), 0.1)
    r = post()
    body = r.json()
    assert r.status_code == 200
    assert body["visual_score"] is None
    assert "Visual analysis failed." in body["analysis_warnings"]
    assert post().json()["cached"] is False


def test_both_models_fail_returns_503(monkeypatch):
    patch_models(monkeypatch, RuntimeError("v"), RuntimeError("a"))
    assert post().status_code == 503


def test_temp_dir_is_deleted(monkeypatch):
    created = []
    real_mkdtemp = m.tempfile.mkdtemp

    def recording_mkdtemp(*args, **kwargs):
        d = real_mkdtemp(*args, **kwargs)
        created.append(d)
        return d

    patch_models(monkeypatch, 0.1, 0.1)
    monkeypatch.setattr(m.tempfile, "mkdtemp", recording_mkdtemp)
    assert post().status_code == 200
    assert created and all(not os.path.exists(d) for d in created)
