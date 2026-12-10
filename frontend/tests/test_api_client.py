"""Unit tests for the frontend client. No backend needed:  pytest tests/test_api_client.py"""
import os
import sys

import pytest
import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import api_client as ac  # noqa: E402


class FakeResp:
    def __init__(self, status, payload=None):
        self.status_code = status
        self._p = payload

    def json(self):
        if self._p is None:
            raise ValueError("no json")
        return self._p


def patch_post(monkeypatch, resp=None, exc=None):
    def fake_post(*a, **k):
        if exc:
            raise exc
        return resp
    monkeypatch.setattr(ac.requests, "post", fake_post)


def test_success(monkeypatch):
    patch_post(monkeypatch, FakeResp(200, {"verdict": "Likely Fake", "visual_score": 0.85,
                                           "audio_score": 0.89, "cached": False}))
    r = ac.analyze("http://x", "a.mp4", b"123")
    assert r["ok"] and r["result"]["verdict"] == "Likely Fake"


def test_audio_null(monkeypatch):
    patch_post(monkeypatch, FakeResp(200, {"verdict": "Likely Authentic", "visual_score": 0.1,
                                           "audio_score": None, "cached": False}))
    r = ac.analyze("http://x", "a.mp4", b"123")
    assert r["ok"] and ac.format_score(r["result"]["audio_score"]) == "No audio analysed"


def test_too_big_never_uploads(monkeypatch):
    patch_post(monkeypatch, exc=AssertionError("must not upload"))
    r = ac.analyze("http://x", "big.mp4", b"0" * (ac.MAX_BYTES + 1))
    assert not r["ok"] and r["status"] == 413 and "10 MB" in r["message"]


@pytest.mark.parametrize("status,key", [(413, "too_big"), (422, "invalid"), (500, "server"), (502, "server")])
def test_error_codes(monkeypatch, status, key):
    patch_post(monkeypatch, FakeResp(status, {"detail": "technical text"}))
    r = ac.analyze("http://x", "a.mp4", b"123")
    assert not r["ok"] and r["message"] == ac.MSG[key] and "technical" not in r["message"]


def test_offline(monkeypatch):
    patch_post(monkeypatch, exc=requests.exceptions.ConnectionError())
    assert ac.analyze("http://x", "a.mp4", b"1")["message"] == ac.MSG["offline"]


def test_timeout(monkeypatch):
    patch_post(monkeypatch, exc=requests.exceptions.ReadTimeout())
    assert ac.analyze("http://x", "a.mp4", b"1")["message"] == ac.MSG["timeout"]


def test_bad_json(monkeypatch):
    patch_post(monkeypatch, FakeResp(200, None))
    assert ac.analyze("http://x", "a.mp4", b"1")["message"] == ac.MSG["bad_reply"]


def test_empty_file():
    assert ac.analyze("http://x", "a.mp4", b"")["message"] == ac.MSG["empty"]


def test_format_score():
    assert ac.format_score(0.8536) == "85.4%"
    assert ac.format_score(0) == "0.0%"
    assert ac.format_score(None, "audio") == "No audio analysed"
    assert ac.format_score(None, "visual") == "Not analysed"


def test_modality_level_visual():
    # backend: one visual threshold 0.5 (Member 2 v2 model)
    assert ac.modality_level(0.85, "visual") == "High"
    assert ac.modality_level(0.5, "visual") == "High"
    assert ac.modality_level(0.49, "visual") == "Low"
    assert ac.modality_level(None, "visual") == "Not analysed"


def test_modality_level_audio():
    # backend: audio thresholds 0.364 / 0.769 (Member 3 v4 model)
    assert ac.modality_level(0.80, "audio") == "High"
    assert ac.modality_level(0.769, "audio") == "High"
    assert ac.modality_level(0.5, "audio") == "Medium"
    assert ac.modality_level(0.364, "audio") == "Medium"
    assert ac.modality_level(0.2, "audio") == "Low"
    assert ac.modality_level(None, "audio") == "No audio analysed"


def test_models_failed_503(monkeypatch):
    patch_post(monkeypatch, FakeResp(503, {"detail": "Both visual and audio analysis failed"}))
    res = ac.analyze("http://x", "a.mp4", b"1")
    assert not res["ok"] and res["status"] == 503 and res["message"] == ac.MSG["models"]


def test_warnings_default(monkeypatch):
    patch_post(monkeypatch, FakeResp(200, {"verdict": "Likely Authentic", "visual_score": 0.1, "audio_score": None}))
    r = ac.analyze("http://x", "a.mp4", b"1")["result"]
    assert r["analysis_warnings"] == [] and r["cached"] is False
