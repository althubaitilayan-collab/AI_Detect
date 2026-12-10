# AI-Detect — Frontend, Integration & QA (Member 5)

Streamlit web app that uploads a video to the backend (`POST /analyze`) and shows a
colour-coded verdict with both model scores, plus automated tests for the whole system.

## Files

| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI: upload, preview, analyze, colour badge, scores, session history |
| `api_client.py` | All backend communication + friendly error messages (never crashes the UI) |
| `tests/test_api_client.py` | Unit tests (no backend needed) |
| `tests/test_e2e.py` | End-to-end tests against the running backend (6 cases from the handover guide) |
| `requirements.txt` | Frontend dependencies |

## Run

```powershell
# Terminal 1 — backend (see backend/README_MEMBER5): wait for "Application startup complete"
$env:AI_AUDIO_VERSION = "v4"; $env:PYTHONPATH = "$PWD;$PWD\backend"   # from the repository root
cd backend
.\venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --reload-dir app

# Terminal 2 — frontend
cd frontend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py          # opens http://localhost:8501
```

The backend address can be changed in the sidebar (or `$env:AI_DETECT_API`).

## Tests

```powershell
cd frontend
pytest tests/test_api_client.py -v     # no backend needed
pytest tests/test_e2e.py -v            # backend must be running
```

Optional: `$env:DEMO_DIR = "C:\path\to\demo_videos"` makes case 1 use a real FakeAVCeleb clip.

| # | Case | Expected |
|---|------|----------|
| 1 | Valid video | 200, verdict + scores in [0, 1] |
| 2 | Same video twice | 1st `cached: false`, 2nd `cached: true` and faster |
| 3 | File > 10 MB | backend returns 413; UI shows "smaller than 10 MB" without uploading |
| 4 | Text file renamed `.mp4` | 422, friendly message, backend still running |
| 5 | Video without audio | `audio_score: null`, UI shows "No audio analysed" |
| 6 | Backend offline | "Cannot reach the backend" message, no crash |
| 7 | Response time | a new video finishes in < 60 s on CPU |

Test videos are generated with ffmpeg and tagged with a random ID, so the cache test is
valid without restarting the backend.

## Error messages shown to the user

| Situation | Message |
|-----------|---------|
| > 10 MB (checked before upload) / 413 | Please upload a video smaller than 10 MB. |
| 422 | Invalid video. Please upload a valid video file. |
| 500 / other | Something went wrong. Please try again. |
| Backend not running | Cannot reach the backend. Is it running? |
| > 120 s | The analysis took too long. Please try again. |
