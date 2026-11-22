# AI-Detect — Backend Handover Guide

## Member 4 → Member 5

**Project:** AI-Detect — Deepfake Detection System  
**Handover:** Backend / API → Frontend, Integration & QA

### 1. Backend Status

The FastAPI backend is implemented and ready for frontend integration.

The backend includes:

- Video upload endpoint.
- File-size validation (maximum 10 MB).
- SHA-256 hash-based caching.
- Video frame and audio extraction.
- Parallel visual and audio model inference.
- Verdict aggregation.
- Temporary file deletion for privacy.
- Docker configuration.
- GitHub Actions CI/CD pipeline.

### 2. How to Run the Backend

First, make sure you have the latest repository files and model weights.

Open PowerShell in the project root and run:

```powershell
git lfs install
git lfs pull
cd backend
```

Create and activate the virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
pip install -r requirements.txt
```

Make sure FFmpeg is installed and available in your system PATH.

Start the backend:

```powershell
uvicorn app.main:app --reload --reload-dir app
```

The backend should now be available at:

- API: http://localhost:8000
- Interactive API documentation: http://localhost:8000/docs

### 3. API Endpoint

**Method:** POST

**Endpoint:**

```text
http://localhost:8000/analyze
```

**Request format:** multipart/form-data

**Required field:**

| Field | Type       | Description              |
| ----- | ---------- | ------------------------ |
| file  | Video file | MP4 video, maximum 10 MB |

The frontend must send the uploaded video using the field name `file`.

### 4. API Response

A successful request returns HTTP 200 with JSON similar to:

```json
{
  "verdict": "Likely Fake",
  "visual_score": 0.8536,
  "audio_score": 0.8931,
  "cached": false
}
```

Response fields:

| Field        | Description                                             |
| ------------ | ------------------------------------------------------- |
| verdict      | Likely Authentic, Suspicious, or Likely Fake            |
| visual_score | Probability of fake from the visual model (0–1)         |
| audio_score  | Probability of fake from the audio model (0–1), or null |
| cached       | True if the result was retrieved from cache             |

**Important:** `audio_score` can be null if the video has no usable audio. The frontend must handle this case without displaying an error.

### 5. Verdict Display

The frontend should display the verdict using three color-coded states:

| Verdict          | Suggested Color |
| ---------------- | --------------- |
| Likely Authentic | Green           |
| Suspicious       | Yellow / Orange |
| Likely Fake      | Red             |

The backend uses the following highest-threat-first logic:

- If either available score is >= 0.7: Likely Fake.
- Otherwise, if either available score is >= 0.5: Suspicious.
- Otherwise: Likely Authentic.

### 6. Error Handling

The frontend should handle these HTTP responses:

| HTTP Status | Meaning                                    | Suggested UI Message                             |
| ----------- | ------------------------------------------ | ------------------------------------------------ |
| 413         | File exceeds 10 MB                         | Please upload a video smaller than 10 MB.        |
| 422         | Invalid or unreadable video / missing file | Invalid video. Please upload a valid video file. |
| 500         | Unexpected server error                    | Something went wrong. Please try again.          |

### 7. Connecting the Frontend

The recommended option is Streamlit because it can communicate directly with FastAPI using Python's `requests` library.

Example API request:

```python
import requests

API_URL = "http://localhost:8000/analyze"

response = requests.post(
    API_URL,
    files={
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type
        )
    },
    timeout=120
)

if response.status_code == 200:
    result = response.json()
    print(result["verdict"])
    print(result["visual_score"])
    print(result["audio_score"])
    print(result["cached"])
else:
    print(response.status_code, response.text)
```

For a Chrome Extension or Flutter Web application, the frontend communicates through browser HTTP requests. CORS must be enabled in FastAPI.

**Current backend configuration:** The technical report confirms that CORS is already enabled for all origins in the prototype. Check `backend/app/main.py` before adding middleware again.

For Streamlit using Python requests, browser CORS configuration is not required.

### 8. Integration & QA Tasks

Please complete the following:

1. Build the video upload interface.
2. Connect the upload button to `POST /analyze`.
3. Display the verdict and both model scores.
4. Handle videos without audio.
5. Display loading indicators while analysis is running.
6. Handle invalid and oversized files.
7. Test cache behavior by uploading the same video twice.
8. Test the interface using real and fake videos from FakeAVCeleb.
9. Document the installation and execution steps.
10. Prepare screenshots and a demonstration for the final presentation.

### 9. Important Notes

- The backend deletes temporary uploaded and extracted media after processing.
- Cached results contain scores and verdicts, not the original media.
- The first request can take several seconds because the models need to initialize.
- Repeated uploads of the same video should return a cached result.
- The cache is currently stored in memory and is cleared when the server restarts.
- The backend runs model inference on CPU.

**Testing note:** The initial system smoke test is not a final accuracy evaluation. The full 240-video system evaluation is still pending.

### 10. Communication

If you need help with the API, backend configuration, endpoint testing, or model integration, contact Member 4(yasmen alateeq)

The backend is ready for frontend integration. The next step is to complete the UI and test the entire system end-to-end.

**Member 4 — Backend / API**
