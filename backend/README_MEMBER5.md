# AI-Detect: Backend Handover Guide

## Member 4 to Member 5

**Project:** AI-Detect, Deepfake Detection System
**Handover:** Backend / API to Frontend, Integration & QA

## 1. Backend Status

The FastAPI backend is implemented and ready for frontend integration. Both real models are integrated: the visual model (Member 2, EfficientNet-B4) and the audio model (Member 3, wav2vec 2.0).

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

## 2. How to Run the Backend

Requirements: Git, Git LFS, Python 3.12 (Python 3.14 also worked on Member 4's machine), FFmpeg available in the system PATH, and internet access on the first start.

First, get the latest repository files and the model weights. Open PowerShell in the project root and run:

```powershell
git pull
git lfs install
git lfs pull
cd backend
```

The visual model weights (`models/visual/member2_final/member2_efficientnet_b4_state_dict.pth`) should be about 70 MB. If the file is only a few bytes, Git LFS did not download it; run `git lfs pull` again.

Create and activate the virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, run this once in the same window and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Install the dependencies:

```powershell
pip install -r requirements.txt
```

Check that FFmpeg works:

```powershell
ffmpeg -version
```

Start the backend:

```powershell
uvicorn app.main:app --reload --reload-dir app
```

The first start takes a while: it downloads the wav2vec2 model (about 360 MB, internet required) and loads both models. Wait for `Application startup complete` and keep this terminal open while you work.

The backend is then available at:

- API: http://localhost:8000
- Interactive API documentation: http://localhost:8000/docs

You can test the endpoint immediately from the documentation page: open `POST /analyze`, click **Try it out**, choose a short video and click **Execute**.

**Docker (alternative):** from the repository root run `docker build -t ai-detect-backend .` and then `docker run --rm -p 8000:8000 ai-detect-backend`. The image is built successfully by the CI pipeline, but it has not yet been run locally by Member 4; report any problem.

## 3. API Endpoint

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

## 4. API Response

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
| visual_score | Probability of fake from the visual model (0-1)         |
| audio_score  | Probability of fake from the audio model (0-1), or null |
| cached       | True if the result was retrieved from cache             |

**Important:** `audio_score` can be null if the video has no usable audio (no audio track, or shorter than 0.5 seconds). The frontend must handle this case without displaying an error, for example by showing "No audio analysed".

## 5. Verdict Display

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

## 6. Error Handling

The frontend should handle these cases:

| HTTP Status                   | Meaning                                    | Suggested UI Message                             |
| ----------------------------- | ------------------------------------------ | ------------------------------------------------ |
| 413                           | File exceeds 10 MB                         | Please upload a video smaller than 10 MB.        |
| 422                           | Invalid or unreadable video / missing file | Invalid video. Please upload a valid video file. |
| 500                           | Unexpected server error                    | Something went wrong. Please try again.          |
| No response / connection error | Backend not running or wrong address      | Cannot reach the backend. Is it running?         |

Check the file size in the UI before sending (10 MB = 10 x 1024 x 1024 bytes) so the user gets a clear message without waiting for the upload. Do not show the technical `detail` text of a 422 response to end users.

## 7. Connecting the Frontend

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

Use a timeout of at least 120 seconds and show a loading indicator: a new video takes about 3 to 6 seconds on a laptop without a GPU.

For a Chrome Extension or Flutter Web application, the frontend communicates through browser HTTP requests, so CORS must be enabled in FastAPI. It is already enabled for all origins in `backend/app/main.py` (a prototype setting), so do not add the middleware again. Keep the API address in one configuration value so it is easy to change for the demo.

For Streamlit using Python requests, browser CORS configuration is not required.

## 8. Integration & QA Tasks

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

Suggested end-to-end test cases (restart the backend before the cache test, so the video has not been analysed yet):

| # | Case                  | How                                    | Expected                                                        |
| - | --------------------- | -------------------------------------- | --------------------------------------------------------------- |
| 1 | Valid video           | upload a short real video              | 200, a verdict and both scores                                  |
| 2 | Cache hit             | upload the same video twice            | first `cached: false`, second `cached: true`, much faster       |
| 3 | Oversized file        | upload a file larger than 10 MB        | 413 and a friendly message                                      |
| 4 | Corrupt file          | upload a text file renamed to `.mp4`   | 422 and a friendly message, no crash                            |
| 5 | Video without audio   | upload a clip with no sound track      | 200 with `audio_score: null`, verdict from the visual score     |
| 6 | Backend offline       | stop the backend and click Analyze     | "Cannot reach the backend" message, no crash                    |

## 9. Important Notes

- The backend deletes temporary uploaded and extracted media after processing.
- Cached results contain scores and verdicts, not the original media.
- Starting the backend for the first time takes a while (model download and loading). The first request after start-up is also slower than the following ones (about 5 seconds compared with about 3 seconds), so run one test request before a demo.
- Repeated uploads of the same video should return a cached result almost instantly.
- The cache is currently stored in memory and is cleared when the server restarts.
- The backend runs model inference on CPU.

**Testing note:** The initial system smoke test is not a final accuracy evaluation. The full 240-video system evaluation is still pending, so do not quote an accuracy figure for the system yet.

### Demo preparation

The demo videos are not stored in the repository. Ask Member 4 for the `demo_videos` folder. The results below were observed on Member 4's machine and are approximate:

| Video                        | What it is               | Observed verdict | Why                                      |
| ---------------------------- | ------------------------ | ---------------- | ---------------------------------------- |
| RealVideo-RealAudio_00010    | real video, real audio   | Likely Authentic | both scores near zero                    |
| FakeVideo-FakeAudio_00078    | fake video, fake audio   | Likely Fake      | visual 0.85, audio 0.89                  |
| RealVideo-FakeAudio_00149    | real video, fake voice   | Likely Fake      | audio 0.88, visual score very low        |
| FakeVideo-RealAudio_00006    | fake video, real voice   | Likely Fake      | visual about 0.96, audio near zero       |

Rehearse the demo first, because the models are not perfect. In our small tests, fake videos from FaceForensics (Deepfakes, Face2Face, FaceSwap, NeuralTextures) were not detected, some real CelebDF videos were flagged as fake, and a few fake videos were missed. FakeAVCeleb videos give the clearest results, because the visual and audio models complement each other there.

## 10. Troubleshooting

| Problem                              | Likely cause and fix                                                                 |
| ------------------------------------ | ------------------------------------------------------------------------------------ |
| "Cannot reach the backend"           | the server is not running or the address/port is wrong; check http://localhost:8000/docs |
| First request is slow                | the models warm up on the first request; send one test request before the demo       |
| Start-up error about the weights     | run `git lfs pull`; the visual weights file must be about 70 MB                      |
| `ffmpeg` not found                   | install FFmpeg, restart the terminal and run `ffmpeg -version`                       |
| 422 for a video that looks valid     | unusual codec; re-save the video as a standard MP4 (H.264) and try again             |
| `audio_score` is null                | the clip has no sound track or is very short; this is normal                         |
| Browser shows a CORS error           | use `http://127.0.0.1:8000` or `http://localhost:8000` and tell Member 4             |

## 11. Communication

If you need help with the API, backend configuration, endpoint testing, or model integration, contact Member 4 (Yasmen Alateeq).

The backend is ready for frontend integration. The next step is to complete the UI and test the entire system end to end.

**Member 4, Backend / API**
