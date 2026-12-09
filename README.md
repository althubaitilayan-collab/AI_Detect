# AI-Detector
**A Lightweight, Multimodal Deepfake Detection System**

A project report submitted to Qassim University in partial fulfillment of the requirements for the degree of B.Sc. in Computer Science.

## 👥 Team Members
* **Yasmen Alateeq** (432205229)-Member4
* **Layan Alotaibi** (432205247)-Member3
* **Ruba Alhedaithi** (432205290)-Member2
* **Maram Alharbi** (431201670)-Member1
* **Jana Alharbi** (431201772)-Member5

**Supervisor:** Dr. Abdullah Alabdulatif  
**Academic Year:** 2025/2026 (1447 H)

---

## 📖 Overview
AI-Detector is an intelligent system capable of detecting manipulated or AI-generated video content (deepfakes). The system accepts a video file and internally analyses both its visual frames and audio track using machine learning algorithms to detect hidden artefacts.

## 🏗️ System Architecture
* **Visual Stream:** EfficientNet-B4 (Frozen backbone + trainable head) for frame analysis.
* **Audio Stream:** wav2vec 2.0 (Self-supervised feature extractor) for spectral analysis.
* **Backend:** FastAPI (Python) for asynchronous parallel inference.
* **Aggregation:** "Highest-Threat-First" logic (If Audio OR Visual > 0.7 → Likely Fake).

---

## 📁 Repository Structure
* `member3_audio/`: Contains the audio detection pipeline, including the Colab notebook (`audio.ipynb`), trained weights (`robust_audio_classifier_head.pth`), and integration docs.
* `AI_Detect.pdf`: The official Phase 1 Project Report.

## 🗂️ Data Pipeline (Member 1)
Code: `data_pipeline/`. Sources: FaceForensics++ (c23), Celeb-DF v2, FakeAVCeleb v1.2.

**v1 (delivered):** balanced sample of 1,200 videos (600 real / 600 fake); 80/20 split **grouped by identity**
(no person in both train and test); frames 380×380 (1 fps, first 16 frames); audio mono 16 kHz;
separate labels per modality (`video_label`, `audio_label`); augmentation on the training split only.

**v2 (better accuracy on real-world videos):** the v1 test split (240 videos) is kept unchanged for a fair v1 vs v2 comparison; all new data goes to training or to a separate real-world test split (`wild_test`).

| Tool | What it does |
|---|---|
| `python -m data_pipeline.build_frames_v2` | 16 frames spread over the **whole** video + **face crop** (YuNet detector, bundled) → `data_v2/`. Same split as v1, resumable, writes `stats_v2.json` and `preview_v2.jpg` |
| `python -m data_pipeline.add_videos` | **more and more varied training videos**: unused videos from the same datasets (no test identity), new real-world datasets (WildDeepfake, DFDC, any real/fake folders), **social-media re-encoded copies** (YouTube / X / WhatsApp / TikTok profiles, train only) and AI-generated videos (separate `data_aigen/`). 20 % of every new dataset is held out by group as `wild_test` |
| `python -m data_pipeline.prepare_extra_audio` | extra real/fake speech for Member 3 (In-the-Wild, Fake-or-Real, MLAAD, unused FakeAVCeleb voices, MUSAN noise) → 16 kHz mono WAV in `train/` and `wild_test/`, plus social-media codec copies (Opus, AAC, MP3, telephone) of training clips |
| `python -m data_pipeline.verify_member1_v2` | PASS/FAIL checks: balance, no identity leakage (train/test and train/wild_test), v1 test split unchanged, social copies only in train, 380×380, face-detection rate, audio format |
| `data_pipeline/copy_manifest_videos.py` | copies only the videos used by the dataset to a USB drive / new computer |

Install: `pip install -r data_pipeline/requirements.txt`. Step-by-step guide (Arabic): `docs/MEMBER1_V2_AR.md`.
The YuNet model (`data_pipeline/assets/`, 230 KB) is from OpenCV Zoo, MIT licence.

## 📊 Audio Model Performance (Member 3)
* **Architecture:** wav2vec 2.0 Base + 4-Layer MLP Head
* **Accuracy:** 82.5% (Optimized for high Recall/Security)
* **Recall:** 100% (Catches all fake audio samples)
* **ROC-AUC:** 0.93
   
---  
 ## ⚙️ Backend Development (Member 4)
The backend was developed using **FastAPI and Python** to connect the visual and audio detection pipelines and provide an API for video analysis.

### Backend Implementation
* Developed the FastAPI backend service.
* Implemented the `POST /analyze` endpoint to receive video files and return deepfake detection results.
* Integrated the visual and audio detection pipelines into the backend.
* Implemented video frame extraction using OpenCV, sampling up to 16 frames at 1 frame per second and resizing them to 380 × 380 pixels.
* Implemented audio extraction using FFmpeg and converted the audio to mono, 16 kHz WAV format.
* Implemented asynchronous parallel execution of visual and audio predictions using `asyncio.gather()`.
* Implemented the Highest-Threat-First aggregation logic to combine the model scores and generate the final verdict.
* Implemented SHA-256-based video identification and in-memory caching to avoid repeating analysis for previously processed videos.
* Added video upload validation with a maximum file size of 10 MB.
* Implemented error handling for invalid or corrupted video files.
* Added automatic cleanup of temporary uploaded and extracted files after processing.
* Configured CORS middleware to allow communication between the backend API and frontend applications.
* Wrote automated tests (pytest) covering valid uploads, cache hits, the 10 MB limit and invalid files.
* Containerized the backend with Docker.
* Set up a GitHub Actions CI/CD pipeline that runs the tests and builds the Docker image on every push.

### API Endpoint

| Method | Endpoint | Description |
|---|---|---|
| POST | `/analyze` | Receives a video file and returns the deepfake detection results. |

**Request:**
* Content type: `multipart/form-data`
* Field name: `file`
* Maximum file size: 10 MB

**Response:**
The API returns a JSON response containing:

* `verdict`: Final classification (`Likely Fake`, `Suspicious`, or `Likely Authentic`).
* `visual_score`: Visual detection score.
* `audio_score`: Audio detection score. Can be `null` if no audio is available.
* `cached`: Indicates whether the result was retrieved from cache.

**Error Handling:**
* `413`: Uploaded file exceeds the maximum allowed size.
* `422`: Invalid or unsupported video file.

### Running the Backend

Navigate to the backend directory:

```bash
cd backend
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```
Access the interactive API documentation at:

```text
http://127.0.0.1:8000/docs
```

**Requirements:** Git LFS (the visual model weights are stored with Git LFS: run `git lfs install` and `git lfs pull`) and FFmpeg available in the system PATH. Use `uvicorn app.main:app --reload --reload-dir app` for faster reloads.

**Docker:** from the repository root run `docker build -t ai-detect-backend .` and then `docker run --rm -p 8000:8000 ai-detect-backend`.

**Tests:** from the `backend` directory run `python -m pytest tests -v`.

---  
## 🚀 How to Run
1. Navigate to the respective member folders.
2. Open the `.ipynb` notebooks in Google Colab.
3. Ensure a T4 GPU runtime is enabled.
