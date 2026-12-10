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

## 💻 Run AI-Detect on your computer (Windows)

**You need:** Windows 10/11, Google Chrome, about 5 GB of free disk space, internet for the first setup,
and a GitHub account that has access to this private repository.

**1. Get the setup script.** On this page click **Code → Download ZIP**, extract it, and open the
`scripts` folder. (Or, if you use Git: `git clone https://github.com/althubaitilayan-collab/AI_Detect.git`.)

**2. Double-click `scripts\SETUP_AI_DETECT.bat`** (one time, 15–30 minutes). It:
- installs Python 3.12, Git, Git LFS and FFmpeg if they are missing (click **Yes** if Windows asks);
- downloads the project **with the model weights** to `C:\Users\<you>\AI_Detect`
  (a GitHub sign-in window opens the first time: sign in with your account);
- installs the Python packages, creates a Desktop shortcut **AI-Detect backend** and starts the backend.

If Windows shows "Windows protected your PC", click **More info → Run anyway**.
Wait until the backend window shows `Application startup complete`. Keep that window open (you can minimise it).

**3. Add the extension to Chrome.** Open `chrome://extensions` → turn on **Developer mode** →
**Load unpacked** → choose `C:\Users\<you>\AI_Detect\chrome_extension` (or the `chrome_extension` folder of your own clone). Pin AI-Detect (puzzle icon 🧩 → 📌).

**4. Use it.** Open a page with a video → click the AI-Detect icon → **Analyze**. The popup shows **online**
when the backend is running.

**Every day:** double-click **AI-Detect backend** on the Desktop and wait for `Application startup complete`.
To start it automatically when you sign in to Windows, double-click `scripts\AUTOSTART_ON.bat` once
(`AUTOSTART_OFF.bat` turns it off). The backend uses about 2–3 GB of RAM while it runs.

| Problem | Fix |
|---|---|
| The popup says **offline** | Start **AI-Detect backend** and wait for `Application startup complete`, then close and reopen the popup |
| The setup window stops with an error | Close it and run `SETUP_AI_DETECT.bat` again (finished steps are skipped). Send a screenshot to Member 5 if it repeats |
| "Python/Git not found" right after it was installed | Close the window and run the setup again (Windows needs a new window to see new programs) |
| Weights still small / "Git LFS pointer" | Run the setup again; it repeats `git lfs pull` |

The backend runs only on your own computer (`http://localhost:8000`); videos are deleted right after analysis.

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

👁️ Visual Deepfake Detection (Member 2)

The visual detection module was developed using EfficientNet-B4 with PyTorch and timm to identify facial manipulation artifacts in video frames.

Model Implementation

* Architecture: EfficientNet-B4, initialized from a previously trained ImageNet-based checkpoint.
* Input: RGB face-cropped images resized to 380 × 380 pixels.
* Dataset: FaceForensics++, Celeb-DF v2, and FakeAVCeleb.
* V2 Improvements: Face-cropped frames, expanded training data, and social-media compression variants.
* Training: Fine-tuning with AdamW and Binary Cross-Entropy loss.
* Preprocessing: ImageNet normalization using the model’s configuration.
* Data Augmentation: Horizontal flipping, color jitter, JPEG compression, and Gaussian blur.
* Frame Sampling: Up to 16 frames distributed across the entire video.
* Video Prediction: Mean of frame-level sigmoid probabilities, using a classification threshold of 0.5.

Visual Model Performance (V2)

The model was evaluated on 240 test videos containing 3,830 face-cropped frames.

Metric	V1	V2
Accuracy	76.25%	80.00%
Recall	61.67%	66.67%
F1-Score	72.20%	76.92%
ROC-AUC	85.02%	82.10%

V2 Precision: 90.91%

V2 Confusion Matrix: TP = 80, FP = 8, FN = 40, TN = 112.

Dataset-Level Test Accuracy

Dataset	Accuracy
Celeb-DF v2	89.87%
FakeAVCeleb	96.39%
FaceForensics++	52.56%

Challenges and Improvements

The main challenge was detecting manipulated videos from FaceForensics++, particularly Face2Face and NeuralTextures.

Several experiments were conducted, including face-crop inspection, FaceForensics-focused fine-tuning, category-balanced training, and a specialist-model ensemble.

Although some experiments improved validation performance, the improvements were insufficient to replace the selected V2 model. Therefore, the original V2 checkpoint was retained for integration.

Model Files

GitHub branch: member2-visual-model

Model directory: models/visual/member2_v2_facecrop/

* efficientnet_weights_v2.pth — trained model weights.
* README.md — model documentation.
* test_metrics.json — test evaluation results.
* test_video_predictions.csv — video-level predictions.

The visual model outputs a Fake Probability score between 0 and 1, which is passed to the backend for multimodal aggregation with the audio detection results.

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

## 🖥️ Frontend, Integration & QA (Member 5)

**Main UI: Chrome extension** (`chrome_extension/`, Manifest V3, HTML / CSS / vanilla JavaScript, Chrome 100+).
On any page with a video the user clicks the AI-Detect icon → **Analyze**. The extension sends the
exact file when it is a direct video ≤ 10 MB, otherwise it records 10 seconds of the playing video
(picture + sound) from the current position. The popup shows the colour-coded verdict (FR5),
separate Face and Voice gauges with Low / Medium / High levels using the backend's per-model
thresholds (FR6; visual 0.5, audio 0.364 / 0.769), a plain-language explanation with advice
(§3.3.2), and a badge on the icon. Install: `chrome://extensions` → Developer mode → **Load unpacked** → `chrome_extension`.

**Second UI: Streamlit** (`frontend/app.py`): upload a file → same API → verdict and both scores.

**Run the backend locally** with the same settings as the Dockerfile and CI:

```powershell
$env:AI_AUDIO_VERSION = "v4"; $env:PYTHONPATH = "$PWD;$PWD\backend"   # from the repository root
cd backend
python -m uvicorn app.main:app --port 8000
```

**QA:** `frontend/tests/` — 16 client tests + 8 end-to-end tests against the running backend
(valid video, cache hit, > 10 MB, corrupt file, no audio, backend offline, response time); they also run in CI.
`scripts/run_full_check.ps1 -TestVideos <test_videos_240>` runs everything and the full-system evaluation
(`frontend/tools/evaluate_system.py`: accuracy, precision, recall, F1, ROC-AUC, latency).
`scripts/start_demo.ps1 -DemoVideos <demo_videos>` prepares the demo (`docs/DEMO_SCRIPT.md`).
Requirements mapping: `docs/REQUIREMENTS_TRACEABILITY.md`. Arabic step-by-step: `docs/MEMBER5_GUIDE_AR.md`.

---  
## 🚀 How to Run
1. Navigate to the respective member folders.
2. Open the `.ipynb` notebooks in Google Colab.
3. Ensure a T4 GPU runtime is enabled.
