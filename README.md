# AI-Detector
**A Lightweight, Multimodal Deepfake Detection System**

A project report submitted to Qassim University in partial fulfillment of the requirements for the degree of B.Sc. in Computer Science.

## 👥 Team Members
* **Yasmen Alateeq** (432205229)
* **Layan Alotaibi** (432205247)
* **Ruba Alhedaithi** (432205290)
* **Maram Alharbi** (431201670)
* **Jana Alharbi** (431201772)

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

## 📁 Repository Structure
* `member3_audio/`: Contains the audio detection pipeline, including the Colab notebook (`audio.ipynb`), trained weights (`robust_audio_classifier_head.pth`), and integration docs.
* `AI_Detect.pdf`: The official Phase 1 Project Report.

## 👩‍💻 Team Contributions

### Member 3 – Audio Detection Model
* Developed the audio detection pipeline using wav2vec 2.0 Base with a 4-Layer MLP Head.
* Trained and evaluated the audio classification model.
* Prepared the trained weights and integration documentation.

### Member 4 – Backend Development & API
* Developed the backend service using **FastAPI (Python)**.
* Implemented the video analysis API endpoint (`POST /analyze`) to receive video files and return detection results.
* Integrated the backend analysis workflow with the visual and audio detection outputs.
* Implemented API response handling for the final verdict and individual visual/audio scores.
* Added input validation and file-size handling for uploaded videos.
* Prepared the backend to be used by the frontend through an HTTP API.

## 📊 Audio Model Performance (Member 3)
* **Architecture:** wav2vec 2.0 Base + 4-Layer MLP Head
* **Accuracy:** 82.5% (Optimized for high Recall/Security)
* **Recall:** 100% (Catches all fake audio samples)
* **ROC-AUC:** 0.93

## 🔌 Backend API (Member 4)

The backend exposes an endpoint for video analysis.

| Method | Endpoint | Description |
|---|---|---|
| POST | `/analyze` | Uploads a video and returns its deepfake detection results. |

### Request
* Content type: `multipart/form-data`
* Field name: `file`
* Supported format: MP4
* Maximum file size: 10 MB

### Response
The API returns a JSON response containing:

* `verdict`: Final classification (`Likely Fake`, `Suspicious`, or `Likely Authentic`).
* `visual_score`: Visual detection score.
* `audio_score`: Audio detection score. May be `null` if no audio is available.
* `cached`: Indicates whether the result was retrieved from cache.

### Error Handling
* `413`: Uploaded file exceeds the maximum allowed size.
* `422`: Invalid or unsupported input file.

## 🚀 How to Run

### 1. Start the Backend
Navigate to the backend directory:

```bash
cd backend
```

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

### 2. Access the API Documentation
Once the server is running, open:

```text
http://127.0.0.1:8000/docs
```

The interactive Swagger documentation allows you to test the API by uploading a video file to the `/analyze` endpoint.

### 3. Frontend Integration
The frontend can communicate with the backend using the `/analyze` endpoint.

Send a `POST` request with the video file using the multipart field name `file`, then process the returned JSON response to display the detection verdict and scores.

### 4. Model Development
Navigate to the respective member folders and open the `.ipynb` notebooks in Google Colab. Ensure a T4 GPU runtime is enabled when required.
