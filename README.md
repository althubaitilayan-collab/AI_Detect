# AI-Detector
**A Lightweight, Multimodal Deepfake Detection System**

A project report submitted to Qassim University in partial fulfillment of the requirements for the degree of B.Sc. in Computer Science.

## 👥 Team Members
* **Yasmen Alateeq** (432205229)
* **Layan Alotaibi** (432205247) - *Audio Model Lead*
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

## 📊 Audio Model Performance (Member 3)
* **Architecture:** wav2vec 2.0 Base + 4-Layer MLP Head
* **Accuracy:** 82.5% (Optimized for high Recall/Security)
* **Recall:** 100% (Catches all fake audio samples)
* **ROC-AUC:** 0.93

## 🚀 How to Run
1. Navigate to the respective member folders.
2. Open the `.ipynb` notebooks in Google Colab.
3. Ensure a T4 GPU runtime is enabled.
