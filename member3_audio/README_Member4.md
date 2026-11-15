# 🎧 Audio Model Integration Guide (For Member 4)

Hi! Here is exactly how to navigate the repository and integrate my trained audio model (`wav2vec 2.0`) into the FastAPI backend. All specifications below strictly follow our approved **Phase 1 Report (AI_Detect.pdf)**.

## 📂 1. Locate Your Files
All audio-related assets are isolated in the `member3_audio/` folder to prevent conflicts with other modalities.
* **Trained Weights:** `member3_audio/robust_audio_classifier_head.pth` (~1 MB)
* **Integration Code & Thresholds:** `member3_audio/README_Member4.md` (This file)
* **Training Notebook:** `member3_audio/audio.ipynb` (Reference only; do not run in production)

## ⚙️ 2. Install Dependencies
Add these libraries to your FastAPI environment. They are required for raw waveform processing and inference:
```bash
pip install torch transformers librosa numpy
