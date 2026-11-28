# 🎧 Audio Model Integration Guide (For Member 4)

> **⚠️ IMPORTANT UPDATE (Nov 23):** 
> The audio model was retrained using corrected dataset labels (folder-based instead of filename-based). 
> **New Performance:** 97.01% Accuracy | 98.21% Recall | 0.9972 ROC-AUC.
> The backend aggregation logic (0.7 / 0.5 thresholds) remains unchanged and is fully compatible with these improved weights.

This document provides the exact specifications, code, and logic required to integrate the Audio Modality (`wav2vec 2.0`) into the FastAPI backend. All implementations strictly adhere to **Algorithm 2** and **FR4** defined in the approved Phase 1 Report (`AI_Detect.pdf`).

## 📂 1. Repository Navigation & Assets
All audio-related assets are isolated in the `member3_audio/` directory.

| File | Description | Reference in AI_Detect.pdf |
| :--- | :--- | :--- |
| `robust_audio_classifier_head.pth` | Trained binary classification head weights (~1 MB). Backbone is frozen. | Sec 2.5, Alg 1 (Line 18-29) |
| `audio.ipynb` | Complete Colab notebook showing training pipeline, augmentation, and evaluation. | Sec 4.4.1, Alg 1 |
| `README_Member4.md` | This integration guide. | N/A |

## ⚙️ 2. Environment Setup
Install the following dependencies in your FastAPI environment:

```bash
pip install torch transformers librosa numpy
