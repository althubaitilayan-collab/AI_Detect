# AI-Detector

Final-year project (B.Sc. Computer Science, Qassim University): a lightweight system that detects AI-generated / manipulated video by analysing the visual frames (EfficientNet-B4) and the audio track (wav2vec 2.0).

## This repository section: audio model
- `notebooks/audio_final.ipynb` - the full, executed Colab notebook (data preparation, robustness augmentation, training, evaluation).
- `src/audio_final_cells.py` - the same code as a plain text file.
- `RESULTS.md` - all results, with the main caveats.
- `backend/README_audio_model.md` - how the backend should load and use the trained audio model.
- `models/` - trained classifier heads.
- `results/` - result tables and figures.

## How to reproduce
1. Open `notebooks/audio_final.ipynb` in Google Colab (GPU runtime: T4).
2. Put `data_v2.zip` (audio) in the root of Google Drive and `extra_audio.zip` in `MyDrive/AI_Detect_v2/`.
3. Run all cells (about 40-60 minutes; embeddings are cached in Drive so the slow cell can be resumed).

## Headline results (see RESULTS.md for everything)
- Near-perfect on clean audio and under MP3 / AAC / Opus / Vorbis / WhatsApp / YouTube / telephone compression.
- Heavy noise (about 10 dB) is the main weakness: up to about 7% of real clips called Likely Fake and about 5% of fake clips called Likely Authentic in the worst conditions.
- Caveat: the dataset contains easy shortcuts (length / loudness / bandwidth alone give 97.7% accuracy), all data derives from FakeAVCeleb, and Arabic speech was not tested. Do not read the clean-audio scores as proof of real-world performance.
