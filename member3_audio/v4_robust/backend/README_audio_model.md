# Audio model - handoff for the backend

## Files (in `models/`)
- `robust_audio_classifier_head_v4_seed0.pth`, `_seed1.pth`, `_seed2.pth` - three trained heads (state_dicts). The audio score is the **mean of the three sigmoid outputs**.

## Model (must match exactly)
- Backbone: `Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base')`, all parameters frozen, shared by the 3 heads.
- Head: `Linear(768,256) -> BatchNorm1d(256) -> ReLU -> Dropout(0.3) -> Linear(256,64) -> ReLU -> Dropout(0.3) -> Linear(64,1)`
- For each head file: `head.load_state_dict(torch.load(file)); head.eval()`

## Preprocessing
1. Extract audio from the video; convert to mono, 16 kHz float waveform.
2. Cut into non-overlapping 4-second windows (64000 samples). If the clip is shorter, tile it (`np.pad(w, (0, 64000-len(w)), mode='wrap')`); do not zero-pad.
3. `Wav2Vec2FeatureExtractor(sampling_rate=16000, padding=True)` -> backbone -> mean over time (768-d) -> head -> sigmoid.
4. Clip score = mean over windows; final score = mean over the 3 heads.

## Decision logic (chosen on validation data)
- score >= 0.769 -> **Likely Fake**
- 0.364 <= score < 0.769 -> **Suspicious**
- score < 0.364 -> **Likely Authentic**

## Known limitations
- Heavy background noise (about 10 dB SNR) raises false alarms and misses (see `RESULTS.md`).
- Training data derives from FakeAVCeleb; unseen voice generators and Arabic speech are not validated.
