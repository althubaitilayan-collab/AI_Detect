# Audio Model Export (Member 3) - Tasks 13-18 Complete

## Files
- robust_audio_classifier_head.pth : Trained binary classification head weights.
- Optimal Threshold : 0.8811 (use for Task 23 verdict logic)

## Backend Integration (Member 4)
1. Load frozen backbone:
   Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base')
   set requires_grad = False on all backbone params
2. Build head (must match exactly):
   Linear(768,256) -> BatchNorm1d(256) -> ReLU -> Dropout(0.5)
   -> Linear(256,64) -> ReLU -> Dropout(0.3) -> Linear(64,1) -> Sigmoid
   head.load_state_dict(torch.load('robust_audio_classifier_head.pth'))
3. Preprocessing:
   - Input MUST be 16 kHz raw audio waveform
   - Use Wav2Vec2FeatureExtractor with padding=True
   - Mean-pool backbone hidden states, then pass through head
4. Verdict (Task 23): score >= 0.7 = Likely Fake, >= 0.5 = Suspicious, else Authentic