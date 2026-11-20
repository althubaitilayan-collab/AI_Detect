# Member 2 final visual model handoff - AI-Detector-V2

## Selected model
- EfficientNet-B4 with ImageNet-pretrained initialization, fine-tuned on project data.
- Weights selected by **validation video accuracy**, epoch 1.
- Validation video accuracy: 0.8541.
- Test video accuracy: 0.7625; F1: 0.7220; ROC-AUC: 0.8502.
- Test frame accuracy: 0.7048; F1: 0.6442; ROC-AUC: 0.7796.
- Test: 240 videos and 2751 frames.
- IMPORTANT: Test split was previously evaluated during other experiments; it is not an untouched independent external test. No 85% test-accuracy claim.
- Model trained on CPU, AdamW/BCEWithLogitsLoss. No claim of Google Colab GPU use or literal Adam training for this checkpoint.

## Installation and verification
```powershell
python -m pip install -r requirements_inference.txt
python verify_member2_handoff.py
```
Verification uses a synthetic image to ensure loading works; it is NOT an accuracy test.

## Member 4 backend contract
1. Load once: `detector = VisualDeepfakeDetector('member2_efficientnet_b4_state_dict.pth')`.
2. Supply RGB frames; convert OpenCV BGR arrays using `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)` first.
3. Resize 380x380, scale pixels to [0,1], normalize per `member2_model_metadata.json`.
4. `predict_image(frame)` returns visual P(fake). One output logit is converted using sigmoid.
5. `predict_video_frames(frames, max_frames=16)` returns the **arithmetic mean** of P(fake) across frames.
6. Binary threshold for the visual model: 0.5. Backend's multimodal thresholds are independent.
7. This model uses **FULL-FRAME** preprocessing; do NOT enable experimental face cropping or face mix.

```python
from member2_visual_inference import VisualDeepfakeDetector
visual = VisualDeepfakeDetector('member2_efficientnet_b4_state_dict.pth')
result = visual.predict_video_frames(frames_rgb, max_frames=16)
visual_score = result['fake_probability']
```

## Files
- `member2_efficientnet_b4_state_dict.pth`: trained raw PyTorch state dict.
- `member2_model_metadata.json`: preprocess settings, sha256, selection and result summary.
- `member2_visual_inference.py`: production-facing helper.
- `verify_member2_handoff.py`: smoke check for load/inference.
- `final_test_metrics_recorded.json`: previously recorded test scores; **not** recomputed by exporter.
- `requirements_inference.txt`: minimal inference dependencies.

The full system's >=85% accuracy requirement must be evaluated separately after Member 4 combines visual and audio models.
