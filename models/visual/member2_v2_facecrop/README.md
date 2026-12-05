# Member 2 - EfficientNet-B4 V2 Face-Crop Model

Status: Experimental - not yet approved for production.

## Model
- Architecture: EfficientNet-B4
- Input: RGB face crops, 380x380
- Sampling: 16 frames spread across the video
- Video score: Mean of frame fake probabilities
- Classification threshold: 0.5

## Validation V2 Results
- Video accuracy: 84.64% (1302 videos)
- Video F1: 84.42%
- Video ROC-AUC: 92.43%
- FaceForensics accuracy: 62.73%
- FaceForensics fake recall: 14.58%

## Backend Integration
Use Member 1's V2 frame extraction:

data_pipeline.frames.sample_frames(path, 16, "spread", face_crop=True)

Apply the same RGB normalization as training.
The weights are an EfficientNet-B4 state_dict.

## Important
The model has not been evaluated on Test.
Keep the previous V1 checkpoint for comparison.
