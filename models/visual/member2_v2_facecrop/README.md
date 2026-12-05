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

## Test Results — 240 Videos

Evaluation uses the fixed 0.5 threshold and mean frame probabilities.

| Dataset | Videos | Accuracy |
|---|---:|---:|
| CelebDF | 79 | 89.87% |
| FaceForensics++ | 78 | 52.56% |
| FakeAVCeleb | 83 | 96.39% |
| **Overall** | **240** | **80.00%** |

### Overall Metrics
- Precision: 90.91%
- Recall: 66.67%
- F1-score: 76.92%
- ROC-AUC: 82.10%

### Comparison with V1
- V1 Test Accuracy: 76.25%
- V2 Test Accuracy: 80.00%
- Improvement: +3.75 percentage points

### Important
The 240-video test pool was previously used during V1 evaluation.
It is not a new independent external test set.

FaceForensics++ remains challenging: only 5 of 40 fake videos
were correctly detected. Further real-world validation is needed.

Detailed results:
- `test_metrics.json`
- `test_video_predictions.csv`
