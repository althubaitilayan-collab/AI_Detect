# Backend Evaluation – Visual V2 and Audio V4

## 1. Overview

The AI Detect backend integrates two deepfake detection models through a FastAPI REST API:

- Visual V2: EfficientNet-B4 with face-crop analysis.
- Audio V4: Wav2Vec2-base with an ensemble of three classification heads.

The models are executed concurrently through the `/analyze` endpoint. The final verdict is determined using threshold-based multimodal fusion.

## 2. Model Configuration

| Parameter                  | Configuration                        |
| -------------------------- | ------------------------------------ |
| Visual model               | EfficientNet-B4                      |
| Visual input size          | 380 × 380                            |
| Sampled frames             | Up to 16 evenly distributed frames   |
| Face detection             | YuNet with Haar fallback             |
| Normalization              | ImageNet mean and standard deviation |
| Visual threshold           | 0.5                                  |
| Audio backbone             | Wav2Vec2-base                        |
| Audio classification heads | 3                                    |
| Audio sample rate          | 16 kHz                               |
| Audio window duration      | 4 seconds                            |
| Audio suspicious threshold | 0.364                                |
| Audio fake threshold       | 0.769                                |
| Maximum upload size        | 10 MB                                |
| Caching                    | SHA-256-based in-memory cache        |

The visual preprocessing configuration follows the main settings used during training. Exact numerical equivalence between the training and inference preprocessing pipelines was not independently established.

## 3. Evaluation Environment

- CPU: Intel Core i7-1165G7
- RAM: 16 GB
- Inference device: CPU
- CUDA: Not available in the tested environment
- Backend framework: FastAPI
- Containerization: Docker
- Docker image: `ai-detect-backend:v2-v4`
- Docker image size: approximately 4.68 GB

## 4. Test Dataset

The complete backend was evaluated using 240 videos from CelebDF, FaceForensics++, and FakeAVCeleb.

| Dataset         | Number of videos |
| --------------- | ---------------: |
| CelebDF         |               79 |
| FaceForensics++ |               78 |
| FakeAVCeleb     |               83 |
| Total           |              240 |

The original visual ground truth contained 120 authentic and 120 fake videos.

For multimodal evaluation, a video was considered fake if either its visual content or its audio content was manipulated.

| Ground truth      | Authentic | Fake |
| ----------------- | --------: | ---: |
| Visual labels     |       120 |  120 |
| Multimodal labels |       102 |  138 |

All 240 videos were successfully matched with their manifest records.

## 5. Final Fused System Performance

The evaluation was performed through the actual `/analyze` API endpoint running inside Docker.

| Metric              |  Result |
| ------------------- | ------: |
| Accuracy            |  81.25% |
| Precision           |  94.29% |
| Recall              |  71.74% |
| F1-score            |  81.48% |
| Successful requests | 240/240 |
| Failed requests     |       0 |

### Confusion Matrix

| Actual / Predicted | Authentic | Fake |
| ------------------ | --------: | ---: |
| Authentic          |        96 |    6 |
| Fake               |        39 |   99 |

- True Negatives: 96
- False Positives: 6
- False Negatives: 39
- True Positives: 99

The system correctly classified 195 out of 240 videos.

### Verdict Distribution

| Verdict          | Count | Percentage |
| ---------------- | ----: | ---------: |
| Likely Authentic |   135 |     56.25% |
| Likely Fake      |   105 |     43.75% |
| Suspicious       |     0 |      0.00% |

Two evaluation policies were considered:

- Strict: Only Likely Fake is treated as positive.
- Screening: Both Likely Fake and Suspicious are treated as positive.

Both policies produced identical results because no videos received a Suspicious verdict.

### Comparison Using Original Visual Labels

| Metric    | Result |
| --------- | -----: |
| Accuracy  | 73.75% |
| Precision | 77.14% |
| Recall    | 67.50% |
| F1-score  | 72.00% |

These secondary results evaluate the fused predictions against visual-only labels. They should not be interpreted as standalone visual model performance, because audio-only manipulations are labeled authentic under this ground truth.

## 6. Audio V4 Evaluation

Audio V4 was evaluated separately on 83 audio samples from the official test dataset.

| Metric                  | Result |
| ----------------------- | -----: |
| Accuracy                |   100% |
| Precision               |   100% |
| Recall                  |   100% |
| F1-score                |   100% |
| Authentic audio samples |     45 |
| Fake audio samples      |     38 |

Confusion matrix:

| Actual / Predicted | Authentic | Fake |
| ------------------ | --------: | ---: |
| Authentic          |        45 |    0 |
| Fake               |         0 |   38 |

These results are limited to the evaluated subset and do not establish perfect performance on unseen external datasets.

## 7. Missing Audio Handling

| Analysis type             | Videos |
| ------------------------- | -----: |
| Visual-only analysis      |    157 |
| Visual and audio analysis |     83 |
| Failed API requests       |      0 |

For the 157 videos without usable audio, the API returned the following warning:

`Audio analysis was unavailable or no usable audio was found.`

The backend continued processing these videos using the visual model without failing the API request.

All 83 videos with audio returned audio scores without analysis warnings.

## 8. Latency and Caching Performance

| Metric             |  Uncached |       Cached |
| ------------------ | --------: | -----------: |
| Number of requests |       240 |           10 |
| Mean latency       |  6.6907 s |     0.0829 s |
| Median latency     |  6.5372 s |     0.0723 s |
| Minimum latency    |  2.8392 s |     0.0261 s |
| Maximum latency    | 20.5381 s |     0.1609 s |
| P95 latency        |  9.6697 s | Not measured |

All 10 repeated requests returned `cached: true`.

The comparison between the measured averages indicates an approximate 98.76% latency reduction and an 80.7× speedup.

However, the cached and uncached averages were calculated using different sample sizes. These figures represent an approximate comparison rather than a controlled paired benchmark.

The measured latency includes the API request and response after application startup. It does not include initial model loading or Docker startup time.

## 9. Automated Backend Testing

The local backend test suite completed successfully with nine passing tests.

The tested functionality included:

- File upload validation.
- Maximum upload size enforcement.
- Invalid video handling.
- Missing audio handling.
- SHA-256 caching.
- Concurrent model inference.

## 10. Docker Verification

The Docker image was successfully built and executed locally.

The application startup, Visual V2 imports, Audio V4 imports, and API responses were verified.

The Audio V4 configuration was enabled using the `AI_AUDIO_VERSION=v4` environment variable.

## 11. Continuous Integration

GitHub Actions was configured through `.github/workflows/ci.yml`.

The workflow is triggered by pushes and pull requests and includes two sequential jobs:

1. Test Job:
   - Install Python 3.12, FFmpeg, and required dependencies.
   - Cache Wav2Vec2 backbone weights.
   - Run automated backend tests using Audio V4.
   - Start the FastAPI backend using Uvicorn.
   - Verify backend availability.
   - Run frontend API client tests and end-to-end integration tests.

2. Docker Job:
   - Build the Docker image after all tests pass.

This workflow provides automated continuous integration and build verification. Continuous deployment to a production server has not been implemented.

The successful execution of workflow #40 was verified on the main branch.

| CI information  | Result  |
| --------------- | ------- |
| Workflow        | CI #40  |
| Commit          | fcd6a55 |
| Branch          | main    |
| Test job        | Success |
| Test duration   | 2m 13s  |
| Docker job      | Success |
| Docker duration | 3m 50s  |
| Total duration  | 6m 9s   |

Continuous deployment to a production server was not implemented.

GitHub Actions: https://github.com/althubaitilayan-collab/AI_Detect/actions

## 12. Evaluation Reproduction

Start the Docker container:

```powershell
docker run -d --name ai-detect-eval -p 8001:8000 -e AI_AUDIO_VERSION=v4 ai-detect-backend:v2-v4
```

Install the evaluation dependencies:

```powershell
pip install requests pandas scikit-learn
```

Run the evaluation from the repository root:

```powershell
python -u backend/tools/evaluate_fused_v2_v4.py
```

A custom dataset location can be provided using:

```powershell
python -u backend/tools/evaluate_fused_v2_v4.py --data-root "PATH_TO_DATASET"
```

The dataset directory must contain the 240 MP4 videos and their manifest.csv file.

The evaluation generates:

- `backend/fused_v2_v4_results.csv`
- `backend/fused_v2_v4_summary.json`

The script supports resuming previously completed successful requests. Existing results should only be reused when the dataset, model versions, and backend configuration remain unchanged.

## 13. Limitations and Future Work

- The system missed 39 manipulated videos in the fused evaluation.
- Generalization to unseen manipulation techniques requires improvement.
- The audio evaluation was limited to 83 samples from the official test dataset.
- Further evaluation on external datasets and Arabic speech is required.
- CPU-based inference introduces variable processing latency.
- The in-memory cache is not persistent across application restarts.
- Exact training-to-inference preprocessing equivalence was not independently established.
- Continuous production deployment was not implemented.
- A controlled paired latency benchmark and concurrent-user load testing are recommended.

## 14. Conclusion

The integrated AI Detect backend successfully processed all 240 test videos without failed API requests. The multimodal system achieved an accuracy of 81.25%, precision of 94.29%, recall of 71.74%, and an F1-score of 81.48%.

The results demonstrate successful integration of visual and audio inference, missing audio handling, caching, Docker containerization, and automated continuous integration.

Although the system achieved high precision, improving recall and generalization remains an important direction for future development.

**Yasmen-Member 4 – Backend / API**
