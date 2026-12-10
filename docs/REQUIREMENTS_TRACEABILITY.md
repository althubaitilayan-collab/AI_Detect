# Requirements Traceability (Phase 1 report → implementation)

Status legend: ✅ implemented and tested · ⏳ needs the full-system run on the team laptop · ⚠️ partially met / deviation explained

Current models (repository `main`): visual **v2 face-crop EfficientNet-B4** (Member 2,
`models/visual/member2_v2_facecrop/`), audio **v4 robust wav2vec 2.0, 3-head ensemble**
(Member 3, `member3_audio/v4_robust/`), data **v2** (Member 1, face crops over the whole video).

## Objectives (report §1.4.2)

| Objective | Where | Status |
|---|---|---|
| Balanced real/fake dataset, preprocessed | `data_pipeline/` (Member 1): FF++, Celeb-DF, FakeAVCeleb; v2: face crops over the whole video, 6,592 training videos, v1 test split unchanged | ✅ |
| Train models on visual frames and audio | `models/visual/member2_v2_facecrop/` (Member 2), `member3_audio/v4_robust/` (Member 3) | ✅ |
| Backend API: upload → extract streams → scores | `backend/app/` (Member 4) | ✅ |
| Simple UI for upload and clear result | `chrome_extension/` (main UI), `frontend/app.py` (Streamlit, second UI) | ✅ |
| Evaluate with Accuracy, Precision, Recall, F1 | `frontend/tools/evaluate_system.py` (+ ROC-AUC, §4.2.4) | ⏳ |
| Modular design | separate data / model / backend / client modules | ✅ |

## Functional requirements (Table 3.1)

| ID | Requirement | Where | Status |
|---|---|---|---|
| FR1 | One video file in; backend extracts frames and audio | `backend/app/main.py`, `media.py`; the extension sends one file (or one 10 s capture) | ✅ |
| FR2 | EfficientNet for visual artefacts | `backend/app/visual_model_v2.py` (EfficientNet-B4, 16 face crops spread over the video) | ✅ |
| FR3 | wav2vec 2.0 for audio | `backend/app/audio_model.py` (frozen wav2vec 2.0 Base, v4: 4 s windows, mean of 3 heads) | ✅ |
| FR4 | Highest-Threat-First aggregation | `determine_verdict()` in `backend/app/main.py`: per-model thresholds, visual 0.5; audio 0.364 (suspicious) / 0.769 (fake) | ✅ ⚠️ thresholds differ from the 0.5 / 0.7 of Algorithm 2: they were chosen on validation data by Members 2 and 3; update the report text |
| FR5 | Labels: Likely Authentic / Suspicious / Likely Fake | backend response; colour-coded in both UIs | ✅ |
| FR6 | Independent modality indicators (audio vs visual) | extension popup: separate Face and Voice gauges with Low / Medium / High (same per-model thresholds as the backend), "No audio" when there is none; Streamlit level chips | ✅ |
| §3.3.2 | 'Suspicious' must say it can't be verified with certainty and advise caution before sharing | `guidanceFor()` in `chrome_extension/api.js`, shown in the popup | ✅ |

## Non-functional requirements

| ID | Requirement | Where | Status |
|---|---|---|---|
| NFR1 Usability | Non-technical users, minimal training | one click on the video page → **Analyze**; plain-language explanation; friendly error messages for 413 / 422 / 503 / offline | ✅ |
| NFR2 Privacy | No permanent storage of media | backend deletes temp files (`finally: rmtree`); cache keeps only scores; the extension keeps no media, only the last result in session storage | ✅ |
| NFR3 Scalability | Modular architecture | independent modules; the models were replaced (v1 → v2 / v4) without changing the clients | ✅ |
| NFR4 Performance | Accuracy ≥ 85% | per-model results: `models/visual/member2_v2_facecrop/`, `member3_audio/v4_robust/RESULTS.md`; system accuracy: `scripts/run_full_check.ps1` on the 240 test videos | ⏳ |

## Design (Chapter 4)

| Item | Where | Status |
|---|---|---|
| §4.2.2 frames 380×380, audio 16 kHz | `data_pipeline/frames.py` (shared by training and backend), `backend/app/media.py` | ✅ |
| §4.2.3 80/20 split, augmentation on train only | `data_pipeline/split.py`, `augment.py`; v2 keeps the v1 test split | ✅ |
| §4.3.2 step 1: extension sends one multipart payload; compress if needed | `chrome_extension/background.js`: exact file if ≤ 10 MB, otherwise a 10 s WebM capture from the current position | ✅ |
| §4.3.2 step 2: validate < 10 MB, check cache | backend 413 + SHA-256 cache; extension and Streamlit check size before upload | ✅ |
| §4.3.2 step 3: parallel async inference | `asyncio.gather()` in `main.py` | ✅ |
| §4.3.2 step 5: extension renders colour-coded badge | colour-coded verdict in the popup + icon badge (`OK`, `?`, `!`) | ✅ |
| §4.3.3 REST + JSON, CORS, Docker | `main.py` CORS, `Dockerfile` | ✅ ⚠️ prototype runs on `http://localhost`; HTTPS deployment is future work |
| §3.5 / §4.2.5 periodic fine-tuning on new media | Member 1 v2 tools (`add_videos.py`, `prepare_extra_audio.py`), Member 2 v2 and Member 3 v4 retraining | ✅ |
| §3.5 / §4.2.5 CI/CD on GitHub | `.github/workflows/ci.yml`: backend tests, frontend client tests + end-to-end tests against the running backend, Docker build | ✅ |
| Appendix A: Chrome v100+ | `manifest.json` `minimum_chrome_version: 100` | ✅ |

## Member 5 tasks (task assignment file and backend/README_MEMBER5.md §8)

| # | Task | Where | Status |
|---|---|---|---|
| 1 | Build the video upload interface | `chrome_extension/`, `frontend/app.py` | ✅ |
| 2 | Connect to `POST /analyze` | `chrome_extension/api.js`, `frontend/api_client.py` | ✅ |
| 3 | Display the verdict and both scores | both UIs | ✅ |
| 4 | Handle videos without audio | "No audio" gauge / info message; e2e test 5 | ✅ |
| 5 | Loading indicators | scanning animation + steps (extension), spinner (Streamlit) | ✅ |
| 6 | Invalid and oversized files | size check before upload, friendly 413 / 422 / 503 messages; e2e tests 3, 4 | ✅ |
| 7 | Cache behaviour | "Instant (seen before)" label; e2e test 2 | ✅ |
| 8 | Test with real and fake FakeAVCeleb videos | `scripts/start_demo.ps1`, `frontend/tools/evaluate_system.py` | ⏳ |
| 9 | Installation and execution steps | `README.md`, `chrome_extension/README.md`, `frontend/README.md`, `docs/MEMBER5_GUIDE_AR.md` | ✅ |
| 10 | Screenshots and demonstration | `docs/DEMO_SCRIPT.md` | ⏳ |

## Known limitations (state them in the report)

- The backend must run with `AI_AUDIO_VERSION=v4` and the repository root on `PYTHONPATH`
  (as in the Dockerfile and CI); the scripts in `scripts/` set both.
- Streaming sites: the extension captures 10 s of the playing video, re-encoded by the browser (WebM). Scores can differ slightly from the original file. DRM-protected sites block capture.
- CPU inference; the in-memory cache is cleared on restart.
