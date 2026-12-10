# AI-Detect — Demo Script (presentation day)

**Length:** about 7 minutes · **Presenter:** Member 5 · **Laptop:** backend + Chrome extension

## Before the presentation (30 min before)

1. Open PowerShell in the repository root and run:
   `.\scripts\start_demo.ps1 -DemoVideos C:\path\to\demo_videos`
   It starts the backend (v4 audio model), serves the demo videos at http://localhost:8080 (or `-DemoPort 8091`), sends one warm-up
   request and opens Chrome. Keep the window open.
2. Check the AI-Detect icon is pinned in Chrome and the popup shows **● online**.
3. Open the 4 demo videos (below) from the list at http://localhost:8080 in 4 tabs, in order.
4. Turn off notifications, close other apps, plug in the charger.
5. Have `frontend` (Streamlit) ready as a backup: `cd frontend; streamlit run app.py`.

## Demo flow

| # | Tab / video | Say | Expected |
|---|-------------|-----|----------|
| 0 | — | "A user watching a video clicks one button. The extension sends the video; the backend splits it into frames and audio and runs EfficientNet-B4 on 16 face crops and wav2vec 2.0 on 4-second windows **in parallel**, then a highest-threat-first rule decides." | — |
| 1 | `RealVideo-RealAudio_00010` | "A real person with a real voice." Click icon → **Analyze**. | 🟢 Likely Authentic, Face Low, Voice Low |
| 2 | `FakeVideo-FakeAudio_00078` | "Face and voice are both generated." | 🔴 Likely Fake, Face High, Voice High |
| 3 | `RealVideo-FakeAudio_00149` | "The face is real, only the **voice** is cloned. A face-only detector misses this; our audio model catches it." Point at the two indicators. | 🔴 Likely Fake, Voice High, Face Low |
| 4 | `FakeVideo-RealAudio_00006` | "The opposite: a face swap with the real voice. Now the **visual** model catches it." | 🔴 Likely Fake, Face High, Voice Low |
| 5 | Tab 2 again → **Analyze again** | "Same video again: SHA-256 caching answers instantly." | ⚡ Instant (seen before) |
| 6 | Point at the explanation in the popup | "Each result comes with a plain-language explanation and advice for the user. The video itself is deleted from the server right after analysis." | Explanation text |
| 7 | (optional) a short public clip on a news/social site | "On streaming sites there is no file, so the extension records 10 seconds of the video with its sound." | Capturing 10 s → result |

**Key message:** videos 3 and 4 show why we use **two** models: each catches what the other misses.

## Backup plan

| Problem | Do this |
|---------|---------|
| Popup shows **offline** | Check the PowerShell window; rerun `start_demo.ps1`. |
| A verdict differs from rehearsal | "The models are not perfect — our measured system accuracy is X%." Move on. |
| Extension problem | Use the Streamlit app (backup) with the same videos. |
| Laptop or network fails | Show the screenshots in the slides (take them during rehearsal). |

## Known limitations (be honest if asked)

- FaceForensics++ fakes are often missed and some real Celeb-DF videos are flagged; FakeAVCeleb gives the clearest results.
- Streaming sites: a 10 s recording is analysed (re-encoded), not the original file; DRM sites block capture.
- Runs locally on CPU; deploying the backend on an HTTPS server is future work.
- Quote only the system accuracy from `frontend/results/system_eval_*.md` (the 240-video run).

> Expected verdicts come from Member 4's handover tests with the earlier models. Re-check them in the rehearsal with the current models (visual v2, audio v4) and update this table.
