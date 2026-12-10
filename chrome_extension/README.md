# AI-Detect Chrome Extension (Member 5)

One click to check the video you are watching. Chrome v100+.

## Install (any computer with Chrome)

1. Download or copy the `chrome_extension` folder (keep the folder, don't open the files).
2. In Chrome open `chrome://extensions`.
3. Turn on **Developer mode** (top right).
4. Click **Load unpacked** and choose the `chrome_extension` folder.
5. Click the puzzle icon 🧩 in the toolbar and **pin** AI-Detect 📌.

The extension talks to the backend at `http://localhost:8000` (`DEFAULT_API` in `api.js`).
To use another server (e.g. a deployed HTTPS backend), change that one line and reload the extension.

## Use

1. Open any page with a video (news site, social media, or a demo file).
2. Click the AI-Detect icon → **Analyze**.
3. The result appears in the popup: colour-coded verdict (Likely Authentic / Suspicious /
   Likely Fake), independent Face and Voice indicators (Low / Medium / High, using the
   same per-model thresholds as the backend: visual 0.5; audio 0.364 / 0.769), a short
   explanation and advice.
4. The popup can be closed while it works; the result also shows on the icon (`OK`, `?`, `!`).

Right-click a video → **Analyze this video with AI-Detect** does the same.

## How the video is obtained

| Video on the page | What the extension sends |
|---|---|
| A direct video file (http/https, ≤ 10 MB) | the exact file |
| Streaming (YouTube, X, …), `blob:` URLs, or files > 10 MB | a 10-second recording of the playing video (picture + sound, WebM) **from where the user is watching**, made inside the page |
| DRM-protected (e.g. Netflix) | not possible: a clear message is shown |

For the demo, serve the demo files over HTTP (`scripts/start_demo.ps1`) so the exact files are analyzed.

## Files

| File | Purpose |
|---|---|
| `manifest.json` | Manifest V3, permissions: storage, contextMenus, scripting, activeTab, all sites (to read the video on the page) |
| `popup.html/.css/.js` | the popup (340 px, no scrolling, nothing opens in a new tab) |
| `background.js` | finds the video, downloads or records it, sends it, sets the icon badge |
| `api.js` | backend client, same contract and messages as `frontend/api_client.py` |

## Privacy

The extension keeps no video. Only the last result (verdict and scores) is kept in the
browser session. The backend deletes the uploaded media right after analysis (NFR2).
