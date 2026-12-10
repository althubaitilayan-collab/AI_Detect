// AI-Detect: shared API client for the popup and the background worker (Member 5).
// Same contract and messages as frontend/api_client.py (Member 4 handover guide).

const DEFAULT_API = "http://localhost:8000";
const MAX_BYTES = 10 * 1024 * 1024;
const TIMEOUT_MS = 120000;

const MSG = {
  too_big: "Please upload a video smaller than 10 MB.",
  invalid: "Invalid video. Please upload a valid video file.",
  server: "Something went wrong. Please try again.",
  offline: "Cannot reach the backend. Is it running?",
  timeout: "The analysis took too long. Please try again.",
  bad_reply: "The backend sent an unexpected response.",
  empty: "The selected file is empty.",
  fetch_video: "Could not download this video from the page. Save it and upload it from the popup instead.",
  models: "The AI models could not analyse this video. Please try another video.",
};

// Same thresholds as determine_verdict() in backend/app/main.py (Member 4):
//   visual (Member 2, v2 face-crop model): one threshold, 0.5
//   audio  (Member 3, v4 robust model):    0.364 (suspicious) and 0.769 (fake)
const THRESHOLDS = {
  visual: { mid: 0.5, high: 0.5 },
  audio: { mid: 0.364, high: 0.769 },
};

const VERDICTS = ["Likely Authentic", "Suspicious", "Likely Fake"];

async function getApiUrl() {
  try {
    const { apiUrl } = await chrome.storage.sync.get("apiUrl");
    return (apiUrl || DEFAULT_API).replace(/\/+$/, "");
  } catch (_) {
    return DEFAULT_API;
  }
}

// Upload a Blob/File to POST /analyze. Never throws: always returns {ok, ...}.
async function analyzeBlob(blob, filename) {
  if (!blob || blob.size === 0) return { ok: false, message: MSG.empty };
  if (blob.size > MAX_BYTES) return { ok: false, status: 413, message: MSG.too_big };

  const api = await getApiUrl();
  const form = new FormData();
  form.append("file", blob, filename || "video.mp4");
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), TIMEOUT_MS);
  const t0 = performance.now();
  let r;
  try {
    r = await fetch(api + "/analyze", { method: "POST", body: form, signal: ctrl.signal });
  } catch (e) {
    clearTimeout(timer);
    return { ok: false, message: e.name === "AbortError" ? MSG.timeout : MSG.offline };
  }
  clearTimeout(timer);
  const elapsed = (performance.now() - t0) / 1000;

  if (r.status === 200) {
    let res;
    try { res = await r.json(); } catch (_) { return { ok: false, status: 200, message: MSG.bad_reply }; }
    if (!VERDICTS.includes(res.verdict) || !("visual_score" in res)) {
      return { ok: false, status: 200, message: MSG.bad_reply };
    }
    if (!("audio_score" in res)) res.audio_score = null;
    return { ok: true, status: 200, result: res, elapsed };
  }
  if (r.status === 413) return { ok: false, status: 413, message: MSG.too_big };
  if ([400, 415, 422].includes(r.status)) return { ok: false, status: r.status, message: MSG.invalid };
  if (r.status === 503) return { ok: false, status: 503, message: MSG.models };
  return { ok: false, status: r.status, message: MSG.server };
}

async function backendAlive() {
  const api = await getApiUrl();
  for (const path of ["/docs", "/openapi.json"]) {     // FastAPI pages, always available
    try {
      const r = await fetch(api + path, { method: "GET" });
      if (r.ok) return true;
    } catch (_) {}
  }
  return false;
}

// FR6: independent level per modality, using the same thresholds as the verdict.
function modalityLevel(score, kind = "visual") {
  if (score === null || score === undefined)
    return { label: kind === "audio" ? "No audio analysed" : "Not analysed", cls: "none" };
  const t = THRESHOLDS[kind] || THRESHOLDS.visual;
  if (score >= t.high) return { label: "High", cls: "high" };
  if (score >= t.mid) return { label: "Medium", cls: "medium" };
  return { label: "Low", cls: "low" };
}

function formatScore(score) {
  return score === null || score === undefined ? "—" : (score * 100).toFixed(1) + "%";
}

// What the user should do with each verdict (report §3.3.2, interpretation of 'Suspicious').
function guidanceFor(r) {
  if (r.verdict === "Likely Fake")
    return "Strong signs of manipulation were found. Do not trust or share this video without checking the original source.";
  if (r.verdict === "Suspicious")
    return "This video can't be verified with certainty: some unusual patterns were found. Be careful before sharing it.";
  return "No strong signs of manipulation were found. Still check the source if the content is important.";
}
