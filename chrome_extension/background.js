// AI-Detect background worker (Member 5)
// Finds the video on the current page and analyzes it:
//   1. direct video file (http/https, <= 10 MB)  -> download the exact file and send it
//   2. streaming / blob: / large / protected      -> record RECORD_SECONDS of the playing video
//                                                    (picture + sound) inside the page and send that
// The job state lives in chrome.storage.session so the popup can be closed and reopened.
importScripts("api.js");
const STORE = chrome.storage.session || chrome.storage.local;   // session: Chrome 102+, local: Chrome 100+

const RECORD_SECONDS = 10;
const MENU_ID = "ai-detect-analyze";
const BADGE = { "Likely Authentic": ["OK", "#12b76a"], "Suspicious": ["?", "#f79009"], "Likely Fake": ["!", "#f04438"] };

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({ id: MENU_ID, title: "Analyze this video with AI-Detect", contexts: ["video"] });
});

// ---------------------------------------------------------------- functions injected into the page
function pageFindVideos() {
  return [...document.querySelectorAll("video")].map((v, index) => {
    const r = v.getBoundingClientRect();
    return {
      index,
      src: v.currentSrc || v.src || "",
      duration: Number.isFinite(v.duration) ? v.duration : null,
      width: v.videoWidth, height: v.videoHeight,
      area: Math.max(0, r.width) * Math.max(0, r.height),
      playing: !v.paused && !v.ended,
      ready: v.readyState >= 2,
      title: document.title,
    };
  });
}

async function pageRecordVideo(index, seconds, maxBytes) {
  const v = document.querySelectorAll("video")[index];
  if (!v) return { error: "gone" };
  if (v.readyState < 2) {
    await Promise.race([new Promise((r) => v.addEventListener("loadeddata", r, { once: true })),
                        new Promise((r) => setTimeout(r, 5000))]);
  }
  let stream;
  try { stream = v.captureStream ? v.captureStream() : v.mozCaptureStream(); }
  catch (e) { return { error: "protected" }; }

  const was = { paused: v.paused, time: v.currentTime, muted: v.muted };
  // record from where the user is watching; if too close to the end, step back
  const dur = Number.isFinite(v.duration) ? v.duration : null;
  if (v.ended || (dur && dur - v.currentTime < seconds)) {
    try { v.currentTime = dur ? Math.max(0, dur - seconds) : 0; } catch (_) {}
  }
  try { await v.play(); }
  catch (_) {                                 // autoplay blocked: play muted (sound is still captured)
    v.muted = true;
    try { await v.play(); } catch (e) { return { error: "noplay" }; }
  }
  const types = ["video/webm;codecs=vp8,opus", "video/webm;codecs=vp8", "video/webm"];
  const mimeType = types.find((t) => MediaRecorder.isTypeSupported(t));
  let rec;
  try { rec = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 2500000 }); }
  catch (e) { return { error: "protected" }; }
  const chunks = [];
  rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  const t0 = performance.now();
  rec.start(500);
  await new Promise((r) => {
    const t = setTimeout(r, seconds * 1000);
    v.addEventListener("ended", () => { clearTimeout(t); r(); }, { once: true });
  });
  const stopped = new Promise((r) => (rec.onstop = r));
  rec.stop();
  await stopped;
  const recorded = (performance.now() - t0) / 1000;
  // restore what the user had
  v.muted = was.muted;
  if (was.paused) { v.pause(); try { v.currentTime = was.time; } catch (_) {} }

  const blob = new Blob(chunks, { type: "video/webm" });
  if (blob.size === 0) return { error: "empty" };
  if (blob.size > maxBytes) return { error: "toobig" };
  const buf = new Uint8Array(await blob.arrayBuffer());
  let s = "";
  for (let i = 0; i < buf.length; i += 0x8000) s += String.fromCharCode.apply(null, buf.subarray(i, i + 0x8000));
  return { b64: btoa(s), seconds: Math.round(recorded * 10) / 10 };
}

// ---------------------------------------------------------------- helpers
async function setJob(patch) {
  const { job = {} } = await STORE.get("job");
  await STORE.set({ job: { ...job, ...patch, updated: Date.now() } });
}

async function findVideos(tabId) {
  try {
    const [r] = await chrome.scripting.executeScript({ target: { tabId }, func: pageFindVideos });
    return r.result || [];
  } catch (e) {
    return null;            // page cannot be scripted (chrome:// pages, Web Store, file:// without permission)
  }
}

function pickVideo(videos) {
  const usable = videos.filter((v) => v.src || v.ready);
  if (!usable.length) return null;
  return usable.sort((a, b) => (b.playing - a.playing) || (b.area - a.area))[0];
}

async function downloadIfSmall(url) {
  if (!/^https?:/i.test(url)) return null;
  const ctrl = new AbortController();
  try {
    const r = await fetch(url, { signal: ctrl.signal });
    if (!r.ok) return null;
    const len = Number(r.headers.get("content-length") || 0);
    const type = r.headers.get("content-type") || "";
    if (len > MAX_BYTES || /mpegurl|dash|xml|json|text/i.test(type)) { ctrl.abort(); return null; }
    const blob = await r.blob();
    return blob.size > 0 && blob.size <= MAX_BYTES ? blob : null;
  } catch (_) {
    return null;
  }
}

function b64ToBlob(b64) {
  const bin = atob(b64), out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return new Blob([out], { type: "video/webm" });
}

const RECORD_ERRORS = {
  protected: "This site protects its videos, so they can't be captured. Download the video and use “Analyze a file”.",
  noplay: "The video could not be played. Press play on the page and try again.",
  empty: "Nothing was captured. Press play on the page and try again.",
  toobig: MSG.too_big,
  gone: "The video disappeared from the page. Try again.",
};

// ---------------------------------------------------------------- the job
let keepAlive = null;
async function analyzeTab(tabId, preferredSrc) {
  // MV3 service workers can be stopped while waiting; a light API call every 20 s keeps it running
  clearInterval(keepAlive);
  keepAlive = setInterval(() => chrome.runtime.getPlatformInfo(() => {}), 20000);
  try {
    return await runJob(tabId, preferredSrc);
  } catch (e) {
    return finish(tabId, { ok: false, message: MSG.server });
  } finally {
    clearInterval(keepAlive);
  }
}

async function runJob(tabId, preferredSrc) {
  await STORE.set({ job: { stage: "finding", tabId, started: Date.now(), updated: Date.now() } });
  chrome.action.setBadgeBackgroundColor({ color: "#7c5cff" });
  chrome.action.setBadgeText({ text: "…" });

  const videos = await findVideos(tabId);
  if (videos === null) return finish(tabId, { ok: false, message: "This page can't be analyzed. Open the video in a normal web page and try again." });
  let video = preferredSrc ? videos.find((v) => v.src === preferredSrc) : null;
  video = video || pickVideo(videos);
  if (!video) return finish(tabId, { ok: false, message: "No video found on this page." });
  await setJob({ title: video.title, src: video.src, videoIndex: video.index });

  // 1) exact file
  await setJob({ stage: "downloading" });
  const file = await downloadIfSmall(video.src);
  let res;
  if (file) {
    await setJob({ stage: "analyzing", method: "file" });
    const name = decodeURIComponent(new URL(video.src).pathname.split("/").pop() || "video.mp4").slice(0, 80);
    res = await analyzeBlob(file, name);
  } else {
    // 2) record the playing video
    await setJob({ stage: "recording", method: "recording", seconds: RECORD_SECONDS,
                   recordUntil: Date.now() + RECORD_SECONDS * 1000 });
    let out;
    try {
      const [r] = await chrome.scripting.executeScript({
        target: { tabId }, func: pageRecordVideo, args: [video.index, RECORD_SECONDS, MAX_BYTES],
      });
      out = r.result;
    } catch (e) {
      out = { error: "protected" };
    }
    if (!out || out.error) return finish(tabId, { ok: false, message: RECORD_ERRORS[out && out.error] || MSG.server });
    await setJob({ stage: "analyzing", recorded: out.seconds });
    res = await analyzeBlob(b64ToBlob(out.b64), "capture.webm");
  }
  return finish(tabId, res);
}

async function finish(tabId, res) {
  await setJob({ stage: "done", res });
  const [text, color] = res.ok ? BADGE[res.result.verdict] : ["ERR", "#6b7394"];
  chrome.action.setBadgeBackgroundColor({ color });
  chrome.action.setBadgeText({ text });
  return res;
}

// ---------------------------------------------------------------- messages from the popup
chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
  if (msg.type === "scan") {
    findVideos(msg.tabId).then((videos) => reply({ videos, best: videos ? pickVideo(videos) : null }));
    return true;
  }
  if (msg.type === "analyze") {
    analyzeTab(msg.tabId);          // runs on even if the popup is closed
    reply({ started: true });
  }
  if (msg.type === "reset") {
    STORE.remove("job");
    chrome.action.setBadgeText({ text: "" });
    reply({});
  }
});

// right-click on a video
chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (info.menuItemId !== MENU_ID || !tab) return;
  analyzeTab(tab.id, info.srcUrl);
  try { await chrome.action.openPopup(); } catch (_) {}   // if not allowed, the badge on the icon shows the result
});
