// AI-Detect popup (Member 5): analyze the video on the current page with one click.
const $ = (id) => document.getElementById(id);
const CLS = { "Likely Authentic": "authentic", "Suspicious": "suspicious", "Likely Fake": "fake" };
const ICON = { "Likely Authentic": "✓", "Suspicious": "?", "Likely Fake": "!" };
const CIRC = 2 * Math.PI * 42;
const STORE = chrome.storage.session || chrome.storage.local;
const SECTIONS = ["finding", "none", "found", "working", "error", "result"];
let tabId = null;
let ticker = null;

function show(name) { for (const s of SECTIONS) $(s).hidden = s !== name; }

function fmtDuration(s) {
  if (!s) return "";
  const m = Math.floor(s / 60), r = Math.round(s % 60);
  return m ? `${m}:${String(r).padStart(2, "0")}` : `${r}s`;
}

// ------------------------------------------------------------- target tab
async function getTabId() {
  const q = new URLSearchParams(location.search).get("tab");     // used when opened as a window
  if (q) return Number(q);
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab ? tab.id : null;
}

// ------------------------------------------------------------- scan the page
async function scan() {
  show("finding");
  const { videos, best } = await chrome.runtime.sendMessage({ type: "scan", tabId });
  if (videos === null) {
    $("noneHint").textContent = "AI-Detect can't read this page (browser or store pages). Open the video in a normal web page.";
    return show("none");
  }
  if (!best) {
    $("noneHint").textContent = "Open a page with a video, then click the AI-Detect icon again.";
    return show("none");
  }
  $("vcTitle").textContent = best.title || "Untitled page";
  const bits = [];
  if (best.width) bits.push(`${best.width}×${best.height}`);
  if (best.duration) bits.push(fmtDuration(best.duration));
  bits.push(/^https?:/i.test(best.src) ? "video file" : "streaming video");
  if (best.playing) bits.push("playing");
  $("vcMeta").textContent = bits.join(" · ");
  show("found");
}

// ------------------------------------------------------------- job progress (from background.js)
const STEP_TEXT = {
  finding: ["Finding the video", "Looking at the page…"],
  downloading: ["Getting the video", "Downloading the video file…"],
  recording: ["Capturing the video", "Recording 10 s from where you are watching…"],
  analyzing: ["Analyzing", "Running EfficientNet-B4 and wav2vec 2.0…"],
};

function renderWorking(job) {
  const [title, step] = STEP_TEXT[job.stage] || STEP_TEXT.analyzing;
  $("workTitle").textContent = title;
  $("workStep").textContent = step;
  const analyzing = job.stage === "analyzing";
  $("s1").className = analyzing ? "done" : "on";
  $("s2").className = analyzing ? "done" : "";
  $("s3").className = analyzing ? "on" : "";
  clearInterval(ticker);
  $("countdown").textContent = "";
  if (job.stage === "recording" && job.recordUntil) {
    const tick = () => {
      const left = Math.max(0, Math.ceil((job.recordUntil - Date.now()) / 1000));
      $("countdown").textContent = left ? `${left}s` : "";
    };
    tick(); ticker = setInterval(tick, 250);
  }
  show("working");
}

function setGauge(id, score, kind) {
  const g = $(id), lvl = modalityLevel(score, kind);
  g.className = "gauge " + lvl.cls;
  g.querySelector(".pill").textContent = lvl.cls === "none" ? (kind === "audio" ? "No audio" : "Not analysed") : lvl.label + " risk";
  g.querySelector(".g-val").textContent = score == null ? "N/A" : Math.round(score * 100) + "%";
  const arc = g.querySelector(".arc");
  arc.style.strokeDashoffset = CIRC;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    arc.style.strokeDashoffset = score == null ? CIRC : CIRC * (1 - score);
  }));
}

function renderResult(res, job) {
  clearInterval(ticker);
  if (!res.ok) { $("errorText").textContent = res.message; return show("error"); }
  const r = res.result;
  $("verdict").className = "verdict " + CLS[r.verdict];
  $("vIcon").textContent = ICON[r.verdict];
  $("vText").textContent = r.verdict;
  setGauge("gVisual", r.visual_score, "visual");
  setGauge("gAudio", r.audio_score, "audio");
  $("why").textContent = explain(r);
  const parts = [r.cached ? "⚡ Instant (seen before)" : "New analysis"];
  if (typeof res.elapsed === "number") parts.push(res.elapsed.toFixed(1) + " s");
  if (job && job.method === "recording") parts.push(`${job.recorded || ""} s captured`);
  if (r.audio_score == null) parts.push("face only (no audio)");
  if (r.visual_score == null) parts.push("voice only");
  $("meta").textContent = parts.join(" · ");
  $("source").textContent = job && job.title ? job.title : "";
  show("result");
}

const STALE_MS = 150 * 1000;   // longer than the 120 s API timeout + 10 s capture
async function renderFromJob() {
  const { job } = await STORE.get("job");
  if (!job || job.tabId !== tabId) return false;
  if (job.stage !== "done" && Date.now() - (job.updated || job.started || 0) > STALE_MS) {
    await chrome.runtime.sendMessage({ type: "reset" });   // interrupted job: start fresh
    return false;
  }
  if (job.stage === "done") renderResult(job.res, job);
  else renderWorking(job);
  return true;
}

chrome.storage.onChanged.addListener((changes, area) => {
  if (changes.job && changes.job.newValue && changes.job.newValue.tabId === tabId) {
    const job = changes.job.newValue;
    if (job.stage === "done") renderResult(job.res, job);
    else renderWorking(job);
  }
});

// ------------------------------------------------------------- buttons
$("analyze").addEventListener("click", () => {
  renderWorking({ stage: "finding" });
  chrome.runtime.sendMessage({ type: "analyze", tabId });
});
for (const id of ["again", "retry"]) {
  $(id).addEventListener("click", async () => {
    await chrome.runtime.sendMessage({ type: "reset" });
    scan();
  });
}
$("rescan").addEventListener("click", scan);
$("cancel").addEventListener("click", async () => {
  clearInterval(ticker);
  await chrome.runtime.sendMessage({ type: "reset" });
  scan();
});

// plain-language explanation of the two scores
function explain(r) {
  const part = (name, s, kind) => {
    if (s == null) return null;
    const p = Math.round(s * 100) + "%", lvl = modalityLevel(s, kind).cls;
    if (lvl === "high") return `the ${name} shows strong signs of manipulation (${p})`;
    if (lvl === "medium") return `the ${name} shows some unusual patterns (${p})`;
    return `the ${name} looks natural (${p})`;
  };
  const parts = [part("face", r.visual_score, "visual"), part("voice", r.audio_score, "audio")].filter(Boolean);
  let text = parts.join(", while ");
  text = text.charAt(0).toUpperCase() + text.slice(1) + ".";
  if (r.audio_score == null) text += " No usable audio was found, so only the face was checked.";
  if (r.visual_score == null) text += " The face could not be analysed, so only the voice was checked.";
  return text + " " + guidanceFor(r);
}

async function refreshStatus() {
  const up = await backendAlive();
  $("status").className = "status " + (up ? "up" : "down");
  $("status").querySelector("b").textContent = up ? "online" : "offline";
}

(async () => {
  refreshStatus();
  tabId = await getTabId();
  if (!(await renderFromJob())) scan();
})();
