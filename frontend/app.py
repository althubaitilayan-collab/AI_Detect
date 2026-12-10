"""
AI-Detect: Streamlit frontend (Member 5).

    cd frontend
    streamlit run app.py

The backend must be running first (see backend/README_MEMBER5): http://localhost:8000
Change the address in the sidebar, or set the AI_DETECT_API environment variable.
"""
import os

import pandas as pd
import streamlit as st

from api_client import MAX_BYTES, VERDICT_STYLE, analyze, backend_alive, format_score, modality_level

DEFAULT_API = os.environ.get("AI_DETECT_API", "http://localhost:8000")

st.set_page_config(page_title="AI-Detect", page_icon="🛡️", layout="centered")

if "history" not in st.session_state:
    st.session_state.history = []

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    api_url = st.text_input("Backend address", DEFAULT_API)
    if st.button("Check connection", use_container_width=True):
        if backend_alive(api_url):
            st.success("Backend is running.")
        else:
            st.error("Cannot reach the backend. Is it running?")
    st.divider()
    st.caption("How the verdict is decided")
    st.markdown(
        "- A score **≥ 70%** in either model → **Likely Fake**\n"
        "- A score **≥ 50%** → **Suspicious**\n"
        "- Otherwise → **Likely Authentic**"
    )
    st.caption("Visual model: EfficientNet-B4 · Audio model: wav2vec 2.0")

# --------------------------------------------------------------------------- header
st.title("🛡️ AI-Detect")
st.write("Upload a short video to check whether its **face** or **voice** has been manipulated.")

uploaded = st.file_uploader("Choose a video (MP4, max 10 MB)",
                            type=["mp4", "mov", "avi", "mkv", "webm"])

if uploaded is not None:
    data = uploaded.getvalue()
    size_mb = len(data) / (1024 * 1024)
    st.caption(f"{uploaded.name} · {size_mb:.2f} MB")

    if len(data) > MAX_BYTES:
        st.error("Please upload a video smaller than 10 MB.")
    else:
        _, mid, _ = st.columns([1, 2, 1])       # small preview so the result stays on screen
        mid.video(data)
        if st.button("Analyze video", type="primary", use_container_width=True):
            with st.spinner("Analyzing frames and audio… this usually takes 3–6 seconds."):
                res = analyze(api_url, uploaded.name, data, uploaded.type)

            if not res["ok"]:
                st.error(res["message"])
            else:
                r = res["result"]
                bg, fg, icon = VERDICT_STYLE[r["verdict"]]
                st.markdown(
                    f"""<div style="background:{bg};color:{fg};padding:22px;border-radius:14px;
                    text-align:center;font-size:1.7rem;font-weight:700;margin:8px 0 16px">
                    {icon} {r['verdict']}</div>""",
                    unsafe_allow_html=True,
                )
                c1, c2 = st.columns(2)
                lvl_color = {"High": "red", "Medium": "orange", "Low": "green"}
                for col, name, sc, kind in ((c1, "Visual (face)", r["visual_score"], "visual"),
                                            (c2, "Audio (voice)", r["audio_score"], "audio")):
                    lvl = modality_level(sc, kind)
                    col.metric(f"{name} fake score", format_score(sc, kind))
                    col.markdown(f":{lvl_color.get(lvl, 'gray')}-background[{lvl}]")
                if r["audio_score"] is None:
                    st.info("This video has no usable audio, so the verdict is based on the visual model only.")
                if r["visual_score"] is None:
                    st.info("The face could not be analysed, so the verdict is based on the audio model only.")
                speed = "⚡ cached result" if r["cached"] else "new analysis"
                st.caption(f"{speed} · {res['elapsed']:.2f} s")

                st.session_state.history.insert(0, {
                    "Video": uploaded.name,
                    "Verdict": r["verdict"],
                    "Visual": format_score(r["visual_score"], "visual"),
                    "Audio": format_score(r["audio_score"], "audio"),
                    "Cached": "yes" if r["cached"] else "no",
                    "Time (s)": res["elapsed"],
                })

# --------------------------------------------------------------------------- history
if st.session_state.history:
    st.divider()
    st.subheader("Results this session")
    st.dataframe(pd.DataFrame(st.session_state.history), hide_index=True, use_container_width=True)
    if st.button("Clear results"):
        st.session_state.history = []
        st.rerun()

st.divider()
st.caption("Privacy: uploaded videos are deleted from the server right after analysis. "
           "Results are an aid, not proof.")
