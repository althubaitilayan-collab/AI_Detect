import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import pandas as pd
from PIL import Image, JpegImagePlugin

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.visual_model import MAX_FRAMES, detector  # noqa: E402


def cv_frames(video, size=380, n=16):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 0:
        fps = 25.0
    step = max(1, int(round(fps)))
    out, idx = [], 0
    while len(out) < n:
        if not cap.grab():
            break
        if idx % step == 0:
            ok, bgr = cap.retrieve()
            if ok and bgr is not None:
                out.append(cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA))
        idx += 1
    cap.release()
    return out


def save(frames, folder, ext, params=None):
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, f in enumerate(frames):
        ok, buf = cv2.imencode(ext, f, params or [])
        p = folder / f"{i:04d}{ext}"
        buf.tofile(str(p))
        paths.append(p)
    return paths


def ffmpeg_png(video, folder):
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(video), "-vf", "fps=1",
                    "-frames:v", "16", str(folder / "%04d.png")],
                   check=True, stdin=subprocess.DEVNULL)
    return sorted(folder.glob("*.png"))


def score(paths):
    return detector.predict_video_frames(paths, max_frames=MAX_FRAMES)["fake_probability"]


def jpeg_info(p):
    im = Image.open(p)
    q = im.quantization
    return f"sampling={JpegImagePlugin.get_sampling(im)} lum_q0={q[0][0]} chroma_q0={q[1][0] if len(q) > 1 else '-'}"


ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--raw-root", required=True)
ap.add_argument("--data-root", required=True)
ap.add_argument("--match", nargs="+", default=["wavtolip", "NeuralTextures_", "Celeb-real_"])
a = ap.parse_args()

m = pd.read_csv(a.manifest, keep_default_na=False)
m = m[(m.split == "test") & (m.n_frames.astype(int) > 0)]
root = Path(a.raw_root)
sampling_key = getattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR", None)
sampling_444 = getattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR_444", None)

print(f"opencv {cv2.__version__}")
print(f"{'file':44s} {'m1':>6s} {'cv_jpg95':>9s} {'cv_jpg444':>9s} {'cv_png':>7s} {'ffmpeg_png':>10s}")
seen, info_done = set(), False
for r in m.itertuples():
    rel = r.path.replace("\\", "/")
    if rel.startswith("raw/"):
        rel = rel[4:]
    video = root / rel
    if not video.exists():
        video = root / f"{r.category}_{Path(rel).name}"
    if not video.exists() or video.name in seen or not any(k in video.name for k in a.match):
        continue
    seen.add(video.name)
    label_dir = "real" if int(r.video_label) == 0 else "fake"
    m1 = sorted((Path(a.data_root) / "frames" / "test" / label_dir / r.video_id).glob("*.jpg"))
    if not m1:
        continue
    frames = cv_frames(video)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        p_jpg = save(frames, t / "jpg", ".jpg", [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not info_done:
            print("  Member 1 frame :", jpeg_info(m1[0]))
            print("  backend frame  :", jpeg_info(p_jpg[0]))
            info_done = True
        s_m1 = score(m1)
        s_jpg = score(p_jpg)
        s_444 = "n/a"
        if sampling_key is not None and sampling_444 is not None:
            p444 = save(frames, t / "j444", ".jpg", [cv2.IMWRITE_JPEG_QUALITY, 95, sampling_key, sampling_444])
            s_444 = f"{score(p444):.3f}"
        s_png = score(save(frames, t / "png", ".png"))
        try:
            s_ff = f"{score(ffmpeg_png(video, t / 'ff')):.3f}"
        except Exception:
            s_ff = "err"
    print(f"{video.name[:44]:44s} {s_m1:6.3f} {s_jpg:9.3f} {s_444:>9s} {s_png:7.3f} {s_ff:>10s}")
