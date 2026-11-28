import argparse
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.media import _extract_frames_sync  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--raw-root", required=True)
ap.add_argument("--data-root", required=True)
a = ap.parse_args()

m = pd.read_csv(a.manifest, keep_default_na=False)
m = m[(m.split == "test") & (m.n_frames.astype(int) > 0)]

print(f"{'category':22s} {'file':34s} m1_n  bk_n  mean_px_diff  max_px_diff")
for r in m.itertuples():
    rel = r.path.replace("\\", "/")
    if rel.startswith("raw/"):
        rel = rel[4:]
    root = Path(a.raw_root)
    video = root / rel
    if not video.exists():
        video = root / f"{r.category}_{Path(rel).name}"
    if not video.exists():
        continue
    label_dir = "real" if int(r.video_label) == 0 else "fake"
    m1 = sorted((Path(a.data_root) / "frames" / "test" / label_dir / r.video_id).glob("*.jpg"))
    with tempfile.TemporaryDirectory() as tmp:
        _extract_frames_sync(str(video), tmp)
        bk = sorted(Path(tmp).glob("*.jpg"))
        k = min(len(m1), len(bk))
        if k == 0:
            print(f"{r.category:22s} {video.name[:34]:34s} {len(m1):4d} {len(bk):5d}   (no frames to compare)")
            continue
        d = [np.abs(cv2.imread(str(x)).astype(np.int16) - cv2.imread(str(y)).astype(np.int16)).mean()
             for x, y in zip(m1[:k], bk[:k])]
        print(f"{r.category:22s} {video.name[:34]:34s} {len(m1):4d} {len(bk):5d}   {np.mean(d):10.2f}   {np.max(d):10.2f}")
