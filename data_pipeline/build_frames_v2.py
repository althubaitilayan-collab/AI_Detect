"""
Member 1 (v2): rebuild the frame dataset for the visual model.

Reuses Member 1's data/manifest.csv, so the train/test split (and the identity grouping
that prevents leakage) is EXACTLY the same as v1 — only the frames change:
  * 16 frames spread evenly over the WHOLE video (beginning, middle, end)
    instead of the first 16 seconds
  * the largest face is cropped with the YuNet detector before resizing to 380x380,
    so the face fills the image (centre crop if no face is found)

    python -m data_pipeline.build_frames_v2 --manifest data/manifest.csv --raw-root raw --out data_v2

Quick trial on a few videos first (recommended on a new computer):
    python -m data_pipeline.build_frames_v2 --manifest data/manifest.csv --raw-root raw --out data_v2_trial --limit 5

Paths in the manifest that contain raw/ are resolved against --raw-root, so the dataset can
live in another folder or on another computer. Already-built videos are skipped, so the
command can be stopped and run again.

Output:
  data_v2/frames/{train,test}/{real,fake}/<video_id>/0000.jpg ... 0015.jpg
  data_v2/manifest.csv     (v1 manifest + n_frames_v2, faces_v2, error_v2)
  data_v2/stats_v2.json    (counts, face-detection rate, failures)
  data_v2/preview_v2.jpg   (grid of sample crops — open it and check by eye)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
import pandas as pd

from data_pipeline.frames import FRAME_SIZE, sample_frames, save_frames

LABEL = {0: "real", 1: "fake"}


def _resolve(path: str, raw_root: str) -> str:
    p = path.replace("\\", "/")
    if os.path.exists(p):
        return p
    for anchor in ("raw/", "/raw/"):
        if anchor in p:
            cand = os.path.join(raw_root, p.split(anchor, 1)[1])
            if os.path.exists(cand):
                return cand
    return p


def _video_dir(out: str, row: dict) -> str:
    return os.path.join(out, "frames", row["split"], LABEL[int(row["video_label"])], str(row["video_id"]))


def _work(row: dict, out: str, n: int, mode: str, face: bool) -> tuple:
    d = _video_dir(out, row)
    if os.path.isdir(d) and os.path.exists(os.path.join(d, ".done")):
        return row["video_id"], len(os.listdir(d)) - 1, -1, ""      # already built (faces unknown)
    try:
        st: dict = {}
        frames = sample_frames(row["path"], n_frames=n, mode=mode, face_crop=face, stats=st)
        if not frames:
            return row["video_id"], 0, 0, "no frames could be decoded"
        n_saved = save_frames(frames, d)
        open(os.path.join(d, ".done"), "w").close()                  # marks a complete video (safe to resume)
        return row["video_id"], n_saved, st.get("faces", 0), ""
    except Exception as e:  # keep going
        return row["video_id"], 0, 0, f"{type(e).__name__}: {e}"


def _preview(out: str, df: pd.DataFrame, per_class: int = 6, tile: int = 128) -> str | None:
    rows = []
    for split in ("train", "test"):
        for lbl in (0, 1):
            sub = df[(df.split == split) & (df.video_label.astype(int) == lbl) & (df.n_frames_v2 > 0)].head(per_class)
            tiles = []
            for r in sub.to_dict("records"):
                d = _video_dir(out, r)
                files = sorted(os.listdir(d)) if os.path.isdir(d) else []
                if files:
                    im = cv2.imread(os.path.join(d, files[len(files) // 2]))
                    tiles.append(cv2.resize(im, (tile, tile)))
            if not tiles:
                continue
            tiles += [np.zeros((tile, tile, 3), np.uint8)] * (per_class - len(tiles))
            row = np.hstack(tiles)
            cv2.putText(row, f"{split}/{LABEL[lbl]}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            rows.append(row)
    if not rows:
        return None
    path = os.path.join(out, "preview_v2.jpg")
    cv2.imwrite(path, np.vstack(rows))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/manifest.csv", help="Member 1 manifest from run_pipeline.py")
    ap.add_argument("--raw-root", default="raw", help="folder that contains the raw datasets")
    ap.add_argument("--out", default="data_v2")
    ap.add_argument("--n-frames", type=int, default=16)
    ap.add_argument("--mode", choices=["spread", "first"], default="spread")
    ap.add_argument("--no-face-crop", action="store_true", help="keep full frames (not recommended)")
    ap.add_argument("--limit", type=int, default=0, help="only N videos per split and class (quick trial)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()

    if not os.path.exists(a.manifest):
        sys.exit(f"Manifest not found: {a.manifest}\nRun Member 1's run_pipeline.py first or pass --manifest.")
    m = pd.read_csv(a.manifest, keep_default_na=False)
    need = {"path", "split", "video_label", "video_id"}
    if not need <= set(m.columns):
        sys.exit(f"Manifest is missing columns: {sorted(need - set(m.columns))}")
    if "n_frames" in m:
        m = m[pd.to_numeric(m.n_frames, errors="coerce").fillna(0) > 0]      # skip audio-only rows
    m = m.assign(path=[_resolve(p, a.raw_root) for p in m.path])
    found = m.path.map(os.path.exists)
    if (~found).sum():
        print(f"WARNING: {(~found).sum()} of {len(m)} videos not found (check --raw-root). First missing: {m.path[~found].iloc[0]}")
    m = m[found]
    if m.empty:
        sys.exit("No videos found. Check --raw-root (the folder that contains FaceForensics++, Celeb-DF, FakeAVCeleb).")
    if a.limit:
        m = m.groupby(["split", "video_label"], group_keys=False).head(a.limit)
    face = not a.no_face_crop
    print(f"{len(m)} videos -> {a.out}  (mode={a.mode}, face_crop={face}, n={a.n_frames}, workers={a.workers})")

    t0, res = time.time(), []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_work, r, a.out, a.n_frames, a.mode, face) for r in m.to_dict("records")]
        for k, f in enumerate(as_completed(futs), 1):
            res.append(f.result())
            if k % 50 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)}  ({time.time() - t0:.0f}s)")
    r = pd.DataFrame(res, columns=["video_id", "n_frames_v2", "faces_v2", "error_v2"])
    out = m.drop(columns=[c for c in r.columns if c != "video_id" and c in m.columns]).merge(r, on="video_id", how="left")
    os.makedirs(a.out, exist_ok=True)
    out.to_csv(os.path.join(a.out, "manifest.csv"), index=False)
    failed = out[out.n_frames_v2.fillna(0) == 0]
    if len(failed):
        failed[["video_id", "path", "error_v2"]].to_csv(os.path.join(a.out, "failed_videos_v2.csv"), index=False)

    new = out[out.faces_v2 >= 0]
    face_rate = float(new.faces_v2.sum() / max(1, new.n_frames_v2.sum())) if face and len(new) else None
    stats = {
        "videos": int(len(out)), "failed": int(len(failed)), "frames": int(out.n_frames_v2.sum()),
        "frames_per_video": a.n_frames, "mode": a.mode, "face_crop": face, "size": FRAME_SIZE,
        "face_detected_rate": face_rate, "seconds": round(time.time() - t0, 1),
        "split": {s: {LABEL[l]: int(((out.split == s) & (out.video_label.astype(int) == l)).sum()) for l in (0, 1)}
                  for s in ("train", "test")},
    }
    json.dump(stats, open(os.path.join(a.out, "stats_v2.json"), "w"), indent=2)
    prev = _preview(a.out, out)

    print(f"done in {stats['seconds']:.0f}s · frames: {stats['frames']} · failed: {stats['failed']}")
    if face_rate is not None:
        print(f"  face found in {face_rate:.0%} of frames (the rest use a centre crop)")
    for s, d in stats["split"].items():
        print(f"  {s}: real {d['real']} / fake {d['fake']}")
    if prev:
        print("  preview:", prev, "<- open it and check the crops by eye")
    sys.exit(1 if len(failed) == len(out) else 0)


if __name__ == "__main__":
    main()
