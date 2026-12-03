"""
Member 1 (v2): MORE and MORE VARIED training videos, added to data_v2/ without touching the
v1 test split (so v1 vs v2 stays a fair comparison).

Run build_frames_v2 first (it creates data_v2/manifest.csv). Then any of:

1) raw     — more videos from the datasets you already have (FaceForensics++, Celeb-DF, FakeAVCeleb).
             Only identities that are NOT in the test split; balanced real/fake; spread over
             datasets and manipulation types.
    python -m data_pipeline.add_videos raw --raw-root raw --data data_v2

2) folders — a NEW dataset with real/ and fake/ folders (videos, or folders of frames such as
             WildDeepfake). A part of its groups is held out as "wild_test" (real-world test set
             that is never trained on).
    python -m data_pipeline.add_videos folders --name wilddeepfake --real D:/wdf/real --fake D:/wdf/fake --data data_v2

3) dfdc    — Meta's Deepfake Detection Challenge parts (folders with metadata.json).
    python -m data_pipeline.add_videos dfdc --src D:/dfdc --data data_v2

4) social  — "social-media" copies of every TRAINING video: re-encoded at lower resolution and
             bitrate like YouTube / X (Twitter) / WhatsApp, then sampled again. Same identity
             group, training split only.
    python -m data_pipeline.add_videos social --data data_v2

AI-generated (Sora / Runway / Pika ...) videos for the third model go to their OWN folder,
without face crop (most of them have no face):
    python -m data_pipeline.add_videos folders --name genvidbench --kind aigen --real ... --fake ... --data data_aigen --no-face-crop --n-frames 8

All modes are resumable and write into <data>/frames/<split>/<real|fake>/<video_id>/ and
append to <data>/manifest.csv (column `source` says where each row came from).
Check afterwards:  python -m data_pipeline.verify_member1_v2 --data-v2 data_v2
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
import pandas as pd

from data_pipeline.frames import detect_largest_face, evenly_spaced, sample_frames, save_frames, square_crop

LABEL = {0: "real", 1: "fake"}
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
# (name, max height, x264 CRF, fps) — typical re-encodes of social platforms
SOCIAL_PROFILES = [
    ("yt480", 480, 28, 30),      # YouTube 480p
    ("x720", 720, 31, 30),       # X / Twitter
    ("wa360", 360, 35, 25),      # WhatsApp forward
    ("tt540", 540, 30, 30),      # TikTok / Reels
]


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s).strip("_")


def _seed(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


# ------------------------------------------------------------------ frame extraction
def _frames_from_images(folder: str, n: int, face: bool, size: int, st: dict):
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXT))
    out, faces = [], 0
    for f in evenly_spaced(files, n):
        bgr = cv2.imread(os.path.join(folder, f))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if face:
            box = detect_largest_face(rgb)
            faces += box is not None
            rgb = square_crop(rgb, box)
        out.append(cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA))
    st.update(frames=len(out), faces=faces)
    return out


def _social_copy(src: str, video_id: str) -> tuple[str, str]:
    from data_pipeline.preprocessing import get_ffmpeg
    name, h, crf, fps = SOCIAL_PROFILES[_seed(video_id) % len(SOCIAL_PROFILES)]
    fd, tmp = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    cmd = [get_ffmpeg(), "-y", "-v", "error", "-i", src, "-an",
           "-vf", f"scale=-2:'min({h},ih)':flags=bilinear,fps={fps}",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", tmp]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or os.path.getsize(tmp) < 1000:
        os.remove(tmp)
        raise RuntimeError("ffmpeg re-encode failed: " + r.stderr[-200:])
    return tmp, name


def _work(row: dict, out: str, n: int, face: bool, size: int) -> dict:
    d = os.path.join(out, "frames", row["split"], LABEL[int(row["video_label"])], row["video_id"])
    res = {"video_id": row["video_id"], "n_frames_v2": 0, "faces_v2": 0, "error_v2": ""}
    if os.path.exists(os.path.join(d, ".done")):
        res.update(n_frames_v2=len(glob.glob(os.path.join(d, "*.jpg"))), faces_v2=-1)
        return res
    tmp = None
    try:
        st: dict = {}
        src = row["path"]
        if row.get("source") == "social_copy":
            tmp, prof = _social_copy(row["orig_path"], row["video_id"])
            res["profile"] = prof
            src = tmp
        if os.path.isdir(src):
            frames = _frames_from_images(src, n, face, size, st)
        else:
            frames = sample_frames(src, n_frames=n, mode="spread", face_crop=face, size=size, stats=st)
        if not frames:
            res["error_v2"] = "no frames could be decoded"
            return res
        res["n_frames_v2"] = save_frames(frames, d)
        res["faces_v2"] = st.get("faces", 0)
        open(os.path.join(d, ".done"), "w").close()
    except Exception as e:  # keep going
        res["error_v2"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)
    return res


def _run(rows: pd.DataFrame, a) -> pd.DataFrame:
    face = not a.no_face_crop
    t0, res = time.time(), []
    print(f"processing {len(rows)} videos -> {a.data} (face_crop={face}, n={a.n_frames}, workers={a.workers})")
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_work, r, a.data, a.n_frames, face, a.size) for r in rows.to_dict("records")]
        for k, f in enumerate(as_completed(futs), 1):
            res.append(f.result())
            if k % 50 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)}  ({time.time() - t0:.0f}s)")
    r = pd.DataFrame(res)
    return rows.drop(columns=[c for c in r.columns if c != "video_id" and c in rows.columns]).merge(r, on="video_id", how="left")


# ------------------------------------------------------------------ manifest helpers
def _load(data: str, required: bool = True) -> pd.DataFrame:
    p = os.path.join(data, "manifest.csv")
    if not os.path.exists(p):
        if required:
            sys.exit(f"{p} not found — run data_pipeline.build_frames_v2 first.")
        return pd.DataFrame()
    m = pd.read_csv(p, keep_default_na=False)
    if "source" not in m:
        m["source"] = "v1"
    m.loc[m.source == "", "source"] = "v1"
    return m


def _save(data: str, m: pd.DataFrame, new: pd.DataFrame, a) -> None:
    out = pd.concat([m, new], ignore_index=True)
    out = out.drop_duplicates("video_id", keep="last")
    os.makedirs(data, exist_ok=True)
    tmp = os.path.join(data, "manifest.csv.tmp")
    out.to_csv(tmp, index=False)
    os.replace(tmp, os.path.join(data, "manifest.csv"))
    ok = new[pd.to_numeric(new.n_frames_v2, errors="coerce").fillna(0) > 0]
    failed = len(new) - len(ok)
    if failed:
        new[new.n_frames_v2.fillna(0).astype(int) == 0][["video_id", "path", "error_v2"]].to_csv(
            os.path.join(data, f"failed_{a.mode}.csv"), index=False)
    done = new[new.faces_v2.astype(float) >= 0]
    rate = float(done.faces_v2.sum() / max(1, done.n_frames_v2.sum())) if len(done) and not a.no_face_crop else None
    summary = {"mode": a.mode, "added": int(len(ok)), "failed": int(failed), "face_detected_rate": rate,
               "by_split": {s: {LABEL[l]: int(((ok.split == s) & (ok.video_label.astype(int) == l)).sum()) for l in (0, 1)}
                            for s in sorted(ok.split.unique())}}
    log = os.path.join(data, "added_videos_log.json")
    hist = json.load(open(log)) if os.path.exists(log) else []
    hist.append({**summary, "args": {k: v for k, v in vars(a).items() if k != "func"}, "time": time.strftime("%Y-%m-%d %H:%M")})
    json.dump(hist, open(log, "w"), indent=2)
    print(f"added {summary['added']} videos · failed {failed}" + (f" · face found in {rate:.0%} of frames" if rate is not None else ""))
    for s, d in summary["by_split"].items():
        print(f"  {s}: real {d['real']} / fake {d['fake']}")
    tot = out[pd.to_numeric(out.n_frames_v2, errors="coerce").fillna(0) > 0]
    print("dataset now:", {s: int((tot.split == s).sum()) for s in sorted(tot.split.unique())}, "videos")


def _balanced(df: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """Same number of real and fake, spread over datasets and manipulation types."""
    counts = df.video_label.value_counts()
    if len(counts) < 2:
        return df.iloc[0:0]
    n = int(min(counts.min(), per_class)) if per_class else int(counts.min())
    parts = []
    for _, g in df.groupby("video_label"):
        g = g.sample(frac=1.0, random_state=seed).copy()
        g["_r"] = g.groupby(["dataset", "category"]).cumcount()
        parts.append(g.sort_values(["_r", "dataset", "category"]).head(n).drop(columns="_r"))
    return pd.concat(parts, ignore_index=True)


def _holdout(groups: pd.Series, frac: float, seed: int, labels: pd.Series | None = None) -> pd.Series:
    """True for rows whose group is held out (wild_test). Whole groups only; stratified by
    group type (only-real / only-fake / mixed) so the held-out set gets both classes."""
    if frac <= 0:
        return pd.Series(False, index=groups.index)
    kinds = (labels.groupby(groups).agg(lambda x: tuple(sorted(set(x)))) if labels is not None
             else pd.Series("all", index=sorted(groups.unique())))
    rng, held = np.random.RandomState(seed), set()
    for _, gs in kinds.groupby(kinds):
        gs = sorted(gs.index)
        k = max(1, int(round(frac * len(gs)))) if len(gs) > 1 else 0
        held |= set(rng.choice(gs, size=k, replace=False)) if k else set()
    return groups.isin(held)


# ------------------------------------------------------------------ modes
def mode_raw(a):
    from data_pipeline.manifest import scan_raw_dir
    m = _load(a.data)
    pool = scan_raw_dir(a.raw_root)
    if pool.empty:
        sys.exit(f"No videos under {a.raw_root}")
    test_groups = set(m[m.split.isin(["test", "wild_test"])].group)
    if a.v1_manifest and os.path.exists(a.v1_manifest):                    # also audio-only test rows of v1
        v1 = pd.read_csv(a.v1_manifest, keep_default_na=False)
        test_groups |= set(v1[v1.split == "test"].group)
        used = set(v1.video_id)
    else:
        used = set()
    pool = pool[~pool.video_id.isin(set(m.video_id) | used)]               # not used yet
    before = len(pool)
    pool = pool[~pool.group.isin(test_groups)]                             # no test identity -> no leakage
    print(f"unused videos: {before} · after removing test identities: {len(pool)} "
          f"(real {(pool.video_label == 0).sum()} / fake {(pool.video_label == 1).sum()})")
    new = _balanced(pool, a.per_class, a.seed)
    if new.empty:
        sys.exit("Nothing to add (no unused real videos left?).")
    new = new.assign(split="train", source="extra_raw", use_frames=True)
    _save(a.data, m, _run(new, a), a)


def _collect(root: str, label: int, dataset: str, kind: str) -> list:
    rows = []
    root = os.path.normpath(root)
    for dirpath, dirs, files in os.walk(root):
        dirs.sort()
        rel = os.path.relpath(dirpath, root)
        top = rel.split(os.sep)[0] if rel != "." else ""
        vids = [f for f in sorted(files) if f.lower().endswith(VIDEO_EXT)]
        imgs = [f for f in files if f.lower().endswith(IMAGE_EXT)]
        for f in vids:
            p = os.path.join(dirpath, f)
            rows.append(dict(path=p, rel=os.path.relpath(p, root), top=top or os.path.splitext(f)[0]))
        if imgs and len(imgs) >= 4 and not vids:                         # a folder of frames = one "video"
            rows.append(dict(path=dirpath, rel=rel, top=top or rel))
            dirs[:] = []
    out = []
    for r in rows:
        cat = r["top"] if (kind == "aigen" and label == 1) else LABEL[label]
        out.append(dict(path=r["path"], dataset=dataset, category=cat, video_label=label,
                        audio_label=-1, group=f"{dataset}:{_safe(r['top'])}",
                        video_id=_safe(f"{dataset}_{LABEL[label]}_{os.path.splitext(r['rel'])[0]}")))
    return out


def mode_folders(a):
    m = _load(a.data, required=False)
    rows = []
    for d in a.real:
        rows += _collect(d, 0, a.name, a.kind)
    for d in a.fake:
        rows += _collect(d, 1, a.name, a.kind)
    df = pd.DataFrame(rows)
    if df.empty or df.video_label.nunique() < 2:
        sys.exit("Need both --real and --fake folders with videos (or folders of frames).")
    if a.group_by_file:
        df["group"] = df.video_id
    if a.kind == "aigen":
        # real clips: each its own group; fake clips: grouped by GENERATOR, so wild_test holds out
        # whole generators -> measures detection of a generator never seen in training
        df.loc[df.video_label == 0, "group"] = df.loc[df.video_label == 0, "video_id"]
    if a.per_class:
        df = _balanced(df, a.per_class, a.seed)
    if a.kind == "aigen":
        held = pd.concat([_holdout(df.group[df.video_label == l], a.holdout, a.seed) for l in (0, 1)]).reindex(df.index)
    else:
        held = _holdout(df.group, a.holdout, a.seed, df.video_label)
    df["split"] = np.where(held, "wild_test", "train")
    df = df.assign(source=f"{a.kind}:{a.name}", use_frames=True)
    if len(m):
        df = df[~df.video_id.isin(set(m.video_id))]
    print(f"{a.name}: {len(df)} videos ({(df.video_label == 0).sum()} real / {(df.video_label == 1).sum()} fake), "
          f"groups {df.group.nunique()}, held out as wild_test: {(df.split == 'wild_test').sum()} videos")
    _save(a.data, m if len(m) else pd.DataFrame(columns=df.columns), _run(df, a), a)


def mode_dfdc(a):
    m = _load(a.data)
    rows = []
    for meta in sorted(glob.glob(os.path.join(a.src, "**", "metadata.json"), recursive=True)):
        part = os.path.basename(os.path.dirname(meta))
        info = json.load(open(meta))
        for fn, v in info.items():
            p = os.path.join(os.path.dirname(meta), fn)
            if not os.path.exists(p):
                continue
            lbl = 1 if str(v.get("label", "")).upper() == "FAKE" else 0
            orig = v.get("original") or fn                                  # a fake and its original share a group
            rows.append(dict(path=p, dataset="DFDC", category=LABEL[lbl], video_label=lbl, audio_label=-1,
                             group=f"DFDC:{os.path.splitext(orig)[0]}",
                             video_id=_safe(f"DFDC_{part}_{os.path.splitext(fn)[0]}")))
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit(f"No metadata.json found under {a.src}")
    df = _balanced(df, a.per_class, a.seed)
    held = _holdout(df.group, a.holdout, a.seed, df.video_label)
    df["split"] = np.where(held, "wild_test", "train")
    df = df.assign(source="dfdc", use_frames=True)
    df = df[~df.video_id.isin(set(m.video_id))]
    print(f"DFDC: {len(df)} videos (balanced), wild_test {(df.split == 'wild_test').sum()}")
    _save(a.data, m, _run(df, a), a)


def mode_social(a):
    m = _load(a.data)
    ok = pd.to_numeric(m.n_frames_v2, errors="coerce").fillna(0) > 0
    base = m[(m.split == "train") & ok & (m.source != "social_copy") & m.path.map(lambda p: os.path.isfile(str(p)))]
    if a.fraction < 1:
        base = base.sample(frac=a.fraction, random_state=a.seed)
    new = base.copy()
    new["orig_path"] = new.path
    new["video_id"] = new.video_id.astype(str) + "_sm"
    new["source"] = "social_copy"
    new = new[~new.video_id.isin(set(m.video_id))]
    if new.empty:
        sys.exit("All training videos already have a social-media copy.")
    print(f"social-media copies of {len(new)} training videos (profiles: {', '.join(p[0] for p in SOCIAL_PROFILES)})")
    _save(a.data, m, _run(new, a), a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p_raw = sub.add_parser("raw", help="more videos from raw/ (FaceForensics++, Celeb-DF, FakeAVCeleb)")
    p_raw.add_argument("--raw-root", default="raw")
    p_raw.add_argument("--v1-manifest", default="", help="Member 1 data/manifest.csv (also excludes its audio-only test identities)")
    p_f = sub.add_parser("folders", help="a new dataset: real/ and fake/ folders")
    p_f.add_argument("--name", required=True)
    p_f.add_argument("--real", nargs="+", required=True)
    p_f.add_argument("--fake", nargs="+", required=True)
    p_f.add_argument("--kind", choices=["deepfake", "aigen"], default="deepfake")
    p_f.add_argument("--group-by-file", action="store_true", help="each video is its own group (no identity info)")
    p_d = sub.add_parser("dfdc", help="Deepfake Detection Challenge parts (metadata.json)")
    p_d.add_argument("--src", required=True)
    p_s = sub.add_parser("social", help="social-media re-encoded copies of the training videos")
    p_s.add_argument("--fraction", type=float, default=1.0, help="share of training videos to copy (1.0 = all)")
    for p in (p_raw, p_f, p_d, p_s):
        p.add_argument("--data", default="data_v2")
        p.add_argument("--n-frames", type=int, default=16)
        p.add_argument("--size", type=int, default=380)
        p.add_argument("--no-face-crop", action="store_true")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    for p in (p_raw, p_f, p_d):
        p.add_argument("--per-class", type=int, default=0, help="max videos per class (0 = as many as balance allows)")
    for p in (p_f, p_d):
        p.add_argument("--holdout", type=float, default=0.2, help="share of groups kept as wild_test (never trained on)")
    a = ap.parse_args()
    {"raw": mode_raw, "folders": mode_folders, "dfdc": mode_dfdc, "social": mode_social}[a.mode](a)


if __name__ == "__main__":
    main()
