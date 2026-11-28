"""
Step 1 - Build a manifest (CSV) of all raw videos with their labels.

Expected raw layout (put each dataset in its own folder under raw/):

    raw/
      FaceForensics/            # any visual-only dataset: real/ + fake/ sub-folders
        real/*.mp4
        fake/*.mp4
      CelebDF/
        real/*.mp4
        fake/*.mp4
      FakeAVCeleb/              # keep the OFFICIAL FakeAVCeleb folder structure as-is
        RealVideo-RealAudio/...
        FakeVideo-RealAudio/...
        RealVideo-FakeAudio/...
        FakeVideo-FakeAudio/...

Labels (0 = real, 1 = fake) are stored separately for each modality:

* video_label : is the FACE / visual stream fake?   -> used by Member 2
* audio_label : is the VOICE / audio stream fake?   -> used by Member 3
                -1 = unknown (excluded from audio training)

Why separate labels? In FakeAVCeleb a "FakeVideo-RealAudio" clip has a fake face
but a REAL voice. Training the audio model on the video label would teach it the
wrong thing. In face-swap datasets (FaceForensics++, Celeb-DF) the audio of fake
videos is just the original audio, so it is marked unknown (-1).
"""
from __future__ import annotations

import os
import re
from typing import List

import pandas as pd

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
FAKEAVCELEB_CATEGORIES = {
    "RealVideo-RealAudio": (0, 0),
    "FakeVideo-RealAudio": (1, 0),
    "RealVideo-FakeAudio": (0, 1),
    "FakeVideo-FakeAudio": (1, 1),
}


def _iter_videos(folder: str):
    for root, _, files in os.walk(folder):
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() in VIDEO_EXTS:
                yield os.path.join(root, f)


def infer_group(path: str, dataset: str) -> str:
    """
    Identity/source id of a video, used so the SAME person never appears in both
    train and test (prevents data leakage and inflated test scores).
    """
    name = os.path.splitext(os.path.basename(path))[0]
    # FakeAVCeleb: .../<race>/<gender>/id00076/xxx.mp4
    m = re.search(r"(id\d{3,})", path.replace("\\", "/"))
    if "fakeav" in dataset.lower() and m:
        return f"{dataset}:{m.group(1)}"
    # Celeb-DF: id0_0000.mp4 (real) / id0_id16_0000.mp4 (fake) -> id0
    m = re.match(r"(id\d+)_", name)
    if m:
        return f"{dataset}:{m.group(1)}"
    # FaceForensics++: 000.mp4 (real) / 000_003.mp4 (fake) / 01__walking.mp4 (DFD) -> 000 / 01
    m = re.match(r"(\d+)(?:_|$)", name)
    if m:
        return f"{dataset}:{m.group(1)}"
    return f"{dataset}:{name}"


REAL_DIRS = {"real", "original_sequences", "celeb-real", "youtube-real"}
FAKE_DIRS = {"fake", "manipulated_sequences", "celeb-synthesis"}
SKIP_DIRS = {"masks", "models"}


def label_from_path(rel_path: str):
    """
    Decide (category, video_label, audio_label) from the folder names in the path, so the
    datasets can be used exactly as downloaded:

      FakeAVCeleb     : .../RealVideo-FakeAudio/...                -> folder name gives both labels
      FaceForensics++ : original_sequences/... | manipulated_sequences/<Method>/...
      Celeb-DF        : Celeb-real/ | YouTube-real/ | Celeb-synthesis/
      any dataset     : real/ | fake/
    Returns None for files to skip (e.g. FaceForensics++ masks).
    """
    parts = rel_path.replace("\\", "/").split("/")[:-1]
    low = [x.lower() for x in parts]
    if SKIP_DIRS & set(low):
        return None
    for x in parts:
        if x in FAKEAVCELEB_CATEGORIES:
            v, a = FAKEAVCELEB_CATEGORIES[x]
            return x, v, a
    for i, x in enumerate(low):
        if x in REAL_DIRS:
            return parts[i], 0, 0
        if x in FAKE_DIRS:
            # FaceForensics++: use the manipulation method (Deepfakes, Face2Face...) as category
            cat = parts[i + 1] if x == "manipulated_sequences" and i + 1 < len(parts) else parts[i]
            return cat, 1, -1      # face-swap fakes keep the original audio -> audio unknown
    return None


def scan_raw_dir(raw_dir: str) -> pd.DataFrame:
    rows: List[dict] = []
    for dataset in sorted(os.listdir(raw_dir)):
        ds_path = os.path.join(raw_dir, dataset)
        if not os.path.isdir(ds_path):
            continue
        n_before, skipped = len(rows), 0
        for p in _iter_videos(ds_path):
            lab = label_from_path(os.path.relpath(p, ds_path))
            if lab is None:
                skipped += 1
                continue
            cat, v_lbl, a_lbl = lab
            rows.append(dict(path=p, dataset=dataset, category=cat,
                             video_label=v_lbl, audio_label=a_lbl))
        n = len(rows) - n_before
        if n == 0:
            print(f"[manifest] WARNING: no labelled videos in '{dataset}' - check the folder names (see README)")
        else:
            print(f"[manifest] {dataset}: {n} videos" + (f" ({skipped} skipped)" if skipped else ""))

    df = pd.DataFrame(rows, columns=["path", "dataset", "category", "video_label", "audio_label"])
    if df.empty:
        return df
    df["group"] = [infer_group(p, d) for p, d in zip(df.path, df.dataset)]
    # unique, filesystem-safe id per video
    df["video_id"] = [
        re.sub(r"[^A-Za-z0-9_-]+", "_", f"{d}_{os.path.relpath(p, os.path.join(raw_dir, d))}".rsplit(".", 1)[0])
        for p, d in zip(df.path, df.dataset)
    ]
    return df


def limit_and_balance(df: pd.DataFrame, limit_per_class: int | None, balance: bool,
                      seed: int = 42) -> pd.DataFrame:
    """
    * limit_per_class: keep at most N real and N fake videos (use 50-100 for the first sample run).
    * balance: down-sample the majority class (by video_label) so real == fake.
    Sampling is spread across datasets so every dataset is represented.
    """
    parts = []
    counts = df.video_label.value_counts()
    target = counts.min() if balance else None
    if limit_per_class:
        target = min(target, limit_per_class) if target is not None else limit_per_class

    for lbl, g in df.groupby("video_label"):
        n = len(g) if target is None else min(len(g), int(target))
        # proportional draw per dataset (keeps mix of datasets)
        g = g.sample(frac=1.0, random_state=seed)
        g["_rank"] = g.groupby("dataset").cumcount()
        g = g.sort_values(["_rank", "dataset"]).head(n).drop(columns="_rank")
        parts.append(g)
    return pd.concat(parts).sort_values(["dataset", "video_label", "path"]).reset_index(drop=True)
