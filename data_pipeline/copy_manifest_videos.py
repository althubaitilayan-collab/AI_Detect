"""
Member 1: copy ONLY the videos used by the dataset (the rows of data/manifest.csv) to another
folder or USB drive, so the dataset can be moved to a new computer without the full raw
download (~18 GB). Standard library only — runs on any computer with Python 3.

On the OLD computer (folder that contains raw/ and data/):
    python copy_manifest_videos.py --manifest data/manifest.csv --raw-root raw --dest E:/AI_Detect_transfer

It writes  <dest>/raw/<same sub-folders>/...  and  <dest>/data/manifest.csv
On the NEW computer use  --manifest <dest>/data/manifest.csv --raw-root <dest>/raw
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--raw-root", default="raw")
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    if not os.path.exists(a.manifest):
        sys.exit(f"Manifest not found: {a.manifest}")
    with open(a.manifest, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    copied = skipped = missing = size = 0
    for r in rows:
        p = r["path"].replace("\\", "/")
        rel = p.split("raw/", 1)[1] if "raw/" in p else p
        src = p if os.path.exists(p) else os.path.join(a.raw_root, rel)
        if not os.path.exists(src):
            missing += 1
            continue
        dst = os.path.join(a.dest, "raw", rel)
        if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src):
            skipped += 1
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1
        size += os.path.getsize(dst)
        if copied % 100 == 0:
            print(f"  {copied} copied ({size / 1e9:.1f} GB)")
    os.makedirs(os.path.join(a.dest, "data"), exist_ok=True)
    shutil.copy2(a.manifest, os.path.join(a.dest, "data", "manifest.csv"))
    print(f"done: {copied} copied ({size / 1e9:.2f} GB), {skipped} already there, {missing} missing -> {a.dest}")
    if missing:
        print("WARNING: some videos were not found — check --raw-root.")


if __name__ == "__main__":
    main()
