"""
Member 1 (v2): verify the v2 deliverables before handing them to Members 2 and 3.

    python -m data_pipeline.verify_member1_v2 --data-v2 data_v2 --v1-manifest data/manifest.csv
    python -m data_pipeline.verify_member1_v2 --extra-audio extra_audio
    (both can be given together)

Prints PASS / FAIL / WARN for every check. Exit code 0 = no FAIL.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import pandas as pd
from PIL import Image

RES = []


def check(name, ok, detail="", warn=False):
    status = "PASS" if ok else ("WARN" if warn else "FAIL")
    RES.append(status)
    print(f"[{status}] {name}" + (f"  ->  {detail}" if detail else ""))


def verify_frames(root: str, v1_manifest: str | None, n_expected: int):
    print(f"\n== data_v2 frames: {root}")
    man = os.path.join(root, "manifest.csv")
    check("manifest.csv exists", os.path.exists(man), man)
    if not os.path.exists(man):
        return
    m = pd.read_csv(man, keep_default_na=False)
    m["n_frames_v2"] = pd.to_numeric(m.get("n_frames_v2", 0), errors="coerce").fillna(0).astype(int)
    ok = m[m.n_frames_v2 > 0]

    for s in ("train", "test"):
        d = ok[ok.split == s]
        if s == "test" and d.empty and (ok.split == "wild_test").any():
            check("test: none (this dataset uses wild_test only)", True)
            continue
        r, f = int((d.video_label.astype(int) == 0).sum()), int((d.video_label.astype(int) == 1).sum())
        check(f"{s}: has real and fake videos", r > 0 and f > 0, f"real {r} / fake {f}")
        if r and f:
            check(f"{s}: balanced (ratio ≤ 1.5)", max(r, f) / min(r, f) <= 1.5, f"{max(r, f) / min(r, f):.2f}", warn=True)
    if "source" in m:
        src = ok.assign(source=ok.source.replace("", "v1")).groupby(["source", "split"]).size()
        print("       videos by source: " + ", ".join(f"{a}/{b}={n}" for (a, b), n in src.items()))
        sm = ok[ok.source == "social_copy"]
        check("social-media copies only in train", (sm.split == "train").all(), f"{len(sm)} copies")
    wt = ok[ok.split == "wild_test"]
    if len(wt):
        r, f = int((wt.video_label.astype(int) == 0).sum()), int((wt.video_label.astype(int) == 1).sum())
        check("wild_test (real-world test) has real and fake", r > 0 and f > 0, f"real {r} / fake {f}")

    fail_rate = 1 - len(ok) / max(1, len(m))
    check("failed videos ≤ 5%", fail_rate <= 0.05, f"{len(m) - len(ok)} of {len(m)} ({fail_rate:.1%})")

    if "group" in m:
        tr, te = set(ok[ok.split == "train"].group), set(ok[ok.split == "test"].group)
        check("no identity in both train and test (no leakage)", not (tr & te), f"shared: {len(tr & te)}")
        wt_g = set(ok[ok.split == "wild_test"].group)
        if wt_g:
            check("no group in both train and wild_test", not (tr & wt_g), f"shared: {len(tr & wt_g)}")

    if v1_manifest and os.path.exists(v1_manifest):
        v1 = pd.read_csv(v1_manifest, keep_default_na=False)
        if "n_frames" in v1:
            v1 = v1[pd.to_numeric(v1.n_frames, errors="coerce").fillna(0) > 0]      # video rows only
        same = m.merge(v1[["video_id", "split"]], on="video_id", suffixes=("", "_v1"))
        check("split identical to v1 (same test videos as before)", (same.split == same.split_v1).all() and len(same) == len(v1),
              f"{len(same)} of {len(v1)} v1 videos matched")
        new_test = m[(m.split == "test") & ~m.video_id.isin(set(v1.video_id))]
        check("no new videos added to the v1 test split", new_test.empty, f"{len(new_test)} new")
        if "group" in v1 and "group" in m:
            v1_test_g = set(pd.read_csv(v1_manifest, keep_default_na=False).query("split == 'test'").group)
            leak = set(ok[ok.split == "train"].group) & v1_test_g
            check("no v1 test identity (incl. audio-only rows) in train", not leak, f"shared: {len(leak)}")
    else:
        check("split compared with v1", False, "pass --v1-manifest data/manifest.csv", warn=True)

    # folder contents
    bad_count, bad_size, missing = 0, 0, 0
    sample = ok.sample(min(len(ok), 200), random_state=0) if len(ok) else ok
    lbl = {0: "real", 1: "fake"}
    for r in ok.to_dict("records"):
        d = os.path.join(root, "frames", r["split"], lbl[int(r["video_label"])], str(r["video_id"]))
        files = glob.glob(os.path.join(d, "*.jpg"))
        if not files:
            missing += 1
        elif len(files) != n_expected:
            bad_count += 1
    check("every video folder exists on disk", missing == 0, f"missing {missing}")
    check(f"{n_expected} frames per video", bad_count == 0, f"{bad_count} videos with a different count", warn=True)
    for r in sample.to_dict("records"):
        d = os.path.join(root, "frames", r["split"], lbl[int(r["video_label"])], str(r["video_id"]))
        for f in glob.glob(os.path.join(d, "*.jpg"))[:2]:
            with Image.open(f) as im:
                if im.size != (380, 380) or im.mode != "RGB":
                    bad_size += 1
    check("frames are 380×380 RGB (sample of 200 videos)", bad_size == 0, f"{bad_size} wrong")

    st = os.path.join(root, "stats_v2.json")
    if os.path.exists(st):
        s = json.load(open(st))
        rate = s.get("face_detected_rate")
        if rate is not None:
            check("face found in ≥ 80% of frames", rate >= 0.8, f"{rate:.0%}", warn=True)
        check("mode = spread (frames from the whole video)", s.get("mode") == "spread", s.get("mode"))
    check("preview_v2.jpg exists (look at it!)", os.path.exists(os.path.join(root, "preview_v2.jpg")), warn=True)


def verify_audio(root: str):
    print(f"\n== extra audio: {root}")
    sets = sorted({os.path.dirname(os.path.normpath(p)) for p in glob.glob(os.path.join(root, "**", "train"), recursive=True)
                   if os.path.isdir(p)})
    sets = [d for d in sets if os.path.basename(os.path.normpath(d)) != "_noise"]
    check("at least one dataset with train/real|fake", bool(sets), root)
    import soundfile as sf
    for d in sets:
        name = os.path.relpath(d, root) if os.path.normpath(d) != os.path.normpath(root) else os.path.basename(os.path.normpath(d))
        n = {(s, c): len(glob.glob(os.path.join(d, s, c, "*", "*.wav"))) for s in ("train", "wild_test") for c in ("real", "fake")}
        check(f"{name}: train has real and fake", n[("train", "real")] > 0 and n[("train", "fake")] > 0,
              f"real {n[('train', 'real')]} / fake {n[('train', 'fake')]}")
        if n[("wild_test", "real")] + n[("wild_test", "fake")]:
            check(f"{name}: wild_test has real and fake", n[("wild_test", "real")] > 0 and n[("wild_test", "fake")] > 0,
                  f"real {n[('wild_test', 'real')]} / fake {n[('wild_test', 'fake')]}", warn=True)
        g = {s: {os.path.basename(x) for c in ("real", "fake") for x in glob.glob(os.path.join(d, s, c, "*"))} for s in ("train", "wild_test")}
        check(f"{name}: no speaker/group in both train and wild_test", not (g["train"] & g["wild_test"]),
              f"shared: {len(g['train'] & g['wild_test'])}")
        codec_test = glob.glob(os.path.join(d, "wild_test", "*", "*", "*__*.wav"))
        check(f"{name}: social-media copies only in train", not codec_test, f"{len(codec_test)} in wild_test")
        files = glob.glob(os.path.join(d, "*", "real", "*", "*.wav"))[:25] + glob.glob(os.path.join(d, "*", "fake", "*", "*.wav"))[:25]
        bad = sum(not (sf.info(f).samplerate == 16000 and sf.info(f).channels == 1) for f in files)
        check(f"{name}: 16 kHz mono (sample of {len(files)})", bad == 0, f"{bad} wrong")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-v2", default="")
    ap.add_argument("--v1-manifest", default="data/manifest.csv")
    ap.add_argument("--n-frames", type=int, default=16)
    ap.add_argument("--extra-audio", default="")
    a = ap.parse_args()
    if not a.data_v2 and not a.extra_audio:
        ap.error("give --data-v2 and/or --extra-audio")
    if a.data_v2:
        verify_frames(a.data_v2, a.v1_manifest, a.n_frames)
    if a.extra_audio:
        verify_audio(a.extra_audio)
    f, w = RES.count("FAIL"), RES.count("WARN")
    print(f"\n{len(RES) - f - w} passed · {w} warnings · {f} failed")
    sys.exit(1 if f else 0)


if __name__ == "__main__":
    main()
