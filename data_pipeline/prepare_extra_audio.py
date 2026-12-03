"""
Member 1 (v2): MORE and MORE REALISTIC audio for Member 3.

Every mode writes the same layout (mono 16 kHz 16-bit WAV, same as Member 1's v1 audio):

    <out>/train/<real|fake>/<group>/*.wav        <- train on these
    <out>/wild_test/<real|fake>/<group>/*.wav    <- never train on these: real-world test set
    <out>/manifest.csv                           (path, split, label, group, source, codec, seconds)

<group> = speaker / source, and train and wild_test never share a group (no leakage).
Social-media copies (--codec-copies) are made for TRAIN clips only: the same clip after
WhatsApp (Opus 16 kb/s), YouTube/X (AAC 64 kb/s), MP3 32 kb/s or telephone (8 kHz G.711)
compression, so the model learns to ignore compression and still find the fake.

Modes
  in_the_wild  In-the-Wild (Müller et al. 2022): real + deepfake speech of 58 public figures
               python -m data_pipeline.prepare_extra_audio in_the_wild --src release_in_the_wild --out extra_audio/in_the_wild
  for          Fake-or-Real (FoR, York University): for-norm / for-rerecorded / for-2sec / for-original
               (its own "testing" folder becomes wild_test)
               python -m data_pipeline.prepare_extra_audio for --src for-rerecorded --out extra_audio/for_rerecorded
  folders      any real / fake folders, e.g. MLAAD fake voices (many TTS systems and languages) + M-AILABS real speech
               python -m data_pipeline.prepare_extra_audio folders --real m-ailabs --fake mlaad/fake --out extra_audio/mlaad
  asvspoof     ASVspoof 2019 LA / 2021 LA / 2021 DF (Zenodo, open): audio folder + protocol/key file
               python -m data_pipeline.prepare_extra_audio asvspoof --src ASVspoof2021_DF_eval --protocol keys/DF/CM/trial_metadata.txt --limit-per-class 5000 --out extra_audio/asvspoof2021_df
  raw          FakeAVCeleb voices not used yet in v1 (excluding test identities)
               python -m data_pipeline.prepare_extra_audio raw --raw-root raw --v1-manifest data/manifest.csv --out extra_audio/fakeavceleb_extra
  v1           social-media copies of Member 1's v1 TRAIN audio (data/audio/train)
               python -m data_pipeline.prepare_extra_audio v1 --data data --out extra_audio/v1_social --codec-copies 2
  noise        background noise / music (e.g. MUSAN) for Member 3's noise mixing -> <out>/*.wav
               python -m data_pipeline.prepare_extra_audio noise --src musan --out extra_audio/_noise

Check afterwards:  python -m data_pipeline.verify_member1_v2 --extra-audio extra_audio
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

SR = 16000
AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus", ".aac")
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm")
# name -> ffmpeg encode arguments (decoded back to 16 kHz mono afterwards)
CODECS = {
    "whatsapp": ["-ar", "16000", "-c:a", "libopus", "-b:a", "16k", "-f", "ogg"],
    "youtube": ["-ar", "44100", "-c:a", "aac", "-b:a", "64k", "-f", "mp4"],
    "mp3": ["-ar", "22050", "-c:a", "libmp3lame", "-b:a", "32k", "-f", "mp3"],
    "phone": ["-ar", "8000", "-c:a", "pcm_mulaw", "-f", "wav"],
}
LABEL = {0: "real", 1: "fake"}


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "unknown"


def _h(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def _ffmpeg() -> str:
    from data_pipeline.preprocessing import get_ffmpeg
    return get_ffmpeg()


def _load(src: str, max_s: float) -> np.ndarray | None:
    """Any audio (or video) file -> mono float32 at 16 kHz."""
    if src.endswith(".npy"):
        y = np.load(src).astype(np.float32)
        return y[: int(max_s * SR)]
    if src.lower().endswith(VIDEO_EXT):
        from data_pipeline.preprocessing import extract_audio
        y = extract_audio(src, sr=SR)
        return None if y is None else y[: int(max_s * SR)]
    import librosa
    y, _ = librosa.load(src, sr=SR, mono=True, duration=max_s)
    return y.astype(np.float32)


def _write(y: np.ndarray, dst: str) -> None:
    import soundfile as sf
    peak = float(np.abs(y).max()) if len(y) else 0.0
    if peak > 1.0:
        y = y / peak
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    sf.write(dst, y, SR, subtype="PCM_16")


def _codec(y: np.ndarray, name: str) -> np.ndarray:
    """Encode with a social-media codec, then decode back to 16 kHz mono (both with ffmpeg)."""
    import soundfile as sf
    ext = {"ogg": ".ogg", "mp4": ".m4a", "mp3": ".mp3", "wav": ".wav"}[CODECS[name][-1]]
    tmp = []
    try:
        for suf in (".wav", ext, ".dec.wav"):
            fd, t = tempfile.mkstemp(suffix=suf); os.close(fd); tmp.append(t)
        a, b, c = tmp
        sf.write(a, y, SR, subtype="PCM_16")
        for cmd in ([_ffmpeg(), "-y", "-v", "error", "-i", a, "-ac", "1", *CODECS[name], b],
                    [_ffmpeg(), "-y", "-v", "error", "-i", b, "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", c]):
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(r.stderr.strip()[-200:])
        z, _ = sf.read(c, dtype="float32")
        return z
    finally:
        for t in tmp:
            if os.path.exists(t):
                os.remove(t)


def _job(item: dict, out: str, min_s: float, max_s: float, n_codecs: int) -> list:
    """Convert one clip (+ social-media copies if train). Returns manifest rows."""
    rows = []
    rel = os.path.join(item["split"], LABEL[item["label"]], item["group"], item["name"])
    dst = os.path.join(out, rel + ".wav")
    try:
        if item.get("codec_only"):
            y = _load(item["src"], max_s)
        elif os.path.exists(dst):
            y = None
            rows.append({**item, "path": dst, "codec": "none", "seconds": None})
        else:
            y = _load(item["src"], max_s)
            if y is None or len(y) < min_s * SR or not np.isfinite(y).all():
                return rows
            _write(y, dst)
            rows.append({**item, "path": dst, "codec": "none", "seconds": round(len(y) / SR, 2)})
        if item["split"] == "train" and n_codecs:
            names = list(CODECS)
            start = _h(item["name"]) % len(names)
            for k in range(min(n_codecs, len(names))):
                c = names[(start + k) % len(names)]
                cdst = os.path.join(out, rel + f"__{c}.wav")
                if not os.path.exists(cdst):
                    if y is None:
                        y = _load(item["src"], max_s)
                    if y is None or len(y) < min_s * SR:
                        break
                    _write(_codec(y, c), cdst)
                rows.append({**item, "path": cdst, "codec": c, "seconds": None})
    except Exception as e:  # keep going
        print("  skip:", item["src"], "-", type(e).__name__, str(e)[:120])
    return rows


def _holdout(items: list, frac: float, seed: int) -> None:
    """Mark whole groups as wild_test (only items whose split is not already fixed).
    Stratified by group type (only-real / only-fake / mixed) so wild_test gets both classes,
    and a group (speaker) is never split between train and wild_test."""
    labels: dict = {}
    for i in items:
        if i.get("split") is None:
            labels.setdefault(i["group"], set()).add(i["label"])
    rng, held = np.random.RandomState(seed), set()
    for kind in ({0}, {1}, {0, 1}):
        gs = sorted(g for g, l in labels.items() if l == kind)
        k = int(round(frac * len(gs))) if len(gs) > 1 else 0
        if frac > 0 and len(gs) > 1:
            k = max(1, k)
        held |= set(rng.choice(gs, size=k, replace=False)) if k else set()
    for i in items:
        if i.get("split") is None:
            i["split"] = "wild_test" if i["group"] in held else "train"


def _limit(items: list, n: int, seed: int) -> list:
    if not n:
        return items
    rng = np.random.RandomState(seed)
    out = []
    for lbl in (0, 1):
        cls = [i for i in items if i["label"] == lbl]
        rng.shuffle(cls)
        out += cls[:n]
    return out


def _run(items: list, a) -> None:
    if not items:
        sys.exit("No audio files found — check the paths.")
    items = _limit(items, a.limit_per_class, a.seed)
    _holdout(items, a.holdout, a.seed)
    print(f"{len(items)} clips -> {a.out} (codec copies per train clip: {a.codec_copies}, workers {a.workers})")
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_job, i, a.out, a.min_seconds, a.max_seconds, a.codec_copies) for i in items]
        for k, f in enumerate(as_completed(futs), 1):
            rows += f.result()
            if k % 200 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)}")
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("Nothing was written.")
    man = os.path.join(a.out, "manifest.csv")
    old = pd.read_csv(man, keep_default_na=False) if os.path.exists(man) else pd.DataFrame()
    df = pd.concat([old, df[["path", "split", "label", "group", "source", "codec", "seconds"]]], ignore_index=True)
    df = df.drop_duplicates("path", keep="last")
    df.to_csv(man, index=False)
    for s in ("train", "wild_test"):
        d = df[df.split == s]
        if len(d):
            print(f"  {s}: real {(d.label.astype(int) == 0).sum()} / fake {(d.label.astype(int) == 1).sum()}"
                  f"  (of which social-media copies: {(d.codec != 'none').sum()}) · groups {d.group.nunique()}")
    if df.label.astype(int).nunique() < 2:
        print("WARNING: only one class — Member 3 needs both real and fake.")


# ------------------------------------------------------------------ modes
def mode_in_the_wild(a) -> list:
    meta = os.path.join(a.src, "meta.csv")
    if not os.path.exists(meta):
        sys.exit(f"meta.csv not found in {a.src} — point --src at the extracted release_in_the_wild folder.")
    items = []
    with open(meta, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            src = os.path.join(a.src, r["file"])
            if os.path.exists(src):
                lbl = 0 if r["label"].strip().lower().startswith("bona") else 1
                items.append(dict(src=src, label=lbl, group=_safe(r.get("speaker", "unknown")),
                                  name=_safe(os.path.splitext(r["file"])[0]), source="in_the_wild", split=None))
    return items


def mode_for(a) -> list:
    items, variant = [], _safe(os.path.basename(os.path.normpath(a.src)))
    for dirpath, _, files in os.walk(a.src):
        parts = [p.lower() for p in os.path.relpath(dirpath, a.src).split(os.sep)]
        if "real" in parts:
            lbl = 0
        elif "fake" in parts:
            lbl = 1
        else:
            continue
        split = "wild_test" if "testing" in parts else "train"
        part = next((p for p in parts if p in ("training", "validation", "testing")), "all")
        for fn in sorted(files):
            if fn.lower().endswith(AUDIO_EXT):
                items.append(dict(src=os.path.join(dirpath, fn), label=lbl, group=f"{variant}_{part}",
                                  name=_safe(os.path.splitext(fn)[0]), source=f"for:{variant}", split=split))
    return items


def mode_folders(a) -> list:
    items = []
    for lbl, roots in ((0, a.real), (1, a.fake)):
        for root in roots:
            if not os.path.isdir(root):
                sys.exit(f"Folder not found: {root}")
            base = _safe(os.path.basename(os.path.normpath(root)))
            for dirpath, _, files in os.walk(root):
                rel = os.path.relpath(dirpath, root)
                parts = [] if rel == "." else rel.split(os.sep)
                group = _safe("_".join([base] + parts[: a.group_depth])) if parts else base
                for fn in sorted(files):
                    if fn.lower().endswith(AUDIO_EXT):
                        items.append(dict(src=os.path.join(dirpath, fn), label=lbl, group=group,
                                          name=_safe(os.path.splitext(os.path.join(rel, fn))[0]),
                                          source=f"folders:{_safe(a.name or base)}", split=None))
    return items


def mode_raw(a) -> list:
    from data_pipeline.manifest import scan_raw_dir
    pool = scan_raw_dir(a.raw_root)
    pool = pool[pool.audio_label.isin([0, 1])]
    v1 = pd.read_csv(a.v1_manifest, keep_default_na=False) if a.v1_manifest else pd.DataFrame(columns=["video_id", "split", "group"])
    test_groups = set(v1[v1.split == "test"].group)
    pool = pool[~pool.video_id.isin(set(v1.video_id)) & ~pool.group.isin(test_groups)]
    n = int(pool.audio_label.value_counts().min()) if pool.audio_label.nunique() == 2 else 0
    print(f"unused FakeAVCeleb voices (no test identity): real {(pool.audio_label == 0).sum()} / fake {(pool.audio_label == 1).sum()} -> {n} per class")
    pool = pd.concat([g.sample(min(len(g), n), random_state=a.seed) for _, g in pool.groupby("audio_label")]) if n else pool.iloc[0:0]
    return [dict(src=r.path, label=int(r.audio_label), group=_safe(r.group), name=r.video_id,
                 source="fakeavceleb_extra", split="train") for r in pool.itertuples()]


def mode_asvspoof(a) -> list:
    """ASVspoof (2019 LA / 2021 LA / 2021 DF): audio files + a protocol / key file whose lines
    contain the speaker, the file id and 'bonafide' or 'spoof'. The 2021 DF track also includes
    MP3 / M4A / OGG compressed speech, like audio shared online."""
    files = {}
    for dirpath, _, fns in os.walk(a.src):
        for fn in fns:
            if fn.lower().endswith(AUDIO_EXT):
                files[os.path.splitext(fn)[0]] = os.path.join(dirpath, fn)
    items = []
    with open(a.protocol, encoding="utf-8") as f:
        for line in f:
            tok = line.split()
            key = next((t for t in tok if t in ("bonafide", "spoof")), None)
            fid = next((t for t in tok if t in files), None)
            if key and fid:
                items.append(dict(src=files[fid], label=0 if key == "bonafide" else 1, group=_safe(tok[0]),
                                  name=fid, source=f"asvspoof:{_safe(a.name)}", split=None))
    print(f"protocol lines matched to audio files: {len(items)} "
          f"(bonafide {sum(i['label'] == 0 for i in items)} / spoof {sum(i['label'] == 1 for i in items)})")
    return items


def mode_v1(a) -> list:
    items = []
    man = os.path.join(a.data, "manifest.csv")
    groups = dict(zip(*[pd.read_csv(man, keep_default_na=False)[c] for c in ("video_id", "group")])) if os.path.exists(man) else {}
    for lbl in (0, 1):
        d = os.path.join(a.data, "audio", "train", LABEL[lbl])
        for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if fn.endswith(".npy"):
                vid = fn[:-4]
                items.append(dict(src=os.path.join(d, fn), label=lbl, group=_safe(groups.get(vid, vid)), name=vid,
                                  source="v1_social", split="train", codec_only=True))
    if not items:
        sys.exit(f"No .npy files in {a.data}/audio/train — point --data at Member 1's v1 data folder.")
    return items


def mode_noise(a) -> None:
    n = 0
    for dirpath, _, files in os.walk(a.src):
        for fn in sorted(files):
            if fn.lower().endswith(AUDIO_EXT):
                y = _load(os.path.join(dirpath, fn), a.max_seconds)
                if y is not None and len(y) >= SR:
                    _write(y, os.path.join(a.out, _safe(os.path.relpath(os.path.join(dirpath, fn), a.src).rsplit(".", 1)[0]) + ".wav"))
                    n += 1
    print(f"done: {n} noise/music files -> {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = {m: sub.add_parser(m) for m in ("in_the_wild", "for", "folders", "asvspoof", "raw", "v1", "noise")}
    p["asvspoof"].add_argument("--protocol", required=True, help="protocol / key file (e.g. trial_metadata.txt)")
    p["asvspoof"].add_argument("--name", default="2021_df")
    for m in ("in_the_wild", "for", "asvspoof", "noise"):
        p[m].add_argument("--src", required=True)
    p["folders"].add_argument("--real", nargs="*", default=[])
    p["folders"].add_argument("--fake", nargs="*", default=[])
    p["folders"].add_argument("--name", default="")
    p["folders"].add_argument("--group-depth", type=int, default=1, help="sub-folder levels that form a group (speaker / TTS model)")
    p["raw"].add_argument("--raw-root", default="raw")
    p["raw"].add_argument("--v1-manifest", default="data/manifest.csv")
    p["v1"].add_argument("--data", default="data")
    for m, q in p.items():
        q.add_argument("--out", required=True)
        q.add_argument("--max-seconds", type=float, default=12.0)
        if m == "noise":
            continue
        q.add_argument("--min-seconds", type=float, default=1.0)
        q.add_argument("--limit-per-class", type=int, default=0)
        q.add_argument("--holdout", type=float, default=0.0 if m in ("raw", "v1", "for") else 0.2,
                       help="share of groups kept as wild_test (never trained on)")
        q.add_argument("--codec-copies", type=int, default=2 if m == "v1" else 1,
                       help="social-media copies per TRAIN clip (0-4)")
        q.add_argument("--seed", type=int, default=42)
        q.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    if a.mode == "noise":
        return mode_noise(a)
    items = {"in_the_wild": mode_in_the_wild, "for": mode_for, "folders": mode_folders,
             "asvspoof": mode_asvspoof, "raw": mode_raw, "v1": mode_v1}[a.mode](a)
    _run(items, a)


if __name__ == "__main__":
    main()
