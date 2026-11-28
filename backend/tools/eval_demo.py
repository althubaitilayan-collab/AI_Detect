import argparse
import asyncio
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.audio_model import predict_audio  # noqa: E402
from app.media import extract_media  # noqa: E402
from app.visual_model import MAX_FRAMES, _pick_frames, detector  # noqa: E402


def resolve(root, rel, category, video_id=""):
    p = root / rel
    if p.exists():
        return p
    by_id = root / f"{video_id}.mp4"; flat = by_id if by_id.exists() else root / f"{category}_{Path(rel).name}"
    return flat if flat.exists() else None


async def process(video):
    with tempfile.TemporaryDirectory() as tmp:
        frames_dir, audio_path = await extract_media(str(video), tmp)
        v = detector.predict_video_frames(_pick_frames(frames_dir), max_frames=MAX_FRAMES)["fake_probability"]
        a = await predict_audio(audio_path)
    return v, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--data-root", default="", help="Member 1 'data' folder (has frames/)")
    ap.add_argument("--out", default="backend/eval_demo_results.csv")
    a = ap.parse_args()

    m = pd.read_csv(a.manifest, keep_default_na=False)
    m = m[(m.split == "test") & (m.n_frames.astype(int) > 0)]
    root = Path(a.raw_root)

    found = []
    for r in m.itertuples():
        rel = r.path.replace("\\", "/")
        if rel.startswith("raw/"):
            rel = rel[4:]
        p = resolve(root, rel, r.category, r.video_id)
        if p is not None:
            found.append((r, p))
    print(f"found {len(found)} / {len(m)} test videos in {root}\n")

    rows = []
    for i, (r, p) in enumerate(found, 1):
        truth = 1 if (int(r.video_label) == 1 or str(r.category).endswith("FakeAudio")) else 0
        v, au = asyncio.run(process(p))
        s_m1 = None
        if a.data_root:
            label_dir = "real" if int(r.video_label) == 0 else "fake"
            jpgs = sorted((Path(a.data_root) / "frames" / "test" / label_dir / r.video_id).glob("*.jpg"))
            if jpgs:
                s_m1 = detector.predict_video_frames(jpgs, max_frames=MAX_FRAMES)["fake_probability"]
        rows.append({"category": r.category, "truth": truth, "visual": round(v, 4),
                     "audio": None if au is None else round(au, 4),
                     "visual_m1_frames": None if s_m1 is None else round(s_m1, 4),
                     "file": p.name})
        print(f"[{i}/{len(found)}] {r.category}: visual={v:.3f} audio={au} m1={s_m1}")

    if not rows:
        print("nothing to evaluate")
        return
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False, encoding="utf-8")

    print("\n=== 1) Frame consistency: Member 1 JPEG frames vs backend ffmpeg frames ===")
    c = df.dropna(subset=["visual_m1_frames"])
    if len(c):
        d = (c.visual - c.visual_m1_frames).abs()
        same = ((c.visual >= 0.5) == (c.visual_m1_frames >= 0.5)).mean()
        print(f"videos={len(c)}  mean|diff|={d.mean():.3f}  max|diff|={d.max():.3f}  same decision at 0.5: {same:.0%}")
    else:
        print("skipped (no --data-root or no matching frame folders)")

    print("\n=== 2) System decision = fake if max(visual, audio) >= t  (SMALL SAMPLE: smoke test only) ===")
    df["score"] = df[["visual", "audio"]].fillna(0).max(axis=1)
    for t in (0.5, 0.7):
        tp = int(((df.truth == 1) & (df.score >= t)).sum())
        fn = int(((df.truth == 1) & (df.score < t)).sum())
        fp = int(((df.truth == 0) & (df.score >= t)).sum())
        tn = int(((df.truth == 0) & (df.score < t)).sum())
        print(f"t={t}: acc={(tp + tn) / len(df):.2f} TP={tp} FN={fn} FP={fp} TN={tn}")

    print("\n=== 3) Correct decisions per category (t=0.5 / t=0.7) ===")
    for cat, g in df.groupby("category"):
        out = []
        for t in (0.5, 0.7):
            ok = int(((g.score >= t) == (g.truth == 1)).sum())
            out.append(f"{ok}/{len(g)}")
        print(f"  {cat}: {out[0]}   {out[1]}")


if __name__ == "__main__":
    main()

