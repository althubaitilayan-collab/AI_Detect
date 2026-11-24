import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="backend/eval_240.csv")
ap.add_argument("--member2", required=True)
a = ap.parse_args()

b = pd.read_csv(a.backend)
b["video_id"] = b.file.map(lambda s: Path(str(s)).stem)
m2 = pd.read_csv(a.member2, keep_default_na=False)
j = b.merge(m2, on="video_id", how="inner")
print(f"backend rows: {len(b)}  member2 rows: {len(m2)}  matched: {len(j)}")
if j.empty:
    raise SystemExit("No matches: the video file names must be <video_id>.mp4")

d = (j.visual - j.mean_fake_probability).abs()
same = ((j.visual >= 0.5) == (j.mean_fake_probability >= 0.5)).mean()
print(f"visual score: mean|diff|={d.mean():.4f}  max|diff|={d.max():.4f}  same decision at 0.5: {same:.1%}")
print(j.assign(diff=d).sort_values("diff", ascending=False)[["video_id", "visual", "mean_fake_probability", "diff"]].head(5).to_string(index=False))

j["score"] = j[["visual", "audio"]].fillna(0).max(axis=1)
truth = j.truth == 1
print("\nSystem decision = fake if max(visual, audio) >= t")
for t in (0.3, 0.5, 0.7):
    pred = j.score >= t
    tp = int((pred & truth).sum()); fn = int((~pred & truth).sum())
    fp = int((pred & ~truth).sum()); tn = int((~pred & ~truth).sum())
    print(f"t={t}: acc={(tp + tn) / len(j):.3f} recall={tp / (tp + fn):.3f} FPR={fp / (fp + tn):.3f} TP={tp} FN={fn} FP={fp} TN={tn}")

print("\nPer dataset at t=0.5:")
for ds, g in j.groupby("dataset"):
    pred = g.score >= 0.5
    print(f"  {ds}: n={len(g)} acc={(pred == (g.truth == 1)).mean():.3f}")
