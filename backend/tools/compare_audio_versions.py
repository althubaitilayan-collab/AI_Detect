import pandas as pd

old = pd.read_csv("backend/eval_240.csv")
new = pd.read_csv("backend/eval_240_new_audio.csv")
j = old.merge(new, on="file", suffixes=("_old", "_new")).dropna(subset=["audio_old", "audio_new"])
j["audio_fake"] = j.category_old.str.endswith("FakeAudio")
print(f"videos with audio: {len(j)} (fake voice: {int(j.audio_fake.sum())}, real voice: {int((~j.audio_fake).sum())})")
d = (j.audio_old - j.audio_new).abs()
print(f"audio score change: mean={d.mean():.4f} max={d.max():.4f}; decision changes at 0.5: {int(((j.audio_old >= 0.5) != (j.audio_new >= 0.5)).sum())}")
for name in ("old", "new"):
    s = j[f"audio_{name}"]
    for t in (0.5, 0.7):
        pred = s >= t
        tp = int((pred & j.audio_fake).sum()); fn = int((~pred & j.audio_fake).sum())
        fp = int((pred & ~j.audio_fake).sum()); tn = int((~pred & ~j.audio_fake).sum())
        print(f"{name} audio t={t}: acc={(tp + tn) / len(j):.3f} TP={tp} FN={fn} FP={fp} TN={tn}")
print()
print(j.groupby("category_old")[["audio_old", "audio_new"]].mean().round(3).to_string())
print()
print(j.assign(diff=d).sort_values("diff", ascending=False)[["file", "audio_old", "audio_new"]].head(5).to_string(index=False))
