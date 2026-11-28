import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--raw-root", required=True)
a = ap.parse_args()

root = Path(a.raw_root)
m = pd.read_csv(a.manifest, keep_default_na=False)
m = m[(m.split == "test") & (m.n_frames.astype(int) > 0)]

print("top-level entries:", [p.name for p in root.iterdir()][:15])
print("mp4 files under raw-root:", sum(1 for _ in root.rglob("*.mp4")))

rows = []
for r in m.itertuples():
    rel = r.path.replace("\\", "/")
    if rel.startswith("raw/"):
        rel = rel[4:]
    rows.append((r.dataset, r.category, (root / rel).exists(), rel))

df = pd.DataFrame(rows, columns=["dataset", "category", "found", "rel"])
print()
print(df.groupby(["dataset", "category"]).found.agg(["sum", "count"]).rename(columns={"sum": "found", "count": "expected"}))
print(f"\nTOTAL found {int(df.found.sum())} / {len(df)} test videos")
print("\nexamples of expected paths not found:")
for x in df[~df.found].rel.head(3):
    print("  ", x)
