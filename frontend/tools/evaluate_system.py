"""
Full-system evaluation through the HTTP API (Member 5, integration testing) — v2.

Sends every video to the RUNNING backend exactly like a user would (POST /analyze) and
compares the verdict with the ground truth. Two kinds of test set:

  1. Member 1's held-out test split (240 videos):
       python frontend/tools/evaluate_system.py --videos C:\\path\\test_videos_240 --tag v2
     truth = fake if the face OR the voice is fake (manifest video_label / audio_label)

  2. "In the wild" set (YouTube / social media clips you collected, see docs/WILD_TEST.md):
       python frontend/tools/evaluate_system.py --labels C:\\path\\wild\\labels.csv --tag v2
     labels.csv columns: file,label[,type,source]   label = real|fake (or 0|1)

Writes frontend/results/<name>_<tag>_<time>.csv and .md (report-ready tables).
Compare two runs (e.g. v1 vs v2) with frontend/tools/compare_results.py.
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from api_client import analyze, backend_alive  # noqa: E402

FIELDS = ["file", "group", "type", "truth", "verdict", "visual_score", "audio_score",
          "models", "cached", "seconds"]


def load_manifest(folder: Path):
    path = folder / "manifest.csv"
    if not path.exists():
        sys.exit(f"manifest.csv not found in {folder}")
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["split"] == "test" and int(float(r.get("n_frames") or 0)) > 0]
    items = []
    for r in rows:
        vid = folder / f"{r['video_id']}.mp4"
        if vid.exists():
            truth = 1 if (str(r["video_label"]) == "1" or str(r["audio_label"]) == "1") else 0
            items.append({"path": vid, "truth": truth, "group": r.get("dataset", ""), "type": r.get("category", "")})
    return items, len(rows)


def load_labels(csv_path: Path):
    items = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            p = Path(r["file"])
            p = p if p.is_absolute() else csv_path.parent / p
            lab = str(r["label"]).strip().lower()
            if lab not in ("real", "fake", "0", "1"):
                continue
            if p.exists():
                items.append({"path": p, "truth": 1 if lab in ("fake", "1") else 0,
                              "group": r.get("source", "") or "wild", "type": r.get("type", "") or lab})
    return items, sum(1 for _ in open(csv_path, encoding="utf-8-sig")) - 1


def metrics(y, pred):
    tp = sum(t == 1 and p == 1 for t, p in zip(y, pred)); tn = sum(t == 0 and p == 0 for t, p in zip(y, pred))
    fp = sum(t == 0 and p == 1 for t, p in zip(y, pred)); fn = sum(t == 1 and p == 0 for t, p in zip(y, pred))
    n = len(y) or 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"n": len(y), "accuracy": (tp + tn) / n, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def roc_auc(y, s):
    pos = [v for t, v in zip(y, s) if t == 1 and v is not None]
    neg = [v for t, v in zip(y, s) if t == 0 and v is not None]
    if not pos or not neg:
        return float("nan")
    return sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg) / (len(pos) * len(neg))


def _f(v):
    return None if v in ("", None) else float(v)


def pct(x):
    return "—" if x != x else f"{x * 100:.1f}%"


def summarize(rows, title):
    ok = [r for r in rows if r["verdict"] != "ERROR"]
    y = [r["truth"] for r in ok]
    strict = metrics(y, [1 if r["verdict"] == "Likely Fake" else 0 for r in ok])
    loose = metrics(y, [1 if r["verdict"] != "Likely Authentic" else 0 for r in ok])
    sysscore = [max([v for v in (_f(r["visual_score"]), _f(r["audio_score"])) if v is not None] or [0]) for r in ok]
    auc = {"system (max)": roc_auc(y, sysscore),
           "visual": roc_auc(y, [_f(r["visual_score"]) for r in ok]),
           "audio": roc_auc(y, [_f(r["audio_score"]) for r in ok]),
           }
    times = [r["seconds"] for r in ok if not r["cached"]]
    models = sorted({r["models"] for r in ok if r["models"]})
    md = [f"# {title}", "", f"Date: {time.strftime('%Y-%m-%d %H:%M')} · videos evaluated: **{len(ok)}** · errors: {len(rows) - len(ok)}",
          f"Models: {', '.join(models) or 'unknown'} · truth: fake if face OR voice is fake (or labelled fake)", "",
          "## Overall", "", "| Rule | Accuracy | Precision | Recall | F1 | TP | TN | FP | FN |", "|---|---|---|---|---|---|---|---|---|"]
    for name, m in (("Fake = 'Likely Fake'", strict), ("Fake = 'Likely Fake' or 'Suspicious'", loose)):
        md.append(f"| {name} | {pct(m['accuracy'])} | {pct(m['precision'])} | {pct(m['recall'])} | {pct(m['f1'])} | "
                  f"{m['tp']} | {m['tn']} | {m['fp']} | {m['fn']} |")
    md += ["", "## ROC-AUC (threshold-independent)", "", "| Score | AUC |", "|---|---|"]
    md += [f"| {k} | {'—' if v != v else f'{v:.3f}'} |" for k, v in auc.items()]
    md += ["", "Report target NFR4: accuracy ≥ 85%.", "", "## Verdict distribution", "",
           "| Truth | Likely Authentic | Suspicious | Likely Fake |", "|---|---|---|---|"]
    for t, label in ((0, "Real"), (1, "Fake")):
        c = [sum(r["truth"] == t and r["verdict"] == v for r in ok) for v in ("Likely Authentic", "Suspicious", "Likely Fake")]
        md.append(f"| {label} | {c[0]} | {c[1]} | {c[2]} |")
    for key, name in (("group", "Per dataset / source"), ("type", "Per category / type")):
        g = defaultdict(list)
        for r in ok:
            g[r[key] or "—"].append(r)
        md += ["", f"## {name} (rule: 'Likely Fake')", "", "| Group | Videos | Correct | Accuracy |", "|---|---|---|---|"]
        for k in sorted(g):
            c = sum((r["verdict"] == "Likely Fake") == (r["truth"] == 1) for r in g[k])
            md.append(f"| {k} | {len(g[k])} | {c} | {pct(c / len(g[k]))} |")
    md += ["", "## Behaviour", "",
           f"- No usable audio (`audio_score: null`): {sum(r['audio_score'] in ('', None) for r in ok)}",
           (f"- Response time (new videos): median {statistics.median(times):.2f} s · max {max(times):.2f} s"
            if times else "- Response time: all results were cached"), ""]
    return "\n".join(md), strict, auc


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--videos", help="test_videos_240 folder (with manifest.csv)")
    src.add_argument("--labels", help="labels.csv for an in-the-wild test set")
    ap.add_argument("--api", default=os.environ.get("AI_DETECT_API", "http://localhost:8000"))
    ap.add_argument("--out-dir", default=str(HERE.parent / "results"))
    ap.add_argument("--tag", default="run", help="name of this run, e.g. v1 or v2")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    if not backend_alive(a.api):
        sys.exit(f"Backend not reachable at {a.api}. Start it first.")
    if a.videos:
        items, total = load_manifest(Path(a.videos)); name = "system_eval"
    else:
        items, total = load_labels(Path(a.labels)); name = "wild_eval"
    if a.limit:
        items = items[:a.limit]
    print(f"{len(items)} / {total} videos found. Sending to {a.api} ...\n")

    rows = []
    for i, it in enumerate(items, 1):
        res = analyze(a.api, it["path"].name, it["path"].read_bytes(), "video/mp4")
        base = {"file": it["path"].name, "group": it["group"], "type": it["type"], "truth": it["truth"]}
        if not res["ok"]:
            print(f"[{i}/{len(items)}] {it['path'].name}: ERROR {res['status']} {res['message']}")
            rows.append({**base, "verdict": "ERROR", "visual_score": "", "audio_score": "",
                         "models": "", "cached": "", "seconds": res["elapsed"]})
            continue
        o = res["result"]
        m = o.get("models") or {}
        rows.append({**base, "verdict": o["verdict"], "visual_score": o["visual_score"],
                     "audio_score": "" if o.get("audio_score") is None else o["audio_score"],
                     "models": " ".join(f"{k}:{v}" for k, v in m.items() if v) or "v1",
                     "cached": o["cached"], "seconds": res["elapsed"]})
        if i % 10 == 0 or i == len(items):
            print(f"  {i}/{len(items)} done")

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{name}_{a.tag}_{time.strftime('%Y%m%d_%H%M')}"
    with open(f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    title = ("System evaluation — Member 1 test split" if a.videos else "In-the-wild evaluation") + f" ({a.tag})"
    md, _, _ = summarize(rows, title)
    Path(f"{stem}.md").write_text(md, encoding="utf-8")
    print("\n" + md + f"\nSaved: {stem}.csv\n       {stem}.md")


if __name__ == "__main__":
    main()
