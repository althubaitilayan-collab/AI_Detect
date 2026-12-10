"""
Compare two evaluation runs (e.g. v1 vs v2) made by evaluate_system.py on the SAME videos.

    python frontend/tools/compare_results.py frontend/results/system_eval_v1_*.csv frontend/results/system_eval_v2_*.csv

Prints a markdown table (accuracy, precision, recall, F1, AUC per run) and how many videos each
version fixed or broke, and saves it next to the second file as *_compare.md.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_system import _f, metrics, pct, roc_auc  # noqa: E402


def load(p):
    with open(p, newline="", encoding="utf-8") as f:
        return {r["file"]: r for r in csv.DictReader(f) if r["verdict"] != "ERROR"}


def row(name, rs):
    y = [int(r["truth"]) for r in rs]
    m = metrics(y, [1 if r["verdict"] == "Likely Fake" else 0 for r in rs])
    s = [max([v for v in (_f(r["visual_score"]), _f(r["audio_score"])) if v is not None] or [0]) for r in rs]
    a = roc_auc(y, s)
    return f"| {name} | {len(rs)} | {pct(m['accuracy'])} | {pct(m['precision'])} | {pct(m['recall'])} | {pct(m['f1'])} | {a:.3f} |"


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, b = load(sys.argv[1]), load(sys.argv[2])
    common = sorted(set(a) & set(b))
    if not common:
        sys.exit("The two runs have no video in common.")
    ra, rb = [a[k] for k in common], [b[k] for k in common]
    ok = lambda r: (r["verdict"] == "Likely Fake") == (r["truth"] == "1")  # noqa: E731
    fixed = sum(not ok(a[k]) and ok(b[k]) for k in common)
    broke = sum(ok(a[k]) and not ok(b[k]) for k in common)
    md = ["# Comparison", "", f"`{Path(sys.argv[1]).name}` vs `{Path(sys.argv[2]).name}` on {len(common)} common videos", "",
          "| Run | Videos | Accuracy | Precision | Recall | F1 | AUC |", "|---|---|---|---|---|---|---|",
          row(Path(sys.argv[1]).stem, ra), row(Path(sys.argv[2]).stem, rb), "",
          f"- Videos fixed by the second run: **{fixed}**", f"- Videos that became wrong: **{broke}**", ""]
    text = "\n".join(md)
    print(text)
    Path(sys.argv[2]).with_name(Path(sys.argv[2]).stem + "_compare.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
