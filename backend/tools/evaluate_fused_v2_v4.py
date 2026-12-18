
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATA = (
    Path.home()
    / "Downloads"
    / "test_videos_240"
    / "test_videos_240"
)

VALID_VERDICTS = {
    "Likely Fake",
    "Suspicious",
    "Likely Authentic",
}


def calculate_metrics(truth, predicted):
    return {
        "Accuracy": float(accuracy_score(truth, predicted)),
        "Precision": float(
            precision_score(truth, predicted, zero_division=0)
        ),
        "Recall": float(
            recall_score(truth, predicted, zero_division=0)
        ),
        "F1": float(
            f1_score(truth, predicted, zero_division=0)
        ),
        "ConfusionMatrix": confusion_matrix(
            truth, predicted, labels=[0, 1]
        ).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA,
    )

    parser.add_argument(
        "--url",
        default="http://localhost:8001/analyze",
    )

    args = parser.parse_args()

    data_root = args.data_root
    manifest_path = data_root / "manifest.csv"

    output_csv = ROOT / "backend/fused_v2_v4_results.csv"
    output_json = ROOT / "backend/fused_v2_v4_summary.json"

    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    manifest = pd.read_csv(
        manifest_path,
        keep_default_na=False,
    )

    manifest = manifest[
        manifest["split"].astype(str).str.lower() == "test"
    ].copy()

    manifest["match_id"] = (
        manifest["video_id"].astype(str).str.strip().str.lower()
    )

    if manifest["match_id"].duplicated().any():
        raise RuntimeError("Duplicate video IDs in manifest.")

    manifest = manifest.set_index("match_id")

    files = sorted(data_root.rglob("*.mp4"))

    print(f"Videos found: {len(files)}")

    if len(files) != 240:
        raise RuntimeError("Expected exactly 240 videos.")

    matched = []
    unmatched = []

    for video in files:
        video_id = video.stem.strip().lower()

        if video_id not in manifest.index:
            unmatched.append(video.name)
            continue

        row = manifest.loc[video_id]

        visual_truth = int(row["video_label"])
        category = str(row["category"])

        audio_truth = int(
            category.lower().endswith("fakeaudio")
        )

        fused_truth = int(
            visual_truth == 1 or audio_truth == 1
        )

        matched.append({
            "path": video,
            "VideoID": str(row["video_id"]),
            "Category": category,
            "VisualTruth": visual_truth,
            "AudioFake": audio_truth,
            "FusedTruth": fused_truth,
        })

    print(f"Matched videos: {len(matched)}")
    print(f"Unmatched videos: {len(unmatched)}")

    if unmatched:
        print(unmatched)
        raise RuntimeError("Some videos did not match the manifest.")

    if len({r["VideoID"] for r in matched}) != 240:
        raise RuntimeError("Duplicate matched video IDs.")

    visual_real = sum(r["VisualTruth"] == 0 for r in matched)
    visual_fake = sum(r["VisualTruth"] == 1 for r in matched)

    fused_real = sum(r["FusedTruth"] == 0 for r in matched)
    fused_fake = sum(r["FusedTruth"] == 1 for r in matched)

    print("\nGround truth distribution:")
    print(f"Visual real: {visual_real}")
    print(f"Visual fake: {visual_fake}")
    print(f"Fused real: {fused_real}")
    print(f"Fused fake: {fused_fake}")

    if (visual_real, visual_fake) != (120, 120):
        raise RuntimeError("Unexpected visual label distribution.")

    if (fused_real, fused_fake) != (102, 138):
        raise RuntimeError("Unexpected fused label distribution.")

    rows = []
    completed = set()

    # Resume previously completed successful analyses.
    if output_csv.exists():
        old = pd.read_csv(output_csv, keep_default_na=False)
        old = old[old["Status"] == "OK"]
        rows = old.to_dict("records")
        completed = set(old["VideoID"])

        valid_ids = {r["VideoID"] for r in matched}

        if not completed.issubset(valid_ids):
            raise RuntimeError("Existing CSV belongs to another dataset.")

        if len(completed) != len(rows):
            raise RuntimeError("Duplicate results in existing CSV.")

        print(f"\nResuming: {len(completed)} completed videos")

    session = requests.Session()

    for i, item in enumerate(matched, 1):

        if item["VideoID"] in completed:
            continue

        video = item["path"]

        result = {
            key: value
            for key, value in item.items()
            if key != "path"
        }

        start = time.perf_counter()

        try:
            with video.open("rb") as file:
                response = session.post(
                    args.url,
                    files={
                        "file": (
                            video.name,
                            file,
                            "video/mp4",
                        )
                    },
                    timeout=300,
                )

            elapsed = time.perf_counter() - start

            response.raise_for_status()
            data = response.json()

            verdict = data["verdict"]

            if verdict not in VALID_VERDICTS:
                raise ValueError(f"Unexpected verdict: {verdict}")

            result.update({
                "VisualScore": data.get("visual_score"),
                "AudioScore": data.get("audio_score"),
                "Verdict": verdict,
                "Cached": data.get("cached", False),
                "LatencySeconds": round(elapsed, 4),
                "Status": "OK",
                "Warnings": json.dumps(
                    data.get("analysis_warnings", [])
                ),
                "Error": "",
            })

            print(
                f"[{i}/240] {verdict} | "
                f"Visual={result['VisualScore']} | "
                f"Audio={result['AudioScore']} | "
                f"{elapsed:.2f}s",
                flush=True,
            )

        except Exception as exc:
            result.update({
                "VisualScore": None,
                "AudioScore": None,
                "Verdict": "",
                "Cached": False,
                "LatencySeconds": round(
                    time.perf_counter() - start, 4
                ),
                "Status": "FAILED",
                "Warnings": "",
                "Error": str(exc),
            })

            print(
                f"[{i}/240] FAILED: {exc}",
                flush=True,
            )

        rows.append(result)

        # Save progress after every video.
        pd.DataFrame(rows).to_csv(
            output_csv,
            index=False,
            encoding="utf-8",
        )

    df = pd.DataFrame(rows)
    valid = df[df["Status"] == "OK"].copy()

    summary = {
        "TotalVideos": len(matched),
        "Successful": len(valid),
        "Failed": len(matched) - len(valid),
        "VisualGroundTruth": {
            "Real": visual_real,
            "Fake": visual_fake,
        },
        "FusedGroundTruth": {
            "Real": fused_real,
            "Fake": fused_fake,
        },
    }

    if valid.empty:
        print("No successful predictions.")
        return

    # Three-class verdict distribution.
    summary["VerdictCounts"] = {
        verdict: int((valid["Verdict"] == verdict).sum())
        for verdict in sorted(VALID_VERDICTS)
    }

    # Strict: only Likely Fake is positive.
    strict = (
        valid["Verdict"] == "Likely Fake"
    ).astype(int)

    # Screening: Suspicious and Likely Fake are positive.
    screening = (
        valid["Verdict"] != "Likely Authentic"
    ).astype(int)

    # Primary evaluation: audio OR visual manipulation.
    summary["Fused_Strict"] = calculate_metrics(
        valid["FusedTruth"].astype(int),
        strict,
    )

    summary["Fused_Screening"] = calculate_metrics(
        valid["FusedTruth"].astype(int),
        screening,
    )

    # Secondary comparison using original visual labels.
    summary["VisualLabels_Strict"] = calculate_metrics(
        valid["VisualTruth"].astype(int),
        strict,
    )

    summary["VisualLabels_Screening"] = calculate_metrics(
        valid["VisualTruth"].astype(int),
        screening,
    )

    # Latency of requests that did not use the cache.
    uncached = valid[
        valid["Cached"].astype(str).str.lower() == "false"
    ]

    if not uncached.empty:
        latency = uncached["LatencySeconds"].astype(float)

        summary["UncachedLatencySeconds"] = {
            "Count": len(latency),
            "Mean": float(latency.mean()),
            "Median": float(latency.median()),
            "Min": float(latency.min()),
            "Max": float(latency.max()),
            "P95": float(latency.quantile(0.95)),
        }

    summary["RequestsWithWarnings"] = int(
        (valid["Warnings"].astype(str) != "[]").sum()
    )

    summary["CompleteEvaluation"] = (
        len(valid) == len(matched)
    )

    output_json.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print("\n========== FINAL RESULTS ==========")
    print(json.dumps(summary, indent=4))

    print(f"\nCSV saved to: {output_csv}")
    print(f"JSON saved to: {output_json}")

    if len(valid) != len(matched):
        print(
            "\nWARNING: Evaluation incomplete. "
            "Metrics are based only on successful requests."
        )


if __name__ == "__main__":
    main()
