from pathlib import Path
import sys
import csv
import os 
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VISUAL_DIR = ROOT / "models" / "visual" / "member2_final"
sys.path.insert(0, str(VISUAL_DIR))

from member2_visual_inference import VisualDeepfakeDetector

TEST_DIR = Path(
    os.environ.get(
        "AI_DETECTOR_TEST_DIR",
        ROOT / "data" / "frames" / "test"
    )
)
WEIGHTS = VISUAL_DIR / "member2_efficientnet_b4_state_dict.pth"
OUTPUT_CSV = ROOT / "backend" / "visual_test_results.csv"
MAX_FRAMES = 16
THRESHOLDS = (0.3, 0.5, 0.7)


def auc_score(labels, scores):
    """Calculate ROC-AUC using pairwise ranking; ties count as 0.5."""
    positives = [s for y, s in zip(labels, scores) if y == 1]
    negatives = [s for y, s in zip(labels, scores) if y == 0]
    if not positives or not negatives:
        return float("nan")
    wins = sum(
        1.0 if p > n else 0.5 if p == n else 0.0
        for p in positives for n in negatives
    )
    return wins / (len(positives) * len(negatives))


def calculate_metrics(labels, predictions):
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def main():
    if not TEST_DIR.is_dir():
        raise FileNotFoundError(f"Test directory not found: {TEST_DIR}")
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Model weights not found: {WEIGHTS}")

    detector = VisualDeepfakeDetector(WEIGHTS)
    rows = []
    errors = []

    for class_name, true_label in (("real", 0), ("fake", 1)):
        class_dir = TEST_DIR / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Class directory not found: {class_dir}")

        video_dirs = sorted(p for p in class_dir.iterdir() if p.is_dir())
        print(f"\n{class_name}: found {len(video_dirs)} video folders")

        for index, video_dir in enumerate(video_dirs, start=1):
            frames = sorted(
                p for p in video_dir.iterdir()
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg")
            )[:MAX_FRAMES]

            try:
                if not frames:
                    raise ValueError("No JPG frames found")

                result = detector.predict_video_frames(
                    frames, max_frames=MAX_FRAMES
                )
                score = float(result["fake_probability"])
                prediction = 1 if score >= 0.5 else 0

                rows.append({
                    "video_folder": video_dir.name,
                    "true_label": true_label,
                    "true_class": class_name,
                    "fake_probability": score,
                    "predicted_label": prediction,
                    "predicted_class": "fake" if prediction else "real",
                    "correct": prediction == true_label,
                    "frames_used": result["n_frames"],
                    "error": "",
                })
            except Exception as exc:
                message = str(exc).replace("\n", " ")
                errors.append((video_dir.name, message))
                rows.append({
                    "video_folder": video_dir.name,
                    "true_label": true_label,
                    "true_class": class_name,
                    "fake_probability": "",
                    "predicted_label": "",
                    "predicted_class": "",
                    "correct": "",
                    "frames_used": len(frames),
                    "error": message,
                })

            if index % 25 == 0 or index == len(video_dirs):
                print(f"  Processed {index}/{len(video_dirs)}")

    valid_rows = [r for r in rows if r["error"] == ""]
    if not valid_rows:
        raise RuntimeError("No videos were evaluated successfully.")

    labels = [int(r["true_label"]) for r in valid_rows]
    scores = [float(r["fake_probability"]) for r in valid_rows]

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "video_folder", "true_label", "true_class", "fake_probability",
        "predicted_label", "predicted_class", "correct", "frames_used", "error"
    ]
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\n========== VISUAL MODEL TEST RESULTS ==========")
    print(f"Videos evaluated successfully: {len(valid_rows)}")
    print(f"Videos with errors: {len(errors)}")
    print(f"Real videos: {sum(y == 0 for y in labels)}")
    print(f"Fake videos: {sum(y == 1 for y in labels)}")
    print(f"ROC-AUC: {auc_score(labels, scores):.4f}")

    for threshold in THRESHOLDS:
        predictions = [1 if score >= threshold else 0 for score in scores]
        metrics = calculate_metrics(labels, predictions)
        print(f"\n--- Threshold = {threshold:.1f} ---")
        print(f"Accuracy:    {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        print(f"Precision:   {metrics['precision']:.4f}")
        print(f"Recall:      {metrics['recall']:.4f}")
        print(f"F1-score:    {metrics['f1']:.4f}")
        print(f"Specificity: {metrics['specificity']:.4f}")
        print("Confusion Matrix:")
        print(f"                 Predicted Real   Predicted Fake")
        print(f"Actual Real      {metrics['tn']:>13}   {metrics['fp']:>14}")
        print(f"Actual Fake      {metrics['fn']:>13}   {metrics['tp']:>14}")

    print(f"\nCSV saved to: {OUTPUT_CSV}")
    if errors:
        print("\nFirst errors:")
        for name, message in errors[:10]:
            print(f"  {name}: {message}")


if __name__ == "__main__":
    main()
