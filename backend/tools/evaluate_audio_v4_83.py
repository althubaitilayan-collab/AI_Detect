
import argparse
import subprocess
import tempfile
import sys
from pathlib import Path

import librosa
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app import audio_model as am


def extract_audio(video_path, wav_path):
    result = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-y", "-v", "error",
            "-i", str(video_path),
            "-vn", "-ac", "1", "-ar", "16000",
            "-acodec", "pcm_s16le", str(wav_path),
        ],
        capture_output=True,
    )
    return (
        result.returncode == 0
        and wav_path.exists()
        and wav_path.stat().st_size > 44
    )


def evaluate(manifest_path, output_path):
    data = pd.read_csv(manifest_path)

    results = []

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_dir = Path(temp_dir)

        for index, row in data.iterrows():
            video = Path(row["VideoPath"])
            wav = temp_dir / "audio.wav"

            print(f"[{index + 1}/{len(data)}] {video.name}")

            if not extract_audio(video, wav):
                results.append({
                    "VideoID": row["VideoID"],
                    "Category": row["Category"],
                    "TrueLabel": int(row["AudioLabel"]),
                    "Score": None,
                    "Status": "Extraction Failed",
                })
                continue

            try:
                score = am._predict_sync(str(wav), version="v4")

                results.append({
                    "VideoID": row["VideoID"],
                    "Category": row["Category"],
                    "TrueLabel": int(row["AudioLabel"]),
                    "Score": score,
                    "Status": "OK" if score is not None else "No Usable Audio",
                })

            except Exception as error:
                results.append({
                    "VideoID": row["VideoID"],
                    "Category": row["Category"],
                    "TrueLabel": int(row["AudioLabel"]),
                    "Score": None,
                    "Status": f"Prediction Failed: {error}",
                })

            wav.unlink(missing_ok=True)

    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    valid = df.dropna(subset=["Score"]).copy()

    print("\n========== EVALUATION SUMMARY ==========")
    print(f"Total videos: {len(df)}")
    print(f"Successful predictions: {len(valid)}")
    print(f"Failed / missing: {len(df) - len(valid)}")

    if valid.empty:
        print("No valid predictions. Cannot calculate metrics.")
        return

    y_true = valid["TrueLabel"].astype(int)
    scores = valid["Score"].astype(float)

    for threshold in (0.5, 0.7, 0.769, 0.364):
        y_pred = (scores >= threshold).astype(int)

        print(f"\n--- Threshold: {threshold} ---")
        print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
        print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
        print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.4f}")
        print(f"F1-score:  {f1_score(y_true, y_pred, zero_division=0):.4f}")
        print("Confusion Matrix:")
        print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--output",
        default="backend/audio_v4_eval_83.csv",
    )
    args = parser.parse_args()

    evaluate(args.manifest, args.output)
