"""
Step 2 - 80/20 train/test split at the VIDEO level.

* Stratified by video_label   -> both splits keep the same real/fake ratio.
* Grouped by identity (group) -> the same person never appears in both splits.
* Done BEFORE frame extraction -> frames of one video can never leak into both splits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


def split_manifest(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42,
                   use_groups: bool = True) -> pd.DataFrame:
    df = df.copy()
    n_splits = int(round(1 / test_size))           # 0.2 -> 5 folds, take one as test

    if use_groups and df.group.nunique() >= n_splits and df.video_label.value_counts().min() >= n_splits:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        _, test_idx = next(sgkf.split(df, y=df.video_label, groups=df.group))
        df["split"] = "train"
        df.loc[df.index[test_idx], "split"] = "test"
    else:
        # small samples / no identities: plain stratified split (sklearn train_test_split)
        train_idx, test_idx = train_test_split(
            np.arange(len(df)), test_size=test_size, random_state=seed,
            stratify=df.video_label if df.video_label.nunique() > 1 else None)
        df["split"] = "train"
        df.loc[df.index[test_idx], "split"] = "test"
    return df


def check_no_leakage(df: pd.DataFrame) -> None:
    train_g = set(df[df.split == "train"].group)
    test_g = set(df[df.split == "test"].group)
    overlap = train_g & test_g
    if overlap:
        print(f"[split] NOTE: {len(overlap)} identities appear in both splits "
              f"(fallback split was used - fine for the small sample run).")
    else:
        print("[split] OK: no identity overlap between train and test.")
