"""Phase 4 — Reusable Preprocessing, Scaling, and Sequence Construction.

Strictly fits imputers and scalers on TRAINING data only to guarantee zero
validation/test leakage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.data_validation import (
    validate_feature_matrix,
    validate_labels_binary,
    validate_no_leakage,
)


def fit_and_save_preprocessor(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    leakage_blocklist: list[str],
    out_dir: str | Path,
    tag: str = "full",
) -> Pipeline:
    """Fit median imputer + RobustScaler strictly on train_df and persist."""
    validate_no_leakage(feature_cols, leakage_blocklist)
    validate_labels_binary(train_df)

    X_train = train_df[feature_cols].to_numpy(dtype=np.float64)
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    X_scaled = pipe.fit_transform(X_train)
    validate_feature_matrix(X_scaled, context=f"fit_{tag}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out_path / f"preprocessor_{tag}.joblib")
    with open(out_path / f"preprocessing_config_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "tag": tag,
                "feature_cols": feature_cols,
                "n_features": len(feature_cols),
                "train_rows_fitted": int(len(train_df)),
                "imputer_strategy": "median",
                "scaler": "RobustScaler",
            },
            f,
            indent=2,
        )
    return pipe


def transform_features(
    df: pd.DataFrame,
    feature_cols: list[str],
    pipe: Pipeline,
    context: str = "",
) -> np.ndarray:
    """Transform a split using an already train-fitted preprocessor."""
    X = df[feature_cols].to_numpy(dtype=np.float64)
    X_t = np.clip(pipe.transform(X), -20.0, 20.0)
    validate_feature_matrix(X_t, context=context)
    return X_t.astype(np.float32)


def build_causal_sequences(
    df: pd.DataFrame,
    X_scaled: np.ndarray,
    seq_len: int = 20,
    group_col: str = "scenario_uid",
    time_col: str = "t_rel_s",
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal sliding-window sequences (past seq_len epochs -> label at t).

    Never crosses group boundaries and never peeks into future epochs.
    For initial epochs where history < seq_len, left-pads with the earliest epoch in group.
    Returns (X_seq [N, seq_len, F], y [N], row_indices [N]).
    """
    df_work = df.copy()
    df_work["_orig_pos"] = np.arange(len(df_work))
    df_work = df_work.sort_values([group_col, time_col])

    seqs: list[np.ndarray] = []
    ys: list[int] = []
    orig_indices: list[int] = []

    for _, grp in df_work.groupby(group_col, sort=False):
        pos = grp["_orig_pos"].to_numpy()
        Xg = X_scaled[pos]
        yg = grp["label"].to_numpy(dtype=np.int64)
        n = len(grp)
        for i in range(0, n, stride):
            start = i - seq_len + 1
            if start >= 0:
                window = Xg[start : i + 1]
            else:
                pad_n = -start
                pad = np.repeat(Xg[0:1], pad_n, axis=0)
                window = np.vstack([pad, Xg[0 : i + 1]])
            seqs.append(window)
            ys.append(int(yg[i]))
            orig_indices.append(int(pos[i]))

    return (
        np.asarray(seqs, dtype=np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(orig_indices, dtype=np.int64),
    )
