"""Data validation, schema verification, and leakage guard utilities."""

from __future__ import annotations

from typing import Iterable
import numpy as np
import pandas as pd


def validate_no_leakage(
    feature_cols: Iterable[str],
    blocklist: Iterable[str],
) -> None:
    """Assert that no metadata, identifier, or ground-truth column enters features."""
    bad = sorted(set(feature_cols).intersection(set(blocklist)))
    if bad:
        raise ValueError(f"Leakage detected! Blocked columns present in feature set: {bad}")


def validate_splits_disjoint(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    group_col: str,
) -> dict[str, int]:
    """Assert strictly zero group overlap across train, validation, and test splits."""
    g_tr = set(train_df[group_col].unique())
    g_va = set(val_df[group_col].unique())
    g_te = set(test_df[group_col].unique())

    if g_tr & g_va:
        raise AssertionError(f"Group overlap between train and val on {group_col}: {g_tr & g_va}")
    if g_tr & g_te:
        raise AssertionError(f"Group overlap between train and test on {group_col}: {g_tr & g_te}")
    if g_va & g_te:
        raise AssertionError(f"Group overlap between val and test on {group_col}: {g_va & g_te}")

    return {"train_groups": len(g_tr), "val_groups": len(g_va), "test_groups": len(g_te)}


def validate_labels_binary(df: pd.DataFrame, label_col: str = "label") -> None:
    """Assert labels are strictly verified binary {0, 1} with no NaNs or unexpected classes."""
    if df[label_col].isna().any():
        raise AssertionError("NaN values found in label column.")
    uniq = set(df[label_col].unique().tolist())
    if not uniq.issubset({0, 1}):
        raise AssertionError(f"Unexpected label values {uniq}; expected subset of {{0, 1}}.")
    if "label_verified" in df.columns and not (df["label_verified"] == 1).all():
        raise AssertionError("Unverified rows (label_verified != 1) present in supervised dataset.")


def validate_feature_matrix(X: pd.DataFrame | np.ndarray, context: str = "") -> None:
    """Assert no NaN or Inf values remain in preprocessed model inputs."""
    arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
    if np.isnan(arr).any():
        raise AssertionError(f"NaN values detected in feature matrix ({context}).")
    if np.isinf(arr).any():
        raise AssertionError(f"Inf values detected in feature matrix ({context}).")
