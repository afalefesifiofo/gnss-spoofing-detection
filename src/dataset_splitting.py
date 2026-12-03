"""Phase 5 — Leakage-Free Group-Based Train / Validation / Test Splitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedShuffleSplit

from src.data_validation import validate_labels_binary, validate_splits_disjoint
from src.feature_engineering import engineer_android_features, engineer_marsim_features


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def split_dataset_by_group(
    df: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split dataframe into disjoint group-based train/val/test sets."""
    validate_labels_binary(df)
    split_cfg = cfg["splitting"]
    group_col = split_cfg["group_col"]

    if "train_groups" in split_cfg:
        tr_g = set(split_cfg["train_groups"])
        va_g = set(split_cfg["val_groups"])
        te_g = set(split_cfg["test_groups"])
        train_df = df[df[group_col].isin(tr_g)].copy()
        val_df = df[df[group_col].isin(va_g)].copy()
        test_df = df[df[group_col].isin(te_g)].copy()
    else:
        strat_col = split_cfg.get("stratify_col")
        seed = int(split_cfg.get("random_seed", 42))
        train_ratio = float(split_cfg.get("train_ratio", 0.70))
        val_ratio = float(split_cfg.get("val_ratio", 0.15))
        test_ratio = float(split_cfg.get("test_ratio", 0.15))

        grp_df = df.groupby(group_col, as_index=False).first()[[group_col] + ([strat_col] if strat_col else [])]
        y_strat = grp_df[strat_col] if strat_col else None

        sss1 = StratifiedShuffleSplit(
            n_splits=1, test_size=(val_ratio + test_ratio), random_state=seed
        )
        tr_idx, tmp_idx = next(sss1.split(grp_df, y_strat))
        tmp_df = grp_df.iloc[tmp_idx].reset_index(drop=True)
        rel_test = test_ratio / (val_ratio + test_ratio)
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
        va_rel, te_rel = next(sss2.split(tmp_df, tmp_df[strat_col] if strat_col else None))

        tr_g = set(grp_df.iloc[tr_idx][group_col])
        va_g = set(tmp_df.iloc[va_rel][group_col])
        te_g = set(tmp_df.iloc[te_rel][group_col])

        train_df = df[df[group_col].isin(tr_g)].copy()
        val_df = df[df[group_col].isin(va_g)].copy()
        test_df = df[df[group_col].isin(te_g)].copy()

    group_counts = validate_splits_disjoint(train_df, val_df, test_df, group_col)

    def _stats(part: pd.DataFrame) -> dict[str, Any]:
        n = len(part)
        n1 = int((part["label"] == 1).sum())
        n0 = int((part["label"] == 0).sum())
        return {
            "rows": int(n),
            "groups": int(part[group_col].nunique()),
            "scenarios": int(part["scenario_uid"].nunique()) if "scenario_uid" in part.columns else int(part[group_col].nunique()),
            "authentic_0": n0,
            "spoofed_1": n1,
            "spoofed_rate": float(n1 / n) if n else 0.0,
        }

    report = {
        "dataset": cfg["dataset_name"],
        "group_col": group_col,
        "disjoint_group_check": "PASSED",
        "group_counts": group_counts,
        "splits": {
            "train": _stats(train_df),
            "validation": _stats(val_df),
            "test": _stats(test_df),
        },
        "group_lists": {
            "train": sorted(map(str, tr_g))[:20] if len(tr_g) > 20 else sorted(map(str, tr_g)),
            "validation": sorted(map(str, va_g))[:20] if len(va_g) > 20 else sorted(map(str, va_g)),
            "test": sorted(map(str, te_g))[:20] if len(te_g) > 20 else sorted(map(str, te_g)),
        },
    }
    return train_df, val_df, test_df, report


def run_splitting(
    rich_cfg_path: str = "configs/rich_config.yaml",
    small_cfg_path: str = "configs/small_config.yaml",
) -> dict[str, Any]:
    """Engineer features from audited datasets and create train/val/test CSVs."""
    rich_cfg = _load_yaml(rich_cfg_path)
    small_cfg = _load_yaml(small_cfg_path)

    # Dataset A: MARSIM
    rich_dir = Path(rich_cfg["output_dir"])
    df_rich_raw = pd.read_csv(rich_dir / "marsim_audited.csv")
    df_rich_feat, rich_fcols = engineer_marsim_features(df_rich_raw)
    tr_r, va_r, te_r, rep_r = split_dataset_by_group(df_rich_feat, rich_cfg)
    rep_r["feature_cols"] = rich_fcols
    tr_r.to_csv(rich_dir / "train.csv", index=False)
    va_r.to_csv(rich_dir / "validation.csv", index=False)
    te_r.to_csv(rich_dir / "test.csv", index=False)
    with open(rich_dir / "split_report.json", "w", encoding="utf-8") as f:
        json.dump(rep_r, f, indent=2)

    # Dataset B: Android GNSS
    small_dir = Path(small_cfg["output_dir"])
    df_small_raw = pd.read_csv(small_dir / "android_audited.csv")
    df_small_feat, small_fcols = engineer_android_features(df_small_raw)
    tr_s, va_s, te_s, rep_s = split_dataset_by_group(df_small_feat, small_cfg)
    rep_s["feature_cols"] = small_fcols
    tr_s.to_csv(small_dir / "train.csv", index=False)
    va_s.to_csv(small_dir / "validation.csv", index=False)
    te_s.to_csv(small_dir / "test.csv", index=False)
    with open(small_dir / "split_report.json", "w", encoding="utf-8") as f:
        json.dump(rep_s, f, indent=2)

    return {"rich_dataset": rep_r, "small_dataset": rep_s}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rich-config", default="configs/rich_config.yaml")
    parser.add_argument("--small-config", default="configs/small_config.yaml")
    args = parser.parse_args()
    out = run_splitting(args.rich_config, args.small_config)
    print(json.dumps({k: v["splits"] for k, v in out.items()}, indent=2))
