"""Phase 8 — Comprehensive Evaluation Metrics & Subgroup/Latency Analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Compute 95% bootstrap confidence intervals for ROC-AUC and F1."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n < 20 or len(np.unique(y_true)) < 2:
        return {"roc_auc_ci95": [float("nan"), float("nan")], "f1_ci95": [float("nan"), float("nan")]}

    aucs, f1s = [], []
    # Subsample bootstrap index size for very large test sets (>50k) for speed
    m = min(n, 20000)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=m)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(float(roc_auc_score(yt, y_prob[idx])))
        f1s.append(float(f1_score(yt, y_pred[idx], zero_division=0)))

    if not aucs:
        return {"roc_auc_ci95": [float("nan"), float("nan")], "f1_ci95": [float("nan"), float("nan")]}
    return {
        "roc_auc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "f1_ci95": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    df_meta: pd.DataFrame | None = None,
    compute_ci: bool = True,
) -> dict[str, Any]:
    """Compute full binary classification + maritime spoofing operational metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    has_both = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both else float("nan")
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both else float("nan")

    # False alarms per hour (both MARSIM and Android aligned at 1 Hz = 1 s/epoch)
    total_auth_sec = float(tn + fp)
    fa_per_hour = float((fp / total_auth_sec) * 3600.0) if total_auth_sec > 0 else 0.0

    metrics: dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "n_authentic": int(tn + fp),
        "n_spoofed": int(tp + fn),
        "threshold": float(threshold),
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "specificity": spec,
        "fpr": fpr,
        "fnr": fnr,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "false_alarms_per_hour": fa_per_hour,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }

    if compute_ci:
        metrics.update(_bootstrap_ci(y_true, y_prob, y_pred))

    if df_meta is not None and "scenario_uid" in df_meta.columns and "t_rel_s" in df_meta.columns:
        lat_info = compute_detection_latency(df_meta, y_true, y_pred)
        metrics.update(lat_info)

    return metrics


def compute_detection_latency(
    df_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute attack detection delay (s) across attacked recording scenarios."""
    work = df_meta[["scenario_uid", "t_rel_s"]].copy()
    work["y_true"] = y_true
    work["y_pred"] = y_pred
    work = work.sort_values(["scenario_uid", "t_rel_s"])

    latencies: list[float] = []
    n_attacked_scenarios = 0
    n_detected_scenarios = 0

    for _, grp in work.groupby("scenario_uid", sort=False):
        atk = grp[grp["y_true"] == 1]
        if len(atk) == 0:
            continue
        n_attacked_scenarios += 1
        t_onset = float(atk["t_rel_s"].iloc[0])
        det = atk[atk["y_pred"] == 1]
        if len(det) > 0:
            n_detected_scenarios += 1
            t_det = float(det["t_rel_s"].iloc[0])
            latencies.append(max(0.0, t_det - t_onset))

    return {
        "attacked_scenarios": int(n_attacked_scenarios),
        "detected_attack_scenarios": int(n_detected_scenarios),
        "scenario_detection_rate": (
            float(n_detected_scenarios / n_attacked_scenarios)
            if n_attacked_scenarios > 0
            else float("nan")
        ),
        "mean_detection_latency_s": float(np.mean(latencies)) if latencies else float("nan"),
        "median_detection_latency_s": float(np.median(latencies)) if latencies else float("nan"),
    }


def evaluate_subgroups(
    df_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    subgroup_col: str,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Evaluate metrics separately per attacker type, device, or scenario group."""
    if subgroup_col not in df_meta.columns:
        return []
    rows = []
    for val, idx in df_meta.groupby(subgroup_col).groups.items():
        pos = df_meta.index.get_indexer(idx)
        yt = y_true[pos]
        yp = y_prob[pos]
        m = compute_classification_metrics(yt, yp, threshold=threshold, df_meta=df_meta.iloc[pos], compute_ci=False)
        m["subgroup_col"] = subgroup_col
        m["subgroup"] = str(val)
        rows.append(m)
    return rows


def tune_threshold_on_val(y_val: np.ndarray, val_prob: np.ndarray) -> float:
    """Select F1-maximizing probability threshold strictly on validation predictions."""
    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.10, 0.90, 33):
        f1 = f1_score(y_val, (val_prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t
