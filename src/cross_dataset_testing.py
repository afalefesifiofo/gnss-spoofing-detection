"""Phase 7 — Cross-Dataset Generalization (Zero-Shot Transfer on Canonical Features).

Uses ONLY CANONICAL_FEATURES (28 single-receiver kinematic and signal-quality
features with identical physical semantics and units across MARSIM and Android GNSS).
Never retrains or tunes hyperparameters/thresholds on the target dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.data_validation import validate_labels_binary, validate_no_leakage
from src.evaluation import compute_classification_metrics, tune_threshold_on_val
from src.feature_engineering import CANONICAL_FEATURES
from src.preprocessing import build_causal_sequences, fit_and_save_preprocessor, transform_features
from src.train_deep_learning import SequenceRNN, TabularMLP, _predict_probs, _train_torch_model


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _evaluate_transfer_direction(
    src_name: str,
    src_cfg: dict[str, Any],
    tgt_name: str,
    tgt_cfg: dict[str, Any],
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Train canonical-feature models on source train/val and evaluate zero-shot on target test."""
    seed = int(src_cfg["training"]["random_seed"])
    src_dir = Path(src_cfg["output_dir"])
    tgt_dir = Path(tgt_cfg["output_dir"])

    src_tr = pd.read_csv(src_dir / "train.csv")
    src_va = pd.read_csv(src_dir / "validation.csv")
    tgt_te = pd.read_csv(tgt_dir / "test.csv")

    for p in (src_tr, src_va, tgt_te):
        validate_labels_binary(p)
    validate_no_leakage(CANONICAL_FEATURES, src_cfg["features"]["leakage_blocklist"])
    validate_no_leakage(CANONICAL_FEATURES, tgt_cfg["features"]["leakage_blocklist"])

    pipe = fit_and_save_preprocessor(
        src_tr, CANONICAL_FEATURES, src_cfg["features"]["leakage_blocklist"], out_dir, tag=f"{src_name}_to_{tgt_name}"
    )
    X_tr = transform_features(src_tr, CANONICAL_FEATURES, pipe, f"{src_name}_tr")
    X_va = transform_features(src_va, CANONICAL_FEATURES, pipe, f"{src_name}_va")
    X_te = transform_features(tgt_te, CANONICAL_FEATURES, pipe, f"{tgt_name}_te")

    y_tr = src_tr["label"].to_numpy(dtype=int)
    y_va = src_va["label"].to_numpy(dtype=int)
    y_te = tgt_te["label"].to_numpy(dtype=int)
    pos_w = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

    rows: list[dict[str, Any]] = []

    def _eval(model_name: str, p_va: np.ndarray, p_te: np.ndarray) -> None:
        thresh = tune_threshold_on_val(y_va, p_va)
        m_src_val = compute_classification_metrics(y_va, p_va, threshold=thresh, df_meta=src_va, compute_ci=False)
        m_tgt = compute_classification_metrics(y_te, p_te, threshold=thresh, df_meta=tgt_te, compute_ci=True)
        rows.append(
            {
                "direction": f"{src_name} -> {tgt_name}",
                "source_dataset": src_name,
                "target_dataset": tgt_name,
                "model": model_name,
                "threshold_from_source_val": thresh,
                "source_val_f1": m_src_val["f1"],
                "source_val_auc": m_src_val["roc_auc"],
                **{f"target_{k}": v for k, v in m_tgt.items()},
            }
        )

    # 1. Logistic Regression
    lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500, random_state=seed)
    lr.fit(X_tr, y_tr)
    _eval("LogisticRegression", lr.predict_proba(X_va)[:, 1], lr.predict_proba(X_te)[:, 1])

    # 2. Random Forest
    rf = RandomForestClassifier(n_estimators=150, max_depth=12, class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    rf.fit(X_tr, y_tr)
    _eval("RandomForest", rf.predict_proba(X_va)[:, 1], rf.predict_proba(X_te)[:, 1])

    # 3. XGBoost
    xgb = XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.08, subsample=0.85, colsample_bytree=0.85,
        scale_pos_weight=pos_w, eval_metric="aucpr", n_jobs=4, random_state=seed
    )
    xgb.fit(X_tr, y_tr)
    _eval("XGBoost", xgb.predict_proba(X_va)[:, 1], xgb.predict_proba(X_te)[:, 1])

    # 4. LightGBM
    lgb = LGBMClassifier(
        n_estimators=200, num_leaves=31, learning_rate=0.08, scale_pos_weight=pos_w,
        n_jobs=4, random_state=seed, verbose=-1
    )
    lgb.fit(X_tr, y_tr)
    _eval("LightGBM", lgb.predict_proba(X_va)[:, 1], lgb.predict_proba(X_te)[:, 1])

    # 5. Isolation Forest (authentic source train only)
    iso = IsolationForest(n_estimators=200, contamination="auto", n_jobs=-1, random_state=seed)
    iso.fit(X_tr[y_tr == 0])
    s_tr = -iso.decision_function(X_tr)
    s_va = -iso.decision_function(X_va)
    s_te = -iso.decision_function(X_te)
    med = float(np.median(s_tr[y_tr == 0]))
    iqr = float(np.percentile(s_tr[y_tr == 0], 75) - np.percentile(s_tr[y_tr == 0], 25) + 1e-4)
    sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    _eval("IsolationForest", sig((s_va - med) / iqr - 1.5), sig((s_te - med) / iqr - 1.5))

    # 6. MLP & LSTM on canonical features
    seq_len = int(src_cfg["features"].get("sequence_length", 20))
    X_tr_seq, y_tr_seq, tr_idx = build_causal_sequences(src_tr, X_tr, seq_len=seq_len)
    X_va_seq, y_va_seq, va_idx = build_causal_sequences(src_va, X_va, seq_len=seq_len)
    X_te_seq, y_te_seq, te_idx = build_causal_sequences(tgt_te, X_te, seq_len=seq_len)

    max_seq = src_cfg["training"].get("dl_train_max_sequences")
    if max_seq and len(X_tr_seq) > int(max_seq):
        rng = np.random.default_rng(seed)
        sub = np.sort(rng.choice(len(X_tr_seq), size=int(max_seq), replace=False))
        X_tr_s_fit, y_tr_s_fit = X_tr_seq[sub], y_tr_seq[sub]
        X_tr_t_fit, y_tr_t_fit = X_tr[tr_idx][sub], y_tr[tr_idx][sub]
    else:
        X_tr_s_fit, y_tr_s_fit = X_tr_seq, y_tr_seq
        X_tr_t_fit, y_tr_t_fit = X_tr, y_tr

    tmp_dir = out_dir / f"{src_name}_to_{tgt_name}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cfg_dl = dict(src_cfg)
    cfg_dl["training"] = dict(src_cfg["training"], max_dl_epochs=20, early_stopping_patience=5)

    mlp, _, _ = _train_torch_model(
        "MLP_canon", TabularMLP(len(CANONICAL_FEATURES)), X_tr_t_fit, y_tr_t_fit, X_va, y_va, cfg_dl, tmp_dir, tmp_dir
    )
    _eval("MLP", _predict_probs(mlp, X_va), _predict_probs(mlp, X_te))

    lstm, _, _ = _train_torch_model(
        "LSTM_canon", SequenceRNN(len(CANONICAL_FEATURES), "LSTM"), X_tr_s_fit, y_tr_s_fit, X_va_seq, y_va_seq, cfg_dl, tmp_dir, tmp_dir
    )
    p_va_l = _predict_probs(lstm, X_va_seq)
    p_te_l = _predict_probs(lstm, X_te_seq)
    thresh_l = tune_threshold_on_val(y_va_seq, p_va_l)
    m_src_l = compute_classification_metrics(y_va_seq, p_va_l, threshold=thresh_l, df_meta=src_va.iloc[va_idx], compute_ci=False)
    m_tgt_l = compute_classification_metrics(y_te_seq, p_te_l, threshold=thresh_l, df_meta=tgt_te.iloc[te_idx], compute_ci=True)
    rows.append(
        {
            "direction": f"{src_name} -> {tgt_name}",
            "source_dataset": src_name,
            "target_dataset": tgt_name,
            "model": "LSTM",
            "threshold_from_source_val": thresh_l,
            "source_val_f1": m_src_l["f1"],
            "source_val_auc": m_src_l["roc_auc"],
            **{f"target_{k}": v for k, v in m_tgt_l.items()},
        }
    )

    return rows


def run_cross_dataset_experiments(
    rich_cfg_path: str = "configs/rich_config.yaml",
    small_cfg_path: str = "configs/small_config.yaml",
) -> list[dict[str, Any]]:
    """Run bidirectional zero-shot cross-dataset evaluation."""
    rich_cfg = _load_yaml(rich_cfg_path)
    small_cfg = _load_yaml(small_cfg_path)
    out_dir = Path("results/cross_dataset")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows_ab = _evaluate_transfer_direction("MARSIM_A", rich_cfg, "Android_B", small_cfg, out_dir)
    rows_ba = _evaluate_transfer_direction("Android_B", small_cfg, "MARSIM_A", rich_cfg, out_dir)
    all_rows = rows_ab + rows_ba

    with open(out_dir / "cross_dataset_metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)
    pd.DataFrame(all_rows).to_csv(out_dir / "cross_dataset_summary.csv", index=False)
    return all_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rich-config", default="configs/rich_config.yaml")
    parser.add_argument("--small-config", default="configs/small_config.yaml")
    args = parser.parse_args()
    rows = run_cross_dataset_experiments(args.rich_config, args.small_config)
    for r in rows:
        print(f"{r['direction']:24s} | {r['model']:18s} | Tgt F1={r['target_f1']:.4f} | Tgt Recall={r['target_recall']:.4f} | Tgt FPR={r['target_fpr']:.4f} | Tgt AUC={r['target_roc_auc']:.4f}")
