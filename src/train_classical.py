"""Phase 6 & 7 — Classical ML, Unsupervised Anomaly, Physics & Hybrid Models."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.data_validation import validate_labels_binary, validate_no_leakage
from src.evaluation import (
    compute_classification_metrics,
    evaluate_subgroups,
    tune_threshold_on_val,
)
from src.feature_engineering import ANDROID_EXTRA_FEATURES, CANONICAL_FEATURES, MARSIM_EXTRA_FEATURES
from src.preprocessing import fit_and_save_preprocessor, transform_features


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _get_feature_cols(cfg: dict[str, Any]) -> list[str]:
    if cfg["dataset_name"] == "rich_dataset":
        return CANONICAL_FEATURES + MARSIM_EXTRA_FEATURES
    return CANONICAL_FEATURES + ANDROID_EXTRA_FEATURES


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _compute_physics_score(
    df: pd.DataFrame,
    auth_ref_stats: dict[str, tuple[float, float]],
    is_marsim: bool,
) -> np.ndarray:
    """Domain-physics navigation consistency score (higher = more anomalous).

    Fitted strictly on authentic training statistics (median, IQR).
    """
    cols = ["speed_residual_mps", "turn_rate_dps", "cn0_delta", "cn0_z_15", "accel_mps2"]
    if is_marsim:
        cols.extend(["inter_rx_dist_err_m", "utc_dt_err", "inter_rx_utc_diff"])
    else:
        cols.extend(["clock_bias_unc_log10", "pr_rate_std"])

    z_sum = np.zeros(len(df), dtype=np.float64)
    for c in cols:
        med, scale = auth_ref_stats[c]
        vals = np.abs(df[c].to_numpy(dtype=np.float64) - med) / max(scale, 1e-3)
        z_sum += np.clip(vals, 0.0, 15.0)
    return _sigmoid((z_sum / len(cols)) - 1.5)


def _causal_ema_per_group(
    df: pd.DataFrame, probs: np.ndarray, alpha: float = 0.65, group_col: str = "scenario_uid"
) -> np.ndarray:
    """Apply strictly causal exponential smoothing within each recording group."""
    out = np.empty_like(probs, dtype=np.float64)
    work = df[[group_col, "t_rel_s"]].copy()
    work["_pos"] = np.arange(len(df))
    work["_p"] = probs
    work = work.sort_values([group_col, "t_rel_s"])
    for _, grp in work.groupby(group_col, sort=False):
        p_arr = grp["_p"].to_numpy()
        pos_arr = grp["_pos"].to_numpy()
        ema = p_arr[0]
        out[pos_arr[0]] = ema
        for i in range(1, len(p_arr)):
            ema = alpha * p_arr[i] + (1.0 - alpha) * ema
            out[pos_arr[i]] = ema
    return out


def run_classical_experiments(cfg_path: str) -> dict[str, Any]:
    """Train, tune on val, and evaluate all classical + physics + hybrid models."""
    cfg = _load_yaml(cfg_path)
    seed = int(cfg["training"]["random_seed"])
    ds_dir = Path(cfg["output_dir"])
    models_dir = Path(cfg["models_dir"])
    results_dir = Path(cfg["results_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(ds_dir / "train.csv")
    val_df = pd.read_csv(ds_dir / "validation.csv")
    test_df = pd.read_csv(ds_dir / "test.csv")

    for part in (train_df, val_df, test_df):
        validate_labels_binary(part)

    feature_cols = _get_feature_cols(cfg)
    validate_no_leakage(feature_cols, cfg["features"]["leakage_blocklist"])

    pipe = fit_and_save_preprocessor(
        train_df, feature_cols, cfg["features"]["leakage_blocklist"], ds_dir, tag="full"
    )
    X_tr = transform_features(train_df, feature_cols, pipe, "train")
    X_va = transform_features(val_df, feature_cols, pipe, "val")
    X_te = transform_features(test_df, feature_cols, pipe, "test")

    y_tr = train_df["label"].to_numpy(dtype=int)
    y_va = val_df["label"].to_numpy(dtype=int)
    y_te = test_df["label"].to_numpy(dtype=int)

    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    is_marsim = cfg["dataset_name"] == "rich_dataset"
    subgroup_col = "attacker_type" if is_marsim else "device_id"

    all_results: dict[str, Any] = {}
    best_tree_name = ""
    best_tree_val_auc = -1.0
    best_tree_probs: dict[str, np.ndarray] = {}

    def _record_model(
        name: str,
        model_obj: Any,
        params: dict[str, Any],
        p_tr: np.ndarray,
        p_va: np.ndarray,
        p_te: np.ndarray,
        train_time: float,
        inf_time: float,
    ) -> None:
        thresh = tune_threshold_on_val(y_va, p_va)
        m_tr = compute_classification_metrics(y_tr, p_tr, threshold=thresh, df_meta=train_df, compute_ci=False)
        m_va = compute_classification_metrics(y_va, p_va, threshold=thresh, df_meta=val_df, compute_ci=False)
        m_te = compute_classification_metrics(y_te, p_te, threshold=thresh, df_meta=test_df, compute_ci=True)
        sub_te = evaluate_subgroups(test_df, y_te, p_te, subgroup_col=subgroup_col, threshold=thresh)

        joblib.dump(model_obj, models_dir / f"{name}.joblib")
        pred_df = test_df[["scenario_uid", "t_rel_s", subgroup_col, "label"]].copy()
        pred_df["prob_spoofed"] = p_te
        pred_df["pred_label"] = (p_te >= thresh).astype(int)
        pred_df.to_csv(results_dir / f"preds_{name}.csv", index=False)

        all_results[name] = {
            "model": name,
            "family": "classical",
            "random_seed": seed,
            "best_params": params,
            "threshold": thresh,
            "train_time_s": float(train_time),
            "test_inference_time_s": float(inf_time),
            "train": m_tr,
            "validation": m_va,
            "test": m_te,
            "test_subgroups": sub_te,
        }

    # 1. Logistic Regression (C tuned on val)
    best_lr, best_lr_p, best_lr_auc = None, {}, -1.0
    t0 = time.perf_counter()
    for C in (0.05, 0.2, 1.0, 5.0):
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=500, random_state=seed)
        clf.fit(X_tr, y_tr)
        score = compute_classification_metrics(y_va, clf.predict_proba(X_va)[:, 1], compute_ci=False)["pr_auc"]
        if score > best_lr_auc:
            best_lr_auc = score
            best_lr = clf
            best_lr_p = {"C": C, "class_weight": "balanced"}
    tr_t = time.perf_counter() - t0
    ti = time.perf_counter()
    p_te = best_lr.predict_proba(X_te)[:, 1]
    inf_t = time.perf_counter() - ti
    _record_model("LogisticRegression", best_lr, best_lr_p, best_lr.predict_proba(X_tr)[:, 1], best_lr.predict_proba(X_va)[:, 1], p_te, tr_t, inf_t)

    # 2. Random Forest
    best_rf, best_rf_p, best_rf_auc = None, {}, -1.0
    t0 = time.perf_counter()
    for md in (10, 16):
        clf = RandomForestClassifier(
            n_estimators=100, max_depth=md, class_weight="balanced_subsample", n_jobs=-1, random_state=seed
        )
        clf.fit(X_tr, y_tr)
        score = compute_classification_metrics(y_va, clf.predict_proba(X_va)[:, 1], compute_ci=False)["pr_auc"]
        if score > best_rf_auc:
            best_rf_auc = score
            best_rf = clf
            best_rf_p = {"n_estimators": 100, "max_depth": md}
    tr_t = time.perf_counter() - t0
    ti = time.perf_counter()
    p_te = best_rf.predict_proba(X_te)[:, 1]
    inf_t = time.perf_counter() - ti
    p_tr_rf, p_va_rf = best_rf.predict_proba(X_tr)[:, 1], best_rf.predict_proba(X_va)[:, 1]
    _record_model("RandomForest", best_rf, best_rf_p, p_tr_rf, p_va_rf, p_te, tr_t, inf_t)
    if best_rf_auc > best_tree_val_auc:
        best_tree_val_auc = best_rf_auc
        best_tree_name = "RandomForest"
        best_tree_probs = {"train": p_tr_rf, "val": p_va_rf, "test": p_te}

    # 3. XGBoost
    best_xgb, best_xgb_p, best_xgb_auc = None, {}, -1.0
    t0 = time.perf_counter()
    for md, lr in [(4, 0.12), (6, 0.08)]:
        clf = XGBClassifier(
            n_estimators=150,
            max_depth=md,
            learning_rate=lr,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=pos_weight,
            tree_method="hist",
            eval_metric="aucpr",
            n_jobs=4,
            random_state=seed,
        )
        clf.fit(X_tr, y_tr)
        score = compute_classification_metrics(y_va, clf.predict_proba(X_va)[:, 1], compute_ci=False)["pr_auc"]
        if score > best_xgb_auc:
            best_xgb_auc = score
            best_xgb = clf
            best_xgb_p = {"n_estimators": 150, "max_depth": md, "learning_rate": lr}
    tr_t = time.perf_counter() - t0
    ti = time.perf_counter()
    p_te = best_xgb.predict_proba(X_te)[:, 1]
    inf_t = time.perf_counter() - ti
    p_tr_xgb, p_va_xgb = best_xgb.predict_proba(X_tr)[:, 1], best_xgb.predict_proba(X_va)[:, 1]
    _record_model("XGBoost", best_xgb, best_xgb_p, p_tr_xgb, p_va_xgb, p_te, tr_t, inf_t)
    if best_xgb_auc > best_tree_val_auc:
        best_tree_val_auc = best_xgb_auc
        best_tree_name = "XGBoost"
        best_tree_probs = {"train": p_tr_xgb, "val": p_va_xgb, "test": p_te}

    # 4. LightGBM
    best_lgb, best_lgb_p, best_lgb_auc = None, {}, -1.0
    t0 = time.perf_counter()
    for nl, lr in [(31, 0.1), (63, 0.08)]:
        clf = LGBMClassifier(
            n_estimators=150,
            num_leaves=nl,
            learning_rate=lr,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=pos_weight,
            n_jobs=4,
            random_state=seed,
            verbose=-1,
        )
        clf.fit(X_tr, y_tr)
        score = compute_classification_metrics(y_va, clf.predict_proba(X_va)[:, 1], compute_ci=False)["pr_auc"]
        if score > best_lgb_auc:
            best_lgb_auc = score
            best_lgb = clf
            best_lgb_p = {"n_estimators": 150, "num_leaves": nl, "learning_rate": lr}
    tr_t = time.perf_counter() - t0
    ti = time.perf_counter()
    p_te = best_lgb.predict_proba(X_te)[:, 1]
    inf_t = time.perf_counter() - ti
    p_tr_lgb, p_va_lgb = best_lgb.predict_proba(X_tr)[:, 1], best_lgb.predict_proba(X_va)[:, 1]
    _record_model("LightGBM", best_lgb, best_lgb_p, p_tr_lgb, p_va_lgb, p_te, tr_t, inf_t)
    if best_lgb_auc > best_tree_val_auc:
        best_tree_val_auc = best_lgb_auc
        best_tree_name = "LightGBM"
        best_tree_probs = {"train": p_tr_lgb, "val": p_va_lgb, "test": p_te}

    # 5. RBF SVM (deterministic stratified train subsample <= 6,000 rows for O(N^2) CPU tractability)
    rng = np.random.default_rng(seed)
    if len(X_tr) > 6000:
        idx_0 = np.where(y_tr == 0)[0]
        idx_1 = np.where(y_tr == 1)[0]
        n1 = min(len(idx_1), 2000)
        n0 = 6000 - n1
        sub_idx = np.sort(np.concatenate([rng.choice(idx_0, n0, replace=False), rng.choice(idx_1, n1, replace=False)]))
    else:
        sub_idx = np.arange(len(X_tr))

    best_svm, best_svm_p, best_svm_auc = None, {}, -1.0
    t0 = time.perf_counter()
    for C in (0.5, 2.0):
        base_svc = SVC(C=C, kernel="rbf", class_weight="balanced", cache_size=1000, random_state=seed)
        clf = CalibratedClassifierCV(base_svc, cv=3, method="sigmoid")
        clf.fit(X_tr[sub_idx], y_tr[sub_idx])
        score = compute_classification_metrics(y_va, clf.predict_proba(X_va)[:, 1], compute_ci=False)["pr_auc"]
        if score > best_svm_auc:
            best_svm_auc = score
            best_svm = clf
            best_svm_p = {"C": C, "kernel": "rbf", "train_rows_used": int(len(sub_idx))}
    tr_t = time.perf_counter() - t0
    ti = time.perf_counter()
    p_te = best_svm.predict_proba(X_te)[:, 1]
    inf_t = time.perf_counter() - ti
    _record_model("SVM_RBF", best_svm, best_svm_p, best_svm.predict_proba(X_tr)[:, 1], best_svm.predict_proba(X_va)[:, 1], p_te, tr_t, inf_t)

    # 6. Isolation Forest (unsupervised, fitted ONLY on authentic training rows)
    t0 = time.perf_counter()
    X_tr_auth = X_tr[y_tr == 0]
    iso = IsolationForest(n_estimators=200, contamination="auto", n_jobs=-1, random_state=seed)
    iso.fit(X_tr_auth)
    tr_t = time.perf_counter() - t0
    s_tr = -iso.decision_function(X_tr)
    s_va = -iso.decision_function(X_va)
    ti = time.perf_counter()
    s_te = -iso.decision_function(X_te)
    inf_t = time.perf_counter() - ti
    # Monotonic probability mapping calibrated strictly from authentic training score stats
    s_auth_med = float(np.median(s_tr[y_tr == 0]))
    s_auth_iqr = float(np.percentile(s_tr[y_tr == 0], 75) - np.percentile(s_tr[y_tr == 0], 25) + 1e-4)
    p_tr_iso = _sigmoid((s_tr - s_auth_med) / s_auth_iqr - 1.5)
    p_va_iso = _sigmoid((s_va - s_auth_med) / s_auth_iqr - 1.5)
    p_te_iso = _sigmoid((s_te - s_auth_med) / s_auth_iqr - 1.5)
    _record_model("IsolationForest", iso, {"n_estimators": 200, "fitted_on": "authentic_train_only"}, p_tr_iso, p_va_iso, p_te_iso, tr_t, inf_t)

    # 7. Unsupervised Physics Consistency Baseline
    t0 = time.perf_counter()
    auth_df = train_df[train_df["label"] == 0]
    phys_cols = ["speed_residual_mps", "turn_rate_dps", "cn0_delta", "cn0_z_15", "accel_mps2"] + (
        ["inter_rx_dist_err_m", "utc_dt_err", "inter_rx_utc_diff"] if is_marsim else ["clock_bias_unc_log10", "pr_rate_std"]
    )
    auth_ref = {}
    for c in phys_cols:
        vals = auth_df[c].dropna().to_numpy(dtype=np.float64)
        med = float(np.median(vals))
        iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
        auth_ref[c] = (med, max(iqr, 0.05))
    tr_t = time.perf_counter() - t0
    p_tr_ph = _compute_physics_score(train_df, auth_ref, is_marsim)
    p_va_ph = _compute_physics_score(val_df, auth_ref, is_marsim)
    ti = time.perf_counter()
    p_te_ph = _compute_physics_score(test_df, auth_ref, is_marsim)
    inf_t = time.perf_counter() - ti
    _record_model("PhysicsConsistency", {"auth_ref": auth_ref}, {"features": phys_cols}, p_tr_ph, p_va_ph, p_te_ph, tr_t, inf_t)

    # 8. Hybrid Physics + ML + Causal Temporal Persistence
    t0 = time.perf_counter()
    best_alpha, best_w_ml, best_hyb_auc = 0.7, 0.85, -1.0
    for w_ml in (0.7, 0.85, 0.95):
        for alpha in (0.5, 0.75, 1.0):
            blend_va = w_ml * best_tree_probs["val"] + (1.0 - w_ml) * (0.5 * p_va_ph + 0.5 * p_va_iso)
            ema_va = _causal_ema_per_group(val_df, blend_va, alpha=alpha)
            score = compute_classification_metrics(y_va, ema_va, compute_ci=False)["pr_auc"]
            if score > best_hyb_auc:
                best_hyb_auc = score
                best_alpha = alpha
                best_w_ml = w_ml
    tr_t = time.perf_counter() - t0
    p_tr_hyb = _causal_ema_per_group(
        train_df, best_w_ml * best_tree_probs["train"] + (1.0 - best_w_ml) * (0.5 * p_tr_ph + 0.5 * p_tr_iso), alpha=best_alpha
    )
    p_va_hyb = _causal_ema_per_group(
        val_df, best_w_ml * best_tree_probs["val"] + (1.0 - best_w_ml) * (0.5 * p_va_ph + 0.5 * p_va_iso), alpha=best_alpha
    )
    ti = time.perf_counter()
    p_te_hyb = _causal_ema_per_group(
        test_df, best_w_ml * best_tree_probs["test"] + (1.0 - best_w_ml) * (0.5 * p_te_ph + 0.5 * p_te_iso), alpha=best_alpha
    )
    inf_t = time.perf_counter() - ti
    _record_model(
        "HybridPhysicsML",
        {"base_tree": best_tree_name, "w_ml": best_w_ml, "ema_alpha": best_alpha},
        {"base_tree": best_tree_name, "w_ml": best_w_ml, "ema_alpha": best_alpha},
        p_tr_hyb,
        p_va_hyb,
        p_te_hyb,
        tr_t,
        inf_t,
    )

    with open(results_dir / "classical_metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    res = run_classical_experiments(args.config)
    for k, v in res.items():
        t = v["test"]
        print(f"{k:20s} | Test F1={t['f1']:.4f} | Recall={t['recall']:.4f} | FPR={t['fpr']:.4f} | AUC={t['roc_auc']:.4f} | PR-AUC={t['pr_auc']:.4f} | Lat={t.get('mean_detection_latency_s', float('nan')):.2f}s")
