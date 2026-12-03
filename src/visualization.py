"""Phase 9 — Publication-Quality Visualizations, SHAP Explanations, and Comparison Tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import yaml
from sklearn.metrics import precision_recall_curve, roc_curve

from src.feature_engineering import ANDROID_EXTRA_FEATURES, CANONICAL_FEATURES, MARSIM_EXTRA_FEATURES
from src.preprocessing import transform_features

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_dataset_metrics(results_dir: Path) -> dict[str, Any]:
    combined: dict[str, Any] = {}
    for fn in ("classical_metrics.json", "dl_metrics.json"):
        p = results_dir / fn
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                combined.update(json.load(f))
    return combined


def plot_dataset_overview(cfg: dict[str, Any], out_dir: Path) -> None:
    """Plot class distributions, label timelines, and authentic vs. spoofed GPS trajectories."""
    ds_dir = Path(cfg["output_dir"])
    is_marsim = cfg["dataset_name"] == "rich_dataset"
    tr = pd.read_csv(ds_dir / "train.csv")
    va = pd.read_csv(ds_dir / "validation.csv")
    te = pd.read_csv(ds_dir / "test.csv")
    df = pd.concat(
        [tr.assign(split="Train"), va.assign(split="Validation"), te.assign(split="Test")],
        ignore_index=True,
    )

    # 1. Class distribution per split
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ct = pd.crosstab(df["split"], df["label"]).reindex(["Train", "Validation", "Test"])
    ct.columns = ["Authentic (0)", "Spoofed (1)"]
    ct.plot(kind="bar", stacked=False, color=["#2b7bba", "#d95f02"], ax=ax)
    ax.set_title(f"{cfg['display_name']} — Class Distribution Across Splits")
    ax.set_ylabel("1-Hz Epochs")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig(out_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Label timeline (mean label & speed vs t_rel_s)
    fig, ax = plt.subplots(figsize=(8, 4))
    if is_marsim:
        for att, col in [("A1", "#1b9e77"), ("A2", "#7570b3"), ("A3", "#d95f02")]:
            sub = df[(df["file_label"] == "spoofed") & (df["attacker_type"] == att)]
            g = sub.groupby("t_rel_s")["speed_mps"].mean()
            ax.plot(g.index, g.values, label=f"{att} Spoofed Mean SOG", color=col)
        g_u = df[df["file_label"] == "unspoofed"].groupby("t_rel_s")["speed_mps"].mean()
        ax.plot(g_u.index, g_u.values, label="Unspoofed Mean SOG", color="#2b7bba", linestyle="--")
        ax.axvline(60.0, color="red", linestyle=":", linewidth=1.8, label="Attack Onset (t=60s)")
        ax.set_ylabel("Mean Speed Over Ground (m/s)")
    else:
        for sc, col in [("clean", "#2b7bba"), ("spoof", "#d95f02")]:
            sub = df[(df["scenario"] == sc) & (df["t_rel_s"] >= 0) & (df["t_rel_s"] <= 500)]
            g = sub.groupby("t_rel_s")["cn0_mean"].mean()
            ax.plot(g.index, g.values, label=f"Scenario={sc}", color=col)
        ax.axvline(240.0, color="red", linestyle=":", linewidth=1.8, label="Spoof Onset (~240s)")
        ax.set_ylabel("Mean C/N0 (dB-Hz)")
    ax.set_xlabel("Relative Time (s)")
    ax.set_title(f"{cfg['display_name']} — Label & Signal Timeline")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "label_timelines.png", dpi=150)
    plt.close(fig)

    # 3. GPS trajectories (Authentic vs Spoofed)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    if is_marsim:
        un_uid = te[te["file_label"] == "unspoofed"]["scenario_uid"].iloc[0]
        g_u = te[te["scenario_uid"] == un_uid].sort_values("t_rel_s")
        ax.plot(g_u["rx0_lon_deg"] * 111320, g_u["rx0_lat_deg"] * 110540, label="Unspoofed Track", color="#2b7bba", linewidth=2)
        for att, col in [("A1", "#1b9e77"), ("A2", "#7570b3"), ("A3", "#d95f02")]:
            sp_uid = te[(te["file_label"] == "spoofed") & (te["attacker_type"] == att)]["scenario_uid"].iloc[0]
            g_s = te[te["scenario_uid"] == sp_uid].sort_values("t_rel_s")
            pre = g_s[g_s["label"] == 0]
            post = g_s[g_s["label"] == 1]
            ax.plot(pre["rx0_lon_deg"] * 111320, pre["rx0_lat_deg"] * 110540, color=col, alpha=0.4, linestyle="--")
            ax.plot(post["rx0_lon_deg"] * 111320, post["rx0_lat_deg"] * 110540, color=col, linewidth=2, label=f"{att} Spoofed (t>60s)")
        ax.set_xlabel("East Offset (m)")
        ax.set_ylabel("North Offset (m)")
        ax.set_title("MARSIM Maritime GPS Trajectories (Authentic vs. Attack Types)")
    else:
        for dev, col in [("pixel4", "#d95f02"), ("pixel6", "#7570b3")]:
            sub = te[(te["device_id"] == dev) & (te["scenario"] == "spoof")].sort_values("t_rel_s")
            pre = sub[sub["label"] == 0]
            post = sub[sub["label"] == 1]
            ax.scatter(pre["lon_deg"], pre["lat_deg"], s=12, alpha=0.6, label=f"{dev} Authentic (pre-12:48:23)")
            ax.scatter(post["lon_deg"], post["lat_deg"], s=14, alpha=0.8, marker="x", label=f"{dev} Spoofed (post-12:48:23)")
        ax.set_xlabel("Longitude (deg)")
        ax.set_ylabel("Latitude (deg)")
        ax.set_title("Android GNSS Positions: Capture (pixel4) vs. No-PVT-Capture (pixel6)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "gps_trajectories.png", dpi=150)
    plt.close(fig)


def plot_roc_pr_cm_loss(cfg: dict[str, Any], metrics: dict[str, Any], out_dir: Path) -> None:
    """Plot ROC, PR curves, confusion matrices, and DL loss curves."""
    results_dir = Path(cfg["results_dir"])
    models_sorted = sorted(metrics.keys(), key=lambda k: metrics[k]["test"]["pr_auc"], reverse=True)

    # ROC & PR curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    cmap = plt.get_cmap("tab20")
    for i, m in enumerate(models_sorted):
        p_path = results_dir / f"preds_{m}.csv"
        if not p_path.exists():
            continue
        pdf = pd.read_csv(p_path)
        yt = pdf["label"].to_numpy()
        yp = pdf["prob_spoofed"].to_numpy()
        fpr, tpr, _ = roc_curve(yt, yp)
        prec, rec, _ = precision_recall_curve(yt, yp)
        col = cmap(i % 20)
        axes[0].plot(fpr, tpr, label=f"{m} (AUC={metrics[m]['test']['roc_auc']:.3f})", color=col, linewidth=1.6)
        axes[1].plot(rec, prec, label=f"{m} (AP={metrics[m]['test']['pr_auc']:.3f})", color=col, linewidth=1.6)

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title(f"{cfg['display_name']} — Test ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(fontsize=7, loc="lower right")

    axes[1].set_title(f"{cfg['display_name']} — Test Precision-Recall Curves")
    axes[1].set_xlabel("Recall (Spoofing Detection Rate)")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=7, loc="lower left")
    plt.tight_layout()
    plt.savefig(out_dir / "roc_pr_curves.png", dpi=150)
    plt.close(fig)

    # Confusion matrices for top 6 models
    top6 = models_sorted[:6]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, m in zip(axes.ravel(), top6):
        t = metrics[m]["test"]
        cm = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred Auth", "Pred Spoof"],
            yticklabels=["True Auth", "True Spoof"],
            ax=ax,
        )
        ax.set_title(f"{m}\nF1={t['f1']:.3f} | FPR={t['fpr']:.3f}")
    plt.suptitle(f"{cfg['display_name']} — Test Confusion Matrices", y=1.01)
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    # Deep Learning loss curves
    dl_models = [m for m, v in metrics.items() if v.get("family") == "deep_learning"]
    if dl_models:
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        for ax, m in zip(axes.ravel(), dl_models):
            lh = results_dir / f"loss_history_{m}.csv"
            if not lh.exists():
                ax.axis("off")
                continue
            hdf = pd.read_csv(lh)
            ax.plot(hdf["epoch"], hdf["train_loss"], label="Train Loss", color="#2b7bba")
            ax.plot(hdf["epoch"], hdf["val_loss"], label="Val Loss", color="#d95f02")
            ax.set_title(m)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("BCE Loss")
            ax.legend(fontsize=8)
        plt.suptitle(f"{cfg['display_name']} — Training vs. Validation Loss", y=1.01)
        plt.tight_layout()
        plt.savefig(out_dir / "dl_loss_curves.png", dpi=150)
        plt.close(fig)


def plot_feature_importance_and_shap(cfg: dict[str, Any], out_dir: Path) -> None:
    """Plot XGBoost/LightGBM feature importance and SHAP summary on test sample."""
    ds_dir = Path(cfg["output_dir"])
    models_dir = Path(cfg["models_dir"])
    is_marsim = cfg["dataset_name"] == "rich_dataset"
    fcols = CANONICAL_FEATURES + (MARSIM_EXTRA_FEATURES if is_marsim else ANDROID_EXTRA_FEATURES)

    xgb_path = models_dir / "XGBoost.joblib"
    pipe_path = ds_dir / "preprocessor_full.joblib"
    if not xgb_path.exists() or not pipe_path.exists():
        return

    xgb = joblib.load(xgb_path)
    pipe = joblib.load(pipe_path)
    test_df = pd.read_csv(ds_dir / "test.csv")
    X_te = transform_features(test_df, fcols, pipe, "shap_test")

    # Built-in gain/split importance
    imp = pd.Series(xgb.feature_importances_, index=fcols).sort_values(ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    imp.plot(kind="barh", color="#2b7bba", ax=ax)
    ax.set_title(f"{cfg['display_name']} — Top 15 XGBoost Feature Importances")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(out_dir / "feature_importance.png", dpi=150)
    plt.close(fig)

    # SHAP explanation on deterministic test subsample (<=1500 rows for crisp plotting)
    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(len(X_te), size=min(1500, len(X_te)), replace=False))
    X_sub = pd.DataFrame(X_te[idx], columns=fcols)
    explainer = shap.TreeExplainer(xgb)
    shap_vals = explainer.shap_values(X_sub)
    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_vals, X_sub, max_display=15, show=False)
    plt.title(f"{cfg['display_name']} — SHAP Feature Impact (XGBoost)")
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary.png", dpi=150)
    plt.close()


def plot_detection_timeline(cfg: dict[str, Any], metrics: dict[str, Any], out_dir: Path) -> None:
    """Plot detection probability timeline showing exact attack onset and detector response."""
    results_dir = Path(cfg["results_dir"])
    is_marsim = cfg["dataset_name"] == "rich_dataset"
    top_models = sorted(metrics.keys(), key=lambda k: metrics[k]["test"]["f1"], reverse=True)[:3]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    first_df = pd.read_csv(results_dir / f"preds_{top_models[0]}.csv")
    if is_marsim:
        # Pick an A3 simulator spoofed scenario (hardest stealthy drift attack)
        sub_uids = first_df[(first_df["attacker_type"] == "A3") & (first_df["label"] == 1)]["scenario_uid"].unique()
        uid = sub_uids[0] if len(sub_uids) else first_df[first_df["label"] == 1]["scenario_uid"].iloc[0]
        onset_t = 60.0
    else:
        sub_uids = first_df[(first_df["device_id"] == "pixel4") & (first_df["label"] == 1)]["scenario_uid"].unique()
        uid = sub_uids[0] if len(sub_uids) else first_df[first_df["label"] == 1]["scenario_uid"].iloc[0]
        onset_t = float(first_df[(first_df["scenario_uid"] == uid) & (first_df["label"] == 1)]["t_rel_s"].min())

    gt = first_df[first_df["scenario_uid"] == uid].sort_values("t_rel_s")
    ax.fill_between(gt["t_rel_s"], 0, gt["label"], color="#fee0d2", alpha=0.6, label="Ground Truth Spoofed")
    ax.axvline(onset_t, color="red", linestyle="--", label=f"Attack Onset (t={onset_t:.0f}s)")

    for m, col in zip(top_models, ["#2b7bba", "#1b9e77", "#7570b3"]):
        pdf = pd.read_csv(results_dir / f"preds_{m}.csv")
        g = pdf[pdf["scenario_uid"] == uid].sort_values("t_rel_s")
        ax.plot(g["t_rel_s"], g["prob_spoofed"], label=f"{m} P(spoof)", color=col, linewidth=1.8)

    ax.set_xlabel("Relative Time (s)")
    ax.set_ylabel("Spoofing Probability")
    ax.set_title(f"{cfg['display_name']} — Attack Detection Timeline ({uid})")
    ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.savefig(out_dir / "detection_timelines.png", dpi=150)
    plt.close(fig)


def generate_comparison_tables_and_plots(
    rich_cfg: dict[str, Any], small_cfg: dict[str, Any]
) -> pd.DataFrame:
    """Create unified comparison tables (Train/Val/Test) and cross-dataset plots."""
    comp_dir = Path("results/comparison")
    comp_dir.mkdir(parents=True, exist_ok=True)

    rich_m = _load_dataset_metrics(Path(rich_cfg["results_dir"]))
    small_m = _load_dataset_metrics(Path(small_cfg["results_dir"]))

    rows = []
    for ds_label, m_dict in [("Dataset A (MARSIM)", rich_m), ("Dataset B (Android)", small_m)]:
        for model_name, v in m_dict.items():
            for split in ("train", "validation", "test"):
                s = v[split]
                rows.append(
                    {
                        "Model": model_name,
                        "Dataset": ds_label,
                        "Split": split.capitalize(),
                        "Accuracy": s["accuracy"],
                        "Precision": s["precision"],
                        "Recall": s["recall"],
                        "F1": s["f1"],
                        "FPR": s["fpr"],
                        "AUC": s["roc_auc"],
                        "PR_AUC": s["pr_auc"],
                        "Balanced_Acc": s["balanced_accuracy"],
                        "FA_per_Hour": s["false_alarms_per_hour"],
                        "Latency_s": s.get("mean_detection_latency_s", float("nan")),
                    }
                )

    df_all = pd.DataFrame(rows)
    df_all.to_csv(comp_dir / "model_comparison_full_splits.csv", index=False)

    df_test = df_all[df_all["Split"] == "Test"].copy()
    df_test.to_csv(comp_dir / "model_comparison_table.csv", index=False)

    # Bar comparison of Test F1 & ROC-AUC across Dataset A and Dataset B
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    piv_f1 = df_test.pivot(index="Model", columns="Dataset", values="F1")
    piv_auc = df_test.pivot(index="Model", columns="Dataset", values="AUC")
    piv_f1.plot(kind="bar", color=["#2b7bba", "#d95f02"], ax=axes[0])
    axes[0].set_title("Test F1-Score: Dataset A (MARSIM) vs. Dataset B (Android)")
    axes[0].set_ylabel("F1-Score")
    axes[0].set_ylim(0, 1.05)
    axes[0].tick_params(axis="x", rotation=45)

    piv_auc.plot(kind="bar", color=["#2b7bba", "#d95f02"], ax=axes[1])
    axes[1].set_title("Test ROC-AUC: Dataset A (MARSIM) vs. Dataset B (Android)")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].set_ylim(0, 1.05)
    axes[1].tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(comp_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    # Cross-dataset comparison plot
    cross_csv = Path("results/cross_dataset/cross_dataset_summary.csv")
    if cross_csv.exists():
        cdf = pd.read_csv(cross_csv)
        fig, ax = plt.subplots(figsize=(10, 5))
        piv_c = cdf.pivot(index="model", columns="direction", values="target_roc_auc")
        piv_c.plot(kind="bar", color=["#1b9e77", "#7570b3"], ax=ax)
        ax.axhline(0.5, color="red", linestyle="--", label="Random Chance (0.5)")
        ax.set_title("Zero-Shot Cross-Dataset Generalization (Canonical Features)")
        ax.set_ylabel("Target Test ROC-AUC")
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=30)
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(comp_dir / "cross_dataset_comparison.png", dpi=150)
        plt.close(fig)

    return df_all


def run_visualizations(
    rich_cfg_path: str = "configs/rich_config.yaml",
    small_cfg_path: str = "configs/small_config.yaml",
) -> None:
    """Generate all Phase 9 plots and comparison tables."""
    rich_cfg = _load_yaml(rich_cfg_path)
    small_cfg = _load_yaml(small_cfg_path)

    for cfg in (rich_cfg, small_cfg):
        res_dir = Path(cfg["results_dir"])
        plot_dir = res_dir / "plots"
        plot_dir.mkdir(parents=True, exist_ok=True)
        metrics = _load_dataset_metrics(res_dir)
        plot_dataset_overview(cfg, plot_dir)
        if metrics:
            plot_roc_pr_cm_loss(cfg, metrics, plot_dir)
            plot_detection_timeline(cfg, metrics, plot_dir)
        plot_feature_importance_and_shap(cfg, plot_dir)

    generate_comparison_tables_and_plots(rich_cfg, small_cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rich-config", default="configs/rich_config.yaml")
    parser.add_argument("--small-config", default="configs/small_config.yaml")
    args = parser.parse_args()
    run_visualizations(args.rich_config, args.small_config)
    print("Visualizations and comparison tables generated.")
