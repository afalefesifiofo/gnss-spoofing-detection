"""Phase 6 & 7 — Deep Learning Models (MLP, 1D-CNN, LSTM, GRU, CNN-LSTM, Transformer)."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

from src.data_validation import validate_labels_binary, validate_no_leakage
from src.evaluation import (
    compute_classification_metrics,
    evaluate_subgroups,
    tune_threshold_on_val,
)
from src.feature_engineering import ANDROID_EXTRA_FEATURES, CANONICAL_FEATURES, MARSIM_EXTRA_FEATURES
from src.preprocessing import build_causal_sequences, fit_and_save_preprocessor, transform_features


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _get_feature_cols(cfg: dict[str, Any]) -> list[str]:
    if cfg["dataset_name"] == "rich_dataset":
        return CANONICAL_FEATURES + MARSIM_EXTRA_FEATURES
    return CANONICAL_FEATURES + ANDROID_EXTRA_FEATURES


class TabularMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class CausalCNN1D(nn.Module):
    def __init__(self, in_dim: int, channels: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_dim, channels, kernel_size=3, padding=2)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=2)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(channels * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F] -> [B, F, T]; slice :-2 for strict causality
        z = x.transpose(1, 2)
        z = self.drop(self.act(self.conv1(z)[:, :, :-2]))
        z = self.drop(self.act(self.conv2(z)[:, :, :-2]))
        last = z[:, :, -1]
        avg = z.mean(dim=-1)
        return self.head(torch.cat([last, avg], dim=-1)).squeeze(-1)


class SequenceRNN(nn.Module):
    def __init__(
        self, in_dim: int, rnn_type: str = "LSTM", hidden: int = 64, layers: int = 2, dropout: float = 0.2
    ) -> None:
        super().__init__()
        cls = nn.LSTM if rnn_type == "LSTM" else nn.GRU
        self.rnn = cls(
            input_size=in_dim,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(self.drop(out[:, -1, :])).squeeze(-1)


class CNNLSTM(nn.Module):
    def __init__(self, in_dim: int, channels: int = 48, hidden: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv = nn.Conv1d(in_dim, channels, kernel_size=3, padding=2)
        self.act = nn.ReLU()
        self.lstm = nn.LSTM(channels, hidden, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.act(self.conv(x.transpose(1, 2))[:, :, :-2]).transpose(1, 2)
        out, _ = self.lstm(z)
        return self.head(self.drop(out[:, -1, :])).squeeze(-1)


class TimeSeriesTransformer(nn.Module):
    def __init__(
        self,
        in_dim: int,
        seq_len: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        z = self.proj(x) + self.pos_emb[:, :T, :]
        # Causal mask prevents step t from attending to > t
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        z = self.encoder(z, mask=mask)
        z = self.norm(z[:, -1, :])
        return self.head(z).squeeze(-1)


def _predict_probs(model: nn.Module, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size])
            logits = model(xb)
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0)


def _train_torch_model(
    name: str,
    model: nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    cfg: dict[str, Any],
    models_dir: Path,
    results_dir: Path,
) -> tuple[nn.Module, list[dict[str, Any]], float]:
    tr_cfg = cfg["training"]
    seed = int(tr_cfg["random_seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    pos_w = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], dtype=torch.float32))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(tr_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    batch_size = int(tr_cfg.get("batch_size", 128))
    max_epochs = int(tr_cfg.get("max_dl_epochs", 30))
    patience = int(tr_cfg.get("early_stopping_patience", 6))

    loader_tr = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))),
        batch_size=batch_size,
        shuffle=True,
    )
    loader_va = DataLoader(
        TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va.astype(np.float32))),
        batch_size=512,
        shuffle=False,
    )

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss_sum, tr_n = 0.0, 0
        for xb, yb in loader_tr:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(yb)
            tr_n += len(yb)

        model.eval()
        va_loss_sum, va_n = 0.0, 0
        va_probs = []
        with torch.no_grad():
            for xb, yb in loader_va:
                logits = model(xb)
                loss = criterion(logits, yb)
                va_loss_sum += float(loss.item()) * len(yb)
                va_n += len(yb)
                va_probs.append(torch.sigmoid(logits).cpu().numpy())

        va_p = np.concatenate(va_probs, axis=0)
        va_m = compute_classification_metrics(y_va, va_p, compute_ci=False)
        tr_loss = tr_loss_sum / max(tr_n, 1)
        va_loss = va_loss_sum / max(va_n, 1)
        scheduler.step(va_m["pr_auc"])

        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "val_loss": va_loss,
                "val_pr_auc": va_m["pr_auc"],
                "val_roc_auc": va_m["roc_auc"],
            }
        )

        if va_m["pr_auc"] > best_score + 1e-4:
            best_score = va_m["pr_auc"]
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    torch.save(best_state, models_dir / f"{name}_best.pt")
    pd.DataFrame(history).to_csv(results_dir / f"loss_history_{name}.csv", index=False)
    return model, history, train_time


def run_deep_learning_experiments(cfg_path: str) -> dict[str, Any]:
    """Train and evaluate all 6 PyTorch deep learning models."""
    cfg = _load_yaml(cfg_path)
    seed = int(cfg["training"]["random_seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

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

    pipe_path = ds_dir / "preprocessor_full.joblib"
    if pipe_path.exists():
        pipe = joblib.load(pipe_path)
    else:
        pipe = fit_and_save_preprocessor(
            train_df, feature_cols, cfg["features"]["leakage_blocklist"], ds_dir, tag="full"
        )

    X_tr_tab = transform_features(train_df, feature_cols, pipe, "dl_train")
    X_va_tab = transform_features(val_df, feature_cols, pipe, "dl_val")
    X_te_tab = transform_features(test_df, feature_cols, pipe, "dl_test")

    seq_len = int(cfg["features"].get("sequence_length", 20))
    X_tr_seq, y_tr_seq, tr_idx = build_causal_sequences(train_df, X_tr_tab, seq_len=seq_len)
    X_va_seq, y_va_seq, va_idx = build_causal_sequences(val_df, X_va_tab, seq_len=seq_len)
    X_te_seq, y_te_seq, te_idx = build_causal_sequences(test_df, X_te_tab, seq_len=seq_len)

    # Align metadata dataframes to sequence index order
    tr_seq_meta = train_df.iloc[tr_idx].reset_index(drop=True)
    va_seq_meta = val_df.iloc[va_idx].reset_index(drop=True)
    te_seq_meta = test_df.iloc[te_idx].reset_index(drop=True)

    # Optional deterministic stratified train sequence cap for large Dataset A on CPU
    max_seq = cfg["training"].get("dl_train_max_sequences")
    if max_seq and len(X_tr_seq) > int(max_seq):
        rng = np.random.default_rng(seed)
        idx_sub = np.sort(rng.choice(len(X_tr_seq), size=int(max_seq), replace=False))
        X_tr_seq_fit = X_tr_seq[idx_sub]
        y_tr_seq_fit = y_tr_seq[idx_sub]
        X_tr_tab_fit = X_tr_tab[tr_idx][idx_sub]
        y_tr_tab_fit = train_df["label"].to_numpy(dtype=int)[tr_idx][idx_sub]
    else:
        X_tr_seq_fit = X_tr_seq
        y_tr_seq_fit = y_tr_seq
        X_tr_tab_fit = X_tr_tab
        y_tr_tab_fit = train_df["label"].to_numpy(dtype=int)

    y_va_tab = val_df["label"].to_numpy(dtype=int)
    y_te_tab = test_df["label"].to_numpy(dtype=int)

    is_marsim = cfg["dataset_name"] == "rich_dataset"
    subgroup_col = "attacker_type" if is_marsim else "device_id"
    n_feat = len(feature_cols)

    specs = [
        ("MLP", TabularMLP(n_feat), True),
        ("CNN1D", CausalCNN1D(n_feat), False),
        ("LSTM", SequenceRNN(n_feat, "LSTM"), False),
        ("GRU", SequenceRNN(n_feat, "GRU"), False),
        ("CNN_LSTM", CNNLSTM(n_feat), False),
        ("TimeSeriesTransformer", TimeSeriesTransformer(n_feat, seq_len=seq_len), False),
    ]

    dl_results: dict[str, Any] = {}
    for name, model, is_tab in specs:
        if is_tab:
            model, hist, tr_time = _train_torch_model(
                name, model, X_tr_tab_fit, y_tr_tab_fit, X_va_tab, y_va_tab, cfg, models_dir, results_dir
            )
            p_tr = _predict_probs(model, X_tr_tab)
            p_va = _predict_probs(model, X_va_tab)
            ti = time.perf_counter()
            p_te = _predict_probs(model, X_te_tab)
            inf_time = time.perf_counter() - ti
            m_tr_meta, m_va_meta, m_te_meta = train_df, val_df, test_df
            yt_tr, yt_va, yt_te = train_df["label"].to_numpy(dtype=int), y_va_tab, y_te_tab
        else:
            model, hist, tr_time = _train_torch_model(
                name, model, X_tr_seq_fit, y_tr_seq_fit, X_va_seq, y_va_seq, cfg, models_dir, results_dir
            )
            p_tr = _predict_probs(model, X_tr_seq)
            p_va = _predict_probs(model, X_va_seq)
            ti = time.perf_counter()
            p_te = _predict_probs(model, X_te_seq)
            inf_time = time.perf_counter() - ti
            m_tr_meta, m_va_meta, m_te_meta = tr_seq_meta, va_seq_meta, te_seq_meta
            yt_tr, yt_va, yt_te = y_tr_seq, y_va_seq, y_te_seq

        thresh = tune_threshold_on_val(yt_va, p_va)
        m_tr = compute_classification_metrics(yt_tr, p_tr, threshold=thresh, df_meta=m_tr_meta, compute_ci=False)
        m_va = compute_classification_metrics(yt_va, p_va, threshold=thresh, df_meta=m_va_meta, compute_ci=False)
        m_te = compute_classification_metrics(yt_te, p_te, threshold=thresh, df_meta=m_te_meta, compute_ci=True)
        sub_te = evaluate_subgroups(m_te_meta, yt_te, p_te, subgroup_col=subgroup_col, threshold=thresh)

        pred_df = m_te_meta[["scenario_uid", "t_rel_s", subgroup_col, "label"]].copy()
        pred_df["prob_spoofed"] = p_te
        pred_df["pred_label"] = (p_te >= thresh).astype(int)
        pred_df.to_csv(results_dir / f"preds_{name}.csv", index=False)

        dl_results[name] = {
            "model": name,
            "family": "deep_learning",
            "random_seed": seed,
            "epochs_trained": len(hist),
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "threshold": thresh,
            "train_time_s": float(tr_time),
            "test_inference_time_s": float(inf_time),
            "train": m_tr,
            "validation": m_va,
            "test": m_te,
            "test_subgroups": sub_te,
        }

    with open(results_dir / "dl_metrics.json", "w", encoding="utf-8") as f:
        json.dump(dl_results, f, indent=2)
    return dl_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    res = run_deep_learning_experiments(args.config)
    for k, v in res.items():
        t = v["test"]
        print(f"{k:22s} | Test F1={t['f1']:.4f} | Recall={t['recall']:.4f} | FPR={t['fpr']:.4f} | AUC={t['roc_auc']:.4f} | PR-AUC={t['pr_auc']:.4f} | Epochs={v['epochs_trained']}")
