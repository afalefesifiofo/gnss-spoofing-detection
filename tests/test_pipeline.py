"""Phase 11 — Automated Software Testing and Scientific Quality Control."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data_validation import (
    validate_feature_matrix,
    validate_labels_binary,
    validate_no_leakage,
    validate_splits_disjoint,
)
from src.dataset_discovery import nmea_coord_to_deg, nmea_utc_to_sec
from src.evaluation import compute_classification_metrics
from src.feature_engineering import (
    CANONICAL_FEATURES,
    engineer_android_features,
    engineer_marsim_features,
    haversine_m_vec,
    wrap_angle_diff_deg,
)
from src.preprocessing import build_causal_sequences, fit_and_save_preprocessor, transform_features


def test_nmea_converters() -> None:
    assert np.isclose(nmea_coord_to_deg("3017.2548", "N"), 30.0 + 17.2548 / 60.0)
    assert np.isclose(nmea_coord_to_deg("09744.1435", "W"), -(97.0 + 44.1435 / 60.0))
    assert np.isclose(nmea_utc_to_sec("120100.500"), 12 * 3600 + 60.5)


def test_haversine_and_angle_wrap() -> None:
    d = haversine_m_vec(np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([0.0001]))
    assert 10.0 < d[0] < 12.0
    diff = wrap_angle_diff_deg(np.array([1.0, 359.0]), np.array([359.0, 1.0]))
    assert np.allclose(diff, np.array([2.0, -2.0]))


def test_causal_features_no_future_leakage() -> None:
    """Modifying future epochs (t > t0) must NOT alter features at t <= t0."""
    df_base = pd.DataFrame(
        {
            "scenario_uid": ["s1"] * 10,
            "t_rel_s": np.arange(10, dtype=float),
            "rx0_utc_sec": 1000.0 + np.arange(10, dtype=float),
            "rx1_utc_sec": 1000.0 + np.arange(10, dtype=float),
            "rx0_lat_deg": np.linspace(0.0, 0.001, 10),
            "rx0_lon_deg": np.zeros(10),
            "rx1_lat_deg": np.linspace(0.0, 0.001, 10) + 4e-5,
            "rx1_lon_deg": np.zeros(10),
            "rx0_speed_mps": np.full(10, 10.0),
            "rx1_speed_mps": np.full(10, 10.0),
            "rx0_cog_deg": np.zeros(10),
            "rx1_cog_deg": np.zeros(10),
            "rx0_num_sats": np.full(10, 11.0),
            "rx0_hdop": np.full(10, 2.2),
            "rx0_vdop": np.full(10, 1.4),
            "rx0_pdop": np.full(10, 2.7),
            "rx0_cn0_mean": np.full(10, 47.0),
            "rx0_cn0_std": np.full(10, 1.0),
            "rx0_cn0_min": np.full(10, 45.0),
            "rx0_cn0_max": np.full(10, 48.0),
            "rx1_cn0_mean": np.full(10, 47.0),
        }
    )
    df_perturbed = df_base.copy()
    df_perturbed.loc[df_perturbed["t_rel_s"] >= 6, "rx0_speed_mps"] = 50.0
    df_perturbed.loc[df_perturbed["t_rel_s"] >= 6, "rx0_cn0_mean"] = 60.0

    f1, cols = engineer_marsim_features(df_base)
    f2, _ = engineer_marsim_features(df_perturbed)
    assert np.allclose(
        f1.loc[f1["t_rel_s"] <= 5, cols].to_numpy(),
        f2.loc[f2["t_rel_s"] <= 5, cols].to_numpy(),
    )


def test_leakage_guard_and_scaler_train_only(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        validate_no_leakage(["speed_mps", "scenario_uid"], ["scenario_uid", "label"])

    tr = pd.DataFrame({"speed_mps": [10.0, 11.0, 12.0], "label": [0, 1, 0], "label_verified": [1, 1, 1]})
    te = pd.DataFrame({"speed_mps": [1000.0, 2000.0], "label": [1, 0], "label_verified": [1, 1]})
    pipe = fit_and_save_preprocessor(tr, ["speed_mps"], ["label"], tmp_path, tag="unit")
    # Scaler median must equal training median (11.0), unaffected by test outliers
    assert np.isclose(pipe.named_steps["scaler"].center_[0], 11.0)
    Xt = transform_features(te, ["speed_mps"], pipe, "unit_te")
    validate_feature_matrix(Xt, "unit")


def test_label_audit_gate_and_splits_on_disk() -> None:
    required_paths = [
        Path("results/label_audit/label_audit_report.json"),
        Path("datasets/rich_dataset/train.csv"),
        Path("datasets/rich_dataset/validation.csv"),
        Path("datasets/rich_dataset/test.csv"),
        Path("datasets/small_dataset/train.csv"),
        Path("datasets/small_dataset/validation.csv"),
        Path("datasets/small_dataset/test.csv"),
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        pytest.skip(
            "Prepared dataset artifacts are not included; run discovery, audit, "
            f"and splitting first. Missing: {', '.join(missing)}"
        )

    audit_path = Path("results/label_audit/label_audit_report.json")
    with open(audit_path, "r", encoding="utf-8") as f:
        rep = json.load(f)
    assert rep["audit_gate_passed"] is True
    assert rep["auxiliary_local_datasets"]["px4_clean_attack"]["excluded_from_primary_supervised_eval"] is True

    for ds_dir, group_col in [("datasets/rich_dataset", "scenario_uid"), ("datasets/small_dataset", "device_id")]:
        tr = pd.read_csv(Path(ds_dir) / "train.csv")
        va = pd.read_csv(Path(ds_dir) / "validation.csv")
        te = pd.read_csv(Path(ds_dir) / "test.csv")
        for part in (tr, va, te):
            validate_labels_binary(part)
            assert part[CANONICAL_FEATURES].isna().sum().sum() == 0
        validate_splits_disjoint(tr, va, te, group_col)


def test_causal_sequence_boundary_isolation() -> None:
    df = pd.DataFrame(
        {
            "scenario_uid": ["g1", "g1", "g1", "g2", "g2"],
            "t_rel_s": [0.0, 1.0, 2.0, 0.0, 1.0],
            "label": [0, 0, 1, 0, 1],
        }
    )
    X = np.array([[1.0], [2.0], [3.0], [100.0], [200.0]], dtype=np.float32)
    X_seq, y_seq, _ = build_causal_sequences(df, X, seq_len=4)
    # Sequence at g2 t=0 must be padded with 100.0, never bleeding g1's [1,2,3]
    assert np.allclose(X_seq[3, :, 0], [100.0, 100.0, 100.0, 100.0])
    assert np.allclose(X_seq[4, :, 0], [100.0, 100.0, 100.0, 200.0])
    assert list(y_seq) == [0, 0, 1, 0, 1]


def test_evaluation_metrics_and_latency() -> None:
    df_meta = pd.DataFrame(
        {
            "scenario_uid": ["s1", "s1", "s1", "s1", "s2", "s2"],
            "t_rel_s": [0.0, 1.0, 2.0, 3.0, 0.0, 1.0],
        }
    )
    y_true = np.array([0, 0, 1, 1, 0, 0])
    y_prob = np.array([0.1, 0.2, 0.3, 0.9, 0.1, 0.2])
    m = compute_classification_metrics(y_true, y_prob, threshold=0.5, df_meta=df_meta, compute_ci=False)
    assert m["tp"] == 1 and m["fn"] == 1 and m["fp"] == 0 and m["tn"] == 4
    assert np.isclose(m["mean_detection_latency_s"], 1.0)
    assert np.isclose(m["false_alarms_per_hour"], 0.0)


def test_serialized_model_prediction_consistency() -> None:
    ds_dir = Path("datasets/small_dataset")
    model_path = Path("models/small_dataset/RandomForest.joblib")
    pipe_path = ds_dir / "preprocessor_full.joblib"
    preds_path = Path("results/small_dataset/preds_RandomForest.csv")
    if not (model_path.exists() and pipe_path.exists() and preds_path.exists()):
        pytest.skip("Small dataset RandomForest artifacts not yet generated.")

    te = pd.read_csv(ds_dir / "test.csv")
    pipe = joblib.load(pipe_path)
    clf = joblib.load(model_path)
    with open(ds_dir / "preprocessing_config_full.json", "r", encoding="utf-8") as f:
        fcols = json.load(f)["feature_cols"]
    X_te = transform_features(te, fcols, pipe, "test_consistency")
    p_recomp = clf.predict_proba(X_te)[:, 1]
    p_saved = pd.read_csv(preds_path)["prob_spoofed"].to_numpy()
    assert np.allclose(p_recomp, p_saved, atol=1e-6)
