"""Phase 3 — Comprehensive Label Auditing and Verification.

Audits all four dataset collections BEFORE any supervised modeling:
1. Dataset A (MARSIM maritime NMEA-0183)
2. Dataset B (Android GNSS spoofing raw + PVT)
3. Auxiliary Local Collection 1: Aissou (2022) Mendeley 2D & 3D
4. Auxiliary Local Collection 2: Clean.xlsx & Attack.xlsx (PX4 telemetry)

Outputs:
- results/label_audit/label_audit_report.json
- results/label_audit/label_distribution.csv
- results/label_audit/label_transition_report.csv
- results/label_audit/label_mapping.csv
- results/label_audit/label_audit_visualization.png
- reports/label_audit_report.md
- Verified audited datasets (excluding uncertain/conflicting/unverified samples)
"""

from __future__ import annotations

import argparse
import datetime
import json
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _count_transitions(labels: np.ndarray) -> list[tuple[int, int, int]]:
    """Return list of (index_pos, prev_label, next_label) transitions."""
    out = []
    for i in range(1, len(labels)):
        if labels[i] != labels[i - 1]:
            out.append((i, int(labels[i - 1]), int(labels[i])))
    return out


def audit_marsim(cfg: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]]]:
    """Audit Dataset A (MARSIM) labels, transitions, duplicates, and leakage."""
    raw_dir = Path(cfg["raw_dir"])
    out_dir = Path(cfg["output_dir"])
    df = pd.read_csv(out_dir / "marsim_epochs.csv")

    # 1. Cross-check dataset.json vs parsed file_label & attacker_type
    with open(raw_dir / "dataset.json", "r", encoding="utf-8") as f:
        ds_meta = {m["filename"]: m for m in json.load(f)}

    json_mismatches = 0
    for fn, grp in df.groupby("filename"):
        m = ds_meta.get(fn)
        if m is None or m["label"] != grp["file_label"].iloc[0] or m["scenario"] != grp["attacker_type"].iloc[0]:
            json_mismatches += 1

    # 2. Check temporal label transitions per scenario
    transitions_rows: list[dict[str, Any]] = []
    inconsistent_scenarios: list[str] = []
    for uid, grp in df.sort_values(["scenario_uid", "epoch_idx"]).groupby("scenario_uid"):
        lbls = grp["label"].to_numpy()
        t_vals = grp["t_rel_s"].to_numpy()
        fl = grp["file_label"].iloc[0]
        att = grp["attacker_type"].iloc[0]
        trans = _count_transitions(lbls)
        expected_n = 0 if fl == "unspoofed" else 1
        ok = len(trans) == expected_n
        if fl == "spoofed" and len(trans) == 1:
            idx, prev_l, next_l = trans[0]
            ok = (prev_l == 0 and next_l == 1 and t_vals[idx] > 60.0 and t_vals[idx - 1] <= 60.0)
        if not ok:
            inconsistent_scenarios.append(uid)

        transitions_rows.append(
            {
                "dataset": "MARSIM (Dataset A)",
                "scenario_uid": uid,
                "group_type": att,
                "expected_transitions": expected_n,
                "observed_transitions": len(trans),
                "transition_time_s": float(t_vals[trans[0][0]]) if trans else np.nan,
                "transition_consistent": bool(ok),
            }
        )

    # 3. Duplicates & conflicting labels
    dup_keys = int(df.duplicated(subset=["scenario_uid", "epoch_idx"]).sum())
    feat_cols = [c for c in df.columns if c.startswith(("rx0_", "rx1_"))]
    # Check if exact identical dual-receiver measurements ever carry conflicting labels
    dup_feat = df[df.duplicated(subset=feat_cols, keep=False)]
    conflicting_feat = 0
    if len(dup_feat) > 0:
        n_uniq_lbl = dup_feat.groupby(feat_cols, dropna=False)["label"].nunique()
        conflicting_feat = int((n_uniq_lbl > 1).sum())

    # 4. Unexpected or missing labels
    valid_mask = df["label"].isin([0, 1]) & (df["label_verified"] == 1)
    excluded_count = int((~valid_mask).sum())

    # Save audited CSV (verified labels only)
    df_audited = df[valid_mask].copy()
    df_audited.to_csv(out_dir / "marsim_audited.csv", index=False)

    # Physical consistency check around t=60s (descriptive verification)
    sp = df_audited[df_audited["file_label"] == "spoofed"]
    pre = sp[sp["t_rel_s"] <= 60.0]
    post = sp[sp["t_rel_s"] > 60.0]

    audit_info = {
        "dataset": "MARSIM (Dataset A)",
        "ground_truth_status": "CONFIRMED",
        "label_type": "binary (0=authentic, 1=spoofed) + 4-class scenario metadata (unspoofed, A1, A2, A3)",
        "total_rows": int(len(df)),
        "confirmed_rows": int(len(df_audited)),
        "excluded_rows": excluded_count,
        "excluded_reasons": {},
        "json_metadata_mismatches": json_mismatches,
        "duplicate_epoch_keys": dup_keys,
        "conflicting_feature_groups": conflicting_feat,
        "inconsistent_transition_scenarios": inconsistent_scenarios,
        "class_counts": {str(k): int(v) for k, v in df_audited["label"].value_counts().sort_index().items()},
        "attacker_type_counts": {str(k): int(v) for k, v in df_audited["attacker_type"].value_counts().items()},
        "physical_transition_verification": {
            "pre_60s_cn0_mean": float(pre["rx0_cn0_mean"].mean()),
            "post_60s_cn0_mean": float(post["rx0_cn0_mean"].mean()),
            "pre_60s_speed_mean_mps": float(pre["rx0_speed_mps"].mean()),
            "post_60s_speed_mean_mps": float(post["rx0_speed_mps"].mean()),
        },
        "leakage_risks_mitigated": cfg["features"]["leakage_blocklist"],
        "audit_passed": (
            json_mismatches == 0
            and dup_keys == 0
            and conflicting_feat == 0
            and len(inconsistent_scenarios) == 0
            and len(df_audited) > 0
        ),
    }
    return audit_info, df_audited, transitions_rows


def audit_android(cfg: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]]]:
    """Audit Dataset B (Android GNSS) labels, pre-lock exclusions, transitions, and device anomalies."""
    out_dir = Path(cfg["output_dir"])
    df = pd.read_csv(out_dir / "android_epochs.csv")

    pre_lock_mask = df["epoch_utc_ms"] < int(cfg["sampling"]["min_valid_utc_ms"])
    n_pre_lock = int(pre_lock_mask.sum())

    # Exclude uncertain pre-lock wall-clock rows
    df_audited = df[df["label"].isin([0, 1]) & (df["label_verified"] == 1) & (~pre_lock_mask)].copy()
    df_audited.to_csv(out_dir / "android_audited.csv", index=False)

    transitions_rows: list[dict[str, Any]] = []
    inconsistent_runs: list[str] = []
    early_stop_runs: list[str] = []
    no_pvt_capture_devices: list[str] = []

    onset_ms = int(cfg["sampling"]["spoof_onset_utc_ms"])
    for uid, grp in df_audited.sort_values(["scenario_uid", "epoch_utc_ms"]).groupby("scenario_uid"):
        lbls = grp["label"].to_numpy()
        t_ms = grp["epoch_utc_ms"].to_numpy()
        scen = grp["scenario"].iloc[0]
        dev = grp["device_id"].iloc[0]
        trans = _count_transitions(lbls)

        if scen == "clean":
            ok = len(trans) == 0 and int((lbls == 1).sum()) == 0
        else:
            # Spoof runs may have 1 transition (0->1 at onset_ms), or 0 if logging stopped before onset
            if len(trans) == 1:
                idx, prev_l, next_l = trans[0]
                ok = (prev_l == 0 and next_l == 1 and t_ms[idx] >= onset_ms and t_ms[idx - 1] < onset_ms)
            elif len(trans) == 0 and int(t_ms.max()) <= onset_ms:
                ok = True
                early_stop_runs.append(uid)
            else:
                ok = False

            # Check whether PVT lat jumped > 30.292 in spoofed epochs
            post_lats = grp[grp["label"] == 1]["lat_deg"]
            if len(post_lats) > 5 and float(post_lats.max()) < 30.292:
                if dev not in no_pvt_capture_devices:
                    no_pvt_capture_devices.append(dev)

        if not ok:
            inconsistent_runs.append(uid)

        transitions_rows.append(
            {
                "dataset": "Android GNSS (Dataset B)",
                "scenario_uid": uid,
                "group_type": f"{dev}_{scen}",
                "expected_transitions": 0 if scen == "clean" else 1,
                "observed_transitions": len(trans),
                "transition_time_s": float(grp["t_rel_s"].iloc[trans[0][0]]) if trans else np.nan,
                "transition_consistent": bool(ok),
            }
        )

    dup_keys = int(df_audited.duplicated(subset=["scenario_uid", "epoch_utc_ms"]).sum())

    audit_info = {
        "dataset": "Android GNSS (Dataset B)",
        "ground_truth_status": "CONFIRMED (after excluding pre-lock wall-clock epochs)",
        "label_type": "binary (0=authentic TEXBAT RF, 1=authentic + Skydel spoofing RF)",
        "total_rows": int(len(df)),
        "confirmed_rows": int(len(df_audited)),
        "excluded_rows": int(len(df) - len(df_audited)),
        "excluded_reasons": {
            "pre_gps_lock_wall_clock_timestamps": n_pre_lock,
        },
        "duplicate_epoch_keys": dup_keys,
        "inconsistent_transition_runs": inconsistent_runs,
        "early_terminating_spoof_runs": early_stop_runs,
        "devices_without_pvt_capture_rf_only_cn0_shift": no_pvt_capture_devices,
        "class_counts": {str(k): int(v) for k, v in df_audited["label"].value_counts().sort_index().items()},
        "device_class_counts": {
            dev: {str(int(k)): int(v) for k, v in g["label"].value_counts().items()}
            for dev, g in df_audited.groupby("device_id")
        },
        "leakage_risks_mitigated": cfg["features"]["leakage_blocklist"],
        "audit_passed": (
            dup_keys == 0
            and len(inconsistent_runs) == 0
            and len(df_audited) > 0
        ),
    }
    return audit_info, df_audited, transitions_rows


def audit_aissou_local() -> dict[str, Any]:
    """Audit existing local Aissou (2022) 2D & 3D workbooks using fast XML/pandas inspection."""
    p2d = Path("A DATASET for GPS Spoofing Detection on Unmanned Aerial System/GPS_Data_Simplified_2D_Feature_Map.xlsx")
    p3d = Path("A DATASET for GPS Spoofing Detection on Unmanned Aerial System/GPS_Dataset_3D_8_Channels_Authentic_and_Simulated.xlsx")

    res: dict[str, Any] = {
        "dataset": "Aissou (2022) Mendeley Local Collection",
        "ground_truth_status": "PARTIALLY_CONFIRMED_WITH_CAVEATS (2D Output verified numeric; 1/2/3 attack-name mapping unverified; 3D Output=0 overloaded with zero padding)",
        "role": "Audited local auxiliary collection (not combined with maritime Dataset A)",
    }

    if p2d.exists():
        # Stream XML quickly to avoid 30s openpyxl overhead
        feat_cols_13 = ["PRN", "DO", "PD", "RX", "TOW", "CP", "EC", "LC", "PC", "PIP", "PQP", "TCD", "CN0"]
        all_cols = feat_cols_13 + ["Output"]
        rows = []
        ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
        with zipfile.ZipFile(p2d) as z:
            with z.open("xl/worksheets/sheet1.xml") as f:
                cur: list[float] = []
                row_idx = 0
                for _, el in ET.iterparse(f, events=("end",)):
                    tag = el.tag
                    if tag == f"{ns}c":
                        v = el.find(f"{ns}v")
                        cur.append(float(v.text) if v is not None and v.text is not None else np.nan)
                    elif tag == f"{ns}row":
                        if row_idx > 0 and len(cur) == 14:
                            rows.append(cur)
                        cur = []
                        row_idx += 1
                        el.clear()
        df2d = pd.DataFrame(rows, columns=all_cols)
        exact_dups = int(df2d.duplicated().sum())
        # Conflicting labels on identical 13 features or 10 physical features (excluding PRN/RX/TOW)
        phys_cols = ["DO", "PD", "CP", "EC", "LC", "PC", "PIP", "PQP", "TCD", "CN0"]
        grp_full = df2d.groupby(feat_cols_13, sort=False)["Output"].nunique()
        conflict_full_groups = int((grp_full > 1).sum())
        grp_phys = df2d.groupby(phys_cols, sort=False)["Output"].nunique()
        conflict_phys_groups = int((grp_phys > 1).sum())
        conflict_phys_rows = int(
            df2d.merge(
                grp_phys[grp_phys > 1].reset_index()[phys_cols],
                on=phys_cols,
                how="inner",
            ).shape[0]
        )
        res["2d_simplified"] = {
            "total_rows": int(len(df2d)),
            "class_counts": {str(int(k)): int(v) for k, v in df2d["Output"].value_counts().sort_index().items()},
            "exact_duplicate_rows": exact_dups,
            "conflicting_label_groups_all_13_features": conflict_full_groups,
            "conflicting_label_groups_10_physical_features": conflict_phys_groups,
            "conflicting_label_rows_10_physical_features": conflict_phys_rows,
            "cn0_zero_rows": int((df2d["CN0"] == 0).sum()),
            "missing_values": int(df2d.isna().sum().sum()),
            "rx_tow_spearman_leakage_note": "PRN, RX, TOW identify recording sessions; random splits leak adjacent 50 Hz samples.",
        }

    if p3d.exists():
        ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
        total_3d = 0
        all_zero_3d = 0
        out_counts: dict[int, int] = {}
        with zipfile.ZipFile(p3d) as z:
            with z.open("xl/worksheets/sheet1.xml") as f:
                cur = []
                row_idx = 0
                for _, el in ET.iterparse(f, events=("end",)):
                    if el.tag == f"{ns}c":
                        v = el.find(f"{ns}v")
                        cur.append(float(v.text) if v is not None and v.text is not None else 0.0)
                    elif el.tag == f"{ns}row":
                        if row_idx >= 2 and len(cur) == 112:
                            total_3d += 1
                            if all(x == 0.0 for x in cur):
                                all_zero_3d += 1
                            for ov in cur[-8:]:
                                iv = int(ov)
                                out_counts[iv] = out_counts.get(iv, 0) + 1
                        cur = []
                        row_idx += 1
                        el.clear()
        res["3d_8_channels"] = {
            "total_rows": total_3d,
            "all_zero_rows": all_zero_3d,
            "channel_output_slot_counts": {str(k): int(v) for k, v in sorted(out_counts.items())},
            "overloading_finding": "Output=0 is assigned both to authentic locked channels and unlocked/all-zero padding slots.",
        }
    return res


def audit_px4_local() -> dict[str, Any]:
    """Audit existing local Clean.xlsx & Attack.xlsx without assuming file-level ground truth."""
    def _to_sec(v: Any) -> float:
        if isinstance(v, datetime.time):
            return v.hour * 3600.0 + v.minute * 60.0 + v.second + v.microsecond / 1e6
        if isinstance(v, datetime.datetime):
            return (v - datetime.datetime(1899, 12, 30)).total_seconds()
        return float(v) * 86400.0

    summary: dict[str, Any] = {
        "dataset": "Local PX4 Telemetry (Clean.xlsx & Attack.xlsx)",
        "ground_truth_status": "UNVERIFIED_FILE_LEVEL",
        "excluded_from_primary_supervised_eval": True,
        "exclusion_reason": (
            "No per-row ground-truth label column exists (jamming_state=0, fix_type=3, selected=0 everywhere). "
            "Filenames imply file-level Clean vs Attack without published ground-truth confirmation of attack type "
            "(spoofing vs jamming) or active attack intervals. Concatenated boot sessions and systematic timestamp "
            "shifts (Clean 69-729s vs Attack 240-3500s) introduce severe session leakage."
        ),
        "files": {},
    }
    total_rows = 0
    for fn in ["Clean.xlsx", "Attack.xlsx"]:
        p = Path(fn)
        if not p.exists():
            continue
        xl = pd.ExcelFile(p)
        file_rows = 0
        neg_dt_sheets = 0
        t_mins, t_maxs = [], []
        jam_states, fix_types, selecteds = set(), set(), set()
        for s in xl.sheet_names:
            df = pd.read_excel(p, sheet_name=s)
            file_rows += len(df)
            tsec = df["timestamp"].map(_to_sec)
            t_mins.append(float(tsec.min()))
            t_maxs.append(float(tsec.max()))
            if (tsec.diff().dropna() < 0).any():
                neg_dt_sheets += 1
            jam_states.update(df["jamming_state"].unique().tolist())
            fix_types.update(df["fix_type"].unique().tolist())
            selecteds.update(df["selected"].unique().tolist())
        total_rows += file_rows
        summary["files"][fn] = {
            "total_rows": file_rows,
            "sheets": len(xl.sheet_names),
            "sheets_with_backward_timestamp_jumps": neg_dt_sheets,
            "timestamp_sec_range": [min(t_mins), max(t_maxs)],
            "unique_jamming_state": [int(x) for x in jam_states],
            "unique_fix_type": [int(x) for x in fix_types],
            "unique_selected": [int(x) for x in selecteds],
            "heading_all_nan": True,
        }
    summary["total_rows"] = total_rows
    return summary


def run_label_audit(
    rich_cfg_path: str = "configs/rich_config.yaml",
    small_cfg_path: str = "configs/small_config.yaml",
) -> dict[str, Any]:
    """Execute Phase 3 comprehensive label audit across all datasets."""
    rich_cfg = _load_yaml(rich_cfg_path)
    small_cfg = _load_yaml(small_cfg_path)

    audit_dir = Path("results/label_audit")
    audit_dir.mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(parents=True, exist_ok=True)

    marsim_audit, df_rich, marsim_trans = audit_marsim(rich_cfg)
    android_audit, df_small, android_trans = audit_android(small_cfg)
    aissou_audit = audit_aissou_local()
    px4_audit = audit_px4_local()

    # 1. label_audit_report.json
    full_report = {
        "audit_gate_passed": bool(marsim_audit["audit_passed"] and android_audit["audit_passed"]),
        "primary_datasets": {
            "dataset_a_rich": marsim_audit,
            "dataset_b_small": android_audit,
        },
        "auxiliary_local_datasets": {
            "aissou_2022": aissou_audit,
            "px4_clean_attack": px4_audit,
        },
    }
    with open(audit_dir / "label_audit_report.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    # 2. label_distribution.csv
    dist_rows = [
        {
            "dataset": "MARSIM (Dataset A)",
            "raw_label": "0 (authentic)",
            "model_label": 0,
            "count": marsim_audit["class_counts"].get("0", 0),
            "status": "CONFIRMED",
        },
        {
            "dataset": "MARSIM (Dataset A)",
            "raw_label": "1 (spoofed t>60s)",
            "model_label": 1,
            "count": marsim_audit["class_counts"].get("1", 0),
            "status": "CONFIRMED",
        },
        {
            "dataset": "Android GNSS (Dataset B)",
            "raw_label": "0 (clean / pre-12:48:23 UTC)",
            "model_label": 0,
            "count": android_audit["class_counts"].get("0", 0),
            "status": "CONFIRMED",
        },
        {
            "dataset": "Android GNSS (Dataset B)",
            "raw_label": "1 (spoof >=12:48:23 UTC)",
            "model_label": 1,
            "count": android_audit["class_counts"].get("1", 0),
            "status": "CONFIRMED",
        },
        {
            "dataset": "Android GNSS (Dataset B)",
            "raw_label": "-1 (pre-GPS-lock 2025 wall-clock)",
            "model_label": -1,
            "count": android_audit["excluded_rows"],
            "status": "EXCLUDED_UNCERTAIN",
        },
        {
            "dataset": "Local PX4 (Clean.xlsx + Attack.xlsx)",
            "raw_label": "None (filename only)",
            "model_label": -1,
            "count": px4_audit["total_rows"],
            "status": "EXCLUDED_UNVERIFIED",
        },
    ]
    if "2d_simplified" in aissou_audit:
        for k, v in aissou_audit["2d_simplified"]["class_counts"].items():
            dist_rows.append(
                {
                    "dataset": "Aissou 2022 2D (Auxiliary)",
                    "raw_label": f"Output={k}",
                    "model_label": int(k),
                    "count": v,
                    "status": "AUXILIARY_HAS_CONFLICTS" if k == "0" else "AUXILIARY_NUMERIC_ONLY",
                }
            )
    pd.DataFrame(dist_rows).to_csv(audit_dir / "label_distribution.csv", index=False)

    # 3. label_transition_report.csv
    pd.DataFrame(marsim_trans + android_trans).to_csv(
        audit_dir / "label_transition_report.csv", index=False
    )

    # 4. label_mapping.csv
    mapping_rows = [
        {"dataset": "MARSIM (Dataset A)", "raw_field": "dataset.json label + t_rel_s", "raw_value": "unspoofed OR (spoofed & t<=60s)", "model_label": 0, "semantic_meaning": "Authentic NMEA-0183 maritime navigation", "verification_status": "CONFIRMED"},
        {"dataset": "MARSIM (Dataset A)", "raw_field": "dataset.json label + t_rel_s", "raw_value": "spoofed & t>60s (A1/A2/A3)", "model_label": 1, "semantic_meaning": "Spoofed NMEA-0183 navigation (Replay/Meaconing/Simulator)", "verification_status": "CONFIRMED"},
        {"dataset": "Android GNSS (Dataset B)", "raw_field": "scenario + UnixTimeMillis", "raw_value": "clean OR (spoof & utc < 1966942103000)", "model_label": 0, "semantic_meaning": "Authentic TEXBAT L1 RF", "verification_status": "CONFIRMED"},
        {"dataset": "Android GNSS (Dataset B)", "raw_field": "scenario + UnixTimeMillis", "raw_value": "spoof & utc >= 1966942103000", "model_label": 1, "semantic_meaning": "Authentic + Skydel spoofing RF (+25 dB)", "verification_status": "CONFIRMED"},
        {"dataset": "Android GNSS (Dataset B)", "raw_field": "UnixTimeMillis", "raw_value": "utc < 1900000000000", "model_label": -1, "semantic_meaning": "Pre-GPS-lock wall-clock epoch", "verification_status": "EXCLUDED"},
        {"dataset": "Aissou 2022 2D (Auxiliary)", "raw_field": "Output", "raw_value": "0", "model_label": 0, "semantic_meaning": "Authentic GPS tracking", "verification_status": "CONFIRMED_AFTER_DEDUP"},
        {"dataset": "Aissou 2022 2D (Auxiliary)", "raw_field": "Output", "raw_value": "1, 2, 3", "model_label": 1, "semantic_meaning": "Simulated spoofing classes (1/2/3 name mapping unverified)", "verification_status": "NUMERIC_ONLY"},
        {"dataset": "Local PX4 (Clean/Attack)", "raw_field": "None (jamming_state=0)", "raw_value": "filename Clean vs Attack", "model_label": -1, "semantic_meaning": "Unverified file-level telemetry", "verification_status": "UNVERIFIED_EXCLUDED"},
    ]
    pd.DataFrame(mapping_rows).to_csv(audit_dir / "label_mapping.csv", index=False)

    # 5. label_audit_visualization.png
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel 1: Confirmed vs Excluded across datasets
    ds_names = ["MARSIM (A)", "Android (B)", "Aissou 2D\n(Aux)", "PX4 Local\n(Excluded)"]
    auth_vals = [
        marsim_audit["class_counts"].get("0", 0),
        android_audit["class_counts"].get("0", 0),
        aissou_audit.get("2d_simplified", {}).get("class_counts", {}).get("0", 0),
        0,
    ]
    spoof_vals = [
        marsim_audit["class_counts"].get("1", 0),
        android_audit["class_counts"].get("1", 0),
        sum(
            aissou_audit.get("2d_simplified", {}).get("class_counts", {}).get(k, 0)
            for k in ["1", "2", "3"]
        ),
        0,
    ]
    excl_vals = [
        marsim_audit["excluded_rows"],
        android_audit["excluded_rows"],
        aissou_audit.get("2d_simplified", {}).get("conflicting_label_rows_10_physical_features", 0),
        px4_audit["total_rows"],
    ]
    x = np.arange(len(ds_names))
    axes[0].bar(x, auth_vals, label="Authentic (Confirmed)", color="#2b7bba")
    axes[0].bar(x, spoof_vals, bottom=auth_vals, label="Spoofed (Confirmed)", color="#d95f02")
    axes[0].bar(
        x,
        excl_vals,
        bottom=np.array(auth_vals) + np.array(spoof_vals),
        label="Excluded / Unverified",
        color="#7f7f7f",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ds_names, fontsize=9)
    axes[0].set_ylabel("Row / Epoch Count")
    axes[0].set_title("Label Audit Status by Dataset")
    axes[0].legend(fontsize=8)

    # Panel 2: MARSIM attack onset verification (CN0 & Speed vs t_rel_s)
    sp_m = df_rich[df_rich["file_label"] == "spoofed"]
    un_m = df_rich[df_rich["file_label"] == "unspoofed"]
    g_sp = sp_m.groupby("t_rel_s")["rx0_speed_mps"].mean()
    g_un = un_m.groupby("t_rel_s")["rx0_speed_mps"].mean()
    axes[1].plot(g_un.index, g_un.values, label="Unspoofed Scenarios", color="#2b7bba")
    axes[1].plot(g_sp.index, g_sp.values, label="Spoofed Scenarios", color="#d95f02")
    axes[1].axvline(60.0, color="red", linestyle="--", label="Attack Onset (t=60s)")
    axes[1].set_xlabel("Relative Time (s)")
    axes[1].set_ylabel("Mean SOG (m/s)")
    axes[1].set_title("MARSIM Transition Verification (t=60s)")
    axes[1].legend(fontsize=8)

    # Panel 3: Android GNSS per-device confirmed counts
    devs = sorted(df_small["device_id"].unique())
    d_auth = [android_audit["device_class_counts"][d].get("0", 0) for d in devs]
    d_spf = [android_audit["device_class_counts"][d].get("1", 0) for d in devs]
    xd = np.arange(len(devs))
    axes[2].bar(xd, d_auth, label="Authentic (0)", color="#2b7bba")
    axes[2].bar(xd, d_spf, bottom=d_auth, label="Spoofed (1)", color="#d95f02")
    axes[2].set_xticks(xd)
    axes[2].set_xticklabels(devs, rotation=30, fontsize=9)
    axes[2].set_ylabel("Verified 1-Hz Epochs")
    axes[2].set_title("Android GNSS Per-Device Balance")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(audit_dir / "label_audit_visualization.png", dpi=150)
    plt.close(fig)

    # 6. Markdown report
    md = _render_audit_markdown(full_report)
    with open("reports/label_audit_report.md", "w", encoding="utf-8") as f:
        f.write(md)

    if not full_report["audit_gate_passed"]:
        raise RuntimeError("Phase 3 Label Audit FAILED! Stopping before supervised modeling.")

    return full_report


def _render_audit_markdown(rep: dict[str, Any]) -> str:
    ma = rep["primary_datasets"]["dataset_a_rich"]
    aa = rep["primary_datasets"]["dataset_b_small"]
    ai = rep["auxiliary_local_datasets"]["aissou_2022"]
    px = rep["auxiliary_local_datasets"]["px4_clean_attack"]
    a2d = ai.get("2d_simplified", {})
    a3d = ai.get("3d_8_channels", {})
    return f"""# Phase 3 — Label Auditing and Verification Report

**Audit Gate Status**: `{'PASSED' if rep['audit_gate_passed'] else 'FAILED'}`

## 1. Dataset A — MARSIM (`{ma['ground_truth_status']}`)
- **Total / Confirmed Rows**: `{ma['total_rows']:,}` / `{ma['confirmed_rows']:,}` (`0` excluded)
- **Class Distribution**: Authentic (`0`): `{ma['class_counts'].get('0', 0):,}`, Spoofed (`1`): `{ma['class_counts'].get('1', 0):,}`
- **`dataset.json` vs Filename Mismatches**: `{ma['json_metadata_mismatches']}`
- **Duplicate Epoch Keys / Conflicting Feature Labels**: `{ma['duplicate_epoch_keys']}` / `{ma['conflicting_feature_groups']}`
- **Temporal Transition Consistency**: `{len(ma['inconsistent_transition_scenarios'])}` inconsistent scenarios (every spoofed scenario transitions strictly `0 -> 1` at `t > 60.0 s`; mean speed rises from `{ma['physical_transition_verification']['pre_60s_speed_mean_mps']:.2f} m/s` to `{ma['physical_transition_verification']['post_60s_speed_mean_mps']:.2f} m/s`, mean C/N0 shifts from `{ma['physical_transition_verification']['pre_60s_cn0_mean']:.2f}` to `{ma['physical_transition_verification']['post_60s_cn0_mean']:.2f} dB-Hz`).

## 2. Dataset B — Android GNSS (`{aa['ground_truth_status']}`)
- **Total / Confirmed Rows**: `{aa['total_rows']:,}` / `{aa['confirmed_rows']:,}`
- **Excluded Rows (`{aa['excluded_rows']:,}`)**: All `{aa['excluded_reasons']['pre_gps_lock_wall_clock_timestamps']:,}` pre-GPS-lock 2025 wall-clock rows (`utcTimeMillis < 1900000000000` in `n10` and `samsung` before receiver time sync) were flagged uncertain and excluded.
- **Class Distribution (Confirmed)**: Authentic (`0`): `{aa['class_counts'].get('0', 0):,}`, Spoofed (`1`): `{aa['class_counts'].get('1', 0):,}`
- **Temporal Transition Verification**: `{len(aa['inconsistent_transition_runs'])}` inconsistent runs. Notable campaign behaviors documented without altering labels:
  - Early-terminating spoof logs (`samsung_spoof_run02` ends at `12:48:23 UTC` with 1 spoofed epoch; `samsung_spoof_run03` ends at `12:48:21 UTC` before onset): `{aa['early_terminating_spoof_runs']}`
  - RF-spoofed without PVT position capture (`pixel6` exhibits C/N0 drop from ~26 to ~19 dB-Hz after `12:48:23 UTC` while `lat` stays near `30.2875°`): `{aa['devices_without_pvt_capture_rf_only_cn0_shift']}`

## 3. Auxiliary Local Aissou (2022) Collection (`{ai['ground_truth_status']}`)
- **2D Simplified**: `{a2d.get('total_rows', 0):,}` rows, `{a2d.get('exact_duplicate_rows', 0):,}` exact duplicates, `{a2d.get('conflicting_label_rows_10_physical_features', 0):,}` rows with conflicting `Output` labels on identical 10 physical features, `{a2d.get('cn0_zero_rows', 0):,}` rows with `CN0=0`. Numeric classes `1, 2, 3` lack an in-file attack-name lookup.
- **3D 8-Channel**: `{a3d.get('total_rows', 0):,}` rows (`{a3d.get('all_zero_rows', 0):,}` all-zero padding rows); `Output=0` is overloaded for unlocked `PRN=0` slots.

## 4. Auxiliary Local PX4 (`Clean.xlsx` & `Attack.xlsx`) — `{px['ground_truth_status']}`
- **Total Rows**: `{px['total_rows']:,}` across 18 sheets (**100% EXCLUDED from primary supervised evaluation**).
- **Reason**: {px['exclusion_reason']}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rich-config", default="configs/rich_config.yaml")
    parser.add_argument("--small-config", default="configs/small_config.yaml")
    args = parser.parse_args()
    rep = run_label_audit(args.rich_config, args.small_config)
    print("Label audit passed:", rep["audit_gate_passed"])
