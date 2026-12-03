"""Phase 2 — Dataset Discovery, Parsing, and Registry Generation.

Discovers and inventories existing repository datasets, parses Dataset A (MARSIM
maritime NMEA-0183) and Dataset B (Android GNSS Spoofing raw + PVT measurements)
into clean epoch-aligned tables, and generates reports/dataset_report.md.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
from pathlib import Path
from typing import Any

import dpkt
import numpy as np
import pandas as pd
import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def nmea_coord_to_deg(coord_str: str, hemi: str) -> float:
    """Convert NMEA ddmm.mmmmm / dddmm.mmmmm coordinate to signed decimal degrees."""
    if not coord_str or not hemi:
        return float("nan")
    val = float(coord_str)
    deg = int(val // 100)
    minutes = val - deg * 100.0
    out = deg + minutes / 60.0
    if hemi in ("S", "W"):
        out = -out
    return out


def nmea_utc_to_sec(utc_str: str) -> float:
    """Convert NMEA hhmmss.sss UTC string to seconds since midnight."""
    if not utc_str or len(utc_str) < 6:
        return float("nan")
    hh = int(utc_str[0:2])
    mm = int(utc_str[2:4])
    ss = float(utc_str[4:])
    return hh * 3600.0 + mm * 60.0 + ss


def parse_marsim_pcap(
    pcap_path: str | Path,
    scenario_meta: dict[str, Any],
    attack_onset_sec_exclusive: float = 60.0,
) -> list[dict[str, Any]]:
    """Parse a single MARSIM dual-receiver NMEA-0183 pcap into 1-Hz epoch records."""
    epochs: dict[int, dict[str, dict[str, Any]]] = {}
    t0: float | None = None

    with open(pcap_path, "rb") as f:
        pcap = dpkt.pcap.Reader(f)
        for ts, buf in pcap:
            if t0 is None:
                t0 = ts
            epoch_idx = int(round(ts - t0))
            eth = dpkt.ethernet.Ethernet(buf)
            ip = eth.data
            if not hasattr(ip, "data") or not hasattr(ip.data, "data"):
                continue
            src = ".".join(str(b) for b in ip.src)
            rx_key = "rx0" if src.endswith(".10") else ("rx1" if src.endswith(".11") else None)
            if rx_key is None:
                continue

            ep = epochs.setdefault(epoch_idx, {}).setdefault(
                rx_key, {"snr_list": [], "t_pcap_rel": ts - t0}
            )
            payload = ip.data.data.decode(errors="ignore")
            for raw_line in payload.splitlines():
                line = raw_line.strip()
                if not line.startswith("$"):
                    continue
                body = line.split("*")[0]
                parts = body.split(",")
                tag = parts[0]

                if tag == "$GPRMC" and len(parts) >= 10:
                    if parts[1]:
                        ep["utc_sec"] = nmea_utc_to_sec(parts[1])
                    ep["rmc_status"] = parts[2]
                    if parts[3] and parts[4]:
                        ep["lat_deg"] = nmea_coord_to_deg(parts[3], parts[4])
                    if parts[5] and parts[6]:
                        ep["lon_deg"] = nmea_coord_to_deg(parts[5], parts[6])
                    if parts[7]:
                        ep["sog_knots"] = float(parts[7])
                    if parts[8]:
                        ep["cog_deg"] = float(parts[8])

                elif tag == "$GPVTG" and len(parts) >= 8:
                    if parts[1]:
                        ep["cog_deg"] = float(parts[1])
                    if parts[5]:
                        ep["sog_knots"] = float(parts[5])

                elif tag == "$GPGGA" and len(parts) >= 10:
                    if parts[1]:
                        ep["utc_sec"] = nmea_utc_to_sec(parts[1])
                    if parts[6]:
                        ep["fix_quality"] = int(parts[6])
                    if parts[7]:
                        ep["num_sats"] = int(parts[7])
                    if parts[8]:
                        ep["hdop"] = float(parts[8])
                    if parts[9]:
                        ep["alt_m"] = float(parts[9])

                elif tag == "$GPGSA" and len(parts) >= 18:
                    if parts[15]:
                        ep["pdop"] = float(parts[15])
                    if parts[16]:
                        ep["hdop"] = float(parts[16])
                    if parts[17]:
                        ep["vdop"] = float(parts[17])

                elif tag == "$GPGSV" and len(parts) >= 4:
                    if parts[3]:
                        ep["gsv_sats"] = int(parts[3])
                    # Each satellite block is 4 fields: PRN, elev, azim, SNR
                    for i in range(4, len(parts) - 3, 4):
                        snr_s = parts[i + 3]
                        if snr_s:
                            try:
                                ep["snr_list"].append(float(snr_s))
                            except ValueError:
                                pass

    fname = scenario_meta["filename"]
    attacker_type = scenario_meta["scenario"]
    file_label = scenario_meta["label"]
    scenario_uid = fname.replace(".pcap", "")
    stratum = f"{attacker_type}_{file_label}"

    rows: list[dict[str, Any]] = []
    for epoch_idx in sorted(epochs.keys()):
        pair = epochs[epoch_idx]
        rx0 = pair.get("rx0", {})
        rx1 = pair.get("rx1", {})
        if not rx0 or not rx1:
            continue

        t_rel_s = float(epoch_idx)
        is_spoofed = 1 if (file_label == "spoofed" and t_rel_s > attack_onset_sec_exclusive) else 0

        def rx_stats(rx: dict[str, Any], prefix: str) -> dict[str, Any]:
            snrs = rx.get("snr_list", [])
            sog_kn = rx.get("sog_knots", float("nan"))
            return {
                f"{prefix}_utc_sec": rx.get("utc_sec", float("nan")),
                f"{prefix}_lat_deg": rx.get("lat_deg", float("nan")),
                f"{prefix}_lon_deg": rx.get("lon_deg", float("nan")),
                f"{prefix}_alt_m": rx.get("alt_m", float("nan")),
                f"{prefix}_speed_mps": sog_kn * 0.514444 if not math.isnan(sog_kn) else float("nan"),
                f"{prefix}_cog_deg": rx.get("cog_deg", float("nan")),
                f"{prefix}_num_sats": rx.get("num_sats", float("nan")),
                f"{prefix}_hdop": rx.get("hdop", float("nan")),
                f"{prefix}_vdop": rx.get("vdop", float("nan")),
                f"{prefix}_pdop": rx.get("pdop", float("nan")),
                f"{prefix}_cn0_mean": float(np.mean(snrs)) if snrs else float("nan"),
                f"{prefix}_cn0_std": float(np.std(snrs)) if snrs else float("nan"),
                f"{prefix}_cn0_min": float(np.min(snrs)) if snrs else float("nan"),
                f"{prefix}_cn0_max": float(np.max(snrs)) if snrs else float("nan"),
            }

        row: dict[str, Any] = {
            "scenario_uid": scenario_uid,
            "filename": fname,
            "attacker_type": attacker_type,
            "file_label": file_label,
            "stratum": stratum,
            "epoch_idx": epoch_idx,
            "t_rel_s": t_rel_s,
            "label": is_spoofed,
            "label_verified": 1,
        }
        row.update(rx_stats(rx0, "rx0"))
        row.update(rx_stats(rx1, "rx1"))
        rows.append(row)

    return rows


def build_marsim_dataset(cfg: dict[str, Any]) -> pd.DataFrame:
    """Stratified scenario sampling and NMEA parsing for MARSIM Dataset A."""
    raw_dir = Path(cfg["raw_dir"])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "marsim_epochs.csv"

    ds_json_path = raw_dir / "dataset.json"
    if not ds_json_path.exists():
        raise FileNotFoundError(f"MARSIM dataset.json not found at {ds_json_path}")

    with open(ds_json_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    meta_df = pd.DataFrame(metadata)
    meta_df["stratum"] = meta_df["scenario"] + "_" + meta_df["label"]
    max_per_stratum = int(cfg["sampling"]["max_scenarios_per_stratum"])
    seed = int(cfg["sampling"]["random_seed"])
    onset = float(cfg["sampling"]["attack_onset_sec_exclusive"])

    selected_entries: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    for stratum, grp in meta_df.groupby("stratum", sort=True):
        grp_sorted = grp.sort_values("filename").reset_index(drop=True)
        if len(grp_sorted) > max_per_stratum:
            # Uniform deterministic strided sampling across sorted parameter-space filenames
            idx = np.linspace(0, len(grp_sorted) - 1, max_per_stratum, dtype=int)
            # Ensure uniqueness
            idx = np.unique(idx)
            if len(idx) < max_per_stratum:
                remaining = np.setdiff1d(np.arange(len(grp_sorted)), idx)
                extra = rng.choice(remaining, size=max_per_stratum - len(idx), replace=False)
                idx = np.sort(np.concatenate([idx, extra]))
            chosen = grp_sorted.iloc[idx]
        else:
            chosen = grp_sorted
        selected_entries.extend(chosen.to_dict(orient="records"))

    all_rows: list[dict[str, Any]] = []
    for entry in selected_entries:
        pcap_path = raw_dir / entry["filename"]
        if not pcap_path.exists():
            continue
        all_rows.extend(parse_marsim_pcap(pcap_path, entry, attack_onset_sec_exclusive=onset))

    df = pd.DataFrame(all_rows)
    df.to_csv(out_csv, index=False)
    return df


def _safe_float(s: str) -> float:
    if not s:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def parse_android_gnss_file(
    txt_path: str | Path,
    manifest_row: dict[str, Any],
    spoof_onset_utc_ms: int,
) -> list[dict[str, Any]]:
    """Parse one Android GnssLogger txt file into 1-Hz epoch-aligned records."""
    fix_hdr: list[str] = []
    raw_hdr: list[str] = []
    status_hdr: list[str] = []
    fix_rows: list[list[str]] = []
    raw_rows: list[list[str]] = []
    status_rows: list[list[str]] = []

    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line.startswith("# Fix,"):
                fix_hdr = line[2:].split(",")
            elif line.startswith("# Raw,"):
                raw_hdr = line[2:].split(",")
            elif line.startswith("# Status,"):
                status_hdr = line[2:].split(",")
            elif line.startswith("Fix,"):
                fix_rows.append(line.split(","))
            elif line.startswith("Raw,"):
                raw_rows.append(line.split(","))
            elif line.startswith("Status,"):
                status_rows.append(line.split(","))

    if not fix_hdr or not raw_hdr:
        return []

    # Index lookup helpers
    fi = {c: i for i, c in enumerate(fix_hdr)}
    ri = {c: i for i, c in enumerate(raw_hdr)}
    si = {c: i for i, c in enumerate(status_hdr)}

    # Group Raw and Status by rounded 1-second UTC epoch
    raw_by_sec: dict[int, list[list[str]]] = {}
    for r in raw_rows:
        t_ms = int(_safe_float(r[ri["utcTimeMillis"]])) if len(r) > ri["utcTimeMillis"] and r[ri["utcTimeMillis"]] else 0
        if t_ms <= 0:
            continue
        sec = int(round(t_ms / 1000.0))
        raw_by_sec.setdefault(sec, []).append(r)

    status_by_sec: dict[int, list[list[str]]] = {}
    for s in status_rows:
        t_ms = int(_safe_float(s[si["UnixTimeMillis"]])) if len(s) > si["UnixTimeMillis"] and s[si["UnixTimeMillis"]] else 0
        if t_ms <= 0:
            continue
        sec = int(round(t_ms / 1000.0))
        status_by_sec.setdefault(sec, []).append(s)

    # Filter GPS provider fixes and align on 1-second grid
    fix_by_sec: dict[int, list[str]] = {}
    for fx in fix_rows:
        if len(fx) <= fi["UnixTimeMillis"]:
            continue
        if fx[fi["Provider"]] != "GPS":
            continue
        t_ms_str = fx[fi["UnixTimeMillis"]]
        if not t_ms_str:
            continue
        sec = int(round(float(t_ms_str) / 1000.0))
        # Keep latest GPS fix within the 1-s bucket
        fix_by_sec[sec] = fx

    device_id = str(manifest_row["device_id"])
    device_model = str(manifest_row["device_model"])
    scenario = str(manifest_row["scenario"])
    run_number = int(manifest_row["run_number"])
    fname = Path(str(manifest_row["file_path"])).name
    scenario_uid = f"{device_id}_{scenario}_run{run_number:02d}"

    secs = sorted(fix_by_sec.keys())
    if not secs:
        return []

    # Reference start time among valid GPS-locked epochs if available
    valid_secs = [s for s in secs if s * 1000 >= 1900000000000]
    t_ref_sec = valid_secs[0] if valid_secs else secs[0]

    rows: list[dict[str, Any]] = []
    for idx, sec in enumerate(secs):
        fx = fix_by_sec[sec]
        utc_ms = int(float(fx[fi["UnixTimeMillis"]]))
        lat = _safe_float(fx[fi["LatitudeDegrees"]])
        lon = _safe_float(fx[fi["LongitudeDegrees"]])
        alt = _safe_float(fx[fi["AltitudeMeters"]])
        spd = _safe_float(fx[fi["SpeedMps"]])
        acc = _safe_float(fx[fi["AccuracyMeters"]])
        brg = _safe_float(fx[fi["BearingDegrees"]])
        spd_acc = _safe_float(fx[fi["SpeedAccuracyMps"]]) if "SpeedAccuracyMps" in fi and len(fx) > fi["SpeedAccuracyMps"] else float("nan")

        r_list = raw_by_sec.get(sec, [])
        s_list = status_by_sec.get(sec, [])

        raw_cn0 = [_safe_float(r[ri["Cn0DbHz"]]) for r in r_list if len(r) > ri["Cn0DbHz"]]
        raw_cn0 = [v for v in raw_cn0 if not math.isnan(v)]
        raw_pr_rate = [_safe_float(r[ri["PseudorangeRateMetersPerSecond"]]) for r in r_list if len(r) > ri["PseudorangeRateMetersPerSecond"]]
        raw_pr_rate = [v for v in raw_pr_rate if not math.isnan(v)]
        raw_bias_unc = [_safe_float(r[ri["BiasUncertaintyNanos"]]) for r in r_list if len(r) > ri["BiasUncertaintyNanos"]]
        raw_bias_unc = [v for v in raw_bias_unc if not math.isnan(v)]
        raw_drift = [_safe_float(r[ri["DriftNanosPerSecond"]]) for r in r_list if len(r) > ri["DriftNanosPerSecond"]]
        raw_drift = [v for v in raw_drift if not math.isnan(v)]
        raw_full_bias = [_safe_float(r[ri["FullBiasNanos"]]) for r in r_list if len(r) > ri["FullBiasNanos"]]
        raw_full_bias = [v for v in raw_full_bias if not math.isnan(v)]

        used_sats = sum(
            1 for s in s_list
            if len(s) > si["UsedInFix"] and s[si["UsedInFix"]] == "1"
        )
        if used_sats == 0 and r_list:
            used_sats = len({
                (r[ri["ConstellationType"]], r[ri["Svid"]])
                for r in r_list
                if len(r) > max(ri["ConstellationType"], ri["Svid"])
            })

        status_cn0 = [_safe_float(s[si["Cn0DbHz"]]) for s in s_list if len(s) > si["Cn0DbHz"]]
        status_cn0 = [v for v in status_cn0 if not math.isnan(v) and v > 0]
        cn0_vals = raw_cn0 if raw_cn0 else status_cn0

        if utc_ms < 1900000000000:
            # Pre-lock 2025 wall-clock timestamp before GPS time lock -> mark unverified for Phase 3 audit
            label = -1
            label_verified = 0
        elif scenario == "clean":
            label = 0
            label_verified = 1
        elif scenario == "spoof":
            label = 1 if utc_ms >= spoof_onset_utc_ms else 0
            label_verified = 1
        else:
            label = -1
            label_verified = 0

        rows.append(
            {
                "scenario_uid": scenario_uid,
                "filename": fname,
                "device_id": device_id,
                "device_model": device_model,
                "scenario": scenario,
                "run_number": run_number,
                "epoch_idx": idx,
                "epoch_utc_ms": utc_ms,
                "t_rel_s": float(sec - t_ref_sec),
                "label": label,
                "label_verified": label_verified,
                "lat_deg": lat,
                "lon_deg": lon,
                "alt_m": alt,
                "speed_mps": spd,
                "cog_deg": brg,
                "accuracy_m": acc,
                "speed_accuracy_mps": spd_acc,
                "num_sats": float(used_sats),
                "raw_obs_count": float(len(r_list)),
                "cn0_mean": float(np.mean(cn0_vals)) if cn0_vals else float("nan"),
                "cn0_std": float(np.std(cn0_vals)) if cn0_vals else float("nan"),
                "cn0_min": float(np.min(cn0_vals)) if cn0_vals else float("nan"),
                "cn0_max": float(np.max(cn0_vals)) if cn0_vals else float("nan"),
                "pr_rate_std": float(np.std(raw_pr_rate)) if raw_pr_rate else float("nan"),
                "clock_bias_unc_ns": float(np.mean(raw_bias_unc)) if raw_bias_unc else float("nan"),
                "clock_drift_ns_s": float(np.mean(raw_drift)) if raw_drift else float("nan"),
                "full_bias_ns": float(np.mean(raw_full_bias)) if raw_full_bias else float("nan"),
            }
        )

    return rows


def build_android_dataset(cfg: dict[str, Any]) -> pd.DataFrame:
    """Parse all 48 Android GNSS runs into datasets/small_dataset/android_epochs.csv."""
    raw_dir = Path(cfg["raw_dir"])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "android_epochs.csv"

    manifest = pd.read_csv(raw_dir / "dataset_manifest.csv")
    spoof_onset = int(cfg["sampling"]["spoof_onset_utc_ms"])

    all_rows: list[dict[str, Any]] = []
    for _, mrow in manifest.iterrows():
        fp = raw_dir / str(mrow["file_path"])
        if fp.exists():
            all_rows.extend(parse_android_gnss_file(fp, mrow.to_dict(), spoof_onset))

    df = pd.DataFrame(all_rows)
    df.to_csv(out_csv, index=False)
    return df


def summarize_local_px4_workbooks() -> dict[str, Any]:
    """Read-only summary of existing Clean.xlsx and Attack.xlsx without assuming labels."""
    info: dict[str, Any] = {}
    for fname in ["Clean.xlsx", "Attack.xlsx"]:
        p = Path(fname)
        if not p.exists():
            continue
        xl = pd.ExcelFile(p)
        total_rows = 0
        sheets = []
        for s in xl.sheet_names:
            df = pd.read_excel(p, sheet_name=s)
            total_rows += len(df)
            sheets.append({"sheet": s, "rows": int(len(df)), "cols": int(len(df.columns))})
        info[fname] = {"total_rows": total_rows, "sheets": sheets, "columns": list(df.columns)}
    return info


def run_discovery(
    rich_cfg_path: str = "configs/rich_config.yaml",
    small_cfg_path: str = "configs/small_config.yaml",
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Execute Phase 2 dataset discovery, parsing, and documentation."""
    rich_cfg = load_yaml(rich_cfg_path)
    small_cfg = load_yaml(small_cfg_path)

    rich_csv = Path(rich_cfg["output_dir"]) / "marsim_epochs.csv"
    small_csv = Path(small_cfg["output_dir"]) / "android_epochs.csv"

    if force_rebuild or not rich_csv.exists():
        df_rich = build_marsim_dataset(rich_cfg)
    else:
        df_rich = pd.read_csv(rich_csv)

    if force_rebuild or not small_csv.exists():
        df_small = build_android_dataset(small_cfg)
    else:
        df_small = pd.read_csv(small_csv)

    px4_info = summarize_local_px4_workbooks()

    registry = {
        "dataset_a_rich": {
            "name": rich_cfg["display_name"],
            "source_doi": rich_cfg["source_doi"],
            "paper_doi": rich_cfg["paper_doi"],
            "license": rich_cfg["license"],
            "rows": int(len(df_rich)),
            "spoofed_rows": int((df_rich["label"] == 1).sum()),
            "authentic_rows": int((df_rich["label"] == 0).sum()),
            "scenarios": int(df_rich["scenario_uid"].nunique()),
            "sampling_hz": 1.0,
            "missing_values": int(df_rich.isna().sum().sum()),
            "csv_path": str(rich_csv),
        },
        "dataset_b_small": {
            "name": small_cfg["display_name"],
            "source_doi": small_cfg["source_doi"],
            "license": small_cfg["license"],
            "rows": int(len(df_small)),
            "spoofed_rows": int((df_small["label"] == 1).sum()),
            "authentic_rows": int((df_small["label"] == 0).sum()),
            "unverified_rows": int((df_small["label_verified"] == 0).sum()),
            "devices": int(df_small["device_id"].nunique()),
            "runs": int(df_small["scenario_uid"].nunique()),
            "sampling_hz": 1.0,
            "missing_values": int(df_small.isna().sum().sum()),
            "csv_path": str(small_csv),
        },
        "auxiliary_local_px4": px4_info,
    }

    Path("datasets").mkdir(parents=True, exist_ok=True)
    with open("datasets/dataset_registry.json", "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)

    report = _render_dataset_report(registry, df_rich, df_small)
    Path("reports").mkdir(parents=True, exist_ok=True)
    with open("reports/dataset_report.md", "w", encoding="utf-8") as f:
        f.write(report)

    return registry


def _render_dataset_report(
    reg: dict[str, Any], df_rich: pd.DataFrame, df_small: pd.DataFrame
) -> str:
    ra = reg["dataset_a_rich"]
    rb = reg["dataset_b_small"]
    return f"""# Phase 2 — Dataset Discovery and Selection Report

## 1. Selection Criteria & Landscape Assessment

Candidate datasets were evaluated on authentic GNSS availability, verified spoofing scenarios, verified ground-truth labels, temporal continuity, maritime/vessel relevance, kinematic + signal-quality richness, scenario diversity, and independent receiver coverage:

1. **MARSIM (`10.5281/zenodo.8202936`) — Selected as Dataset A (Richest Maritime Dataset)**:
   - Specifically designed for **maritime GPS spoofing detection** on a moving/turning vessel (`20 kn`, `0.5 deg/s`) with dual NMEA-0183 receivers separated by `4 m`.
   - Provides 43,320 independent 120-second 1-Hz recordings across 3 distinct spoofing attacker families (`A1` Replay, `A2` Meaconing, `A3` Simulator shift), verified `dataset.json` labels, and documented attack onset (`t > 60 s`).
   - From the full 43,320-scenario parameter space, `{ra['scenarios']}` independent scenarios (`250` uniformly stratified per `attacker_type × file_label` stratum) were parsed into `{ra['rows']:,}` 1-Hz dual-receiver epochs.
2. **Android GNSS Raw Measurements in Spoofing Environments (`10.5281/zenodo.22289148`) — Selected as Dataset B (Small Independent Dataset)**:
   - Independent laboratory RF collection campaign across **8 distinct hardware GNSS receivers** (`10T`, `n10`, `nord`, `oppo`, `pixel4`, `pixel5`, `pixel6`, `samsung`), `48` total runs (3 clean + 3 spoofed per device), combining TEXBAT authentic L1 RF with Safran Skydel spoofed L1 RF (`+25 dB` advantage, 1 km north shift starting at `12:48:23 UTC` = `1966942103000 ms`).
   - Provides both PVT navigation (`Fix`) and raw signal-quality observables (`Raw`/`Status`) at 1 Hz, enabling direct single-receiver cross-dataset generalization testing with MARSIM.
3. **Existing Local Aissou (2022) Mendeley Dataset (`10.17632/z7dj3yyzt8.3`) — Audited Auxiliary Signal-Space Collection**:
   - Ground-vehicle/rooftop UAS signal-tracking dataset (510,530 2D rows; 158,175 3D rows). Audited in Phase 3 for duplicate conflicts (`8,770` conflicting-label rows) and zero-filled 3D channel slots. Not a maritime navigation dataset and lacks position/velocity/heading kinematics, so not combined with MARSIM.
4. **Existing Local `Clean.xlsx` & `Attack.xlsx` — Audited & Excluded from Primary Supervised Evaluation**:
   - PX4 `vehicle_gps_position` telemetry (27,906 rows across 18 sheets). Lacks per-row ground-truth labels (`jamming_state=0`, `selected=0` throughout) and suffers from Excel `datetime.time` formatting and concatenated boot sessions. Excluded from primary supervised ground-truth claims per Phase 3 protocol.

## 2. Dataset A Summary — MARSIM (Richest Dataset)

- **Original Source & Citation**: Spravil, J., Hemminghaus, C., von Rechenberg, M., Padilla, E., & Bauer, J. (2023). *Detecting Maritime GPS Spoofing Attacks Based on NMEA Sentence Integrity Monitoring*. JMSE, 11(5), 928. DOI: `10.3390/jmse11050928`. Dataset DOI: `10.5281/zenodo.8202936`.
- **Download Location**: `https://zenodo.org/records/8202936`
- **License**: `CC BY 4.0`
- **Parsed Epochs**: `{ra['rows']:,}` (Authentic `0`: `{ra['authentic_rows']:,}`, Spoofed `1`: `{ra['spoofed_rows']:,}`)
- **Independent Scenarios**: `{ra['scenarios']}` (`A1`: `{(df_rich['attacker_type']=='A1').sum()//121}` approx, `A2`, `A3`, balanced unspoofed/spoofed)
- **Sampling Frequency**: `1.0 Hz` (`t = 0..120 s` per scenario)
- **Raw Columns**: `{df_rich.shape[1]}` (dual-receiver NMEA RMC/GSV/GSA/GGA/VTG observables + scenario metadata)
- **Missing Values**: `{ra['missing_values']:,}` (primarily initial 0–2 s warm-up empty SOG/COG in NMEA `GPRMC`/`GPVTG` before receiver velocity initialization)
- **Label Definition**: `0 = Authentic NMEA navigation` (`unspoofed` scenarios and `t <= 60 s` prefix of `spoofed` scenarios); `1 = Spoofed NMEA navigation` (`t > 60 s` of `spoofed` scenarios).
- **Known Limitations**: Simulated NMEA-0183 traffic on a single vessel trajectory model (`20 kn`, `0.5 deg/s` turn); no multipath or rough sea-state wave motion.

## 3. Dataset B Summary — Android GNSS Spoofing (Small Dataset)

- **Original Source & Citation**: Argo, R., & Closas, P. (2026). *Android GNSS Raw Measurements in Spoofing Environments* (v1.0.0). Zenodo. DOI: `10.5281/zenodo.22289148`.
- **Download Location**: `https://zenodo.org/records/22289148`
- **License**: `CC BY 4.0` / `Apache 2.0`
- **Parsed 1-Hz Epochs**: `{rb['rows']:,}` (Verified Authentic `0`: `{rb['authentic_rows']:,}`, Verified Spoofed `1`: `{rb['spoofed_rows']:,}`, Unverified pre-lock wall-clock rows `-1`: `{rb['unverified_rows']:,}`)
- **Independent Receivers / Runs**: `{rb['devices']}` physical smartphone receivers, `{rb['runs']}` independent 8-minute runs
- **Sampling Frequency**: `1.0 Hz` aligned `Fix` + `Raw` + `Status`
- **Raw Columns**: `{df_small.shape[1]}`
- **Missing Values**: `{rb['missing_values']:,}` (e.g., empty `BearingDegrees` and `SpeedAccuracyMps` on static `Fix` epochs when stationary)
- **Label Definition**: `0 = Authentic TEXBAT L1 RF` (all `clean` runs, plus `utcTimeMillis < 1966942103000` in `spoof` runs); `1 = Overlaid TEXBAT + Skydel Spoofing RF` (`utcTimeMillis >= 1966942103000` in `spoof` runs); `-1 = Unverified` (pre-GPS-lock 2025 wall-clock timestamps `utcTimeMillis < 1900000000000`, excluded in Phase 3).
- **Known Limitations**: Static antenna in anechoic chamber (not moving vessel kinematics); `samsung` runs 02/03 terminate at/before spoof onset (`12:48:23 UTC`); `pixel6` exhibits C/N0 degradation (`26 -> 19 dB-Hz`) without PVT position capture (`lat` remains near `30.2875°`).
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    reg = run_discovery(force_rebuild=args.force)
    print(json.dumps({k: v for k, v in reg.items() if k != "auxiliary_local_px4"}, indent=2))
