"""Phase 4 — Causal Navigation & GNSS Signal Feature Engineering.

All temporal differences and rolling window statistics are strictly causal
(computed from current and past epochs only within each independent recording group).
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6371000.0

# Shared single-receiver kinematic & signal-quality features compatible across
# MARSIM (Dataset A) and Android GNSS (Dataset B) for cross-dataset testing.
CANONICAL_FEATURES = [
    "speed_mps",
    "implied_speed_mps",
    "speed_residual_mps",
    "accel_mps2",
    "jerk_mps3",
    "abs_delta_cog_deg",
    "turn_rate_dps",
    "num_sats",
    "cn0_mean",
    "cn0_std",
    "cn0_min",
    "cn0_max",
    "cn0_range",
    "cn0_delta",
    "speed_roll_mean_5",
    "speed_roll_std_5",
    "speed_roll_mean_15",
    "speed_roll_std_15",
    "accel_roll_std_5",
    "turn_rate_roll_mean_5",
    "turn_rate_roll_std_5",
    "cn0_roll_mean_5",
    "cn0_roll_std_5",
    "cn0_roll_mean_15",
    "cn0_roll_std_15",
    "cn0_z_15",
    "speed_z_15",
    "pos_residual_roll_mean_5",
]

MARSIM_EXTRA_FEATURES = [
    "hdop",
    "vdop",
    "pdop",
    "pdop_delta",
    "utc_dt_err",
    "inter_rx_dist_m",
    "inter_rx_dist_err_m",
    "inter_rx_speed_diff",
    "inter_rx_cog_diff",
    "inter_rx_cn0_diff",
    "inter_rx_utc_diff",
]

ANDROID_EXTRA_FEATURES = [
    "accuracy_m",
    "raw_obs_count",
    "pr_rate_std",
    "clock_bias_unc_log10",
    "clock_drift_abs",
]


def haversine_m_vec(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Vectorized Haversine distance in meters."""
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def wrap_angle_diff_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Signed minimal circular difference (a - b) in [-180, 180] degrees."""
    diff = (a - b + 180.0) % 360.0 - 180.0
    return diff


def _add_single_rx_kinematics(
    df: pd.DataFrame,
    group_col: str,
    time_col: str,
    lat_col: str,
    lon_col: str,
    speed_col: str,
    cog_col: str,
    sat_col: str,
    cn0_mean_col: str,
    cn0_std_col: str,
    cn0_min_col: str,
    cn0_max_col: str,
) -> pd.DataFrame:
    """Compute strictly causal single-receiver kinematic and signal features per group."""
    df = df.sort_values([group_col, time_col]).reset_index(drop=True)
    grp = df.groupby(group_col, sort=False)

    dt = grp[time_col].diff().fillna(1.0).clip(lower=0.1)
    prev_lat = grp[lat_col].shift(1)
    prev_lon = grp[lon_col].shift(1)
    step_dist = haversine_m_vec(
        prev_lat.to_numpy(dtype=float),
        prev_lon.to_numpy(dtype=float),
        df[lat_col].to_numpy(dtype=float),
        df[lon_col].to_numpy(dtype=float),
    )
    step_dist = np.where(np.isnan(step_dist), 0.0, step_dist)
    implied_speed = step_dist / dt.to_numpy(dtype=float)

    # First-epoch speed fallback if NMEA warm-up missing
    spd = df[speed_col].astype(float).copy()
    # Fill initial NaNs causally within group using bfill ONLY if all prior are NaN, else ffill;
    # better: use implied_speed=0 at t=0 without peeking into future!
    spd_clean = grp[speed_col].ffill().fillna(0.0)

    speed_residual = np.abs(implied_speed - spd_clean.to_numpy(dtype=float))
    # First epoch per group has no prior point so set implied_speed = spd_clean, residual = 0
    is_first = grp.cumcount() == 0
    implied_speed = np.where(is_first, spd_clean.to_numpy(dtype=float), implied_speed)
    speed_residual = np.where(is_first, 0.0, speed_residual)

    df["speed_mps"] = spd_clean
    df["implied_speed_mps"] = implied_speed
    df["speed_residual_mps"] = speed_residual

    df["accel_mps2"] = df.groupby(group_col, sort=False)["speed_mps"].diff().fillna(0.0) / dt
    df["jerk_mps3"] = df.groupby(group_col, sort=False)["accel_mps2"].diff().fillna(0.0) / dt

    # Circular COG change (0 when stationary or COG missing)
    cog = df[cog_col].astype(float)
    prev_cog = grp[cog_col].shift(1).astype(float)
    d_cog = np.abs(wrap_angle_diff_deg(cog.to_numpy(), prev_cog.to_numpy()))
    d_cog = np.where(np.isnan(d_cog) | (df["speed_mps"].to_numpy() < 0.05) | is_first, 0.0, d_cog)
    df["abs_delta_cog_deg"] = d_cog
    df["turn_rate_dps"] = d_cog / dt.to_numpy(dtype=float)

    df["num_sats"] = df.groupby(group_col, sort=False)[sat_col].ffill().fillna(0.0).astype(float)
    df["cn0_mean"] = df.groupby(group_col, sort=False)[cn0_mean_col].ffill().fillna(0.0).astype(float)
    df["cn0_std"] = df.groupby(group_col, sort=False)[cn0_std_col].ffill().fillna(0.0).astype(float)
    df["cn0_min"] = df.groupby(group_col, sort=False)[cn0_min_col].ffill().fillna(0.0).astype(float)
    df["cn0_max"] = df.groupby(group_col, sort=False)[cn0_max_col].ffill().fillna(0.0).astype(float)
    df["cn0_range"] = df["cn0_max"] - df["cn0_min"]
    df["cn0_delta"] = df.groupby(group_col, sort=False)["cn0_mean"].diff().fillna(0.0)

    # Strictly causal rolling windows (min_periods=1, backward-looking only)
    for w in (5, 15):
        df[f"speed_roll_mean_{w}"] = (
            df.groupby(group_col, sort=False)["speed_mps"]
            .rolling(w, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
        df[f"speed_roll_std_{w}"] = (
            df.groupby(group_col, sort=False)["speed_mps"]
            .rolling(w, min_periods=1)
            .std()
            .fillna(0.0)
            .reset_index(level=0, drop=True)
        )
        df[f"cn0_roll_mean_{w}"] = (
            df.groupby(group_col, sort=False)["cn0_mean"]
            .rolling(w, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
        df[f"cn0_roll_std_{w}"] = (
            df.groupby(group_col, sort=False)["cn0_mean"]
            .rolling(w, min_periods=1)
            .std()
            .fillna(0.0)
            .reset_index(level=0, drop=True)
        )

    df["accel_roll_std_5"] = (
        df.groupby(group_col, sort=False)["accel_mps2"]
        .rolling(5, min_periods=1)
        .std()
        .fillna(0.0)
        .reset_index(level=0, drop=True)
    )
    df["turn_rate_roll_mean_5"] = (
        df.groupby(group_col, sort=False)["turn_rate_dps"]
        .rolling(5, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    df["turn_rate_roll_std_5"] = (
        df.groupby(group_col, sort=False)["turn_rate_dps"]
        .rolling(5, min_periods=1)
        .std()
        .fillna(0.0)
        .reset_index(level=0, drop=True)
    )
    df["pos_residual_roll_mean_5"] = (
        df.groupby(group_col, sort=False)["speed_residual_mps"]
        .rolling(5, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    # Causal z-scores relative to past 15s window (shifted by 1 to measure deviation from prior baseline)
    prior_cn0_mean = df.groupby(group_col, sort=False)["cn0_roll_mean_15"].shift(1).fillna(df["cn0_mean"])
    prior_cn0_std = df.groupby(group_col, sort=False)["cn0_roll_std_15"].shift(1).fillna(0.5)
    df["cn0_z_15"] = (df["cn0_mean"] - prior_cn0_mean) / (prior_cn0_std + 0.25)

    prior_spd_mean = df.groupby(group_col, sort=False)["speed_roll_mean_15"].shift(1).fillna(df["speed_mps"])
    prior_spd_std = df.groupby(group_col, sort=False)["speed_roll_std_15"].shift(1).fillna(0.5)
    df["speed_z_15"] = (df["speed_mps"] - prior_spd_mean) / (prior_spd_std + 0.25)

    return df


def engineer_marsim_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Engineer causal maritime features for MARSIM Dataset A."""
    out = _add_single_rx_kinematics(
        df=df.copy(),
        group_col="scenario_uid",
        time_col="t_rel_s",
        lat_col="rx0_lat_deg",
        lon_col="rx0_lon_deg",
        speed_col="rx0_speed_mps",
        cog_col="rx0_cog_deg",
        sat_col="rx0_num_sats",
        cn0_mean_col="rx0_cn0_mean",
        cn0_std_col="rx0_cn0_std",
        cn0_min_col="rx0_cn0_min",
        cn0_max_col="rx0_cn0_max",
    )

    grp = out.groupby("scenario_uid", sort=False)
    out["hdop"] = grp["rx0_hdop"].ffill().fillna(2.5)
    out["vdop"] = grp["rx0_vdop"].ffill().fillna(1.5)
    out["pdop"] = grp["rx0_pdop"].ffill().fillna(3.0)
    out["pdop_delta"] = out.groupby("scenario_uid", sort=False)["pdop"].diff().fillna(0.0)

    dt_pcap = grp["t_rel_s"].diff().fillna(1.0)
    dt_utc = grp["rx0_utc_sec"].diff().fillna(dt_pcap)
    out["utc_dt_err"] = np.abs(dt_utc - dt_pcap)

    # Dual-receiver maritime antenna baseline consistency (nominal 4.0 m)
    inter_dist = haversine_m_vec(
        out["rx0_lat_deg"].to_numpy(dtype=float),
        out["rx0_lon_deg"].to_numpy(dtype=float),
        out["rx1_lat_deg"].to_numpy(dtype=float),
        out["rx1_lon_deg"].to_numpy(dtype=float),
    )
    out["inter_rx_dist_m"] = np.where(np.isnan(inter_dist), 4.0, inter_dist)
    out["inter_rx_dist_err_m"] = np.abs(out["inter_rx_dist_m"] - 4.0)

    rx1_spd = grp["rx1_speed_mps"].ffill().fillna(out["speed_mps"])
    out["inter_rx_speed_diff"] = np.abs(out["speed_mps"] - rx1_spd)

    rx0_cog = grp["rx0_cog_deg"].ffill().fillna(0.0)
    rx1_cog = grp["rx1_cog_deg"].ffill().fillna(rx0_cog)
    out["inter_rx_cog_diff"] = np.abs(wrap_angle_diff_deg(rx0_cog.to_numpy(), rx1_cog.to_numpy()))

    rx1_cn0 = grp["rx1_cn0_mean"].ffill().fillna(out["cn0_mean"])
    out["inter_rx_cn0_diff"] = np.abs(out["cn0_mean"] - rx1_cn0)
    out["inter_rx_utc_diff"] = np.abs(out["rx0_utc_sec"] - out["rx1_utc_sec"]).fillna(0.0)

    feature_cols = CANONICAL_FEATURES + MARSIM_EXTRA_FEATURES
    return out, feature_cols


def engineer_android_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Engineer causal features for Android GNSS Dataset B."""
    out = _add_single_rx_kinematics(
        df=df.copy(),
        group_col="scenario_uid",
        time_col="t_rel_s",
        lat_col="lat_deg",
        lon_col="lon_deg",
        speed_col="speed_mps",
        cog_col="cog_deg",
        sat_col="num_sats",
        cn0_mean_col="cn0_mean",
        cn0_std_col="cn0_std",
        cn0_min_col="cn0_min",
        cn0_max_col="cn0_max",
    )

    grp = out.groupby("scenario_uid", sort=False)
    out["accuracy_m"] = grp["accuracy_m"].ffill().fillna(10.0)
    out["raw_obs_count"] = grp["raw_obs_count"].ffill().fillna(0.0)
    out["pr_rate_std"] = grp["pr_rate_std"].ffill().fillna(0.0)
    bias_unc = grp["clock_bias_unc_ns"].ffill().fillna(1.0).clip(lower=1.0)
    out["clock_bias_unc_log10"] = np.log10(bias_unc)
    out["clock_drift_abs"] = np.abs(grp["clock_drift_ns_s"].ffill().fillna(0.0))

    feature_cols = CANONICAL_FEATURES + ANDROID_EXTRA_FEATURES
    return out, feature_cols
