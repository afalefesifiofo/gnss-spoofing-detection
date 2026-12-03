# Final Research Report — Naval GPS/GNSS Spoofing Detection

## 1. Dataset Selection and Justification

To evaluate naval GPS/GNSS spoofing detection with both maritime domain fidelity and cross-receiver generalization under limited data, two verified, non-overlapping public datasets were selected alongside a complete audit of existing repository files:

1. **Dataset A (Richest Maritime Dataset) — MARSIM (`10.5281/zenodo.8202936`, CC BY 4.0)**:
   - **Justification**: Specifically models maritime vessel navigation (`20 kn` cruise, `0.5 deg/s` turn rate) with dual NMEA-0183 GPS receivers (`192.168.0.10` & `192.168.0.11`, `4 m` antenna baseline) at `1 Hz` across three distinct attacker models: Replay (`A1`), Meaconing (`A2`), and gradual Simulator position-shift (`A3`).
   - **Sampled Configuration**: `1,500` scenarios (`250` uniformly stratified across the 2D parameter grid per `attacker_type × label` stratum) yielding `178,750` 1-Hz epochs (`135,000` authentic, `43,750` spoofed).
2. **Dataset B (Small Independent Dataset) — Android GNSS Raw Measurements in Spoofing Environments (`10.5281/zenodo.22289148`, CC BY 4.0 / Apache 2.0)**:
   - **Justification**: Independent laboratory RF testbed combining clean TEXBAT GPS L1 signals with Skydel spoofing RF (`+25 dB`, `1 km` north shift at `12:48:23 UTC`) across **8 distinct hardware receivers** (`48` runs, `19,597` 1-Hz aligned `Fix + Raw + Status` epochs). Enables strict unseen-receiver generalization testing and shares 28 single-receiver kinematic and C/N0 features with MARSIM.
3. **Existing Local Collections Audited & Excluded from Primary Modeling**:
   - **Aissou (2022) Mendeley 2D/3D (`10.17632/z7dj3yyzt8.3`)**: Signal-tracking UAS/ground dataset (`510,530` 2D rows; `158,175` 3D rows). Contains `31,218` exact duplicates, `8,770` rows with conflicting `Output` labels on identical physical features, and `41,381` all-zero 3D rows where `Output=0` is overloaded for unlocked `PRN=0` channels. Incompatible with maritime PVT kinematics and excluded from dataset combination.
   - **Local PX4 `Clean.xlsx` & `Attack.xlsx` (`27,906` rows)**: Lacks any per-row ground-truth label (`jamming_state=0`, `fix_type=3`, `selected=0` throughout), exhibits Excel `datetime.time` formatting issues, concatenated boot sessions with negative `dt`, and systematic timestamp shifts between files. Marked `UNVERIFIED_FILE_LEVEL` and excluded from primary supervised evaluation.

## 2. Label Reliability and Audit Results

Phase 3 ([src/label_audit.py](../src/label_audit.py)) executed as a mandatory gate before training:
- **MARSIM (Dataset A)**: `0` `dataset.json` metadata mismatches, `0` duplicate `(scenario_uid, epoch_idx)` keys, `0` conflicting feature labels, and `0` inconsistent transitions across all `1,500` scenarios (verified `0 -> 1` transition strictly at `t > 60 s`).
- **Android GNSS (Dataset B)**: `0` duplicate epoch keys and `0` inconsistent temporal transitions (`19,597` verified GPS-provider epochs; pre-lock 2025 wall-clock fixes filtered via `Provider == 'GPS'` and `utc >= 1900000000000`). **Critical Hardware Finding**: Receiver `pixel6` exhibits an inverse RF response under spoofing (`C/N0` drops from `~26` to `~19 dB-Hz` after `12:48:23 UTC` without PVT capture), whereas the other 7 devices jump `+15–20 dB-Hz` and capture a spoof-induced position fix.

## 3. Preprocessing Methodology & Feature Engineering

- **Causal Feature Engineering ([src/feature_engineering.py](../src/feature_engineering.py))**: All finite differences (`accel_mps2`, `jerk_mps3`, `turn_rate_dps`, `cn0_delta`, `utc_dt_err`) and rolling baselines (`W ∈ {5, 15}` s, `cn0_z_15`, `speed_z_15`) are strictly backward-looking within each `scenario_uid`. Zero future information is accessed.
- **Maritime Dual-Receiver Features (MARSIM)**: `inter_rx_dist_m`, `inter_rx_dist_err_m` (deviation from `4.0 m` baseline), `inter_rx_speed_diff`, `inter_rx_cog_diff`, `inter_rx_cn0_diff`, `inter_rx_utc_diff`, plus `hdop`, `vdop`, `pdop`.
- **Canonical Transfer Features (`28` features)**: Single-receiver relative kinematics and signal-quality observables shared identically between MARSIM `rx0` and Android GNSS (absolute `lat`/`lon`/`alt` and IDs are strictly blocklisted).
- **Leakage-Free Preprocessing ([src/preprocessing.py](../src/preprocessing.py))**: `SimpleImputer(strategy='median')` + `RobustScaler()` fitted exclusively on `train.csv`.

## 4. Experimental Methodology

- **Group-Disjoint Splitting ([src/dataset_splitting.py](../src/dataset_splitting.py))**:
  - **Dataset A (MARSIM)**: Stratified 70% / 15% / 15% split by `scenario_uid` (`1,050 / 225 / 225` scenarios; `125,125 / 26,813 / 26,812` epochs; `~24.5%` spoofed in each split).
  - **Dataset B (Android GNSS)**: Strict receiver-disjoint split by `device_id` (`5` train devices: `10T, n10, nord, oppo, samsung` [`11,776` rows]; `1` val device: `pixel5` [`2,621` rows]; `2` test devices: `pixel4, pixel6` [`5,200` rows]).
- **Models Evaluated**: 8 classical/unsupervised/physics/hybrid models (`LogisticRegression`, `RandomForest`, `XGBoost`, `LightGBM`, `SVM_RBF`, `IsolationForest` trained on authentic-only rows, `PhysicsConsistency`, `HybridPhysicsML`) and 6 PyTorch deep learning architectures (`MLP`, `CNN1D`, `LSTM`, `GRU`, `CNN_LSTM`, `TimeSeriesTransformer` with causal attention mask).

## 5. Quantitative Results & Model Comparison

### Dataset A (MARSIM Maritime — Disjoint Scenarios)
- **Sequence Deep Learning dominates overall**: **`GRU`** achieves the highest Test F1 (`0.9966`, Recall `0.9965`, FPR `0.0011`, ROC-AUC `0.9998`, PR-AUC `0.9997`, Mean Latency `0.20 s`, `3.92 FA/hr`), closely followed by **`LSTM`** (`F1 = 0.9954`), **`TimeSeriesTransformer`** (`F1 = 0.9952`, `AUC = 0.9999`), **`CNN_LSTM`** (`F1 = 0.9951`, lowest `FPR = 0.0006` = `2.14 FA/hr`), and **`CNN1D`** (`F1 = 0.9943`).
- **Classical & Hybrid**: **`HybridPhysicsML`** (`F1 = 0.9871`, 95% CI `0.9849–0.9893`, `AUC = 0.9994`, `Lat = 0.42 s`) outperforms all standalone classical models (`LightGBM` `0.9842`, `XGBoost` `0.9839`, `RandomForest` `0.9827`, `SVM_RBF` `0.9574`, `LogisticRegression` `0.9406`), particularly on stealthy **`A3` Simulator drift** (`F1 = 0.9650` vs `LightGBM` `0.9556`).
- **SHAP Interpretability**: XGBoost SHAP values identify `cn0_roll_mean_15`, `inter_rx_dist_m`, `cn0_mean`, `speed_roll_mean_5/15`, `speed_mps`, and `inter_rx_speed_diff` as top maritime spoofing discriminators.

### Dataset B (Android GNSS — Unseen Hardware Receivers `pixel4` + `pixel6`)
- **Critical Generalization Finding**: Every supervised classifier (`LightGBM` `F1=0.6307`, `XGBoost` `0.6299`, `RandomForest` `0.6289`, `LSTM` `0.6210`, `Transformer` `0.6115`) achieves `0.98–0.998` F1 on `pixel4` (`pixel5`-like `+C/N0` capture) but collapses on `pixel6` (`0.00–0.075` F1) because `pixel6`'s modem responds to the spoofer with a `C/N0` drop (`26 -> 19 dB-Hz`) rather than a surge.
- **Unsupervised Anomaly Detection Excels Under Hardware Shift**: **`IsolationForest`** (fitted solely on authentic data) achieves **Test F1 = `0.8514` (`Recall = 0.8555`, `FPR = 0.0551`, `ROC-AUC = 0.9733`)** across BOTH `pixel4` (`F1 = 0.8972`, `AUC = 0.9878`) and `pixel6` (`F1 = 0.8061`, `AUC = 0.9714`) with `0.00 s` mean detection latency!

## 6. Cross-Dataset Generalization

On the 28 canonical single-receiver features (`CANONICAL_FEATURES`):
- **`LightGBM`** preserves strong ranking separation in zero-shot transfer in **both directions**: `MARSIM -> Android` **ROC-AUC = `0.8627`** (`PR-AUC = 0.7911`) and `Android -> MARSIM` **ROC-AUC = `0.8485`** (`PR-AUC = 0.7743`).
- However, fixed source decision thresholds and `RobustScaler` parameters suffer severe calibration shift (`Android -> MARSIM` `FPR = 1.000` because a `20 kn` moving ship lies outside a static laboratory receiver's `0 m/s` speed distribution). Cross-platform deployment therefore requires target-domain baseline normalization (e.g., per-vessel authentic calibration) rather than raw threshold transfer.

## 7. Limitations

1. **MARSIM Simulation Realism**: MARSIM uses simulated NMEA-0183 streams on a single constant-turn vessel trajectory without sea-state wave heave, multipath, or vessel maneuvering diversity.
2. **Android GNSS Domain Differences**: Dataset B is static in an anechoic chamber with a single abrupt `+25 dB` spoofing profile and lacks NMEA DOP/dual-receiver baseline measurements.
3. **Excluded Local Telemetry**: `Clean.xlsx` / `Attack.xlsx` lack verified per-row ground truth and cannot support supervised naval claims.

## 8. Recommended Architecture for Naval GPS Spoofing Detection

Deploy a **two-tier hybrid defense** onboard vessels:
1. **Primary Supervised Temporal Detector (`GRU` or `CNN-LSTM` / `HybridPhysicsML`)** leveraging dual-antenna baseline consistency (`inter_rx_dist_err_m`, `inter_rx_speed_diff`, `inter_rx_utc_diff`) and causal kinematic/C/N0 sequences — achieving `99.2–99.7%` detection rate at `0.06–0.11%` FPR (`2.1–3.9` false alarms/hour) and `< 0.4 s` mean latency on maritime threats.
2. **Parallel Unsupervised Anomaly Guard (`IsolationForest` calibrated per-receiver on authentic sea-trial baselines)** to catch novel or hardware-specific failure modes (analogous to the `pixel6` C/N0-drop signature) where supervised models face out-of-distribution receiver shifts.

## 9. Future Research Directions

1. Collect real sea-trial multi-vessel GNSS/NMEA + IMU + AIS + raw IQ recordings across diverse sea states and receiver chipsets.
2. Combine per-vessel unsupervised normalization (z-scoring against recent authentic cruise baselines) with sequence neural networks to improve zero-shot cross-vessel threshold transfer.
3. Integrate multi-sensor consistency checks (INS/gyrocompass/DVL/radar) to defeat coordinated dual-antenna simulator attacks (`A3`).
