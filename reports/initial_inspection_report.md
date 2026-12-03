# Phase 1 — Initial Repository Inspection Report

## 1. Existing Repository Inventory

At initial inspection of the local workspace, it contained **raw data files and reference PDFs only**, with no executable pipeline code, configuration files, or tests:

| Asset | Size | Structure | Role / Observations |
|---|---|---|---|
| `Clean.xlsx` | 2.34 MB | 9 sheets (`20m/50m/70m` × `stat/dyn1/dyn2`), 14,207 rows × 27 cols | PX4 `vehicle_gps_position` receiver telemetry (June 2022). No label column (`jamming_state=0`, `fix_type=3`, `selected=0`). |
| `Attack.xlsx` | 2.19 MB | 9 sheets (`20m/50m/70m` × `static/dyn1/dyn2`), 13,699 rows × 27 cols | PX4 `vehicle_gps_position` receiver telemetry. No per-row label column (`jamming_state=0`, `fix_type=3`, `selected=0`). |
| `A DATASET for GPS Spoofing Detection on Unmanned Aerial System/GPS_Data_Simplified_2D_Feature_Map.xlsx` | 72.4 MB | 1 sheet, 510,530 rows × 14 cols | Flattened signal-tracking observables (`PRN, DO, PD, RX, TOW, CP, EC, LC, PC, PIP, PQP, TCD, CN0`) + explicit `Output` (`0`: 397,825; `1`: 36,458; `2`: 44,232; `3`: 32,015). |
| `A DATASET for GPS Spoofing Detection on Unmanned Aerial System/GPS_Dataset_3D_8_Channels_Authentic_and_Simulated.xlsx` | 106.4 MB | 158,175 data rows × 112 cols (8 channels × 13 features + 8 `Output` cols) | 8-channel parallel tracking data; 41,381 all-zero rows. |
| `A DATASET for GPS Spoofing Detection on Unmanned Aerial System/GPS_Authentic_Data_3D_8_Channels.xlsx` | 105.6 MB | 159,145 data rows × 104 cols (8 channels × 13 features) | Authentic 8-channel tracking data without `Output`; 43,398 all-zero rows. |
| `A DATASET for GPS Spoofing Detection on Unmanned Aerial System.zip` | 259.0 MB | Archive of the three Mendeley workbooks | Original archive (CC BY 4.0, Aissou 2022, DOI `10.17632/z7dj3yyzt8.3`). |
| `Combined_GPS_Spoofing_Datasets_Summary.pdf` | 35.3 KB | 3-page summary note | Documents structural differences and warns against unverified label assumptions and random row splitting. |
| `GPS_Spoofing_Detection_by_Neural_Network_Machine_Learning.pdf` | 2.34 MB | 14-page IEEE A&E Systems Magazine article (Bose, June 2022) | Methodology background on C/N0, pseudorange, carrier phase, Doppler shift, and MLP spoofing detection. |

## 2. What Is Missing

1. **Maritime / Naval GNSS Spoofing Dataset**: None of the existing workspace files contain maritime vessel navigation data; both existing collections originate from UAS/ground-vehicle experiments.
2. **Label Auditing & Leakage Verification**: No automated label audit exists to check label semantics, duplicate conflicts, or temporal/metadata leakage.
3. **Executable Pipeline & Configs**: Missing `configs/`, `src/`, `models/`, `results/`, `reports/`, `tests/`, `requirements.txt`, `README.md`, and `run_all.py`.
4. **Reproducible Group-Based Splits & Evaluation Suite**: Missing scenario/session/receiver-grouped splits, classical + deep learning + physics-consistency baselines, latency/FPR-per-hour maritime metrics, visualizations, and cross-dataset evaluation.

## 3. Existing Data Integrity Bugs and Risks Identified

1. **`Clean.xlsx` / `Attack.xlsx` Missing Ground Truth & Timestamp Hazards**:
   - No per-row label column exists (`jamming_state=0`, `selected=0` throughout). File-level labels (`Clean=0`, `Attack=1`) are unverified against an authoritative protocol document and cannot distinguish whether entire sheets or sub-intervals are spoofed vs. jammed.
   - Excel stores `timestamp` as serial day fractions that `openpyxl`/`pandas` parse as `datetime.time` objects (`TypeError` on numeric differencing unless explicitly converted).
   - Individual sheets concatenate multiple boot sessions (`dt` jumps backward by up to `-1352.2 s`), and `timestamp` ranges differ systematically between `Clean.xlsx` (`68.9–729.4 s`) and `Attack.xlsx` (`239.9–3499.5 s`), creating severe session-timestamp leakage.
   - `time_utc_usec` is truncated to multiples of `10^10` (`1654460000000000`) or `0` in all `Clean.xlsx` sheets and static `Attack.xlsx` sheets; `heading` is 100% `NaN`; sheet names differ (`stat` vs `static`).
2. **Aissou (2022) 3D Workbook Zero-Padding Overloading**:
   - Contains 41,381 all-zero rows (out of 158,175) and unlocked channel slots (`PRN=0`) where `Output=0` is recorded alongside authentic locked channels.
3. **Aissou (2022) 2D Workbook Duplicates, Label Conflicts, and Leakage**:
   - Contains 31,218 exact duplicate rows (6.1%) plus duplicate feature vectors with contradictory `Output` labels across reused authentic/simulated blocks.
   - `RX`, `TOW`, and `PRN` encode recording session identity; naive random row splits leak 50 Hz temporally adjacent samples across train and test.
   - Numeric spoofing classes `1, 2, 3` do not carry an in-file lookup to `simplistic`, `intermediate`, and `sophisticated`.

## 4. Plan for Correction

- **Preserve** all original files untouched in the repository root.
- **Acquire and validate** two verified, complementary datasets for naval GPS spoofing detection:
  - **Dataset A (Richest Maritime Dataset)**: **MARSIM** (`10.5281/zenodo.8202936`), NMEA-0183 vessel navigation recordings from dual GPS receivers with verified `dataset.json` scenario ground truth and exact `t=60 s` attack transitions.
  - **Dataset B (Small Independent Dataset)**: **Android GNSS Raw Measurements in Spoofing Environments** (`10.5281/zenodo.22289148`), 8 independent hardware GNSS receivers with verified clean vs. spoofed timestamps (`12:48:23 UTC`), providing both PVT navigation (`Fix`) and raw observables (`Raw`/`Status`).
- **Audit all four collections** (MARSIM, Android GNSS, Aissou 2D/3D, and Clean/Attack) in Phase 3 before any supervised modeling; exclude unverified or conflicting-label samples from primary supervised evaluation.
