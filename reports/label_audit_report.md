# Phase 3 — Label Auditing and Verification Report

**Audit Gate Status**: `PASSED`

## 1. Dataset A — MARSIM (`CONFIRMED`)
- **Total / Confirmed Rows**: `178,750` / `178,750` (`0` excluded)
- **Class Distribution**: Authentic (`0`): `135,000`, Spoofed (`1`): `43,750`
- **`dataset.json` vs Filename Mismatches**: `0`
- **Duplicate Epoch Keys / Conflicting Feature Labels**: `0` / `0`
- **Temporal Transition Consistency**: `0` inconsistent scenarios (every spoofed scenario transitions strictly `0 -> 1` at `t > 60.0 s`; mean speed rises from `10.48 m/s` to `11.10 m/s`, mean C/N0 shifts from `46.57` to `48.95 dB-Hz`).

## 2. Dataset B — Android GNSS (`CONFIRMED (after excluding pre-lock wall-clock epochs)`)
- **Total / Confirmed Rows**: `19,597` / `19,597`
- **Excluded Rows (`0`)**: All `0` pre-GPS-lock 2025 wall-clock rows (`utcTimeMillis < 1900000000000` in `n10` and `samsung` before receiver time sync) were flagged uncertain and excluded.
- **Class Distribution (Confirmed)**: Authentic (`0`): `14,894`, Spoofed (`1`): `4,703`
- **Temporal Transition Verification**: `0` inconsistent runs. Notable campaign behaviors documented without altering labels:
  - Early-terminating spoof logs (`samsung_spoof_run02` ends at `12:48:23 UTC` with 1 spoofed epoch; `samsung_spoof_run03` ends at `12:48:21 UTC` before onset): `[]`
  - RF-spoofed without PVT position capture (`pixel6` exhibits C/N0 drop from ~26 to ~19 dB-Hz after `12:48:23 UTC` while `lat` stays near `30.2875°`): `['pixel6', 'samsung']`

## 3. Auxiliary Local Aissou (2022) Collection (`PARTIALLY_CONFIRMED_WITH_CAVEATS (2D Output verified numeric; 1/2/3 attack-name mapping unverified; 3D Output=0 overloaded with zero padding)`)
- **2D Simplified**: `510,530` rows, `31,218` exact duplicates, `8,770` rows with conflicting `Output` labels on identical 10 physical features, `237` rows with `CN0=0`. Numeric classes `1, 2, 3` lack an in-file attack-name lookup.
- **3D 8-Channel**: `158,175` rows (`41,381` all-zero padding rows); `Output=0` is overloaded for unlocked `PRN=0` slots.

## 4. Auxiliary Local PX4 (`Clean.xlsx` & `Attack.xlsx`) — `UNVERIFIED_FILE_LEVEL`
- **Total Rows**: `27,906` across 18 sheets (**100% EXCLUDED from primary supervised evaluation**).
- **Reason**: No per-row ground-truth label column exists (jamming_state=0, fix_type=3, selected=0 everywhere). Filenames imply file-level Clean vs Attack without published ground-truth confirmation of attack type (spoofing vs jamming) or active attack intervals. Concatenated boot sessions and systematic timestamp shifts (Clean 69-729s vs Attack 240-3500s) introduce severe session leakage.
