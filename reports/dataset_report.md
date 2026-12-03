# Phase 2 — Dataset Discovery and Selection Report

## 1. Selection Criteria & Landscape Assessment

Candidate datasets were evaluated on authentic GNSS availability, verified spoofing scenarios, verified ground-truth labels, temporal continuity, maritime/vessel relevance, kinematic + signal-quality richness, scenario diversity, and independent receiver coverage:

1. **MARSIM (`10.5281/zenodo.8202936`) — Selected as Dataset A (Richest Maritime Dataset)**:
   - Specifically designed for **maritime GPS spoofing detection** on a moving/turning vessel (`20 kn`, `0.5 deg/s`) with dual NMEA-0183 receivers separated by `4 m`.
   - Provides 43,320 independent 120-second 1-Hz recordings across 3 distinct spoofing attacker families (`A1` Replay, `A2` Meaconing, `A3` Simulator shift), verified `dataset.json` labels, and documented attack onset (`t > 60 s`).
   - From the full 43,320-scenario parameter space, `1500` independent scenarios (`250` uniformly stratified per `attacker_type × file_label` stratum) were parsed into `178,750` 1-Hz dual-receiver epochs.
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
- **Parsed Epochs**: `178,750` (Authentic `0`: `135,000`, Spoofed `1`: `43,750`)
- **Independent Scenarios**: `1500` (`A1`: `493` approx, `A2`, `A3`, balanced unspoofed/spoofed)
- **Sampling Frequency**: `1.0 Hz` (`t = 0..120 s` per scenario)
- **Raw Columns**: `37` (dual-receiver NMEA RMC/GSV/GSA/GGA/VTG observables + scenario metadata)
- **Missing Values**: `66,000` (primarily initial 0–2 s warm-up empty SOG/COG in NMEA `GPRMC`/`GPVTG` before receiver velocity initialization)
- **Label Definition**: `0 = Authentic NMEA navigation` (`unspoofed` scenarios and `t <= 60 s` prefix of `spoofed` scenarios); `1 = Spoofed NMEA navigation` (`t > 60 s` of `spoofed` scenarios).
- **Known Limitations**: Simulated NMEA-0183 traffic on a single vessel trajectory model (`20 kn`, `0.5 deg/s` turn); no multipath or rough sea-state wave motion.

## 3. Dataset B Summary — Android GNSS Spoofing (Small Dataset)

- **Original Source & Citation**: Argo, R., & Closas, P. (2026). *Android GNSS Raw Measurements in Spoofing Environments* (v1.0.0). Zenodo. DOI: `10.5281/zenodo.22289148`.
- **Download Location**: `https://zenodo.org/records/22289148`
- **License**: `CC BY 4.0` / `Apache 2.0`
- **Parsed 1-Hz Epochs**: `19,597` (Verified Authentic `0`: `14,894`, Verified Spoofed `1`: `4,703`, Unverified pre-lock wall-clock rows `-1`: `0`)
- **Independent Receivers / Runs**: `8` physical smartphone receivers, `48` independent 8-minute runs
- **Sampling Frequency**: `1.0 Hz` aligned `Fix` + `Raw` + `Status`
- **Raw Columns**: `28`
- **Missing Values**: `22,861` (e.g., empty `BearingDegrees` and `SpeedAccuracyMps` on static `Fix` epochs when stationary)
- **Label Definition**: `0 = Authentic TEXBAT L1 RF` (all `clean` runs, plus `utcTimeMillis < 1966942103000` in `spoof` runs); `1 = Overlaid TEXBAT + Skydel Spoofing RF` (`utcTimeMillis >= 1966942103000` in `spoof` runs); `-1 = Unverified` (pre-GPS-lock 2025 wall-clock timestamps `utcTimeMillis < 1900000000000`, excluded in Phase 3).
- **Known Limitations**: Static antenna in anechoic chamber (not moving vessel kinematics); `samsung` runs 02/03 terminate at/before spoof onset (`12:48:23 UTC`); `pixel6` exhibits C/N0 degradation (`26 -> 19 dB-Hz`) without PVT position capture (`lat` remains near `30.2875°`).
