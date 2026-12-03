# GNSS Spoofing Detection by Machine Learning

Research pipeline for detecting GPS/GNSS spoofing in maritime and receiver-measurement data. The project compares classical machine-learning, anomaly-detection, physics-based, hybrid, and deep-learning approaches, with special emphasis on leakage-resistant evaluation and cross-dataset generalization.

> **Data availability:** This repository contains the pipeline source, configurations, tests, reports, notebooks, trained models, and experiment results. Raw dataset files and generated epoch-level train/validation/test tables are excluded. Download the source datasets from their original records and place them in the configured paths before running the pipeline.

## What this project studies

The pipeline investigates two complementary questions:

1. **Within-dataset detection:** How well do models distinguish authentic and spoofed GNSS epochs when test groups are disjoint from training groups?
2. **Cross-dataset transfer:** Do models trained on one GNSS domain retain useful performance on another domain without fitting to the target test data?

The main experiments use two public datasets with different collection methods and sensor characteristics. Local datasets that lack reliable per-row labels are audited but excluded from the primary supervised evaluation.

## Headline findings

Results below summarize the current experiment reports; they are research results on the stated datasets, not operational performance guarantees.

| Evaluation | Result |
|---|---|
| MARSIM scenario-disjoint test | GRU achieved F1 **0.9966**, ROC-AUC **0.9998**, and FPR **0.0011** in the reported run. |
| Android unseen-receiver test | Isolation Forest achieved F1 **0.8514**, ROC-AUC **0.9733**, and FPR **0.0551** across the two held-out receivers. |
| MARSIM → Android zero-shot transfer | LightGBM achieved ROC-AUC **0.8627** and PR-AUC **0.7911**. |
| Android → MARSIM zero-shot transfer | LightGBM achieved ROC-AUC **0.8485** and PR-AUC **0.7743**, but the source-derived decision threshold yielded FPR near **1.0**. |

The cross-dataset results illustrate an important distinction: ranking metrics such as ROC-AUC can remain useful while the source-domain operating threshold fails under domain shift. A strong AUC alone does not establish a safe deployment threshold.

## Datasets

| Dataset | Role and characteristics | Source |
|---|---|---|
| **MARSIM (Dataset A)** | Maritime NMEA-0183 simulation with two GPS receivers, approximately 1 Hz sampling, and Replay (A1), Meaconing (A2), and Simulator (A3) attack scenarios. The experiment samples 1,500 scenarios, producing 178,750 epochs (135,000 authentic and 43,750 spoofed). | [Zenodo record 8202936](https://doi.org/10.5281/zenodo.8202936); associated paper [JMSE 11(5), 928](https://doi.org/10.3390/jmse11050928). Dataset license: CC BY 4.0. |
| **Android GNSS Raw Measurements in Spoofing Environments (Dataset B)** | Independent GNSS/RF test campaign. The prepared experiment contains 19,597 aligned 1 Hz epochs from 48 runs and 8 physical receivers. It is used to evaluate generalization to unseen hardware. | [Zenodo record 22289148](https://doi.org/10.5281/zenodo.22289148). The dataset materials identify CC BY 4.0 / Apache 2.0 licensing; check the record and individual files before redistribution. |
| **Aissou (2022) Mendeley data** | Auxiliary 2D/3D data audited for duplicates, conflicting labels, and ambiguous zero-filled 3D rows. It is excluded from the primary combined evaluation. | [Mendeley Data, version 3](https://doi.org/10.17632/z7dj3yyzt8.3). |
| **PX4 `Clean.xlsx` / `Attack.xlsx`** | Local auxiliary telemetry. The available workbooks do not provide verified per-row ground truth and are excluded from primary supervised evaluation. | Local files; not included in this repository. |

The published experiment counts refer to the prepared samples used by the pipeline, not the full raw source collections. Obtain the datasets from their original sources and follow their licenses and citation requirements. Do not commit raw data, credentials, or large generated artifacts to this repository.

## Methodology

### Data validation and label audit

The pipeline parses the source data into epoch-level tables and checks binary labels, duplicate keys, metadata consistency, and temporal label transitions. The label audit is a gate before the supervised experiments. The configured MARSIM transition treats epochs through 60 seconds as authentic and epochs after 60 seconds as spoofed in spoofed scenarios.

### Causal feature engineering

Features use present and past observations only. The feature set includes kinematic and signal-quality measurements, finite differences, and rolling statistics. Features are computed within each scenario/run so temporal windows do not cross group boundaries.

For cross-dataset transfer, the code uses `CANONICAL_FEATURES`: 28 single-receiver kinematic and signal-quality features selected to have matching physical meaning and units in both datasets. Dataset-specific features can be used in within-dataset experiments, but are not used in the canonical transfer experiment. Position coordinates and identifiers are excluded from model features by leakage blocklists.

### Splitting and preprocessing

- **MARSIM:** groups are scenario IDs; train/validation/test splits are scenario-disjoint and stratified.
- **Android:** splits are receiver-disjoint: five receivers for training, one for validation, and two held out for testing.
- Imputation and robust scaling are fitted on the training partition only.
- Classification thresholds are tuned on source validation data, not on the target test set in cross-dataset experiments.
- Temporal sequences are causal and isolated at scenario/device boundaries.

These controls reduce leakage, but do not remove dataset bias or guarantee generalization to other hardware, attack types, or operating environments.

### Model families

The experiments compare:

- **Classical supervised models:** Logistic Regression, Random Forest, SVM with RBF kernel, XGBoost, and LightGBM.
- **Unsupervised anomaly detection:** Isolation Forest, fitted on authentic training examples.
- **Physics baseline and hybrid:** physics-consistency scoring and a hybrid physics/ML model.
- **Deep learning:** MLP, 1D CNN, LSTM, GRU, CNN-LSTM, and a time-series Transformer.

Not every model is used in every experiment. The bidirectional canonical-feature transfer evaluates the models implemented in the cross-dataset runner, including Logistic Regression, Random Forest, XGBoost, LightGBM, Isolation Forest, MLP, and LSTM.

## Project layout

The implementation workspace is organized approximately as follows:

```text
configs/
  rich_config.yaml             # MARSIM paths, sampling, split, and training settings
  small_config.yaml            # Android paths, receiver split, and training settings
src/
  dataset_discovery.py         # Raw-data parsing and prepared epoch tables
  label_audit.py               # Label/data-quality audit gate
  data_validation.py           # Label, split, feature and leakage checks
  feature_engineering.py       # Causal features and canonical transfer features
  dataset_splitting.py         # Group-disjoint partitions
  preprocessing.py             # Train-fitted transforms and causal sequences
  train_classical.py           # Classical, anomaly, physics and hybrid models
  train_deep_learning.py       # PyTorch architectures and training
  cross_dataset_testing.py     # Bidirectional zero-shot transfer
  evaluation.py                # Metrics, thresholding, uncertainty and latency
  visualization.py             # Plots, comparisons and interpretability
tests/
  test_pipeline.py             # Pipeline and leakage regression tests
run_all.py                     # Pipeline command-line entry point
requirements.txt
```

Generated datasets, checkpoints, and evaluation results are written under `datasets/`, `models/`, and `results/`, respectively, according to the paths in the YAML configuration files.

## Setup and execution

The commands below are for a checkout that includes the project source and configuration files. Python 3.10 or later is recommended; the project does not currently pin an exact Python version.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Place the raw dataset files in the locations specified by `configs/rich_config.yaml` and `configs/small_config.yaml`, or edit those paths to match your local dataset layout. The configs expect the MARSIM extracted dataset (including its metadata and PCAP files) and the Android GNSS measurement files in their respective raw-data directories.

Run the full pipeline:

```bash
python run_all.py
```

Run individual phases:

```bash
python run_all.py --phase discovery
python run_all.py --phase audit
python run_all.py --phase split
python run_all.py --phase train_classical
python run_all.py --phase train_dl
python run_all.py --phase cross_dataset
python run_all.py --phase visualize
python run_all.py --phase test
```

The default configurations are `configs/rich_config.yaml` and `configs/small_config.yaml`. Override them when needed:

```bash
python run_all.py \
  --phase cross_dataset \
  --rich-config configs/rich_config.yaml \
  --small-config configs/small_config.yaml
```

To rebuild parsed/intermediate data during discovery, pass `--force-rebuild` to `run_all.py`.

The cross-dataset runner can also be called directly:

```bash
python -m src.cross_dataset_testing \
  --rich-config configs/rich_config.yaml \
  --small-config configs/small_config.yaml
```

## Outputs and evaluation

The pipeline produces prepared splits, fitted preprocessors, trained model artifacts, metric reports, plots, and comparison tables under the configured output directories. The cross-dataset phase writes:

```text
results/cross_dataset/
  cross_dataset_metrics.json
  cross_dataset_summary.csv
  <source>_to_<target>/
```

Reported metrics include precision, recall, F1, ROC-AUC, PR-AUC, false-positive rate, confidence intervals, false alarms per hour, and detection latency where applicable. Threshold-based metrics depend on the selected operating threshold; the threshold selection protocol should always be reported alongside scores.

Run the focused automated test suite with:

```bash
python -m pytest -v
```

Tests cover data/label checks, causal feature behavior, leakage prevention, sequence boundaries, split integrity, evaluation outputs, and serialized prediction consistency.

## Limitations and responsible interpretation

- MARSIM is a simulation and does not represent all maritime maneuvers, sea states, multipath conditions, receivers, or real-world attacks.
- The Android campaign is a limited laboratory dataset. Receiver-specific RF responses differ; in the reported experiment, `pixel6` behaved differently from the other held-out phone.
- Cross-dataset threshold transfer is fragile. Per-domain calibration or authentic baseline normalization may be required, and must be evaluated using a protocol that avoids target-test leakage.
- The local PX4 workbooks do not support verified supervised claims without reliable per-row ground truth.
- Metrics are dataset- and split-specific. They must not be interpreted as proof of safety or suitability for navigation-critical deployment.
- The pipeline is a research prototype, not a certified GNSS integrity monitor or a replacement for independent navigation sensors and operational procedures.

## References and data attribution

Please cite the original dataset publications and follow their licenses when using or redistributing the data:

1. MARSIM dataset: [Zenodo 8202936](https://doi.org/10.5281/zenodo.8202936); [Detecting Maritime GPS Spoofing Attacks Based on NMEA Sentence Integrity Monitoring](https://doi.org/10.3390/jmse11050928).
2. Android GNSS raw measurements: [Zenodo 22289148](https://doi.org/10.5281/zenodo.22289148).
3. Aissou auxiliary dataset: [Mendeley Data, version 3](https://doi.org/10.17632/z7dj3yyzt8.3).

No software license is declared by this README. Check the repository for a `LICENSE` file before reusing or redistributing project code.
