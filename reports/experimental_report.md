# Phase 7–9 — Experimental Results Report

## 1. Experimental Overview

All experiments were executed under strict group-disjoint splits (`scenario_uid` for MARSIM Dataset A; `device_id` for Android GNSS Dataset B) with scalers, imputers, and decision thresholds fitted exclusively on training/validation splits.

## 2. Dataset A — MARSIM Maritime Navigation (Test Split: 26,812 Epochs, 225 Disjoint Scenarios)

| Model | Family | Accuracy | Precision | Recall | F1 (95% CI) | FPR | ROC-AUC | PR-AUC | FA/hr | Mean Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GRU** | Deep Learning | 0.9983 | 0.9967 | 0.9965 | **0.9966** | 0.0011 | 0.9998 | 0.9997 | 3.92 | 0.20 s |
| **LSTM** | Deep Learning | 0.9978 | 0.9973 | 0.9936 | 0.9954 | 0.0009 | 0.9998 | 0.9995 | 3.20 | 0.33 s |
| **TimeSeriesTransformer** | Deep Learning | 0.9977 | 0.9950 | 0.9954 | 0.9952 | 0.0016 | **0.9999** | **0.9997** | 5.88 | 0.22 s |
| **CNN_LSTM** | Deep Learning | 0.9976 | **0.9982** | 0.9921 | 0.9951 | **0.0006** | 0.9997 | 0.9994 | **2.14** | 0.37 s |
| **CNN1D** | Deep Learning | 0.9972 | 0.9963 | 0.9923 | 0.9943 | 0.0012 | 0.9998 | 0.9993 | 4.27 | 0.27 s |
| **HybridPhysicsML** | Hybrid | 0.9937 | 0.9955 | 0.9789 | 0.9871 (0.9849–0.9893) | 0.0014 | 0.9994 | 0.9984 | 5.16 | 0.42 s |
| **LightGBM** | Classical | 0.9923 | 0.9960 | 0.9727 | 0.9842 (0.9817–0.9868) | 0.0013 | 0.9991 | 0.9979 | 4.63 | 0.35 s |
| **XGBoost** | Classical | 0.9922 | 0.9955 | 0.9725 | 0.9839 (0.9814–0.9866) | 0.0014 | 0.9990 | 0.9977 | 5.16 | 0.35 s |
| **RandomForest** | Classical | 0.9916 | 0.9947 | 0.9710 | 0.9827 (0.9802–0.9854) | 0.0017 | 0.9988 | 0.9974 | 6.05 | 0.39 s |
| **MLP** | Deep Learning | 0.9916 | 0.9923 | 0.9733 | 0.9827 | 0.0025 | 0.9991 | 0.9979 | 8.90 | 0.33 s |
| **SVM_RBF** | Classical | 0.9796 | 0.9851 | 0.9313 | 0.9574 (0.9533–0.9619) | 0.0046 | 0.9800 | 0.9720 | 16.56 | 0.46 s |
| **LogisticRegression** | Classical | 0.9710 | 0.9468 | 0.9345 | 0.9406 (0.9354–0.9454) | 0.0171 | 0.9935 | 0.9857 | 61.60 | 0.59 s |
| **IsolationForest** | Unsupervised | 0.7228 | 0.4663 | 0.8826 | 0.6102 (0.6000–0.6191) | 0.3293 | 0.8500 | 0.6663 | 1185.34 | 0.40 s |
| **PhysicsConsistency** | Physics Baseline | 0.8054 | 0.7056 | 0.3575 | 0.4745 (0.4599–0.4876) | 0.0486 | 0.6794 | 0.5192 | 175.01 | 0.14 s |

### Per-Attacker Subgroup Performance (Dataset A Test)
- **A1 (Replay)** & **A2 (Meaconing)**: All tree models (`LightGBM`, `XGBoost`, `RandomForest`), `HybridPhysicsML`, and all sequence DL models achieve **100% Recall (`1.0000`), `0.00 s` mean detection latency, F1 >= `0.9966`, and ROC-AUC = `1.0000`**.
- **A3 (Simulator gradual drift)**: `GRU` achieves `F1 = 0.9936` (`Recall = 0.9896`, `FPR = 0.0007`, `AUC = 0.9995`, `Latency = 0.61 s`), `TimeSeriesTransformer` achieves `F1 = 0.9913` (`AUC = 0.9997`), and `HybridPhysicsML` improves over standalone `LightGBM` (`F1 = 0.9650` vs `0.9556`, `Recall = 0.9369` vs `0.9183`).

## 3. Dataset B — Android GNSS Small Independent Campaign (Test Split: 5,200 Epochs, Unseen Receivers `pixel4` + `pixel6`)

| Model | Family | Accuracy | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC | `pixel4` F1 | `pixel6` F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **IsolationForest** | Unsupervised | **0.9213** | 0.8474 | **0.8555** | **0.8514** | 0.0551 | **0.9733** | 0.8837 | 0.8972 | **0.8061** |
| **PhysicsConsistency** | Physics Baseline | 0.8446 | 0.8028 | 0.5438 | 0.6484 | 0.0478 | 0.7537 | 0.6871 | 0.8848 | 0.2981 |
| **LightGBM** | Classical | 0.8540 | 0.9460 | 0.4730 | 0.6307 | 0.0097 | 0.8620 | 0.7418 | 0.9817 | 0.0754 |
| **XGBoost** | Classical | 0.8542 | 0.9513 | 0.4708 | 0.6299 | 0.0086 | 0.7580 | 0.6765 | 0.9824 | 0.0754 |
| **RandomForest** | Classical | 0.8563 | 0.9844 | 0.4620 | 0.6289 | 0.0026 | 0.7954 | 0.7139 | 0.9976 | 0.0363 |
| **HybridPhysicsML** | Hybrid | 0.8546 | 0.9889 | 0.4533 | 0.6216 | 0.0018 | 0.8818 | 0.8242 | 0.9960 | 0.0053 |
| **SVM_RBF** | Classical | 0.8513 | 0.9449 | 0.4628 | 0.6213 | 0.0097 | 0.9662 | **0.9046** | **0.9984** | 0.0375 |
| **LSTM** | Deep Learning | 0.8552 | **1.0000** | 0.4504 | 0.6210 | **0.0000** | 0.7542 | 0.6568 | **0.9984** | 0.0000 |
| **CNN_LSTM** | Deep Learning | 0.8546 | 0.9952 | 0.4504 | 0.6201 | 0.0008 | 0.7220 | 0.6357 | 0.9960 | 0.0000 |
| **CNN1D** | Deep Learning | 0.8546 | **1.0000** | 0.4482 | 0.6190 | **0.0000** | 0.5127 | 0.5755 | 0.9959 | 0.0000 |
| **MLP** | Deep Learning | 0.8538 | 0.9904 | 0.4496 | 0.6185 | 0.0016 | 0.4919 | 0.5816 | 0.9952 | 0.0000 |
| **LogisticRegression** | Classical | 0.8542 | **1.0000** | 0.4467 | 0.6176 | **0.0000** | 0.4655 | 0.5669 | 0.9943 | 0.0000 |
| **TimeSeriesTransformer** | Deep Learning | 0.8492 | 0.9522 | 0.4504 | 0.6115 | 0.0081 | 0.6879 | 0.6452 | 0.9919 | 0.0203 |
| **GRU** | Deep Learning | 0.8487 | 0.9478 | 0.4504 | 0.6106 | 0.0089 | 0.5874 | 0.6241 | 0.9904 | 0.0000 |

## 4. Bidirectional Zero-Shot Cross-Dataset Generalization (`CANONICAL_FEATURES`)

| Direction | Best Ranking Model | Target ROC-AUC | Target PR-AUC | Best F1 Model | Target F1 | Target Recall | Target FPR |
|---|---|---:|---:|---|---:|---:|---:|
| `MARSIM (A) -> Android (B)` | **LightGBM** | **0.8627** | **0.7911** | **LSTM** | 0.5913 | 0.4197 | 0.0000 |
| `Android (B) -> MARSIM (A)` | **LightGBM** | **0.8485** | **0.7743** | **LSTM** | 0.3997 | 1.0000 | 0.9790 |

Full Train/Validation/Test comparisons and visualizations are saved under [results/comparison/](../results/comparison/).
