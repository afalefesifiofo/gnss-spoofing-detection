"""Single-command reproducible orchestrator for the Naval GPS Spoofing Detection pipeline.

Supports running the full pipeline (`python run_all.py`) or individual phases
via `--phase` (discovery, audit, split, train_classical, train_dl, cross_dataset, visualize, test).
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from src.cross_dataset_testing import run_cross_dataset_experiments
from src.dataset_discovery import run_discovery
from src.dataset_splitting import run_splitting
from src.label_audit import run_label_audit
from src.train_classical import run_classical_experiments
from src.train_deep_learning import run_deep_learning_experiments
from src.visualization import run_visualizations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Naval GPS/GNSS Spoofing Detection Reproducible Pipeline"
    )
    parser.add_argument(
        "--phase",
        default="all",
        choices=[
            "all",
            "discovery",
            "audit",
            "split",
            "train_classical",
            "train_dl",
            "cross_dataset",
            "visualize",
            "test",
        ],
        help="Pipeline phase to execute (default: all)",
    )
    parser.add_argument("--rich-config", default="configs/rich_config.yaml")
    parser.add_argument("--small-config", default="configs/small_config.yaml")
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args()

    p = args.phase
    if p in ("all", "discovery"):
        print("[Phase 2] Running dataset discovery & parsing...")
        run_discovery(args.rich_config, args.small_config, force_rebuild=args.force_rebuild)

    if p in ("all", "audit"):
        print("[Phase 3] Running mandatory label audit (hard gate)...")
        rep = run_label_audit(args.rich_config, args.small_config)
        print("  Audit gate passed:", rep["audit_gate_passed"])

    if p in ("all", "split"):
        print("[Phase 4-5] Running feature engineering & group-based splitting...")
        run_splitting(args.rich_config, args.small_config)

    if p in ("all", "train_classical"):
        print("[Phase 6-7] Training classical, anomaly, physics & hybrid models (Dataset A & B)...")
        run_classical_experiments(args.rich_config)
        run_classical_experiments(args.small_config)

    if p in ("all", "train_dl"):
        print("[Phase 6-7] Training deep learning models (Dataset A & B)...")
        run_deep_learning_experiments(args.rich_config)
        run_deep_learning_experiments(args.small_config)

    if p in ("all", "cross_dataset"):
        print("[Phase 7] Running bidirectional zero-shot cross-dataset generalization...")
        run_cross_dataset_experiments(args.rich_config, args.small_config)

    if p in ("all", "visualize"):
        print("[Phase 9] Generating visualizations, SHAP plots & comparison tables...")
        run_visualizations(args.rich_config, args.small_config)

    if p in ("all", "test"):
        print("[Phase 11] Running automated pytest suite...")
        subprocess.run([sys.executable, "-m", "pytest", "-v"], check=True)


if __name__ == "__main__":
    main()
