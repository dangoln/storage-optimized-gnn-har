"""
Phase 2B: Backbone Optimization for DANN+SAGE
===============================================
Tests stronger CNN encoder configurations on the winning DANN+SAGE combo.

Current baseline (Phase 2): 70.73% mean acc with:
  - CNN: [32, 64], embed=64, kernel=5
  - GNN: SAGE × 2 layers, hidden=64
  - Total params: ~51K

Configurations to test:
  A: Deeper CNN [32, 64, 128], embed=128, GNN hidden=128
  B: Wider CNN [64, 128], embed=128, GNN hidden=128
  C: Deep+Wide CNN [64, 128, 256], embed=128, GNN hidden=128, 3 GNN layers
  D: Wide CNN + larger kernel [64, 128], kernel=7, embed=128, GNN hidden=128

Usage:
    # Run all configs
    python experiments/run_backbone_optimization.py

    # Run specific config
    python experiments/run_backbone_optimization.py --config A

    # Quick test on one target
    python experiments/run_backbone_optimization.py --config A --target WISDM
"""

import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
from experiments.run_dann_lodo import run_dann_lodo


# ─────────────────────────────────────────────────────────────────────────────
# Backbone configurations
# ─────────────────────────────────────────────────────────────────────────────

BACKBONE_CONFIGS = {
    "A": {
        "name": "Deep CNN [32,64,128] + embed128 + GNN128",
        "cnn_channels": [32, 64, 128],
        "cnn_embed_dim": 128,
        "cnn_kernel_size": 5,
        "gnn_hidden": 128,
        "gnn_layers": 2,
        "gnn_dropout": 0.3,
        "dann_domain_hidden": 128,
    },
    "B": {
        "name": "Wide CNN [64,128] + embed128 + GNN128",
        "cnn_channels": [64, 128],
        "cnn_embed_dim": 128,
        "cnn_kernel_size": 5,
        "gnn_hidden": 128,
        "gnn_layers": 2,
        "gnn_dropout": 0.3,
        "dann_domain_hidden": 128,
    },
    "C": {
        "name": "Deep+Wide CNN [64,128,256] + embed128 + 3xGNN128",
        "cnn_channels": [64, 128, 256],
        "cnn_embed_dim": 128,
        "cnn_kernel_size": 5,
        "gnn_hidden": 128,
        "gnn_layers": 3,
        "gnn_dropout": 0.3,
        "dann_domain_hidden": 128,
    },
    "D": {
        "name": "Wide CNN [64,128] + kernel7 + embed128 + GNN128",
        "cnn_channels": [64, 128],
        "cnn_embed_dim": 128,
        "cnn_kernel_size": 7,
        "gnn_hidden": 128,
        "gnn_layers": 2,
        "gnn_dropout": 0.3,
        "dann_domain_hidden": 128,
    },
}


def run_backbone_optimization(configs_to_run=None, targets=None):
    """Run backbone optimization experiments."""

    if configs_to_run is None:
        configs_to_run = list(BACKBONE_CONFIGS.keys())

    print("\n" + "=" * 70)
    print("  PHASE 2B: BACKBONE OPTIMIZATION FOR DANN+SAGE")
    print(f"  Configs to test: {configs_to_run}")
    print("=" * 70)

    # Reference baseline
    print("\n  Reference: DANN+SAGE Phase 2 baseline = 70.73% mean acc")
    print("  Target: >= 77% (DAGHAR ConvNet SOTA)")
    print()

    all_summaries = {}

    for cfg_key in configs_to_run:
        cfg = BACKBONE_CONFIGS[cfg_key]
        print(f"\n{'#'*70}")
        print(f"  Config {cfg_key}: {cfg['name']}")
        print(f"{'#'*70}")

        overrides = {
            "gnn_type": "sage",
            "cnn_channels": cfg["cnn_channels"],
            "cnn_embed_dim": cfg["cnn_embed_dim"],
            "cnn_kernel_size": cfg["cnn_kernel_size"],
            "gnn_hidden": cfg["gnn_hidden"],
            "gnn_layers": cfg["gnn_layers"],
            "gnn_dropout": cfg["gnn_dropout"],
            "dann_domain_hidden": cfg["dann_domain_hidden"],
            "dann_lambda_max": 1.0,
            "dann_schedule": "ganin",
            "learning_rate": 0.001,
        }

        summary = run_dann_lodo(
            model_type="sensor_graph",
            targets=targets,
            config_overrides=overrides,
            experiment_name_override=f"dann_sage_cfg{cfg_key}",
        )

        all_summaries[cfg_key] = summary

    # ── Final comparison ────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  BACKBONE OPTIMIZATION RESULTS")
    print(f"{'='*70}")
    print(f"\n  {'Config':8s}  {'Description':50s}  {'Mean Acc':>10s}  {'Mean F1':>10s}")
    print(f"  {'-'*8}  {'-'*50}  {'-'*10}  {'-'*10}")
    print(f"  {'Base':8s}  {'Phase 2 DANN+SAGE [32,64] embed64 GNN64':50s}  {'70.73%':>10s}  {'64.73%':>10s}")

    for cfg_key in configs_to_run:
        s = all_summaries.get(cfg_key)
        if s:
            acc = s.get("mean_accuracy", 0)
            f1 = s.get("mean_f1_macro", 0)
            name = BACKBONE_CONFIGS[cfg_key]["name"]
            print(f"  {cfg_key:8s}  {name:50s}  {acc*100:>9.2f}%  {f1*100:>9.2f}%")

    print(f"\n  DAGHAR ConvNet SOTA: 77.1% mean acc")
    print(f"{'='*70}\n")

    return all_summaries


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Backbone optimization for DANN+SAGE"
    )
    parser.add_argument("--config", type=str, nargs="+", default=None,
                        choices=list(BACKBONE_CONFIGS.keys()),
                        help="Configs to run (default: all)")
    parser.add_argument("--target", type=str, default=None,
                        help="Single LODO target for quick testing")
    args = parser.parse_args()

    targets = [args.target] if args.target else None
    run_backbone_optimization(
        configs_to_run=args.config,
        targets=targets,
    )
