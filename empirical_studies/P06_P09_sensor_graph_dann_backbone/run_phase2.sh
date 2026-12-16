#!/bin/bash
# Phase 2: DANN Domain Adaptation Experiments
# =============================================
# Run after Phase 1 baseline results.
# Tests DANN on all 4 GNN architectures + CNNOnly.
#
# Expected runtime: ~3-4 hours total on T4 GPU

echo "=== Phase 2: DANN Domain Adaptation (all 6 LODO targets) ==="

# All 4 GNN architectures with DANN
python experiments/run_dann_lodo.py --model sensor_graph --gnn sage
python experiments/run_dann_lodo.py --model sensor_graph --gnn gatv2
python experiments/run_dann_lodo.py --model sensor_graph --gnn gin
python experiments/run_dann_lodo.py --model sensor_graph --gnn gcn

# CNNOnly with DANN
python experiments/run_dann_lodo.py --model cnn_only

echo "=== Phase 2 complete ==="
