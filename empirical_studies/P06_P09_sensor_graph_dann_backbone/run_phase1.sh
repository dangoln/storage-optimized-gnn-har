#!/bin/bash
# Phase 1: Full Sensor-Graph Baseline Runs
# ==========================================
# Run after Phase 0 smoke test passes.
# Tests all 4 GNN architectures with SAGEConv as default.

echo "=== Phase 1: Sensor-Graph Baselines (all 6 LODO targets) ==="

# Primary: SensorGraph with each GNN type
python experiments/run_lodo.py --model sensor_graph --gnn sage --topology full
python experiments/run_lodo.py --model sensor_graph --gnn gatv2 --topology full
python experiments/run_lodo.py --model sensor_graph --gnn gin --topology full
python experiments/run_lodo.py --model sensor_graph --gnn gcn --topology full

# Ablation: CNN-only baseline (no GNN)
python experiments/run_lodo.py --model cnn_only

# Topology comparison (best GNN only — run after identifying best above)
# python experiments/run_lodo.py --model sensor_graph --gnn sage --topology physical
# python experiments/run_lodo.py --model sensor_graph --gnn sage --topology minimal

echo "=== Phase 1 complete ==="
