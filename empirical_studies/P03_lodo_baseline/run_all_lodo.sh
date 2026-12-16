#!/bin/bash
# =============================================================================
# run_all_lodo.sh — Run all 36 LODO experiments
# =============================================================================
# Matrix: 2 models (GCN, GAT) × 3 SO (baseline, NC, GS) × 6 LODO targets
#
# RESUMABLE: the runner skips any fold whose result JSON already exists.
# Safe to re-run after a Colab disconnect — it picks up where it left off.
#
# Estimated time on Colab T4:
#   GCN experiments:  ~4-5 hrs total (6 targets × 3 SO)
#   GAT experiments:  ~8-10 hrs total (6 targets × 3 SO)
#   Total:            ~12-15 hrs
#
# Usage:
#   chmod +x run_all_lodo.sh
#   ./run_all_lodo.sh
# =============================================================================

set -e

echo "======================================================================"
echo "  GNN-HAR Storage Optimization — DAGHAR LODO Experiments"
echo "======================================================================"
echo ""
echo "  Matrix:   2 models × 3 SO × 6 targets = 36 runs"
echo "  Models:   GCN, GAT"
echo "  SO:       baseline, NC, GS"
echo "  Targets:  KuHar, MotionSense, RealWorld-Thigh, RealWorld-Waist,"
echo "            UCI, WISDM"
echo "  Resumable: skips completed folds automatically"
echo ""
echo "======================================================================"
echo ""

TOTAL_START=$(date +%s)

count=1
total=6   # 6 experiment groups (each has 6 targets internally)

run_experiment() {
    local model=$1
    local so=$2

    echo ""
    echo "======================================================================"
    echo "  [$count/$total]  model=$model  so=$so  (6 LODO targets)"
    echo "======================================================================"
    echo ""

    python experiments/run_lodo.py --model "$model" --so "$so"

    local exit_code=$?
    if [ $exit_code -eq 0 ]; then
        echo ""
        echo "  ✓ [$count/$total] DONE: ${model^^}-${so^^}"
    else
        echo ""
        echo "  ✗ [$count/$total] FAILED: ${model^^}-${so^^} (exit code $exit_code)"
        echo "    Continuing with next experiment..."
    fi

    count=$((count + 1))
    echo ""
}

# ── Baselines first (so you can inspect results early) ───────────────────
run_experiment gcn baseline
run_experiment gat baseline

# ── Node Coarsening (the UCI-HAR winner for GAT) ─────────────────────────
run_experiment gcn nc
run_experiment gat nc

# ── Graph Sparsification (the UCI-HAR winner for GCN) ────────────────────
run_experiment gcn gs
run_experiment gat gs

# ── Summary ──────────────────────────────────────────────────────────────
TOTAL_END=$(date +%s)
ELAPSED=$((TOTAL_END - TOTAL_START))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))

echo ""
echo "======================================================================"
echo "  All LODO Experiments Complete"
echo "======================================================================"
echo ""
echo "  Total time: ${HOURS}h ${MINUTES}m"
echo ""
echo "  Output files:"
echo "    lodo/folds/          — 36 per-target JSON files"
echo "    lodo/summary/        — 6 experiment summaries + master file"
echo "    lodo/checkpoints/    — 36 model checkpoints"
echo "    lodo/training_curves/ — 36 curve JSONs"
echo ""
echo "  Next steps:"
echo "    python analyze_lodo.py           — tables with mean ± std"
echo "    python create_visualizations.py  — publication figures"
echo "======================================================================"
echo ""
