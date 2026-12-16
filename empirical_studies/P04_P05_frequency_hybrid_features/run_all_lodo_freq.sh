#!/bin/bash
# =============================================================================
# run_all_lodo_freq.sh — Run frequency-domain LODO experiments
# =============================================================================
# Matrix: 4 models (GCN, GAT, GraphSAGE, GIN) × 5 SO × 6 LODO targets
#         = 120 runs total
#
# RESUMABLE: the runner skips any fold whose result JSON already exists.
# Safe to re-run after a Colab disconnect — it picks up where it left off.
#
# Recommended execution order:
#   Batch 1: All 4 baselines first (24 runs, ~8 hrs)
#   Batch 2: All SO techniques (96 runs, ~32 hrs across multiple sessions)
#
# Usage:
#   chmod +x run_all_lodo_freq.sh
#   ./run_all_lodo_freq.sh
# =============================================================================

set -e

echo "======================================================================"
echo "  GNN-HAR Storage Optimization — DAGHAR LODO (Frequency Features)"
echo "======================================================================"
echo ""
echo "  Matrix:   4 models × 5 SO × 6 targets = 120 runs"
echo "  Models:   GCN, GAT, GraphSAGE, GIN"
echo "  SO:       baseline, NC, GS, RED, AW"
echo "  Features: frequency-domain (FFT, window=15)"
echo "  Resumable: skips completed folds automatically"
echo ""
echo "======================================================================"
echo ""

TOTAL_START=$(date +%s)

count=1
total=20   # 20 experiment groups (each has 6 targets internally)

run_experiment() {
    local model=$1
    local so=$2

    echo ""
    echo "======================================================================"
    echo "  [$count/$total]  model=$model  so=$so  features=freq  (6 LODO targets)"
    echo "======================================================================"
    echo ""

    python experiments/run_lodo.py --model "$model" --so "$so" --features freq

    local exit_code=$?
    if [ $exit_code -eq 0 ]; then
        echo ""
        echo "  ✓ [$count/$total] DONE: ${model^^}-${so^^}-FREQ"
    else
        echo ""
        echo "  ✗ [$count/$total] FAILED: ${model^^}-${so^^}-FREQ (exit code $exit_code)"
        echo "    Continuing with next experiment..."
    fi

    count=$((count + 1))
    echo ""
}

# ── Batch 1: Baselines (run these first to get headline numbers) ─────────
echo ">>> BATCH 1: Baselines (4 models × baseline SO)"
echo ""
run_experiment gcn baseline
run_experiment gat baseline
run_experiment graphsage baseline
run_experiment gin baseline

# ── Batch 2: SO techniques ───────────────────────────────────────────────
echo ">>> BATCH 2: Storage Optimization techniques"
echo ""

# NC
run_experiment gcn nc
run_experiment gat nc
run_experiment graphsage nc
run_experiment gin nc

# GS
run_experiment gcn gs
run_experiment gat gs
run_experiment graphsage gs
run_experiment gin gs

# RED
run_experiment gcn red
run_experiment gat red
run_experiment graphsage red
run_experiment gin red

# AW
run_experiment gcn aw
run_experiment gat aw
run_experiment graphsage aw
run_experiment gin aw

# ── Summary ──────────────────────────────────────────────────────────────
TOTAL_END=$(date +%s)
ELAPSED=$((TOTAL_END - TOTAL_START))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))

echo ""
echo "======================================================================"
echo "  All Frequency-Domain LODO Experiments Complete"
echo "======================================================================"
echo ""
echo "  Total time: ${HOURS}h ${MINUTES}m"
echo ""
echo "  Output files:"
echo "    lodo/folds/          — per-target JSON files (*_freq_*)"
echo "    lodo/summary/        — experiment summaries"
echo "    lodo/checkpoints/    — model checkpoints"
echo "    lodo/training_curves/ — curve JSONs"
echo ""
echo "  Next steps:"
echo "    python analyze_lodo.py           — tables with mean ± std"
echo "    python create_visualizations.py  — publication figures"
echo "======================================================================"
echo ""
