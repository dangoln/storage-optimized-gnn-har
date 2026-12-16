#!/bin/bash
# =============================================================================
# run_all_cv.sh — Run all 10 CV experiments sequentially
# =============================================================================
# Phase 2: 5-fold stratified CV on Colab
#
# Each experiment runs 5-fold CV on the CV pool (~2760 samples =
# train.csv + validation.csv merged).
# The fixed DAGHAR-UCIHAR test set (~690 samples) is the final holdout.
#
# Estimated time on Colab T4/A100:
#   GCN experiments: ~1.0–1.5 hrs each
#   GAT experiments: ~2.5–3.5 hrs each
#   Total:           ~18–24 hrs
#
# Results saved to:
#   results/cv/folds/      — per-fold JSON files (50 total)
#   results/cv/summary/    — per-experiment CV summaries (10 files)
#   results/cv/summary/all_cv_results.json — master CV results file
#
# Usage:
#   chmod +x run_all_cv.sh
#   ./run_all_cv.sh
# =============================================================================

set -e   # exit on any error

echo "======================================================================"
echo "  GNN-HAR Storage Optimization — Phase 2: 5-Fold Stratified CV"
echo "======================================================================"
echo ""
echo "  Experiments : 10 (2 models × 5 techniques)"
echo "  CV folds    : 5 per experiment  (50 training runs total)"
echo "  Test set    : fixed DAGHAR-UCIHAR holdout (~690 samples, not in any fold)"
echo "  Batch size  : 16"
echo "  Epochs/fold : 50"
echo ""
echo "  Results → results/cv/"
echo "======================================================================"
echo ""

# Create output directories
mkdir -p results/cv/folds
mkdir -p results/cv/summary

# Track overall start time
TOTAL_START=$(date +%s)

count=1
total=10

run_experiment() {
    local graph_type=$1
    local model=$2

    echo ""
    echo "======================================================================"
    echo "  [$count/$total]  model=$model  graph=$graph_type"
    echo "======================================================================"
    echo ""

    python experiments/run_cv.py "$graph_type" --model "$model" --folds 5

    local exit_code=$?
    if [ $exit_code -eq 0 ]; then
        echo ""
        echo "  ✓ [$count/$total] DONE: ${model^^}-${graph_type^^}"
    else
        echo ""
        echo "  ✗ [$count/$total] FAILED: ${model^^}-${graph_type^^}  (exit code $exit_code)"
        echo "    Check error messages above. Continuing with next experiment..."
    fi

    count=$((count + 1))
    echo ""
}

# ── Run all 10 experiments ───────────────────────────────────────────────────
# Order: baselines first so we can spot-check before the long SO runs

run_experiment baseline gcn
run_experiment baseline gat

run_experiment red gcn
run_experiment red gat

run_experiment nc  gcn
run_experiment nc  gat

run_experiment gs  gcn
run_experiment gs  gat

run_experiment aw  gcn
run_experiment aw  gat   # GAT-AW: may be slow but should fit on Colab GPU

# ── Summary ──────────────────────────────────────────────────────────────────
TOTAL_END=$(date +%s)
ELAPSED=$((TOTAL_END - TOTAL_START))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))

echo ""
echo "======================================================================"
echo "  All CV Experiments Complete"
echo "======================================================================"
echo ""
echo "  Total time: ${HOURS}h ${MINUTES}m"
echo ""
echo "  Output files:"
echo "    results/cv/folds/          — 50 per-fold JSON files"
echo "    results/cv/summary/        — 10 CV summary JSON files"
echo "    results/cv/summary/all_cv_results.json  — master results"
echo ""
echo "  Next steps:"
echo "    python analyze_results.py       — tables with mean ± std"
echo "    python create_visualizations.py — figures with error bars"
echo "======================================================================"
echo ""
