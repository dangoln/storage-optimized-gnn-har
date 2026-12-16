#!/bin/bash
# =============================================================================
# run_all_lodo_hybrid.sh — Run hybrid-feature LODO baseline experiments
# =============================================================================
# Runs 4 baseline models with hybrid (time+freq) features across 6 LODO targets
# = 24 runs total. This is the Week 2.5 baseline improvement experiment.
#
# RESUMABLE: the runner skips any fold whose result JSON already exists.
# Safe to re-run after a Colab disconnect.
#
# Usage:
#   chmod +x run_all_lodo_hybrid.sh
#   ./run_all_lodo_hybrid.sh
# =============================================================================

set -e

echo "======================================================================"
echo "  GNN-HAR — DAGHAR LODO (Hybrid Features: time+freq)"
echo "======================================================================"
echo ""
echo "  Phase:    Week 2.5 — Baseline Improvement"
echo "  Matrix:   4 models × baseline × 6 targets = 24 runs"
echo "  Models:   GCN, GAT, GraphSAGE, GIN"
echo "  Features: hybrid (time 42-dim + freq 72-dim = 114-dim per node)"
echo "  Resumable: skips completed folds automatically"
echo ""
echo "======================================================================"
echo ""

TOTAL_START=$(date +%s)

count=1
total=4   # 4 experiment groups (each has 6 targets internally)

run_experiment() {
    local model=$1

    echo ""
    echo "======================================================================"
    echo "  [$count/$total]  model=$model  so=baseline  features=hybrid  (6 LODO targets)"
    echo "======================================================================"
    echo ""

    python experiments/run_lodo.py --model "$model" --so baseline --features hybrid

    local exit_code=$?
    if [ $exit_code -eq 0 ]; then
        echo ""
        echo "  ✓ [$count/$total] DONE: ${model^^}-BASELINE-HYBRID"
    else
        echo ""
        echo "  ✗ [$count/$total] FAILED: ${model^^}-BASELINE-HYBRID (exit code $exit_code)"
        echo "    Continuing with next experiment..."
    fi

    count=$((count + 1))
    echo ""
}

# ── Run all 4 baselines with hybrid features ──────────────────────────────
run_experiment gcn
run_experiment gat
run_experiment graphsage
run_experiment gin

# ── Summary ──────────────────────────────────────────────────────────────
TOTAL_END=$(date +%s)
ELAPSED=$((TOTAL_END - TOTAL_START))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))

echo ""
echo "======================================================================"
echo "  Hybrid Baseline Experiments Complete"
echo "======================================================================"
echo ""
echo "  Total time: ${HOURS}h ${MINUTES}m"
echo ""
echo "  Output files:"
echo "    lodo/folds/          — per-target JSON files (*_hybrid_*)"
echo "    lodo/summary/        — experiment summaries"
echo "    lodo/checkpoints/    — model checkpoints"
echo "    lodo/training_curves/ — curve JSONs"
echo ""
echo "  Next steps:"
echo "    1. Compare hybrid vs freq vs time baselines"
echo "    2. If hybrid >= 75% mean accuracy → proceed to SO runs"
echo "    3. Run: ./run_all_lodo_hybrid_so.sh  (full SO matrix with hybrid)"
echo "======================================================================"
echo ""
