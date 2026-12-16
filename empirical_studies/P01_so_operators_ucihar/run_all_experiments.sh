#!/bin/bash

# Run All GNN-HAR Storage Optimization Experiments
# =================================================
# This script runs all 10 experiments sequentially.
# Estimated time: ~18 hours with batch_size=16 on M4 MPS

echo "======================================================================"
echo "Starting All GNN-HAR Storage Optimization Experiments"
echo "======================================================================"
echo ""
echo "Total experiments: 10 (2 models × 5 techniques)"
echo "Estimated time: ~18 hours"
echo "Batch size: 16"
echo "Epochs: 30"
echo ""
echo "Results will be saved to:"
echo "  - results/experiments/*.json"
echo "  - results/training_curves/*.json"
echo "  - results/summary/all_results.json"
echo ""
echo "======================================================================"
echo ""

# Create results directories
mkdir -p results/experiments
mkdir -p results/training_curves
mkdir -p results/storage_metrics
mkdir -p results/summary

# Counter
count=1
total=10

# Array of experiments
models=("gcn" "gat")
techniques=("baseline" "red" "nc" "gs" "aw")

# Start time
start_time=$(date +%s)

# Run all experiments
for technique in "${techniques[@]}"; do
    for model in "${models[@]}"; do
        echo ""
        echo "======================================================================"
        echo "[$count/$total] Running: $model + $technique"
        echo "======================================================================"
        echo ""
        
        python experiments/run_experiment.py $technique --model $model
        
        if [ $? -eq 0 ]; then
            echo ""
            echo "✓ Experiment $count/$total complete: $model-$technique"
        else
            echo ""
            echo "✗ Experiment $count/$total FAILED: $model-$technique"
            echo "  Check error messages above"
        fi
        
        count=$((count + 1))
        echo ""
    done
done

# End time
end_time=$(date +%s)
elapsed=$((end_time - start_time))
hours=$((elapsed / 3600))
minutes=$(((elapsed % 3600) / 60))

echo ""
echo "======================================================================"
echo "All Experiments Complete!"
echo "======================================================================"
echo ""
echo "Total time: ${hours}h ${minutes}m"
echo ""
echo "Results saved to:"
echo "  - results/experiments/ (10 JSON files)"
echo "  - results/training_curves/ (10 JSON files)"
echo "  - results/summary/all_results.json (combined summary)"
echo ""
echo "Next steps:"
echo "  1. Run: python analyze_results.py"
echo "  2. Run: python create_visualizations.py"
echo "  3. Check results/summary/ for comparison tables"
echo ""
echo "======================================================================"
