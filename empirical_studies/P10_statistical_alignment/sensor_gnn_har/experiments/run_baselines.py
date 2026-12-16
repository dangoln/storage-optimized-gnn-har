#!/usr/bin/env python3
"""
P10 Phase 1: Baseline Experiments
Run all 4 GNN variants (GCN, GAT, GraphSAGE, GIN) without storage optimization.
Each variant goes through full LODO evaluation (6 targets).

Usage:
    python -m sensor_gnn_har.experiments.run_baselines [--data_dir DATA_DIR] [--variant VARIANT]
"""
import os
import sys
import json
import argparse
import time
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sensor_gnn_har.config import ExperimentConfig, DAGHAR_DATASETS, DAGHAR_DATA_DIR
from sensor_gnn_har.data.loader import load_all_datasets
from sensor_gnn_har.training.lodo import run_lodo_evaluation, save_results


def run_baseline_experiments(data_dir: str, results_dir: str = 'results',
                              variant: str = None, device: str = 'auto'):
    """
    Run Phase 1 baseline experiments.

    Args:
        data_dir: path to DAGHAR data directory
        results_dir: path for saving results
        variant: specific GNN variant to run (None = all 4)
        device: 'auto', 'cuda', or 'cpu'
    """
    print("=" * 70)
    print("P10 PHASE 1: BASELINE EXPERIMENTS")
    print(f"Multi-Source CORAL+MMD Alignment | DSBN | Learnable Edges | Hybrid Features")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # Configure
    config = ExperimentConfig()
    config.data_dir = data_dir
    config.results_dir = results_dir

    if device == 'auto':
        import torch
        config.training.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        config.training.device = device

    print(f"\nDevice: {config.training.device}")
    print(f"Features: hybrid (time {config.features.time_dim} + FFT {config.features.freq_dim})")
    print(f"Projection: {config.features.projection_dim}d")
    print(f"Alignment: {config.alignment.method} "
          f"(CORAL={config.alignment.coral_weight}, MMD={config.alignment.mmd_weight})")
    print(f"DSBN: {config.encoder.use_dsbn}")
    print(f"Learnable edges: {config.graph.use_learnable_edges}")
    print(f"Multi-source weighting: {config.alignment.use_source_weighting}")

    # Load datasets
    print(f"\nLoading DAGHAR datasets from {data_dir}...")
    datasets = load_all_datasets(data_dir, DAGHAR_DATASETS)
    print(f"Loaded {len(datasets)} datasets\n")

    if len(datasets) < 6:
        print("WARNING: Not all 6 DAGHAR datasets loaded. LODO requires all 6.")
        print("Available datasets:", list(datasets.keys()))

    # Determine which variants to run
    variants_to_run = [variant] if variant else config.gnn_variants
    all_summaries = {}

    total_start = time.time()

    for gnn_variant in variants_to_run:
        print(f"\n{'#' * 70}")
        print(f"# Running: {gnn_variant}")
        print(f"{'#' * 70}")

        # Run LODO evaluation
        summary = run_lodo_evaluation(
            config=config,
            datasets=datasets,
            gnn_variant=gnn_variant,
            so_technique='none',
            verbose=True,
        )

        # Save results
        save_dir = os.path.join(results_dir, config.name, 'baselines')
        save_results(summary, save_dir, f"{gnn_variant}_summary.json")

        all_summaries[gnn_variant] = summary

    total_time = time.time() - total_start

    # Print comparison table
    print("\n" + "=" * 70)
    print("PHASE 1 RESULTS COMPARISON")
    print("=" * 70)
    print(f"\n{'GNN Variant':<15} {'Mean Acc':>10} {'Std':>8} {'Mean F1':>10} {'Std':>8}")
    print("-" * 55)

    best_variant = None
    best_acc = 0

    for variant_name, summary in sorted(all_summaries.items(),
                                         key=lambda x: x[1]['accuracy_mean'],
                                         reverse=True):
        acc = summary['accuracy_mean']
        if acc > best_acc:
            best_acc = acc
            best_variant = variant_name

        marker = " ★" if acc >= 0.80 else ""
        print(f"{variant_name:<15} {acc*100:>9.2f}% {summary['accuracy_std']*100:>7.2f}% "
              f"{summary['f1_macro_mean']*100:>9.2f}% {summary['f1_macro_std']*100:>7.2f}%{marker}")

    print(f"\nBest variant: {best_variant} at {best_acc*100:.2f}%")
    print(f"Target: 80.00%  |  Gap: {max(0, 80 - best_acc*100):.2f}pp")
    print(f"Total time: {total_time/60:.1f} minutes")

    # Per-target breakdown
    print(f"\n{'Target':<20}", end="")
    for v in sorted(all_summaries.keys()):
        print(f" {v:>12}", end="")
    print()
    print("-" * (20 + 13 * len(all_summaries)))

    target_names = sorted(list(all_summaries.values())[0]['accuracy_per_target'].keys())
    for target in target_names:
        print(f"{target:<20}", end="")
        for v in sorted(all_summaries.keys()):
            acc = all_summaries[v]['accuracy_per_target'][target]
            print(f" {acc*100:>11.2f}%", end="")
        print()

    # Save combined summary
    combined = {
        'experiment': 'P10_Phase1_Baselines',
        'timestamp': datetime.now().isoformat(),
        'config': {
            'alignment': config.alignment.method,
            'coral_weight': config.alignment.coral_weight,
            'mmd_weight': config.alignment.mmd_weight,
            'dsbn': config.encoder.use_dsbn,
            'learnable_edges': config.graph.use_learnable_edges,
            'source_weighting': config.alignment.use_source_weighting,
            'features': 'hybrid' if (config.features.use_time and config.features.use_freq) else
                        'time' if config.features.use_time else 'freq',
            'projection_dim': config.features.projection_dim,
        },
        'best_variant': best_variant,
        'best_accuracy': best_acc,
        'target_reached': best_acc >= 0.80,
        'all_results': all_summaries,
        'total_time_seconds': total_time,
    }

    save_dir = os.path.join(results_dir, config.name)
    save_results(combined, save_dir, "phase1_combined_summary.json")

    if best_acc >= 0.80:
        print(f"\n✓ TARGET REACHED! {best_variant} achieved {best_acc*100:.2f}% ≥ 80%")
        print(f"  → Ready for Phase 2 (SO experiments) with {best_variant}")
    else:
        print(f"\n✗ Target not yet reached. Best: {best_acc*100:.2f}% (need 80%)")
        print(f"  Consider ablation experiments to identify which components help most.")

    return all_summaries


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='P10 Phase 1: Baseline Experiments')
    parser.add_argument('--data_dir', type=str, default=DAGHAR_DATA_DIR,
                        help='Path to DAGHAR standardized-view directory')
    parser.add_argument('--results_dir', type=str, default='results',
                        help='Path for saving results')
    parser.add_argument('--variant', type=str, default=None,
                        choices=['GCN', 'GAT', 'GraphSAGE', 'GIN'],
                        help='Run specific GNN variant only')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cuda', 'cpu'])
    args = parser.parse_args()

    run_baseline_experiments(args.data_dir, args.results_dir,
                              args.variant, args.device)
