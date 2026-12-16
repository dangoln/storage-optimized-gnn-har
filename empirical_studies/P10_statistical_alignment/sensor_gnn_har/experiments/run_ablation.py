#!/usr/bin/env python3
"""
P10 Ablation Study: Test each improvement independently.
This helps identify which components contribute most to accuracy gains.

Ablation configs:
    1. full:     All improvements (CORAL+MMD, DSBN, learnable edges, hybrid features, source weighting)
    2. no_dsbn:  Remove DSBN → standard BatchNorm
    3. no_edges: Remove learnable edge weights → fixed binary edges
    4. no_coral: Remove CORAL loss → MMD only
    5. no_mmd:   Remove MMD loss → CORAL only
    6. no_weight: Remove multi-source weighting → equal weights
    7. no_align: Remove all alignment → pure supervised
    8. time_only: Time features only (no FFT)
    9. freq_only: FFT features only (no time)

Usage:
    python -m sensor_gnn_har.experiments.run_ablation --data_dir DATA_DIR [--config CONFIG_NAME]
"""
import os
import sys
import json
import copy
import argparse
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sensor_gnn_har.config import ExperimentConfig, DAGHAR_DATASETS, DAGHAR_DATA_DIR
from sensor_gnn_har.data.loader import load_all_datasets
from sensor_gnn_har.training.lodo import run_lodo_evaluation, save_results


ABLATION_CONFIGS = {
    'full': {
        'description': 'All improvements enabled',
        'changes': {},
    },
    'no_dsbn': {
        'description': 'Standard BatchNorm (no domain-specific BN)',
        'changes': {'encoder.use_dsbn': False},
    },
    'no_edges': {
        'description': 'Fixed binary edge weights (no learnable)',
        'changes': {'graph.use_learnable_edges': False},
    },
    'no_coral': {
        'description': 'MMD only (no CORAL)',
        'changes': {'alignment.coral_weight': 0.0},
    },
    'no_mmd': {
        'description': 'CORAL only (no MMD)',
        'changes': {'alignment.mmd_weight': 0.0},
    },
    'no_weight': {
        'description': 'Equal source weighting (no similarity-based)',
        'changes': {'alignment.use_source_weighting': False},
    },
    'no_align': {
        'description': 'No alignment (pure supervised baseline)',
        'changes': {'alignment.method': 'none', 'alignment.coral_weight': 0.0,
                    'alignment.mmd_weight': 0.0},
    },
    'time_only': {
        'description': 'Time-domain features only',
        'changes': {'features.use_freq': False},
    },
    'freq_only': {
        'description': 'FFT frequency features only',
        'changes': {'features.use_time': False},
    },
}


def apply_config_changes(config: ExperimentConfig, changes: dict) -> ExperimentConfig:
    """Apply nested config changes. E.g., 'encoder.use_dsbn': False"""
    cfg = copy.deepcopy(config)
    for key, value in changes.items():
        parts = key.split('.')
        obj = cfg
        for part in parts[:-1]:
            obj = getattr(obj, part)
        setattr(obj, parts[-1], value)
    return cfg


def run_ablation_study(data_dir: str, results_dir: str = 'results',
                        config_name: str = None,
                        gnn_variant: str = 'GraphSAGE',
                        device: str = 'auto'):
    """
    Run ablation study.
    Uses a single GNN variant (default: GraphSAGE, our historically best)
    to test each component's contribution.
    """
    print("=" * 70)
    print("P10 ABLATION STUDY")
    print(f"GNN: {gnn_variant} | Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    base_config = ExperimentConfig()
    base_config.data_dir = data_dir
    base_config.results_dir = results_dir

    if device == 'auto':
        import torch
        base_config.training.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        base_config.training.device = device

    # Load datasets
    print(f"\nLoading DAGHAR datasets...")
    datasets = load_all_datasets(data_dir, DAGHAR_DATASETS)

    configs_to_run = {config_name: ABLATION_CONFIGS[config_name]} if config_name \
        else ABLATION_CONFIGS
    all_results = {}

    total_start = time.time()

    for name, ablation in configs_to_run.items():
        print(f"\n{'#' * 70}")
        print(f"# Ablation: {name} — {ablation['description']}")
        print(f"{'#' * 70}")

        config = apply_config_changes(base_config, ablation['changes'])
        config.name = f"P10_ablation_{name}"

        summary = run_lodo_evaluation(
            config=config,
            datasets=datasets,
            gnn_variant=gnn_variant,
            so_technique='none',
            verbose=True,
        )

        summary['ablation_name'] = name
        summary['ablation_description'] = ablation['description']

        save_dir = os.path.join(results_dir, 'P10_ablation', gnn_variant)
        save_results(summary, save_dir, f"{name}_summary.json")

        all_results[name] = summary

    total_time = time.time() - total_start

    # Print comparison
    print("\n" + "=" * 70)
    print("ABLATION RESULTS")
    print("=" * 70)
    print(f"\n{'Config':<15} {'Mean Acc':>10} {'Δ vs full':>10} {'Description'}")
    print("-" * 75)

    full_acc = all_results.get('full', {}).get('accuracy_mean', 0)
    for name in ['full', 'no_dsbn', 'no_edges', 'no_coral', 'no_mmd',
                 'no_weight', 'no_align', 'time_only', 'freq_only']:
        if name in all_results:
            acc = all_results[name]['accuracy_mean']
            delta = (acc - full_acc) * 100 if full_acc > 0 else 0
            sign = '+' if delta >= 0 else ''
            desc = ABLATION_CONFIGS[name]['description']
            print(f"{name:<15} {acc*100:>9.2f}% {sign}{delta:>8.2f}pp  {desc}")

    print(f"\nTotal time: {total_time/60:.1f} minutes")

    # Save combined
    combined = {
        'experiment': 'P10_Ablation',
        'gnn_variant': gnn_variant,
        'timestamp': datetime.now().isoformat(),
        'results': {k: {'accuracy_mean': v['accuracy_mean'],
                        'f1_macro_mean': v['f1_macro_mean'],
                        'accuracy_per_target': v['accuracy_per_target']}
                    for k, v in all_results.items()},
        'total_time_seconds': total_time,
    }
    save_dir = os.path.join(results_dir, 'P10_ablation')
    save_results(combined, save_dir, f"{gnn_variant}_ablation_summary.json")

    return all_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='P10 Ablation Study')
    parser.add_argument('--data_dir', type=str, default=DAGHAR_DATA_DIR)
    parser.add_argument('--results_dir', type=str, default='results')
    parser.add_argument('--config', type=str, default=None,
                        choices=list(ABLATION_CONFIGS.keys()))
    parser.add_argument('--variant', type=str, default='GraphSAGE',
                        choices=['GCN', 'GAT', 'GraphSAGE', 'GIN'])
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    run_ablation_study(args.data_dir, args.results_dir,
                        args.config, args.variant, args.device)
