#!/usr/bin/env python3
"""
P10 Phase 2: Storage Optimization Experiments
Run 4 SO techniques (RED, GS, NC, AW) on all 4 GNN variants under LODO.
This phase runs AFTER baseline accuracy target is met.

Total runs: 4 GNN variants × 4 SO techniques × 6 LODO targets = 96 training runs

Usage:
    python -m sensor_gnn_har.experiments.run_so [--data_dir DATA_DIR] [--variant VARIANT] [--technique TECHNIQUE]
"""
import os
import sys
import json
import argparse
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sensor_gnn_har.config import ExperimentConfig, DAGHAR_DATASETS, DAGHAR_DATA_DIR
from sensor_gnn_har.data.loader import load_all_datasets
from sensor_gnn_har.training.lodo import run_lodo_evaluation, save_results
from sensor_gnn_har.storage.metrics import compute_so_metrics


def run_so_experiments(data_dir: str, results_dir: str = 'results',
                       variant: str = None, technique: str = None,
                       device: str = 'auto'):
    """
    Run Phase 2 SO experiments.

    Args:
        data_dir: path to DAGHAR data
        results_dir: path for results
        variant: specific GNN variant (None = all 4)
        technique: specific SO technique (None = all 4)
        device: 'auto', 'cuda', 'cpu'
    """
    print("=" * 70)
    print("P10 PHASE 2: STORAGE OPTIMIZATION EXPERIMENTS")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    config = ExperimentConfig()
    config.data_dir = data_dir
    config.results_dir = results_dir

    if device == 'auto':
        import torch
        config.training.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        config.training.device = device

    # Load datasets
    print(f"\nLoading DAGHAR datasets from {data_dir}...")
    datasets = load_all_datasets(data_dir, DAGHAR_DATASETS)
    print(f"Loaded {len(datasets)} datasets\n")

    # Determine what to run
    variants_to_run = [variant] if variant else config.gnn_variants
    so_techniques = [technique] if technique else ['RED', 'GS', 'NC', 'AW']

    # SO technique parameters
    so_params = {
        'RED': {'drop_rate': config.so.red_drop_rate},
        'GS': {'drop_rate': config.so.gs_drop_rate},
        'NC': {'reduction_factor': config.so.nc_reduction_factor},
        'AW': {'variance_threshold': config.so.aw_variance_threshold},
    }

    # Load baseline results for comparison
    baseline_dir = os.path.join(results_dir, config.name, 'baselines')
    baselines = {}
    for v in variants_to_run:
        baseline_path = os.path.join(baseline_dir, f"{v}_summary.json")
        if os.path.exists(baseline_path):
            with open(baseline_path) as f:
                baselines[v] = json.load(f)
            print(f"Loaded baseline for {v}: {baselines[v]['accuracy_mean']*100:.2f}%")
        else:
            print(f"WARNING: No baseline found for {v} at {baseline_path}")

    all_results = {}
    total_start = time.time()

    for gnn_variant in variants_to_run:
        all_results[gnn_variant] = {}

        for so_tech in so_techniques:
            print(f"\n{'#' * 70}")
            print(f"# Running: {gnn_variant} + {so_tech}")
            print(f"{'#' * 70}")

            summary = run_lodo_evaluation(
                config=config,
                datasets=datasets,
                gnn_variant=gnn_variant,
                so_technique=so_tech,
                so_kwargs=so_params.get(so_tech, {}),
                verbose=True,
            )

            # Save individual results
            save_dir = os.path.join(results_dir, config.name, 'so', gnn_variant)
            save_results(summary, save_dir, f"{so_tech}_summary.json")

            # Compute SO metrics if baseline available
            if gnn_variant in baselines:
                so_metrics = compute_so_metrics(baselines[gnn_variant], summary, so_tech)
                summary['so_metrics'] = so_metrics

            all_results[gnn_variant][so_tech] = summary

    total_time = time.time() - total_start

    # Print SO comparison table
    print("\n" + "=" * 70)
    print("PHASE 2: SO RESULTS COMPARISON")
    print("=" * 70)

    for gnn_variant in sorted(all_results.keys()):
        print(f"\n{gnn_variant}:")
        baseline_acc = baselines.get(gnn_variant, {}).get('accuracy_mean', 0)
        print(f"  {'Baseline':<8}: {baseline_acc*100:.2f}%")

        for so_tech in ['RED', 'GS', 'NC', 'AW']:
            if so_tech in all_results[gnn_variant]:
                r = all_results[gnn_variant][so_tech]
                acc = r['accuracy_mean']
                delta = (acc - baseline_acc) * 100
                sign = '+' if delta >= 0 else ''
                print(f"  {so_tech:<8}: {acc*100:.2f}% ({sign}{delta:.2f}pp)")

    # Save combined results
    combined = {
        'experiment': 'P10_Phase2_SO',
        'timestamp': datetime.now().isoformat(),
        'baselines': {v: baselines.get(v, {}).get('accuracy_mean', None)
                      for v in variants_to_run},
        'so_results': {},
        'total_time_seconds': total_time,
    }

    for v in all_results:
        combined['so_results'][v] = {}
        for so in all_results[v]:
            r = all_results[v][so]
            combined['so_results'][v][so] = {
                'accuracy_mean': r['accuracy_mean'],
                'accuracy_std': r['accuracy_std'],
                'f1_macro_mean': r['f1_macro_mean'],
                'accuracy_per_target': r['accuracy_per_target'],
                'so_metrics': r.get('so_metrics', {}),
            }

    save_dir = os.path.join(results_dir, config.name)
    save_results(combined, save_dir, "phase2_so_combined_summary.json")

    print(f"\nTotal time: {total_time/60:.1f} minutes")
    return all_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='P10 Phase 2: SO Experiments')
    parser.add_argument('--data_dir', type=str, default=DAGHAR_DATA_DIR)
    parser.add_argument('--results_dir', type=str, default='results')
    parser.add_argument('--variant', type=str, default=None,
                        choices=['GCN', 'GAT', 'GraphSAGE', 'GIN'])
    parser.add_argument('--technique', type=str, default=None,
                        choices=['RED', 'GS', 'NC', 'AW'])
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cuda', 'cpu'])
    args = parser.parse_args()

    run_so_experiments(args.data_dir, args.results_dir,
                       args.variant, args.technique, args.device)
