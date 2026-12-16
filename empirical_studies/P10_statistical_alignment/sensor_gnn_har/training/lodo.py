"""
Leave-One-Dataset-Out (LODO) evaluation protocol.
For each of the 6 DAGHAR datasets, train on the other 5 and test on the held-out one.
"""
import os
import json
import time
import copy
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from typing import Dict, List, Optional

from ..config import ExperimentConfig, DAGHAR_DATASETS
from ..data.loader import load_all_datasets, create_lodo_splits, DomainAwareDataLoader
from ..models.classifier import SensorGNNClassifier
from ..training.trainer import Trainer


def run_lodo_evaluation(
    config: ExperimentConfig,
    datasets: Dict,
    gnn_variant: str,
    so_technique: str = 'none',
    so_kwargs: dict = None,
    verbose: bool = True,
) -> Dict:
    """
    Run full LODO evaluation for a given GNN variant and SO technique.

    Args:
        config: experiment configuration
        datasets: {name: (X, y)} loaded DAGHAR datasets
        gnn_variant: one of 'GCN', 'GAT', 'GraphSAGE', 'GIN'
        so_technique: one of 'none', 'RED', 'GS', 'NC', 'AW'
        so_kwargs: additional SO parameters
        verbose: print progress

    Returns:
        results: dict with per-target and aggregate metrics
    """
    if so_kwargs is None:
        so_kwargs = {}

    # Set GNN variant in config
    gnn_config = copy.deepcopy(config)
    gnn_config.gnn.variant = gnn_variant

    device = gnn_config.training.device
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'

    target_names = sorted(datasets.keys())
    all_results = {}

    print(f"\n{'='*70}")
    print(f"LODO Evaluation: {gnn_variant} | SO: {so_technique}")
    print(f"{'='*70}")

    for target_name in target_names:
        print(f"\n--- Target: {target_name} ---")
        fold_start = time.time()

        # Set seed for reproducibility
        torch.manual_seed(gnn_config.training.seed)
        np.random.seed(gnn_config.training.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(gnn_config.training.seed)

        # Create LODO split
        train_dataset, test_dataset, domain_map = create_lodo_splits(
            datasets, target_name)

        # Split training data: 90% train, 10% validation (for early stopping)
        train_size = int(0.9 * len(train_dataset))
        val_size = len(train_dataset) - train_size
        train_subset, val_subset = random_split(
            train_dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(gnn_config.training.seed))

        # Create data loaders
        train_loader = DataLoader(
            train_subset,
            batch_size=gnn_config.training.batch_size,
            shuffle=True,
            num_workers=gnn_config.training.num_workers,
            drop_last=True,
            pin_memory=(device == 'cuda'),
        )
        val_loader = DataLoader(
            val_subset,
            batch_size=gnn_config.training.batch_size,
            shuffle=False,
            num_workers=gnn_config.training.num_workers,
            pin_memory=(device == 'cuda'),
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=gnn_config.training.batch_size,
            shuffle=False,
            num_workers=gnn_config.training.num_workers,
            pin_memory=(device == 'cuda'),
        )

        # Create model
        model = SensorGNNClassifier(gnn_config)
        param_counts = model.count_parameters()

        if verbose:
            print(f"  Model: {gnn_variant} | Params: {param_counts['total']:,} "
                  f"| Size: {model.get_model_size_mb():.2f} MB")
            print(f"  Train: {train_size} | Val: {val_size} | Test: {len(test_dataset)}")
            print(f"  Source domains: {domain_map}")

        # Create trainer
        trainer = Trainer(
            model=model,
            training_config=gnn_config.training,
            alignment_config=gnn_config.alignment,
            device=device,
        )

        # Train
        train_info = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            so_technique=so_technique,
            so_kwargs=so_kwargs,
            verbose=verbose,
        )

        # Evaluate on test set
        test_metrics = trainer.evaluate(
            test_loader, so_technique, so_kwargs)

        fold_time = time.time() - fold_start

        # Get learned edge weights
        edge_info = model.sensor_graph.get_edge_info()

        # Store results
        fold_result = {
            'target': target_name,
            'accuracy': test_metrics['accuracy'],
            'f1_macro': test_metrics['f1_macro'],
            'num_test_samples': test_metrics['num_samples'],
            'training_time_seconds': train_info['training_time_seconds'],
            'epochs_trained': train_info['epochs_trained'],
            'best_val_acc': train_info['best_val_acc'],
            'model_size_mb': model.get_model_size_mb(),
            'total_params': param_counts['total'],
            'param_breakdown': param_counts,
            'learned_edge_weights': edge_info,
            'gnn_variant': gnn_variant,
            'so_technique': so_technique,
        }

        all_results[target_name] = fold_result

        print(f"  → Accuracy: {test_metrics['accuracy']*100:.2f}% "
              f"| F1: {test_metrics['f1_macro']*100:.2f}% "
              f"| Time: {fold_time:.1f}s "
              f"| Epochs: {train_info['epochs_trained']}")

    # Compute aggregate metrics
    accuracies = [r['accuracy'] for r in all_results.values()]
    f1_scores = [r['f1_macro'] for r in all_results.values()]

    summary = {
        'experiment_name': f"{gnn_variant}_{'baseline' if so_technique == 'none' else so_technique}",
        'gnn_variant': gnn_variant,
        'so_technique': so_technique,
        'alignment_method': config.alignment.method,
        'accuracy_mean': float(np.mean(accuracies)),
        'accuracy_std': float(np.std(accuracies)),
        'f1_macro_mean': float(np.mean(f1_scores)),
        'f1_macro_std': float(np.std(f1_scores)),
        'accuracy_per_target': {t: r['accuracy'] for t, r in all_results.items()},
        'f1_per_target': {t: r['f1_macro'] for t, r in all_results.items()},
        'per_target_details': all_results,
    }

    print(f"\n{'='*70}")
    print(f"SUMMARY: {gnn_variant} | SO: {so_technique}")
    print(f"  Mean Accuracy: {summary['accuracy_mean']*100:.2f}% ± {summary['accuracy_std']*100:.2f}%")
    print(f"  Mean F1:       {summary['f1_macro_mean']*100:.2f}% ± {summary['f1_macro_std']*100:.2f}%")
    for t in target_names:
        print(f"    {t:20s}: acc={all_results[t]['accuracy']*100:.2f}%  "
              f"f1={all_results[t]['f1_macro']*100:.2f}%")
    print(f"{'='*70}\n")

    return summary


def save_results(results: Dict, save_dir: str, filename: str):
    """Save results to JSON."""
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, filename)

    # Make results JSON-serializable
    def convert(obj):
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2, default=convert)

    print(f"Results saved to {filepath}")
