"""
Results Logger Module
=====================
Saves experimental results to JSON for later analysis and visualization.

Functions (original):
- save_experiment_results : single-run experiment data
- save_training_curves    : epoch-by-epoch training data
- save_storage_comparison : storage metrics comparison
- append_to_summary       : master summary file
- load_all_results        : load all saved experiments

Functions (Phase 2 — CV):
- save_cv_fold_result     : per-fold metrics for one experiment
- save_cv_summary         : aggregated mean±std across all folds
- append_cv_to_master     : add CV summary to master CV results file
"""

import json
import os
from pathlib import Path
import numpy as np


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for numpy types."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def ensure_dir(directory):
    """Create directory if it doesn't exist."""
    Path(directory).mkdir(parents=True, exist_ok=True)


# ── Original single-run functions (unchanged) ────────────────────────────────

def save_experiment_results(
    experiment_name,
    model_type,
    graph_type,
    config,
    final_results,
    per_class_accuracy,
    confusion_matrix,
    training_time_seconds,
    results_dir="results/experiments"
):
    """
    Save complete single-run experiment results to JSON.

    Args:
        experiment_name:       e.g., "GCN-RED"
        model_type:            "gcn" or "gat"
        graph_type:            "baseline", "red", "nc", "gs", "aw"
        config:                configuration dict
        final_results:         dict of final metrics
        per_class_accuracy:    list of per-class accuracies
        confusion_matrix:      confusion matrix (numpy array)
        training_time_seconds: total training time
        results_dir:           directory to save results
    """
    ensure_dir(results_dir)

    data = {
        "experiment_name":       experiment_name,
        "model_type":            model_type,
        "graph_type":            graph_type,
        "config":                config,
        "final_results":         final_results,
        "per_class_accuracy":    per_class_accuracy,
        "confusion_matrix":      confusion_matrix,
        "training_time_seconds": training_time_seconds,
    }

    filepath = os.path.join(
        results_dir,
        f"{experiment_name.lower().replace('-', '_')}.json"
    )

    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, cls=NumpyEncoder)

    print(f"✓ Saved results to: {filepath}")


def save_training_curves(
    experiment_name,
    epochs,
    train_losses,
    train_accuracies,
    val_accuracies,
    results_dir="results/training_curves"
):
    """
    Save epoch-by-epoch training curves to JSON.

    Args:
        experiment_name:  e.g., "GCN-RED"
        epochs:           list of epoch numbers
        train_losses:     list of training losses
        train_accuracies: list of training accuracies
        val_accuracies:   list of validation accuracies
        results_dir:      directory to save curves
    """
    ensure_dir(results_dir)

    data = {
        "experiment_name": experiment_name,
        "epochs":          epochs,
        "train_loss":      train_losses,
        "train_accuracy":  train_accuracies,
        "val_accuracy":    val_accuracies,
    }

    filepath = os.path.join(
        results_dir,
        f"{experiment_name.lower().replace('-', '_')}_curves.json"
    )

    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, cls=NumpyEncoder)

    print(f"✓ Saved training curves to: {filepath}")


def save_storage_comparison(all_storage_metrics,
                             results_dir="results/storage_metrics"):
    ensure_dir(results_dir)
    filepath = os.path.join(results_dir, "all_storage_metrics.json")
    with open(filepath, 'w') as f:
        json.dump(all_storage_metrics, f, indent=2, cls=NumpyEncoder)
    print(f"✓ Saved storage comparison to: {filepath}")


def append_to_summary(experiment_name, summary_data,
                       results_dir="results/summary"):
    ensure_dir(results_dir)
    filepath = os.path.join(results_dir, "all_results.json")

    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            all_results = json.load(f)
    else:
        all_results = {}

    all_results[experiment_name] = summary_data

    with open(filepath, 'w') as f:
        json.dump(all_results, f, indent=2, cls=NumpyEncoder)


def load_all_results(results_dir="results/summary"):
    filepath = os.path.join(results_dir, "all_results.json")
    if not os.path.exists(filepath):
        return {}
    with open(filepath, 'r') as f:
        return json.load(f)


def print_results_summary(results):
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    for exp_name, metrics in sorted(results.items()):
        print(f"\n{exp_name}:")
        print(f"  Accuracy:   {metrics.get('test_accuracy', 0)*100:.2f}%")
        print(f"  F1-Macro:   {metrics.get('test_f1_macro', 0)*100:.2f}%")
        print(f"  GSP:        {metrics.get('gsp', 0):,} edges")
        print(f"  SRR:        {metrics.get('srr', 0):.4f}")
        print(f"  TSC:        {metrics.get('tsc', 0):.4f}")
        print(f"  Model Size: {metrics.get('model_size_mb', 0):.2f} MB")
        print(f"  Data Size:  {metrics.get('data_size_mb', 0):.2f} MB")
    print("\n" + "=" * 70 + "\n")


# ── Phase 2 — CV functions ───────────────────────────────────────────────────

def save_cv_fold_result(
    experiment_name,
    fold_idx,
    fold_metrics,
    training_time_seconds,
    results_dir="results/cv/folds"
):
    """
    Save results for a single CV fold.

    One JSON file per (experiment, fold) pair so individual folds can be
    inspected and the summary can be recomputed without re-running.

    Args:
        experiment_name:       e.g., "GCN-BASELINE"
        fold_idx:              0-indexed fold number
        fold_metrics:          dict with accuracy, f1_macro, per_class_accuracy,
                               confusion_matrix, and optionally gsp/srr/tsc
        training_time_seconds: wall-clock training time for this fold
        results_dir:           directory to write fold JSON files
    """
    ensure_dir(results_dir)

    data = {
        "experiment_name":       experiment_name,
        "fold":                  fold_idx,
        "metrics":               fold_metrics,
        "training_time_seconds": training_time_seconds,
    }

    safe_name = experiment_name.lower().replace("-", "_")
    filepath  = os.path.join(results_dir, f"{safe_name}_fold{fold_idx}.json")

    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, cls=NumpyEncoder)

    print(f"  ✓ Fold {fold_idx} saved → {filepath}")


def save_cv_summary(
    experiment_name,
    fold_results,
    storage_stats,
    total_time_seconds,
    results_dir="results/cv/summary"
):
    """
    Aggregate per-fold results into mean ± std and save as one JSON.

    Args:
        experiment_name:    e.g., "GCN-BASELINE"
        fold_results:       list of per-fold metric dicts (one per fold)
        storage_stats:      dict with gsp, srr, tsc, edge_reduction_pct,
                            data_size_mb, total_deployment_mb, etc.
                            (storage is graph-structure-level, same across folds)
        total_time_seconds: total wall-clock time for all folds
        results_dir:        directory to write summary JSON

    Saves:
        results/cv/summary/<experiment_name_lower>.json
    """
    ensure_dir(results_dir)

    accs  = np.array([r["accuracy"]  for r in fold_results])
    f1s   = np.array([r["f1_macro"]  for r in fold_results])
    times = np.array([r.get("training_time_seconds", 0) for r in fold_results])

    summary = {
        "experiment_name": experiment_name,
        "n_folds":         len(fold_results),

        # Per-fold raw values (needed for paired t-test in Phase 4)
        "fold_accuracies": accs.tolist(),
        "fold_f1s":        f1s.tolist(),

        # Aggregated stats
        "mean_accuracy":   float(accs.mean()),
        "std_accuracy":    float(accs.std(ddof=1)),
        "mean_f1":         float(f1s.mean()),
        "std_f1":          float(f1s.std(ddof=1)),

        # 95% CI (t-distribution, n-1 df)
        "ci95_accuracy":   float(1.96 * accs.std(ddof=1) / np.sqrt(len(accs))),
        "ci95_f1":         float(1.96 * f1s.std(ddof=1) / np.sqrt(len(f1s))),

        # Storage (graph-level, not fold-dependent)
        "storage": storage_stats,

        # Timing
        "fold_times_seconds": times.tolist(),
        "total_time_seconds": total_time_seconds,
        "mean_fold_time_seconds": float(times.mean()) if len(times) else 0.0,
    }

    safe_name = experiment_name.lower().replace("-", "_")
    filepath  = os.path.join(results_dir, f"{safe_name}_cv_summary.json")

    with open(filepath, 'w') as f:
        json.dump(summary, f, indent=2, cls=NumpyEncoder)

    print(f"✓ CV summary saved → {filepath}")
    return summary


def append_cv_to_master(experiment_name, cv_summary,
                         results_dir="results/cv/summary"):
    """
    Append a CV summary entry to the master all_cv_results.json file.
    This is the Phase 4 / Phase 5 input file.

    Args:
        experiment_name: e.g., "GCN-BASELINE"
        cv_summary:      dict returned by save_cv_summary()
        results_dir:     same directory as save_cv_summary()
    """
    ensure_dir(results_dir)
    filepath = os.path.join(results_dir, "all_cv_results.json")

    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            all_cv = json.load(f)
    else:
        all_cv = {}

    all_cv[experiment_name] = cv_summary

    with open(filepath, 'w') as f:
        json.dump(all_cv, f, indent=2, cls=NumpyEncoder)

    print(f"✓ Appended {experiment_name} to master CV results")
