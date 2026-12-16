"""
LODO Experiment Runner — Phase 2 (Extended)
==================================
Runs one (model, SO, feature_type) experiment across all 6 LODO targets,
or a single specified target.

For each LODO fold:
  1. Aggregate 5 source datasets (train + val CSVs)
  2. Build baseline graphs (with time-domain or frequency-domain node features)
  3. Apply SO technique (if not baseline)
  4. Train model with early stopping on source validation
  5. Evaluate on held-out target test set
  6. Save: fold result JSON, training curves, checkpoint

Usage (from project/ directory):
    # Run all 6 LODO targets for GCN baseline with time features (default)
    python experiments/run_lodo.py --model gcn --so baseline

    # Run with frequency-domain features
    python experiments/run_lodo.py --model gcn --so baseline --features freq

    # Run with hybrid (time+freq) features
    python experiments/run_lodo.py --model gcn --so baseline --features hybrid

    # Run a single target with GraphSAGE
    python experiments/run_lodo.py --model graphsage --so nc --target UCI --features hybrid

    # Available SO: baseline, nc, gs, red, aw
    # Available models: gcn, gat, graphsage, gin
    # Available features: time, freq, hybrid
"""

import os
import sys
import time
import argparse
import copy

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch_geometric.loader import DataLoader

from utils.config import get_config, ensure_results_dirs, print_config_summary
from utils.seed import set_seed
from utils.results_logger import (
    save_lodo_fold_result,
    save_training_curves,
    save_lodo_summary,
    append_to_master,
)
from utils.checkpoints import save_checkpoint

from data.daghar_loader import (
    DAGHAR_DATASETS,
    build_lodo_graphs,
    apply_graph_optimization,
)
from training.trainer import Trainer
from training.evaluator import evaluate
from models.gcn import GCNModel
from models.gat import GATModel
from models.graphsage import GraphSAGEModel
from models.gin import GINModel


# ─────────────────────────────────────────────────────────────────────────────
# Storage helpers (same as run_cv.py from the UCI-HAR project)
# ─────────────────────────────────────────────────────────────────────────────

def compute_graph_storage(graphs):
    """Compute storage metrics from a list of PyG graphs."""
    total_edges = 0
    total_nodes = 0
    node_feat_bytes = 0
    edge_index_bytes = 0

    for g in graphs:
        total_edges += g.edge_index.shape[1]
        total_nodes += g.x.shape[0]
        node_feat_bytes += g.x.numel() * 4           # float32
        edge_index_bytes += g.edge_index.numel() * 8  # int64

    num_graphs = len(graphs)
    data_size_mb = (node_feat_bytes + edge_index_bytes) / (1024 * 1024)

    return {
        "gsp":                 total_edges,
        "total_nodes":         total_nodes,
        "num_graphs":          num_graphs,
        "avg_edges_per_graph": total_edges / num_graphs if num_graphs else 0,
        "avg_nodes_per_graph": total_nodes / num_graphs if num_graphs else 0,
        "data_size_mb":        data_size_mb,
    }


def get_model_size_mb(model):
    """Save model to temp file and measure size."""
    import tempfile
    tmp = tempfile.NamedTemporaryFile(suffix=".pth", delete=False)
    tmp.close()
    try:
        torch.save(model.state_dict(), tmp.name)
        size_mb = os.path.getsize(tmp.name) / (1024 * 1024)
    finally:
        os.unlink(tmp.name)
    return size_mb


def build_storage_stats(model, opt_graphs, base_graphs, so_type):
    """Compute complete storage statistics for one LODO fold."""
    opt_stats = compute_graph_storage(opt_graphs)
    base_stats = compute_graph_storage(base_graphs)

    model_size_mb = get_model_size_mb(model)
    deploy_mb = model_size_mb + opt_stats["data_size_mb"]

    if so_type == "baseline":
        srr = 0.0
        edge_red_pct = 0.0
    else:
        baseline_gsp = base_stats["gsp"]
        srr = (1.0 - opt_stats["gsp"] / baseline_gsp) if baseline_gsp > 0 else 0.0
        edge_red_pct = srr * 100

    return {
        "gsp":                 int(opt_stats["gsp"]),
        "total_nodes":         int(opt_stats["total_nodes"]),
        "avg_edges_per_graph": float(opt_stats["avg_edges_per_graph"]),
        "avg_nodes_per_graph": float(opt_stats["avg_nodes_per_graph"]),
        "model_size_mb":       float(model_size_mb),
        "data_size_mb":        float(opt_stats["data_size_mb"]),
        "total_deployment_mb": float(deploy_mb),
        "srr":                 float(srr),
        "edge_reduction_pct":  float(edge_red_pct),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Model / optimizer helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_model(model_type, input_dim, hidden_channels, num_classes):
    if model_type == "gcn":
        return GCNModel(input_dim, hidden_channels, num_classes)
    elif model_type == "gat":
        return GATModel(input_dim, hidden_channels, num_classes)
    elif model_type == "graphsage":
        return GraphSAGEModel(input_dim, hidden_channels, num_classes)
    elif model_type == "gin":
        return GINModel(input_dim, hidden_channels, num_classes)
    raise ValueError(f"Unknown model_type: {model_type}")


def make_optimizer_and_scheduler(model, model_type, config, epochs):
    # GCN uses higher LR without scheduler; all others use lower LR + cosine
    if model_type == "gcn":
        lr = config["learning_rate"]
    else:
        lr = config.get("gat_learning_rate", 0.001)

    optimizer = optim.Adam(
        model.parameters(), lr=lr, weight_decay=config["weight_decay"]
    )
    scheduler = None
    if model_type != "gcn":
        scheduler = lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs,
            eta_min=config.get("gat_eta_min", 1e-5),
        )
    return optimizer, scheduler


# ─────────────────────────────────────────────────────────────────────────────
# Check if a fold result already exists (for resumable runs)
# ─────────────────────────────────────────────────────────────────────────────

def fold_result_exists(results_root, experiment_name, target_dataset):
    """Return True if the fold result JSON already exists."""
    target_slug = target_dataset.lower().replace("-", "_")
    path = os.path.join(results_root, "lodo", "folds",
                        f"{experiment_name}_{target_slug}.json")
    return os.path.isfile(path)


# ─────────────────────────────────────────────────────────────────────────────
# Single LODO fold
# ─────────────────────────────────────────────────────────────────────────────

def run_one_fold(model_type, so_type, target_dataset, config):
    """
    Train and evaluate one (model, SO, target) combination.

    Returns:
        dict with accuracy, f1_macro, per_class_accuracy, confusion_matrix,
        training_time_seconds, target_dataset
    """
    device = torch.device(config["device"])
    hidden = config["hidden_channels"]
    batch_size = config["batch_size"]
    epochs = config["epochs"]
    patience = config["patience"]
    results_root = config["results_root"]
    fmap = config["dataset_folder_names"]

    # Determine feature type and adjust window size accordingly
    feature_type = config.get("feature_type", "time")
    if feature_type == "freq":
        config = dict(config)  # shallow copy to avoid mutating caller's dict
        config["feature_window_size"] = config.get("freq_window_size", 15)
    elif feature_type == "hybrid":
        config = dict(config)  # shallow copy
        # For hybrid: feature_window_size stays at 5 (time component),
        # freq_window_size stays at 15 (freq component) — both are read
        # by build_lodo_graphs and passed to compute_hybrid_features

    # Build experiment name — include feature suffix for non-time runs
    feat_suffix = {"freq": "_freq", "hybrid": "_hybrid"}.get(feature_type, "")
    experiment_name = f"{model_type}_{so_type}{feat_suffix}"

    # ── Skip if already done ────────────────────────────────────────────
    if fold_result_exists(results_root, experiment_name, target_dataset):
        print(f"\n  ⏭  {experiment_name} / {target_dataset} — already done, skipping")
        return None

    print(f"\n{'='*70}")
    print(f"  LODO FOLD: {experiment_name.upper()} → target={target_dataset}")
    print(f"{'='*70}")

    fold_start = time.time()

    # ── 1. Build baseline graphs ────────────────────────────────────────
    print("\n  Step 1/4 — Building baseline graphs...")
    lodo_data = build_lodo_graphs(
        config["data_root"], target_dataset,
        config=config, folder_map=fmap,
    )
    train_graphs_base = lodo_data["train_graphs"]
    val_graphs_base   = lodo_data["val_graphs"]
    test_graphs_base  = lodo_data["test_graphs"]

    # ── 2. Apply SO ─────────────────────────────────────────────────────
    if so_type != "baseline":
        print(f"\n  Step 2/4 — Applying {so_type.upper()}...")
        train_graphs = apply_graph_optimization(
            train_graphs_base, so_type, config)
        val_graphs = apply_graph_optimization(
            val_graphs_base, so_type, config)
        test_graphs = apply_graph_optimization(
            test_graphs_base, so_type, config)
    else:
        print("\n  Step 2/4 — Baseline (no SO)")
        train_graphs = train_graphs_base
        val_graphs   = val_graphs_base
        test_graphs  = test_graphs_base

    # ── 3. Compute storage stats ────────────────────────────────────────
    print("\n  Step 3/4 — Storage metrics...")
    input_dim = train_graphs[0].x.shape[1]
    num_classes = config["num_classes"]
    temp_model = make_model(model_type, input_dim, hidden, num_classes)

    storage_stats = build_storage_stats(
        temp_model, train_graphs, train_graphs_base, so_type
    )
    del temp_model

    print(f"    GSP:            {storage_stats['gsp']:,} edges")
    print(f"    Avg edges/graph: {storage_stats['avg_edges_per_graph']:.1f}")
    print(f"    SRR:            {storage_stats['srr']:.4f}")
    print(f"    Deploy size:    {storage_stats['total_deployment_mb']:.2f} MB")

    # ── 4. Train ────────────────────────────────────────────────────────
    print(f"\n  Step 4/4 — Training {model_type.upper()}...")

    set_seed(config["seed"])

    model = make_model(model_type, input_dim, hidden, num_classes)
    model = model.to(device)

    optimizer, scheduler = make_optimizer_and_scheduler(
        model, model_type, config, epochs
    )
    max_grad_norm = 1.0 if model_type != "gcn" else None

    trainer = Trainer(model, optimizer, device,
                      max_grad_norm=max_grad_norm,
                      scheduler=scheduler,
                      patience=patience)

    train_loader = DataLoader(train_graphs, batch_size=batch_size,
                              shuffle=True, drop_last=False)
    val_loader   = DataLoader(val_graphs, batch_size=batch_size,
                              shuffle=False, drop_last=False)
    test_loader  = DataLoader(test_graphs, batch_size=batch_size,
                              shuffle=False, drop_last=False)

    # Training curves
    train_losses, train_accs = [], []
    val_losses, val_accs = [], []

    lr_display = (config["learning_rate"] if model_type == "gcn"
                  else config.get("gat_learning_rate", 0.001))
    print(f"    LR={lr_display}  epochs={epochs}  patience={patience}")
    print(f"    train={len(train_graphs)}  val={len(val_graphs)}  "
          f"test={len(test_graphs)}")
    print(f"    {'Ep':>4}  {'TrLoss':>8}  {'TrAcc':>7}  "
          f"{'ValAcc':>7}  {'LR':>9}")

    for epoch in range(1, epochs + 1):
        tr = trainer.train_epoch(train_loader)
        vl = trainer.validate(val_loader)
        is_best = trainer.update_checkpoint(vl["accuracy"], epoch)

        train_losses.append(tr["loss"])
        train_accs.append(tr["accuracy"])
        val_losses.append(vl["loss"])
        val_accs.append(vl["accuracy"])

        if epoch % config["log_interval"] == 0 or epoch == epochs:
            cur_lr = optimizer.param_groups[0]["lr"]
            bm = " ✓" if is_best else ""
            print(f"    {epoch:>4}  {tr['loss']:>8.4f}  "
                  f"{tr['accuracy']*100:>6.1f}%  "
                  f"{vl['accuracy']*100:>6.1f}%  "
                  f"{cur_lr:>9.2e}{bm}")

        if trainer.stopped_early:
            print(f"    ⚑ Early stopping at epoch {epoch}")
            break

    trainer.restore_best()
    train_time = time.time() - fold_start

    print(f"    Best: epoch {trainer.best_epoch} "
          f"(val acc {trainer.best_val_acc*100:.2f}%)  "
          f"Time: {train_time:.0f}s")

    # ── Evaluate ────────────────────────────────────────────────────────
    metrics = evaluate(model, test_loader, device)
    metrics["training_time_seconds"] = train_time
    metrics["target_dataset"] = target_dataset

    print(f"    Test acc: {metrics['accuracy']*100:.2f}%  "
          f"F1: {metrics['f1_macro']*100:.2f}%")

    # ── Save everything ─────────────────────────────────────────────────
    # Fold result JSON
    metrics["gsp"] = storage_stats["gsp"]
    metrics["srr"] = storage_stats["srr"]
    metrics["tsc"] = metrics["accuracy"] * storage_stats["srr"]

    save_lodo_fold_result(
        results_root, experiment_name, target_dataset,
        metrics, storage_stats, train_time,
    )

    # Training curves
    save_training_curves(
        results_root, experiment_name, target_dataset,
        train_losses, train_accs, val_losses, val_accs,
    )

    # Checkpoint
    sources = [d for d in DAGHAR_DATASETS if d != target_dataset]
    save_checkpoint(
        results_root, experiment_name, target_dataset,
        model, model_type, config,
        so_type, trainer.best_epoch, trainer.best_val_acc,
        test_metrics={"accuracy": metrics["accuracy"],
                      "f1_macro": metrics["f1_macro"]},
        sources=sources,
    )

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Full LODO run (all 6 targets for one model+SO)
# ─────────────────────────────────────────────────────────────────────────────

def run_lodo(model_type, so_type, targets=None, feature_type="time"):
    """
    Run LODO across specified targets (default: all 6).

    Args:
        model_type:   "gcn", "gat", "graphsage", or "gin"
        so_type:      "baseline", "nc", "gs" (also "red", "aw" if needed)
        targets:      list of target dataset names, or None for all 6
        feature_type: "time" or "freq"

    Returns:
        summary dict (or None if all folds were skipped)
    """
    config = get_config()
    config["feature_type"] = feature_type
    ensure_results_dirs(config["results_root"])

    feat_suffix = {"freq": "_freq", "hybrid": "_hybrid"}.get(feature_type, "")
    experiment_name = f"{model_type}_{so_type}{feat_suffix}"
    targets = targets or list(DAGHAR_DATASETS)

    print("\n" + "=" * 70)
    print(f"  LODO EXPERIMENT: {experiment_name.upper()}")
    print(f"  Targets: {targets}")
    print("=" * 70)
    print_config_summary(config)

    total_start = time.time()
    fold_results = []

    for target in targets:
        result = run_one_fold(model_type, so_type, target, config)
        if result is not None:
            fold_results.append(result)

    total_time = time.time() - total_start

    if not fold_results:
        print(f"\n  All folds already complete for {experiment_name}.")
        return None

    # Build a placeholder storage_stats from the last fold's data
    # (storage ratios are the same across all folds for a given SO)
    storage_stats = {
        "srr": fold_results[0].get("srr", 0.0),
        "gsp": fold_results[0].get("gsp", 0),
    }

    summary = save_lodo_summary(
        config["results_root"], experiment_name,
        fold_results, storage_stats, total_time,
    )
    append_to_master(config["results_root"], experiment_name, summary)

    # Print final summary
    accs = [r["accuracy"] for r in fold_results]
    f1s  = [r["f1_macro"] for r in fold_results]

    print(f"\n{'='*70}")
    print(f"  LODO COMPLETE — {experiment_name.upper()}")
    print(f"{'='*70}")
    print(f"  Targets evaluated: {len(fold_results)}")
    print(f"  Mean accuracy:     {np.mean(accs)*100:.2f}% "
          f"± {np.std(accs, ddof=1)*100:.2f}%")
    print(f"  Mean F1-macro:     {np.mean(f1s)*100:.2f}% "
          f"± {np.std(f1s, ddof=1)*100:.2f}%")
    print(f"  SRR:               {storage_stats['srr']:.4f}")
    print(f"  Total time:        {total_time/60:.1f} min")
    for r in fold_results:
        print(f"    {r['target_dataset']:18s}  "
              f"acc={r['accuracy']*100:.2f}%  "
              f"f1={r['f1_macro']*100:.2f}%")
    print(f"{'='*70}\n")

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Run LODO experiment for one (model, SO) pair"
    )
    parser.add_argument("--model", type=str, required=True,
                        choices=["gcn", "gat", "graphsage", "gin"],
                        help="GNN model type")
    parser.add_argument("--so", type=str, required=True,
                        choices=["baseline", "nc", "gs", "red", "aw"],
                        help="Storage optimization technique")
    parser.add_argument("--target", type=str, default=None,
                        choices=DAGHAR_DATASETS,
                        help="Single LODO target (default: all 6)")
    parser.add_argument("--features", type=str, default="time",
                        choices=["time", "freq", "hybrid"],
                        help="Feature type: time-domain, frequency-domain, or hybrid (both)")
    args = parser.parse_args()

    targets = [args.target] if args.target else None
    run_lodo(model_type=args.model, so_type=args.so, targets=targets,
             feature_type=args.features)


if __name__ == "__main__":
    main()
