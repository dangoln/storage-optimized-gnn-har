"""
LODO Experiment Runner — Sensor-Graph Project
==============================================
Runs (model, topology) experiments across LODO targets.

Usage:
    # Smoke test: one fold
    python experiments/run_lodo.py --model sensor_graph --target WISDM

    # CNN-only ablation baseline
    python experiments/run_lodo.py --model cnn_only --target WISDM

    # Full 6-target run
    python experiments/run_lodo.py --model sensor_graph

    # With different topology
    python experiments/run_lodo.py --model sensor_graph --topology physical

    # With different GNN type
    python experiments/run_lodo.py --model sensor_graph --gnn sage
"""

import os
import sys
import time
import argparse
import tempfile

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
    save_lodo_fold_result, save_training_curves,
    save_lodo_summary, append_to_master,
)
from utils.checkpoints import save_checkpoint
from data.daghar_loader import DAGHAR_DATASETS, build_lodo_sensor_graphs
from training.trainer import Trainer
from training.evaluator import evaluate
from models.sensor_graph import SensorGraphModel, CNNOnlyBaseline


# ─────────────────────────────────────────────────────────────────────────────
# Storage helpers
# ─────────────────────────────────────────────────────────────────────────────

def compute_graph_storage(graphs):
    total_edges = 0
    total_nodes = 0
    node_feat_bytes = 0
    edge_index_bytes = 0

    for g in graphs:
        total_edges += g.edge_index.shape[1]
        total_nodes += g.x.shape[0]
        node_feat_bytes += g.x.numel() * 4
        edge_index_bytes += g.edge_index.numel() * 8

    num_graphs = len(graphs)
    data_size_mb = (node_feat_bytes + edge_index_bytes) / (1024 * 1024)

    return {
        "gsp": total_edges,
        "total_nodes": total_nodes,
        "num_graphs": num_graphs,
        "avg_edges_per_graph": total_edges / num_graphs if num_graphs else 0,
        "avg_nodes_per_graph": total_nodes / num_graphs if num_graphs else 0,
        "data_size_mb": data_size_mb,
    }


def get_model_size_mb(model):
    tmp = tempfile.NamedTemporaryFile(suffix=".pth", delete=False)
    tmp.close()
    try:
        torch.save(model.state_dict(), tmp.name)
        size_mb = os.path.getsize(tmp.name) / (1024 * 1024)
    finally:
        os.unlink(tmp.name)
    return size_mb


# ─────────────────────────────────────────────────────────────────────────────
# Model factory
# ─────────────────────────────────────────────────────────────────────────────

def make_model(model_type, config):
    if model_type == "sensor_graph":
        return SensorGraphModel(config)
    elif model_type == "cnn_only":
        return CNNOnlyBaseline(config)
    else:
        raise ValueError(f"Unknown model: {model_type}")


# ─────────────────────────────────────────────────────────────────────────────
# Single LODO fold
# ─────────────────────────────────────────────────────────────────────────────

def run_one_fold(model_type, target_dataset, config):
    """Train and evaluate one LODO fold."""
    device = torch.device(config["device"])
    batch_size = config["batch_size"]
    epochs = config["epochs"]
    patience = config["patience"]
    results_root = config["results_root"]
    fmap = config["dataset_folder_names"]

    experiment_name = f"{model_type}_{config['edge_topology']}_{config['gnn_type']}"

    print(f"\n{'='*70}")
    print(f"  LODO FOLD: {experiment_name.upper()} → target={target_dataset}")
    print(f"{'='*70}")

    fold_start = time.time()

    # ── 1. Build sensor graphs ──────────────────────────────────────────
    print(f"\n  Step 1/3 — Building sensor graphs...")

    lodo_data = build_lodo_sensor_graphs(
        config["data_root"], target_dataset,
        config=config, folder_map=fmap,
    )

    train_graphs = lodo_data["train_graphs"]
    val_graphs   = lodo_data["val_graphs"]
    test_graphs  = lodo_data["test_graphs"]

    # ── 2. Storage metrics ──────────────────────────────────────────────
    print(f"\n  Step 2/3 — Storage metrics...")
    storage = compute_graph_storage(train_graphs)
    print(f"    Graphs: {storage['num_graphs']}  "
          f"Nodes/graph: {storage['avg_nodes_per_graph']:.0f}  "
          f"Edges/graph: {storage['avg_edges_per_graph']:.0f}")
    print(f"    Data size: {storage['data_size_mb']:.2f} MB")

    # ── 3. Train ────────────────────────────────────────────────────────
    print(f"\n  Step 3/3 — Training {model_type.upper()}...")

    set_seed(config["seed"])
    model = make_model(model_type, config).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    Model params: {num_params:,}")

    optimizer = optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    scheduler = lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5,
    )

    trainer = Trainer(model, optimizer, device,
                      max_grad_norm=1.0, scheduler=scheduler,
                      patience=patience)

    train_loader = DataLoader(train_graphs, batch_size=batch_size,
                              shuffle=True, drop_last=False)
    val_loader   = DataLoader(val_graphs, batch_size=batch_size,
                              shuffle=False, drop_last=False)
    test_loader  = DataLoader(test_graphs, batch_size=batch_size,
                              shuffle=False, drop_last=False)

    train_losses, train_accs = [], []
    val_losses, val_accs = [], []

    print(f"    LR={config['learning_rate']}  epochs={epochs}  patience={patience}")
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

    # ── Save ────────────────────────────────────────────────────────────
    storage_stats = {
        "gsp": int(storage["gsp"]),
        "avg_edges_per_graph": float(storage["avg_edges_per_graph"]),
        "avg_nodes_per_graph": float(storage["avg_nodes_per_graph"]),
        "model_size_mb": float(get_model_size_mb(model)),
        "data_size_mb": float(storage["data_size_mb"]),
        "total_deployment_mb": float(get_model_size_mb(model) + storage["data_size_mb"]),
        "srr": 0.0,
        "edge_reduction_pct": 0.0,
    }

    metrics["gsp"] = storage_stats["gsp"]
    metrics["srr"] = 0.0
    metrics["tsc"] = 0.0
    metrics["num_params"] = num_params

    save_lodo_fold_result(
        results_root, experiment_name, target_dataset,
        metrics, storage_stats, train_time,
    )
    save_training_curves(
        results_root, experiment_name, target_dataset,
        train_losses, train_accs, val_losses, val_accs,
    )
    save_checkpoint(
        results_root, experiment_name, target_dataset,
        model, model_type, config,
        "baseline", trainer.best_epoch, trainer.best_val_acc,
        test_metrics={"accuracy": metrics["accuracy"],
                      "f1_macro": metrics["f1_macro"]},
        sources=[d for d in DAGHAR_DATASETS if d != target_dataset],
    )

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Full LODO run
# ─────────────────────────────────────────────────────────────────────────────

def run_lodo(model_type, targets=None, config_overrides=None):
    config = get_config()
    if config_overrides:
        config.update(config_overrides)

    ensure_results_dirs(config["results_root"])

    experiment_name = f"{model_type}_{config['edge_topology']}_{config['gnn_type']}"
    targets = targets or list(DAGHAR_DATASETS)

    print("\n" + "=" * 70)
    print(f"  LODO EXPERIMENT: {experiment_name.upper()}")
    print(f"  Targets: {targets}")
    print("=" * 70)
    print_config_summary(config)

    total_start = time.time()
    fold_results = []

    for target in targets:
        result = run_one_fold(model_type, target, config)
        if result is not None:
            fold_results.append(result)

    total_time = time.time() - total_start

    if not fold_results:
        print("  No folds completed.")
        return None

    storage_stats = {"srr": 0.0, "gsp": fold_results[0].get("gsp", 0)}

    summary = save_lodo_summary(
        config["results_root"], experiment_name,
        fold_results, storage_stats, total_time,
    )
    append_to_master(config["results_root"], experiment_name, summary)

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
        description="Sensor-Graph LODO experiment runner"
    )
    parser.add_argument("--model", type=str, default="sensor_graph",
                        choices=["sensor_graph", "cnn_only"],
                        help="Model type")
    parser.add_argument("--target", type=str, default=None,
                        choices=DAGHAR_DATASETS,
                        help="Single LODO target (default: all 6)")
    parser.add_argument("--topology", type=str, default="full",
                        choices=["full", "physical", "minimal"],
                        help="Edge topology")
    parser.add_argument("--gnn", type=str, default="sage",
                        choices=["gcn", "sage", "gatv2", "gin"],
                        help="GNN operator type")
    parser.add_argument("--sharing", type=str, default="per_modality",
                        choices=["shared", "per_modality", "independent"],
                        help="CNN weight sharing mode")
    parser.add_argument("--lr", type=float, default=None,
                        help="Override learning rate")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Override batch size")
    args = parser.parse_args()

    overrides = {
        "edge_topology": args.topology,
        "gnn_type": args.gnn,
        "cnn_weight_sharing": args.sharing,
    }
    if args.lr:
        overrides["learning_rate"] = args.lr
    if args.batch_size:
        overrides["batch_size"] = args.batch_size

    targets = [args.target] if args.target else None
    run_lodo(model_type=args.model, targets=targets,
             config_overrides=overrides)


if __name__ == "__main__":
    main()
