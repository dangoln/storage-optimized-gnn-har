"""
Cross-Validation Driver
========================
Runs 5-fold stratified CV for a single (model, graph_type) experiment
on the DAGHAR-standardized view of UCI-HAR.

Design:
- StratifiedKFold(n_splits=5, shuffle=True, random_state=42) on the
  DAGHAR-UCIHAR CV pool (~2760 samples = train.csv + validation.csv,
  merged inside the loader).
- The DAGHAR-UCIHAR fixed test set (~690 samples from test.csv) is kept
  as the final holdout and is NOT part of any CV fold.
- Merging train + validation mirrors the original project's protocol:
  in the original UCI-HAR run there was no separate validation file, so
  the entire predefined train split (7352 samples) was the CV pool. The
  analogous "everything except test" pool here is train + validation.
- All 5 DAGHAR-UCIHAR activity classes are guaranteed in every fold
  (stratification). DAGHAR drops "Laying" from the original UCI-HAR set,
  leaving: sit, stand, walk, upstairs, downstairs.
- Storage metrics (GSP, SRR, TSC) are computed from the FULL graph lists
  (not a small sample) to give accurate edge counts and MB figures.

Usage (from project root):
    python experiments/run_cv.py baseline --model gcn
    python experiments/run_cv.py red      --model gcn
    python experiments/run_cv.py nc       --model gat
    ... etc
"""

import os
import sys
import time
import argparse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from sklearn.model_selection import StratifiedKFold
from torch_geometric.loader import DataLoader

from utils.config import get_config
from utils.seed import set_seed
from utils.results_logger import (
    save_cv_fold_result,
    save_cv_summary,
    append_cv_to_master,
)

from data.daghar_loader import build_all_graphs, apply_graph_optimization
from training.trainer import Trainer
from training.evaluator import evaluate
from models.gcn import GCNModel
from models.gat import GATModel


# ── Storage helpers ───────────────────────────────────────────────────────────

def compute_graph_storage(graphs):
    """
    Compute storage metrics directly from a list of PyG graphs.
    Counts edges and node features across the FULL list — no sampling.
    """
    total_edges      = 0
    total_nodes      = 0
    node_feat_bytes  = 0
    edge_index_bytes = 0
    num_graphs       = len(graphs)

    for g in graphs:
        total_edges      += g.edge_index.shape[1]
        total_nodes      += g.x.shape[0]
        node_feat_bytes  += g.x.numel() * 4           # float32
        edge_index_bytes += g.edge_index.numel() * 8  # int64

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
    """Save model to a temp file and measure file size in MB."""
    import tempfile
    tmp = tempfile.NamedTemporaryFile(suffix=".pth", delete=False)
    tmp.close()
    try:
        torch.save(model.state_dict(), tmp.name)
        size_mb = os.path.getsize(tmp.name) / (1024 * 1024)
    finally:
        os.unlink(tmp.name)
    return size_mb


def build_storage_stats(model, train_graphs_opt, train_graphs_base, graph_type):
    """
    Compute complete storage statistics for the CV summary.
    Uses the FULL training graph lists for accurate GSP, data_size_mb,
    SRR, and reduction percentages.
    """
    opt_stats  = compute_graph_storage(train_graphs_opt)
    base_stats = compute_graph_storage(train_graphs_base)

    model_size_mb = get_model_size_mb(model)
    deploy_mb     = model_size_mb + opt_stats["data_size_mb"]

    if graph_type == "baseline":
        srr          = 0.0
        edge_red_pct = 0.0
        data_red_pct = 0.0
    else:
        baseline_gsp     = base_stats["gsp"]
        baseline_data_mb = base_stats["data_size_mb"]
        srr          = (1.0 - opt_stats["gsp"] / baseline_gsp
                        if baseline_gsp > 0 else 0.0)
        edge_red_pct = srr * 100
        data_red_pct = (
            (1.0 - opt_stats["data_size_mb"] / baseline_data_mb) * 100
            if baseline_data_mb > 0 else 0.0
        )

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
        "data_reduction_pct":  float(data_red_pct),
        "tsc":                 0.0,   # filled after CV loop
    }


# ── Model / optimiser helpers ─────────────────────────────────────────────────

def _make_model(model_type, input_dim, hidden_channels, num_classes):
    if model_type == "gcn":
        return GCNModel(input_dim, hidden_channels, num_classes)
    elif model_type == "gat":
        return GATModel(input_dim, hidden_channels, num_classes)
    raise ValueError(f"Unknown model_type: {model_type}")


def _make_optimizer_and_scheduler(model, model_type, config, epochs):
    lr = (config.get("gat_learning_rate", 0.001)
          if model_type == "gat" else config["learning_rate"])

    optimizer = optim.Adam(
        model.parameters(), lr=lr, weight_decay=config["weight_decay"]
    )
    scheduler = None
    if model_type == "gat":
        scheduler = lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=config.get("gat_eta_min", 1e-5),
        )
    return optimizer, scheduler


# ── Single-fold training ──────────────────────────────────────────────────────

def _train_one_fold(model_type, config, device,
                    train_graphs, val_graphs, test_graphs,
                    fold_idx, experiment_name):
    hidden_channels = config.get("hidden_channels", 128)
    batch_size      = config["batch_size"]
    epochs          = config["epochs"]
    patience        = config.get("patience", 15)

    input_dim   = train_graphs[0].x.shape[1]
    num_classes = int(max(g.y.item() for g in train_graphs)) + 1

    train_loader = DataLoader(train_graphs, batch_size=batch_size,
                              shuffle=True,  drop_last=False)
    val_loader   = DataLoader(val_graphs,   batch_size=batch_size,
                              shuffle=False, drop_last=False)
    test_loader  = DataLoader(test_graphs,  batch_size=batch_size,
                              shuffle=False, drop_last=False)

    model = _make_model(model_type, input_dim, hidden_channels, num_classes)
    model = model.to(device)

    optimizer, scheduler = _make_optimizer_and_scheduler(
        model, model_type, config, epochs
    )
    max_grad_norm = 1.0 if model_type == "gat" else None

    trainer = Trainer(model, optimizer, device,
                      max_grad_norm=max_grad_norm,
                      scheduler=scheduler,
                      patience=patience)

    fold_start = time.time()
    print(f"\n  [ Fold {fold_idx + 1}/5 — {experiment_name} ]")
    print(f"  Train: {len(train_graphs)}  Val: {len(val_graphs)}  "
          f"Test: {len(test_graphs)}")
    print(f"  {'Ep':>4}  {'TrLoss':>8}  {'TrAcc':>7}  {'ValAcc':>7}  {'LR':>9}")

    for epoch in range(1, epochs + 1):
        train_stats = trainer.train_epoch(train_loader)
        val_stats   = trainer.validate(val_loader)
        is_best     = trainer.update_checkpoint(val_stats['accuracy'], epoch)

        if epoch % config["log_interval"] == 0 or epoch == epochs:
            cur_lr = optimizer.param_groups[0]['lr']
            bm     = " ✓" if is_best else ""
            print(f"  {epoch:>4}  {train_stats['loss']:>8.4f}  "
                  f"{train_stats['accuracy']*100:>6.1f}%  "
                  f"{val_stats['accuracy']*100:>6.1f}%  "
                  f"{cur_lr:>9.2e}{bm}")

        if trainer.stopped_early:
            print(f"  ⚑ Early stopping at epoch {epoch} "
                  f"(no improvement for {patience} epochs)")
            break

    fold_time = time.time() - fold_start
    trainer.restore_best()

    print(f"  Best: epoch {trainer.best_epoch} "
          f"(val acc {trainer.best_val_acc*100:.2f}%)  "
          f"Time: {fold_time:.0f}s")

    metrics = evaluate(model, test_loader, device)
    metrics["training_time_seconds"] = fold_time

    print(f"  Test acc: {metrics['accuracy']*100:.2f}%  "
          f"F1: {metrics['f1_macro']*100:.2f}%")
    return metrics


# ── Main CV runner ────────────────────────────────────────────────────────────

def run_cv(model_type="gcn", graph_type="baseline", n_splits=5):
    config = get_config()
    config["graph_type"] = graph_type
    set_seed(config["seed"])

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    experiment_name = f"{model_type.upper()}-{graph_type.upper()}"
    lr_display = (config.get("gat_learning_rate", 0.001)
                  if model_type == "gat" else config["learning_rate"])

    print("=" * 70)
    print(f"CV EXPERIMENT: {experiment_name}  ({n_splits}-fold stratified)")
    print("=" * 70)
    print(f"Device:        {device}")
    print(f"Seed:          {config['seed']}")
    print(f"Epochs/fold:   {config['epochs']}")
    print(f"LR:            {lr_display}  "
          f"({'GAT-specific' if model_type == 'gat' else 'shared'})")
    print(f"Patience:      {config.get('patience', 15)}")
    print(f"Batch size:    {config['batch_size']}")
    print()

    total_start = time.time()

    # Step 1 — Build baseline graphs
    print("Step 1/3 — Building baseline graphs...")
    train_graphs_base, test_graphs_base, y_train, y_test = build_all_graphs(
        config["data_path"], config
    )

    # Step 2 — Apply SO optimization
    if graph_type != "baseline":
        print(f"\nStep 2/3 — Applying {graph_type.upper()} optimization "
              f"to {len(train_graphs_base) + len(test_graphs_base)} graphs...")
        train_graphs_opt = apply_graph_optimization(
            train_graphs_base, graph_type, config)
        test_graphs_opt  = apply_graph_optimization(
            test_graphs_base,  graph_type, config)
    else:
        print("\nStep 2/3 — Baseline: no graph optimization to apply.")
        train_graphs_opt = train_graphs_base
        test_graphs_opt  = test_graphs_base

    # Step 3 — Storage metrics from FULL graph lists
    print("\nStep 3/3 — Computing storage metrics (full dataset)...")
    hidden_channels = config.get("hidden_channels", 128)
    input_dim       = train_graphs_opt[0].x.shape[1]
    num_classes     = int(y_train.max()) + 1
    temp_model      = _make_model(model_type, input_dim,
                                   hidden_channels, num_classes)

    storage_stats = build_storage_stats(
        temp_model, train_graphs_opt, train_graphs_base, graph_type
    )

    print(f"  GSP (full train): {storage_stats['gsp']:,} edges  "
          f"(avg {storage_stats['avg_edges_per_graph']:.1f}/graph)")
    print(f"  Data size:        {storage_stats['data_size_mb']:.2f} MB")
    print(f"  Model size:       {storage_stats['model_size_mb']:.2f} MB")
    print(f"  Deploy total:     {storage_stats['total_deployment_mb']:.2f} MB")
    print(f"  SRR:              {storage_stats['srr']:.4f}")
    print(f"  Edge reduction:   {storage_stats['edge_reduction_pct']:.2f}%")
    print(f"  Data reduction:   {storage_stats['data_reduction_pct']:.2f}%")

    # CV loop
    print(f"\n{'='*70}")
    print(f"Starting {n_splits}-fold CV")
    print(f"{'='*70}")

    skf     = StratifiedKFold(n_splits=n_splits, shuffle=True,
                               random_state=config["seed"])
    indices = np.arange(len(train_graphs_opt))
    fold_results = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(indices, y_train)):
        set_seed(config["seed"] + fold_idx)
        fold_train = [train_graphs_opt[i] for i in train_idx]
        fold_val   = [train_graphs_opt[i] for i in val_idx]

        fold_metrics = _train_one_fold(
            model_type=model_type, config=config, device=device,
            train_graphs=fold_train, val_graphs=fold_val,
            test_graphs=test_graphs_opt,
            fold_idx=fold_idx, experiment_name=experiment_name,
        )

        fold_metrics["gsp"]               = storage_stats["gsp"]
        fold_metrics["srr"]               = storage_stats["srr"]
        fold_metrics["tsc"]               = (fold_metrics["accuracy"]
                                              * storage_stats["srr"])
        fold_metrics["edge_reduction_pct"] = storage_stats["edge_reduction_pct"]
        fold_metrics["data_reduction_pct"] = storage_stats["data_reduction_pct"]

        fold_results.append(fold_metrics)
        save_cv_fold_result(
            experiment_name=experiment_name,
            fold_idx=fold_idx,
            fold_metrics=fold_metrics,
            training_time_seconds=fold_metrics["training_time_seconds"],
        )

    total_time = time.time() - total_start

    mean_acc = float(np.mean([r["accuracy"] for r in fold_results]))
    storage_stats["tsc"] = float(mean_acc * storage_stats["srr"])

    cv_summary = save_cv_summary(
        experiment_name=experiment_name,
        fold_results=fold_results,
        storage_stats=storage_stats,
        total_time_seconds=total_time,
    )
    append_cv_to_master(experiment_name, cv_summary)

    accs = np.array([r["accuracy"] for r in fold_results])
    f1s  = np.array([r["f1_macro"] for r in fold_results])

    print(f"\n{'='*70}")
    print(f"CV COMPLETE — {experiment_name}")
    print(f"{'='*70}")
    print(f"  Fold accuracies : "
          f"{', '.join(f'{a*100:.2f}%' for a in accs)}")
    print(f"  Mean accuracy   : {accs.mean()*100:.2f}% "
          f"± {accs.std(ddof=1)*100:.2f}%")
    print(f"  Mean F1-macro   : {f1s.mean()*100:.2f}% "
          f"± {f1s.std(ddof=1)*100:.2f}%")
    print(f"  95% CI acc      : "
          f"± {1.96*accs.std(ddof=1)/np.sqrt(len(accs))*100:.2f}%")
    print(f"  GSP             : {storage_stats['gsp']:,} edges")
    print(f"  SRR             : {storage_stats['srr']:.4f}")
    print(f"  TSC             : {storage_stats['tsc']:.4f}")
    print(f"  Edge reduction  : {storage_stats['edge_reduction_pct']:.2f}%")
    print(f"  Data reduction  : {storage_stats['data_reduction_pct']:.2f}%")
    print(f"  Total time      : {total_time/60:.1f} min")
    print(f"{'='*70}\n")

    return cv_summary


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Run 5-fold stratified CV for one GNN-HAR experiment"
    )
    parser.add_argument("graph_type", type=str, nargs="?", default="baseline",
                        choices=["baseline", "red", "nc", "gs", "aw"])
    parser.add_argument("--model", type=str, default="gcn",
                        choices=["gcn", "gat"])
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    run_cv(model_type=args.model, graph_type=args.graph_type,
           n_splits=args.folds)


if __name__ == "__main__":
    main()
