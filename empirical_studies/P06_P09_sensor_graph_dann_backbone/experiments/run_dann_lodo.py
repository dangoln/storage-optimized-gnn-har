"""
DANN LODO Experiment Runner — Phase 2
======================================
Runs domain-adversarial training on sensor-graph models.

Usage:
    # GATv2 with DANN
    python experiments/run_dann_lodo.py --model sensor_graph --gnn gatv2

    # CNNOnly with DANN
    python experiments/run_dann_lodo.py --model cnn_only

    # All 4 GNNs + CNNOnly
    bash run_phase2.sh

    # Single fold for debugging
    python experiments/run_dann_lodo.py --model sensor_graph --gnn sage --target WISDM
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
from training.dann_trainer import DANNTrainer
from training.evaluator import evaluate
from models.sensor_graph import SensorGraphModel, CNNOnlyBaseline
from models.da_sensor_graph import DomainAdversarialWrapper


def get_model_size_mb(model):
    tmp = tempfile.NamedTemporaryFile(suffix=".pth", delete=False)
    tmp.close()
    try:
        torch.save(model.state_dict(), tmp.name)
        size_mb = os.path.getsize(tmp.name) / (1024 * 1024)
    finally:
        os.unlink(tmp.name)
    return size_mb


def make_dann_model(model_type, config, num_domains):
    """Create backbone + DANN wrapper."""
    if model_type == "sensor_graph":
        backbone = SensorGraphModel(config)
    elif model_type == "cnn_only":
        backbone = CNNOnlyBaseline(config)
    else:
        raise ValueError(f"Unknown model: {model_type}")

    dann_model = DomainAdversarialWrapper(backbone, num_domains, config)
    return dann_model


def run_one_dann_fold(model_type, target_dataset, config, experiment_name_override=None):
    """Train and evaluate one LODO fold with DANN."""
    device = torch.device(config["device"])
    batch_size = config["batch_size"]
    epochs = config["epochs"]
    patience = config["patience"]
    results_root = config["results_root"]
    fmap = config["dataset_folder_names"]

    gnn_type = config.get("gnn_type", "sage")
    if experiment_name_override:
        experiment_name = experiment_name_override
    elif model_type == "cnn_only":
        experiment_name = f"dann_cnn_only"
    else:
        experiment_name = f"dann_{model_type}_{gnn_type}"

    print(f"\n{'='*70}")
    print(f"  DANN FOLD: {experiment_name.upper()} -> target={target_dataset}")
    print(f"{'='*70}")

    fold_start = time.time()

    # ── 1. Build sensor graphs ──────────────────────────────────────────
    print(f"\n  Step 1/3 -- Building sensor graphs...")

    lodo_data = build_lodo_sensor_graphs(
        config["data_root"], target_dataset,
        config=config, folder_map=fmap,
    )

    train_graphs = lodo_data["train_graphs"]
    val_graphs   = lodo_data["val_graphs"]
    test_graphs  = lodo_data["test_graphs"]
    num_domains  = lodo_data["num_domains"]

    print(f"    Domains: {num_domains} source datasets")
    print(f"    Domain map: {lodo_data['domain_map']}")

    # ── 2. Create DANN model ────────────────────────────────────────────
    print(f"\n  Step 2/3 -- Creating DANN model...")

    set_seed(config["seed"])
    model = make_dann_model(model_type, config, num_domains).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    Model: {experiment_name}")
    print(f"    Parameters: {num_params:,}")
    print(f"    Lambda schedule: {config.get('dann_schedule', 'ganin')}")
    print(f"    Lambda max: {config.get('dann_lambda_max', 1.0)}")

    # ── 3. Train with DANN ──────────────────────────────────────────────
    print(f"\n  Step 3/3 -- Training with DANN...")

    optimizer = optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    scheduler = lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5,
    )

    trainer = DANNTrainer(
        model, optimizer, device,
        lambda_max=config.get("dann_lambda_max", 1.0),
        schedule=config.get("dann_schedule", "ganin"),
        max_grad_norm=1.0,
        scheduler=scheduler,
        patience=patience,
    )
    trainer.total_epochs = epochs

    train_loader = DataLoader(train_graphs, batch_size=batch_size,
                              shuffle=True, drop_last=False)
    val_loader   = DataLoader(val_graphs, batch_size=batch_size,
                              shuffle=False, drop_last=False)
    test_loader  = DataLoader(test_graphs, batch_size=batch_size,
                              shuffle=False, drop_last=False)

    train_losses, train_accs = [], []
    val_losses, val_accs = [], []

    log_interval = config.get("log_interval", 5)
    print(f"    LR={config['learning_rate']}  epochs={epochs}  patience={patience}")
    print(f"    train={len(train_graphs)}  val={len(val_graphs)}  "
          f"test={len(test_graphs)}")
    print(f"    {'Ep':>4}  {'TrLoss':>8}  {'ActL':>7}  {'DomL':>7}  "
          f"{'TrAcc':>7}  {'ValAcc':>7}  {'Lam':>6}")

    for epoch in range(1, epochs + 1):
        tr = trainer.train_epoch(train_loader)
        vl = trainer.validate(val_loader)
        is_best = trainer.update_checkpoint(vl["accuracy"], epoch)

        train_losses.append(tr["loss"])
        train_accs.append(tr["accuracy"])
        val_losses.append(vl["loss"])
        val_accs.append(vl["accuracy"])

        if epoch % log_interval == 0 or epoch == epochs:
            bm = " *" if is_best else ""
            print(f"    {epoch:>4}  {tr['loss']:>8.4f}  "
                  f"{tr['activity_loss']:>7.4f}  "
                  f"{tr['domain_loss']:>7.4f}  "
                  f"{tr['accuracy']*100:>6.1f}%  "
                  f"{vl['accuracy']*100:>6.1f}%  "
                  f"{tr['lambda']:>6.3f}{bm}")

        if trainer.stopped_early:
            print(f"    >> Early stopping at epoch {epoch}")
            break

    trainer.restore_best()
    train_time = time.time() - fold_start

    print(f"    Best: epoch {trainer.best_epoch} "
          f"(val acc {trainer.best_val_acc*100:.2f}%)  "
          f"Time: {train_time:.0f}s")

    # ── Evaluate (activity head only) ───────────────────────────────────
    # Use model.predict() for evaluation (no domain head)
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            out = model.predict(batch)
            preds = out.argmax(dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(batch.y.cpu())

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    from sklearn.metrics import accuracy_score, f1_score
    accuracy = accuracy_score(all_labels.numpy(), all_preds.numpy())
    f1_macro = f1_score(all_labels.numpy(), all_preds.numpy(), average='macro')

    metrics = {
        "accuracy": float(accuracy),
        "f1_macro": float(f1_macro),
        "training_time_seconds": train_time,
        "target_dataset": target_dataset,
        "num_params": num_params,
        "gsp": len(train_graphs) * train_graphs[0].edge_index.shape[1],
        "srr": 0.0,
        "tsc": 0.0,
    }

    print(f"    Test acc: {accuracy*100:.2f}%  F1: {f1_macro*100:.2f}%")

    # ── Save ────────────────────────────────────────────────────────────
    storage_stats = {
        "gsp": metrics["gsp"],
        "avg_edges_per_graph": float(train_graphs[0].edge_index.shape[1]),
        "avg_nodes_per_graph": 6.0,
        "model_size_mb": float(get_model_size_mb(model)),
        "srr": 0.0,
        "edge_reduction_pct": 0.0,
    }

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
        "dann", trainer.best_epoch, trainer.best_val_acc,
        test_metrics={"accuracy": accuracy, "f1_macro": f1_macro},
        sources=[d for d in DAGHAR_DATASETS if d != target_dataset],
    )

    return metrics


def run_dann_lodo(model_type, targets=None, config_overrides=None,
                  experiment_name_override=None):
    config = get_config()
    config["dann_enabled"] = True
    if config_overrides:
        config.update(config_overrides)

    ensure_results_dirs(config["results_root"])

    gnn_type = config.get("gnn_type", "sage")
    if experiment_name_override:
        experiment_name = experiment_name_override
    elif model_type == "cnn_only":
        experiment_name = "dann_cnn_only"
    else:
        experiment_name = f"dann_{model_type}_{gnn_type}"

    targets = targets or list(DAGHAR_DATASETS)

    print("\n" + "=" * 70)
    print(f"  DANN LODO EXPERIMENT: {experiment_name.upper()}")
    print(f"  Targets: {targets}")
    print("=" * 70)
    print_config_summary(config)

    total_start = time.time()
    fold_results = []

    for target in targets:
        result = run_one_dann_fold(model_type, target, config,
                                   experiment_name_override=experiment_name)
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
    print(f"  DANN LODO COMPLETE -- {experiment_name.upper()}")
    print(f"{'='*70}")
    print(f"  Targets evaluated: {len(fold_results)}")
    print(f"  Mean accuracy:     {np.mean(accs)*100:.2f}% "
          f"+/- {np.std(accs, ddof=1)*100:.2f}%")
    print(f"  Mean F1-macro:     {np.mean(f1s)*100:.2f}% "
          f"+/- {np.std(f1s, ddof=1)*100:.2f}%")
    print(f"  Total time:        {total_time/60:.1f} min")
    for r in fold_results:
        print(f"    {r['target_dataset']:18s}  "
              f"acc={r['accuracy']*100:.2f}%  "
              f"f1={r['f1_macro']*100:.2f}%")
    print(f"{'='*70}\n")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="DANN Sensor-Graph LODO experiment runner"
    )
    parser.add_argument("--model", type=str, default="sensor_graph",
                        choices=["sensor_graph", "cnn_only"],
                        help="Backbone model type")
    parser.add_argument("--target", type=str, default=None,
                        choices=DAGHAR_DATASETS,
                        help="Single LODO target (default: all 6)")
    parser.add_argument("--gnn", type=str, default="sage",
                        choices=["gcn", "sage", "gatv2", "gin"],
                        help="GNN operator (for sensor_graph model)")
    parser.add_argument("--lambda_max", type=float, default=1.0,
                        help="Maximum DANN lambda")
    parser.add_argument("--schedule", type=str, default="ganin",
                        choices=["ganin", "linear"],
                        help="Lambda schedule type")
    parser.add_argument("--lr", type=float, default=None,
                        help="Override learning rate")
    args = parser.parse_args()

    overrides = {
        "gnn_type": args.gnn,
        "dann_lambda_max": args.lambda_max,
        "dann_schedule": args.schedule,
    }
    if args.lr:
        overrides["learning_rate"] = args.lr

    targets = [args.target] if args.target else None
    run_dann_lodo(model_type=args.model, targets=targets,
                  config_overrides=overrides)


if __name__ == "__main__":
    main()
