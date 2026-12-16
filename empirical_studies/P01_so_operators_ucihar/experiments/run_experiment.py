import os
import sys
import time

# -------------------------------------------------
# Ensure project root is in Python path
# -------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

from utils.config import get_config
from utils.seed import set_seed
from utils.storage_metrics import compute_storage_metrics
from utils.results_logger import (
    save_experiment_results,
    save_training_curves,
    append_to_summary
)

from data.ucihar_loader import get_dataloaders
from training.trainer import Trainer
from training.evaluator import evaluate
from models.gcn import GCNModel
from models.gat import GATModel


def run_experiment(model_type="gcn", graph_type="baseline"):
    """
    Run a single experiment with specified model and graph type.

    PHASE 1 UPDATES:
    - GAT uses gat_learning_rate (0.001) instead of the shared learning_rate (0.01)
    - Cosine annealing eta_min lowered to gat_eta_min (1e-5) to match longer schedule
    - epochs increased to 50 (config); patience increased to 15 (config)
    - GCN behaviour is unchanged

    Args:
        model_type: "gcn" or "gat"
        graph_type: "baseline", "red", "nc", "gs", "aw"
    """
    # Load config
    config = get_config()
    config["graph_type"] = graph_type

    # Set random seed for reproducibility
    set_seed(config["seed"])

    # Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # ── Per-model LR selection ────────────────────────────────────────────────
    # GCN:  uses shared learning_rate (0.01)
    # GAT:  uses gat_learning_rate  (0.001) — Phase 1 fix
    if model_type == "gat":
        effective_lr = config.get("gat_learning_rate", 0.001)
    else:
        effective_lr = config["learning_rate"]

    experiment_name = f"{model_type.upper()}-{graph_type.upper()}"

    print("=" * 70)
    print(f"EXPERIMENT: {experiment_name}")
    print("=" * 70)
    print(f"Device:           {device}")
    print(f"Seed:             {config['seed']}")
    print(f"Epochs:           {config['epochs']}")
    print(f"Learning rate:    {effective_lr}  ", end="")
    print(f"({'GAT-specific' if model_type == 'gat' else 'shared'})")
    print(f"Batch size:       {config['batch_size']}")
    print(f"Patience:         {config['patience']}")
    print(f"Validation split: {config['val_split']*100:.0f}%")
    print()

    # Start timer
    experiment_start_time = time.time()

    # Get data loaders
    train_loader, val_loader, test_loader = get_dataloaders(
        data_path=config["data_path"],
        batch_size=config["batch_size"],
        val_split=config["val_split"],
        graph_type=graph_type,
        config=config
    )

    # Get sample batch to determine dimensions
    sample_batch = next(iter(train_loader))
    input_dim = sample_batch.x.shape[1]
    num_classes = int(sample_batch.y.max()) + 1

    print(f"Input dimension: {input_dim}")
    print(f"Number of classes: {num_classes}")
    print()

    # -------------------------
    # Compute Storage Statistics
    # -------------------------
    print("Computing storage statistics...")
    print("-" * 70)

    hidden_channels = config.get("hidden_channels", 128)
    if model_type == "gcn":
        temp_model = GCNModel(input_dim, hidden_channels, num_classes)
    else:
        temp_model = GATModel(input_dim, hidden_channels, num_classes)

    current_storage = compute_storage_metrics(
        temp_model, train_loader, sample_batch, device, baseline_storage=None
    )

    print("Graph Structure (Theory):")
    print(f"  Total edges (GSP):          {current_storage['gsp']:,}")
    print(f"  Total nodes:                {current_storage['total_nodes']:,}")
    print(f"  Avg edges/graph:            {current_storage['avg_edges_per_graph']:.1f}")
    print(f"  Avg nodes/graph:            {current_storage['avg_nodes_per_graph']:.1f}")
    print()
    print("Physical Storage (Practical):")
    print(f"  Model file size:            {current_storage['model_size_mb']:.2f} MB")
    print(f"  Graph data size:            {current_storage['data_size_mb']:.2f} MB")
    print(f"  Total deployment size:      {current_storage['total_deployment_mb']:.2f} MB")
    print()
    print("Runtime Memory (Estimated):")
    print(f"  Inference memory:           {current_storage['inference_memory_mb']:.2f} MB")

    # Baseline storage comparison (SO techniques only)
    baseline_storage = None
    if graph_type != "baseline":
        print()
        print("Loading baseline graphs for comparison...")
        baseline_train_loader, _, _ = get_dataloaders(
            data_path=config["data_path"],
            batch_size=config["batch_size"],
            val_split=config["val_split"],
            graph_type="baseline",
            config=config
        )

        baseline_sample = next(iter(baseline_train_loader))
        baseline_storage = compute_storage_metrics(
            temp_model, baseline_train_loader, baseline_sample, device, baseline_storage=None
        )

        print()
        print("Baseline Storage:")
        print(f"  Total edges (GSP):          {baseline_storage['gsp']:,}")
        print(f"  Graph data size:            {baseline_storage['data_size_mb']:.2f} MB")

        edge_reduction = (1 - current_storage['gsp'] / baseline_storage['gsp']) * 100
        data_reduction = (1 - current_storage['data_size_mb'] / baseline_storage['data_size_mb']) * 100

        print()
        print("Storage Reduction:")
        print(f"  Edge reduction:             {edge_reduction:.2f}%")
        print(f"  Data reduction (MB):        {data_reduction:.2f}%")

    print("-" * 70)
    print()

    # Create model for training
    print(f"Creating {model_type.upper()} model...")
    if model_type == "gcn":
        model = GCNModel(input_dim, hidden_channels, num_classes)
    elif model_type == "gat":
        model = GATModel(input_dim, hidden_channels, num_classes)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters:     {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print()

    # ── Optimizer ────────────────────────────────────────────────────────────
    optimizer = optim.Adam(
        model.parameters(),
        lr=effective_lr,
        weight_decay=config["weight_decay"]
    )

    # ── LR Scheduler (GAT only) ───────────────────────────────────────────────
    # Cosine annealing over the full epoch budget.
    # GCN trains well with a fixed LR, so no scheduler is applied.
    scheduler = None
    if model_type == "gat":
        scheduler = lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config["epochs"],
            eta_min=config.get("gat_eta_min", 1e-5),
        )
        print(f"Scheduler:  CosineAnnealingLR  "
              f"T_max={config['epochs']}  "
              f"eta_min={config.get('gat_eta_min', 1e-5)}")
        print()

    # ── Gradient clipping (GAT only) ─────────────────────────────────────────
    max_grad_norm = 1.0 if model_type == "gat" else None

    # ── Trainer ──────────────────────────────────────────────────────────────
    trainer = Trainer(
        model, optimizer, device,
        max_grad_norm=max_grad_norm,
        scheduler=scheduler,
        patience=config.get("patience", 15)
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    print("Starting training...")
    print("-" * 70)

    all_epochs = []
    all_train_losses = []
    all_train_accs = []
    all_val_accs = []

    training_start_time = time.time()

    for epoch in range(1, config["epochs"] + 1):
        train_stats = trainer.train_epoch(train_loader)
        val_stats   = trainer.validate(val_loader)
        is_best     = trainer.update_checkpoint(val_stats['accuracy'], epoch)

        all_epochs.append(epoch)
        all_train_losses.append(train_stats['loss'])
        all_train_accs.append(train_stats['accuracy'])
        all_val_accs.append(val_stats['accuracy'])

        if epoch % config["log_interval"] == 0 or epoch == config["epochs"]:
            # Show current LR when using scheduler
            current_lr = optimizer.param_groups[0]['lr']
            best_marker = " ← best" if is_best else ""
            print(f"Epoch {epoch:3d}/{config['epochs']}: "
                  f"Train Loss={train_stats['loss']:.4f}, "
                  f"Train Acc={train_stats['accuracy']*100:.1f}%, "
                  f"Val Acc={val_stats['accuracy']*100:.1f}%"
                  f"  LR={current_lr:.2e}"
                  f"{best_marker}")

        if trainer.stopped_early:
            print(f"\n⚑ Early stopping triggered at epoch {epoch} "
                  f"(no improvement for {config.get('patience', 15)} epochs)")
            break

    training_time = time.time() - training_start_time

    trainer.restore_best()
    print("-" * 70)
    print(f"Training complete! Time: {training_time:.1f}s ({training_time/60:.1f}min)")
    print(f"Best model: epoch {trainer.best_epoch} "
          f"(val acc {trainer.best_val_acc*100:.1f}%)")

    # ── Evaluation ────────────────────────────────────────────────────────────
    print("Evaluating on test set...")

    metrics = evaluate(
        model,
        test_loader,
        device,
        baseline_storage=baseline_storage,
        optimized_storage=current_storage if graph_type != "baseline" else None
    )

    print("=" * 70)
    print("RESULTS")
    print("=" * 70)

    print()
    print("Performance Metrics:")
    print("-" * 70)
    print(f"  Accuracy:                   {metrics['accuracy']*100:.2f}%")
    print(f"  F1-Macro:                   {metrics['f1_macro']*100:.2f}%")

    print()
    print("Per-Class Accuracy:")
    print("-" * 70)
    activity_names = ["Walking", "Walking Upstairs", "Walking Downstairs",
                      "Sitting", "Standing", "Laying"]
    for name, acc in zip(activity_names, metrics['per_class_accuracy']):
        print(f"  {name:20s}: {acc*100:.2f}%")

    if graph_type != "baseline" and baseline_storage:
        print()
        print("Storage Metrics:")
        print("-" * 70)
        print(f"  GSP (edges):                {metrics['gsp']:,}")
        print(f"  SRR:                        {metrics['srr']:.4f}")
        print(f"  TSC:                        {metrics['tsc']:.4f}")

    print()
    print("Storage Statistics:")
    print("-" * 70)
    print(f"  Total edges (GSP):          {current_storage['gsp']:,}")
    print(f"  Total nodes:                {current_storage['total_nodes']:,}")
    print(f"  Model size:                 {current_storage['model_size_mb']:.2f} MB")
    print(f"  Data size:                  {current_storage['data_size_mb']:.2f} MB")
    print(f"  Total deployment:           {current_storage['total_deployment_mb']:.2f} MB")

    if baseline_storage:
        edge_reduction = (1 - current_storage['gsp'] / baseline_storage['gsp']) * 100
        data_reduction = (1 - current_storage['data_size_mb'] / baseline_storage['data_size_mb']) * 100
        print(f"  Edge reduction:             {edge_reduction:.2f}%")
        print(f"  Data reduction:             {data_reduction:.2f}%")

    print("=" * 70)
    print()

    total_experiment_time = time.time() - experiment_start_time
    print(f"Total experiment time: {total_experiment_time:.1f}s ({total_experiment_time/60:.1f}min)")
    print()

    # ── Save results ──────────────────────────────────────────────────────────
    print("Saving results...")

    final_results = {
        "test_accuracy":       float(metrics['accuracy']),
        "test_f1_macro":       float(metrics['f1_macro']),
        "gsp":                 int(current_storage['gsp']),
        "total_nodes":         int(current_storage['total_nodes']),
        "model_size_mb":       float(current_storage['model_size_mb']),
        "data_size_mb":        float(current_storage['data_size_mb']),
        "total_deployment_mb": float(current_storage['total_deployment_mb']),
        "inference_memory_mb": float(current_storage['inference_memory_mb']),
    }

    if graph_type != "baseline" and baseline_storage:
        final_results["srr"]              = float(metrics['srr'])
        final_results["tsc"]              = float(metrics['tsc'])
        final_results["edge_reduction_pct"] = float(
            (1 - current_storage['gsp'] / baseline_storage['gsp']) * 100)
        final_results["data_reduction_pct"] = float(
            (1 - current_storage['data_size_mb'] / baseline_storage['data_size_mb']) * 100)
    else:
        final_results["srr"]               = 0.0
        final_results["tsc"]               = 0.0
        final_results["edge_reduction_pct"] = 0.0
        final_results["data_reduction_pct"] = 0.0

    save_experiment_results(
        experiment_name=experiment_name,
        model_type=model_type,
        graph_type=graph_type,
        config=config,
        final_results=final_results,
        per_class_accuracy=metrics['per_class_accuracy'],
        confusion_matrix=metrics['confusion_matrix'],
        training_time_seconds=training_time
    )

    save_training_curves(
        experiment_name=experiment_name,
        epochs=all_epochs,
        train_losses=all_train_losses,
        train_accuracies=all_train_accs,
        val_accuracies=all_val_accs
    )

    append_to_summary(experiment_name, final_results)

    print()

    return metrics


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Run GNN-HAR Storage Optimization Experiment"
    )
    parser.add_argument(
        "graph_type",
        type=str,
        nargs="?",
        default="baseline",
        choices=["baseline", "red", "nc", "gs", "aw"],
        help="Graph optimization type"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gcn",
        choices=["gcn", "gat"],
        help="Model type"
    )

    args = parser.parse_args()

    metrics = run_experiment(
        model_type=args.model,
        graph_type=args.graph_type
    )

    return metrics


if __name__ == "__main__":
    main()
