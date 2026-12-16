import torch
import numpy as np
from sklearn.metrics import confusion_matrix

from metrics.metrics_primary import (
    compute_performance_metrics,
    compute_storage_metrics,
    compute_tradeoff_metrics,
)

from metrics.metrics_secondary import compute_secondary_metrics


def evaluate(model, loader, device,
             baseline_storage=None,
             optimized_storage=None):
    """
    Evaluate model on test set and compute all metrics.
    
    UPDATED:
    - Now computes per-class accuracy
    - Generates confusion matrix
    - Returns comprehensive metrics
    
    Args:
        model: Trained GNN model
        loader: PyTorch Geometric DataLoader
        device: torch.device
        baseline_storage: Optional dict with baseline storage stats
        optimized_storage: Optional dict with optimized storage stats
        
    Returns:
        dict with all metrics (performance, storage, per-class, confusion)
    """
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            
            # Forward pass
            out = model(batch)

            preds = out.argmax(dim=1)

            y_true.extend(batch.y.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # -------------------------
    # Primary: performance
    # -------------------------
    perf = compute_performance_metrics(y_true, y_pred)

    results = {}
    results.update(perf)

    # -------------------------
    # Per-class accuracy
    # -------------------------
    num_classes = int(y_true.max()) + 1
    per_class_acc = []
    
    for class_idx in range(num_classes):
        mask = y_true == class_idx
        if mask.sum() > 0:
            class_acc = (y_pred[mask] == y_true[mask]).sum() / mask.sum()
            per_class_acc.append(float(class_acc))
        else:
            per_class_acc.append(0.0)
    
    results["per_class_accuracy"] = per_class_acc
    
    # -------------------------
    # Confusion matrix
    # -------------------------
    conf_matrix = confusion_matrix(y_true, y_pred)
    results["confusion_matrix"] = conf_matrix

    # -------------------------
    # Primary: storage + tradeoff
    # -------------------------
    if baseline_storage and optimized_storage:

        storage = compute_storage_metrics(
            optimized_storage,
            baseline_storage
        )

        tradeoff = compute_tradeoff_metrics(
            perf["accuracy"],
            storage["srr"]
        )

        results.update(storage)
        results.update(tradeoff)

    return results
