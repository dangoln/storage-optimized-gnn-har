"""
Storage optimization metrics.
GSP: Graph Storage Percentage (how much of the original graph is retained)
SRR: Storage Reduction Ratio
TSC: Total Storage Cost estimate
"""
import torch
import numpy as np
from typing import Dict, Tuple


def compute_gsp(original_edges: int, reduced_edges: int,
                original_nodes: int = 6, reduced_nodes: int = 6) -> float:
    """
    Graph Storage Percentage: percentage of original graph retained.
    GSP = (reduced_edges + reduced_nodes) / (original_edges + original_nodes) * 100
    """
    original_total = original_edges + original_nodes
    reduced_total = reduced_edges + reduced_nodes
    if original_total == 0:
        return 100.0
    return (reduced_total / original_total) * 100.0


def compute_srr(original_size_mb: float, reduced_size_mb: float) -> float:
    """
    Storage Reduction Ratio: how much storage was saved.
    SRR = 1 - (reduced / original)
    """
    if original_size_mb == 0:
        return 0.0
    return 1.0 - (reduced_size_mb / original_size_mb)


def compute_tsc(model_size_mb: float, graph_size_mb: float,
                num_samples: int = 1) -> float:
    """
    Total Storage Cost: model parameters + graph storage for deployment.
    TSC = model_size + graph_size * num_samples
    """
    return model_size_mb + graph_size_mb * num_samples


def estimate_graph_size(num_nodes: int, num_edges: int,
                        feature_dim: int, edge_has_weight: bool = True) -> float:
    """
    Estimate graph storage in MB.
    Assumes float32 for features, int64 for edge indices, float32 for weights.
    """
    # Node features: num_nodes * feature_dim * 4 bytes
    node_bytes = num_nodes * feature_dim * 4

    # Edge index: 2 * num_edges * 8 bytes (int64)
    edge_idx_bytes = 2 * num_edges * 8

    # Edge weights: num_edges * 4 bytes
    weight_bytes = num_edges * 4 if edge_has_weight else 0

    total_bytes = node_bytes + edge_idx_bytes + weight_bytes
    return total_bytes / (1024 * 1024)


def compute_so_metrics(baseline_results: Dict, so_results: Dict,
                       so_technique: str) -> Dict:
    """
    Compute comprehensive SO metrics comparing baseline vs optimized.

    Returns:
        metrics: dict with GSP, SRR, TSC, accuracy delta, etc.
    """
    # Default graph sizes for 6-node sensor graph
    original_nodes = 6
    original_edges = 18  # physics-based fully connected

    if so_technique == 'RED':
        reduced_nodes = 6
        reduced_edges = int(original_edges * 0.7)  # 30% dropped
    elif so_technique == 'GS':
        reduced_nodes = 6
        reduced_edges = int(original_edges * 0.7)  # 30% sparsified
    elif so_technique == 'NC':
        reduced_nodes = 3  # merged to 3 super-nodes
        reduced_edges = 6  # fully connected 3-node graph
    elif so_technique == 'AW':
        reduced_nodes = 4  # ~30% nodes removed (keep at least 2)
        reduced_edges = 8  # approximate
    else:
        reduced_nodes = original_nodes
        reduced_edges = original_edges

    gsp = compute_gsp(original_edges, reduced_edges, original_nodes, reduced_nodes)

    baseline_acc = baseline_results.get('accuracy_mean', 0)
    so_acc = so_results.get('accuracy_mean', 0)
    acc_delta = so_acc - baseline_acc

    baseline_f1 = baseline_results.get('f1_macro_mean', 0)
    so_f1 = so_results.get('f1_macro_mean', 0)
    f1_delta = so_f1 - baseline_f1

    edge_reduction_pct = (1 - reduced_edges / original_edges) * 100 if original_edges > 0 else 0

    return {
        'so_technique': so_technique,
        'gsp': gsp,
        'edge_reduction_pct': edge_reduction_pct,
        'node_reduction': f"{original_nodes} → {reduced_nodes}",
        'edge_reduction': f"{original_edges} → {reduced_edges}",
        'accuracy_baseline': baseline_acc,
        'accuracy_so': so_acc,
        'accuracy_delta': acc_delta,
        'f1_baseline': baseline_f1,
        'f1_so': so_f1,
        'f1_delta': f1_delta,
    }
