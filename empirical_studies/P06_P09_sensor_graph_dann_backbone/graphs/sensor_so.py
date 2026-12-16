"""
Storage Optimization for Sensor Graphs (Phase 3)
==================================================
SO techniques adapted for the 6-node sensor-channel graph structure.

Unlike the timestep-graph SO (arbitrary node/edge operations), sensor-graph
SO has clear physical interpretations:

  - Node Coarsening (NC) = dropping sensor channels
    "Can we do HAR without gyroscope?" / "Which sensors are essential?"
    This becomes a sensor importance ablation study.

  - Edge Dropping (RED/GS) = weakening cross-sensor connections
    "Are gyro-accel cross-connections necessary?"

  - Adaptive Windowing (AW) = reducing temporal resolution per node
    "Can we use 40 timesteps instead of 60?"
    Reduces node feature dimensionality.
"""

import copy
import torch
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Node Coarsening — Sensor Channel Ablation
# ─────────────────────────────────────────────────────────────────────────────

# Named sensor ablation configurations
# Each maps to: (nodes_to_keep, description)
NC_CONFIGS = {
    # Full (no ablation)
    "all_6":        ([0,1,2,3,4,5], "All 6 channels"),

    # Drop individual channels
    "no_ax":        ([1,2,3,4,5],   "Drop accel-x"),
    "no_ay":        ([0,2,3,4,5],   "Drop accel-y"),
    "no_az":        ([0,1,3,4,5],   "Drop accel-z"),
    "no_gx":        ([0,1,2,4,5],   "Drop gyro-x"),
    "no_gy":        ([0,1,2,3,5],   "Drop gyro-y"),
    "no_gz":        ([0,1,2,3,4],   "Drop gyro-z"),

    # Drop modality
    "accel_only":   ([0,1,2],       "Accelerometer only (drop all gyro)"),
    "gyro_only":    ([3,4,5],       "Gyroscope only (drop all accel)"),

    # Minimal configurations
    "ax_gx":        ([0,3],         "Accel-x + Gyro-x only"),
    "az_gz":        ([2,5],         "Accel-z + Gyro-z only (vertical axis)"),
    "accel_xz":     ([0,2],         "Accel x+z only (no gyro, no y-axis)"),
}


def apply_node_coarsening(graphs, nodes_to_keep, edge_list=None):
    """
    Remove specific sensor nodes from all graphs.

    Args:
        graphs:        list of PyG Data objects (6 nodes each)
        nodes_to_keep: list of node indices to retain (e.g., [0,1,2] for accel only)
        edge_list:     optional new edge list for the reduced node set

    Returns:
        list of new PyG Data objects with reduced nodes
    """
    nodes_to_keep = sorted(nodes_to_keep)
    num_kept = len(nodes_to_keep)

    # Build node index mapping: old_idx -> new_idx
    old_to_new = {old: new for new, old in enumerate(nodes_to_keep)}

    # Build new edges: keep only edges between retained nodes
    new_graphs = []
    for g in graphs:
        g_new = copy.deepcopy(g)

        # Filter node features
        g_new.x = g.x[nodes_to_keep]  # [num_kept, T]

        # Filter edges
        ei = g.edge_index
        # Keep edges where both src and dst are in nodes_to_keep
        keep_set = set(nodes_to_keep)
        mask = torch.tensor([
            ei[0, j].item() in keep_set and ei[1, j].item() in keep_set
            for j in range(ei.shape[1])
        ], dtype=torch.bool)

        if mask.any():
            kept_edges = ei[:, mask]
            # Remap indices
            new_src = torch.tensor([old_to_new[s.item()] for s in kept_edges[0]])
            new_dst = torch.tensor([old_to_new[d.item()] for d in kept_edges[1]])
            g_new.edge_index = torch.stack([new_src, new_dst])
        else:
            g_new.edge_index = torch.zeros(2, 0, dtype=torch.long)

        # Filter edge types if present
        if hasattr(g, 'edge_type') and g.edge_type is not None and mask.any():
            g_new.edge_type = g.edge_type[mask]

        new_graphs.append(g_new)

    return new_graphs


# ─────────────────────────────────────────────────────────────────────────────
# Edge Dropping — Random Edge Deletion (RED)
# ─────────────────────────────────────────────────────────────────────────────

def apply_random_edge_dropping(graphs, drop_ratio=0.3, seed=42):
    """
    Randomly drop a fraction of edges from each graph.

    Args:
        graphs:     list of PyG Data objects
        drop_ratio: fraction of edges to drop (0.0 = keep all, 1.0 = drop all)
        seed:       random seed for reproducibility

    Returns:
        list of new PyG Data objects with reduced edges
    """
    rng = np.random.RandomState(seed)
    new_graphs = []

    for g in graphs:
        g_new = copy.deepcopy(g)
        num_edges = g.edge_index.shape[1]
        num_keep = max(1, int(num_edges * (1 - drop_ratio)))

        keep_idx = rng.choice(num_edges, size=num_keep, replace=False)
        keep_idx.sort()

        g_new.edge_index = g.edge_index[:, keep_idx]
        if hasattr(g, 'edge_type') and g.edge_type is not None:
            g_new.edge_type = g.edge_type[keep_idx]

        new_graphs.append(g_new)

    return new_graphs


# ─────────────────────────────────────────────────────────────────────────────
# Graph Sparsification (GS) — Keep edges by type priority
# ─────────────────────────────────────────────────────────────────────────────

def apply_graph_sparsification(graphs, keep_ratio=0.7, priority="cross_first"):
    """
    Structured edge sparsification based on edge type priority.

    Instead of random dropping, preferentially keeps certain edge types:
      - "cross_first":  prioritize cross-modal edges (most informative for HAR)
      - "intra_first":  prioritize intra-modality edges
      - "uniform":      drop uniformly (same as RED but deterministic)

    Args:
        graphs:     list of PyG Data objects
        keep_ratio: fraction of edges to keep
        priority:   edge type priority strategy

    Returns:
        list of new PyG Data objects with reduced edges
    """
    # Priority order: lower = kept first
    if priority == "cross_first":
        type_priority = {2: 0, 0: 1, 1: 1}  # cross-modal first
    elif priority == "intra_first":
        type_priority = {0: 0, 1: 0, 2: 1}  # intra-modality first
    else:
        type_priority = {0: 0, 1: 0, 2: 0}  # uniform

    new_graphs = []
    for g in graphs:
        g_new = copy.deepcopy(g)
        num_edges = g.edge_index.shape[1]
        num_keep = max(1, int(num_edges * keep_ratio))

        if hasattr(g, 'edge_type') and g.edge_type is not None:
            # Sort edges by priority (keep high-priority edges)
            priorities = torch.tensor([type_priority[t.item()] for t in g.edge_type])
            _, sorted_idx = priorities.sort()
            keep_idx = sorted_idx[:num_keep].sort()[0]
        else:
            # No edge types: just keep first num_keep edges
            keep_idx = torch.arange(num_keep)

        g_new.edge_index = g.edge_index[:, keep_idx]
        if hasattr(g, 'edge_type') and g.edge_type is not None:
            g_new.edge_type = g.edge_type[keep_idx]

        new_graphs.append(g_new)

    return new_graphs


# ─────────────────────────────────────────────────────────────────────────────
# Adaptive Windowing (AW) — Temporal Resolution Reduction
# ─────────────────────────────────────────────────────────────────────────────

def apply_adaptive_windowing(graphs, target_timesteps=40):
    """
    Reduce temporal resolution by downsampling node features.

    Instead of 60 timesteps per node, use fewer (e.g., 40, 30, 20).
    Uses simple strided sampling to reduce feature dimensionality.

    Args:
        graphs:           list of PyG Data objects
        target_timesteps: desired number of timesteps per node

    Returns:
        list of new PyG Data objects with reduced node features
    """
    new_graphs = []
    for g in graphs:
        g_new = copy.deepcopy(g)
        T = g.x.shape[1]  # original timesteps (60)

        if target_timesteps >= T:
            new_graphs.append(g_new)
            continue

        # Strided sampling: pick evenly spaced indices
        indices = torch.linspace(0, T - 1, target_timesteps).long()
        g_new.x = g.x[:, indices]

        new_graphs.append(g_new)

    return new_graphs


# ─────────────────────────────────────────────────────────────────────────────
# Unified SO dispatcher
# ─────────────────────────────────────────────────────────────────────────────

def apply_sensor_so(graphs, so_type, so_config=None):
    """
    Apply a Storage Optimization technique to sensor graphs.

    Args:
        graphs:    list of PyG Data objects
        so_type:   "baseline", "nc", "red", "gs", "aw"
        so_config: dict with SO-specific parameters

    Returns:
        list of optimized PyG Data objects
    """
    if so_type == "baseline":
        return graphs

    cfg = so_config or {}

    if so_type == "nc":
        nc_name = cfg.get("nc_config", "accel_only")
        nodes_to_keep = NC_CONFIGS[nc_name][0]
        return apply_node_coarsening(graphs, nodes_to_keep)

    elif so_type == "red":
        drop_ratio = cfg.get("red_drop_ratio", 0.3)
        return apply_random_edge_dropping(graphs, drop_ratio)

    elif so_type == "gs":
        keep_ratio = cfg.get("gs_keep_ratio", 0.7)
        priority = cfg.get("gs_priority", "cross_first")
        return apply_graph_sparsification(graphs, keep_ratio, priority)

    elif so_type == "aw":
        target_ts = cfg.get("aw_timesteps", 40)
        return apply_adaptive_windowing(graphs, target_ts)

    else:
        raise ValueError(f"Unknown SO type: {so_type}")
