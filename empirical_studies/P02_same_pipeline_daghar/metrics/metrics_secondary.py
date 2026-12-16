import torch


def _compute_density(num_nodes, num_edges):
    if num_nodes <= 1:
        return 0.0
    return (2.0 * num_edges) / (num_nodes * (num_nodes - 1))


def _compute_degree_stats(edge_index, num_nodes):
    degrees = torch.zeros(num_nodes)

    for node in edge_index[0]:
        degrees[node] += 1

    avg_degree = degrees.mean().item()
    degree_var = degrees.var().item()

    return avg_degree, degree_var


def compute_secondary_metrics(original_data, optimized_data):
    """
    Computes structural metrics before and after optimization.
    """

    # -------------------------
    # Basic counts
    # -------------------------
    orig_nodes = original_data.x.shape[0]
    opt_nodes = optimized_data.x.shape[0]

    orig_edges = original_data.edge_index.shape[1]
    opt_edges = optimized_data.edge_index.shape[1]

    # -------------------------
    # Reduction %
    # -------------------------
    edge_reduction = 1 - (opt_edges / orig_edges) if orig_edges > 0 else 0.0
    node_reduction = 1 - (opt_nodes / orig_nodes) if orig_nodes > 0 else 0.0

    # -------------------------
    # Density
    # -------------------------
    density_before = _compute_density(orig_nodes, orig_edges)
    density_after = _compute_density(opt_nodes, opt_edges)

    # -------------------------
    # Degree statistics
    # -------------------------
    avg_deg_before, deg_var_before = _compute_degree_stats(
        original_data.edge_index, orig_nodes
    )

    avg_deg_after, deg_var_after = _compute_degree_stats(
        optimized_data.edge_index, opt_nodes
    )

    return {
        "original_nodes": orig_nodes,
        "optimized_nodes": opt_nodes,
        "node_reduction_pct": node_reduction,

        "original_edges": orig_edges,
        "optimized_edges": opt_edges,
        "edge_reduction_pct": edge_reduction,

        "density_before": density_before,
        "density_after": density_after,

        "avg_degree_before": avg_deg_before,
        "avg_degree_after": avg_deg_after,

        "degree_variance_before": deg_var_before,
        "degree_variance_after": deg_var_after,
    }
