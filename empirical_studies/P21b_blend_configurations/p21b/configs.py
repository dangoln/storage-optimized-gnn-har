"""
P21b — the single source of truth for the graph-construction grid.

Every config is a top-k Pearson-blend graph:
    score_ij = alpha * |rho_ij| + (1 - alpha) * 1[(i,j) in physical prior]
and the k highest-scoring channel pairs become the window's edges.

REFERENCE configs were already run in P21 (their seed-42 dumps are copied into
results/sweep_cfg/ and are NOT retrained). NEW configs are the P21b additions.
"""

# label -> (topk, alpha)
REFERENCE = {
    "topk9_a0.5":  (9, 0.5),    # P21 locked model (equals the fixed physical 9-edge graph)
    "topk6_a1.0":  (6, 1.0),
    "topk9_a1.0":  (9, 1.0),
    "topk12_a1.0": (12, 1.0),
}

NEW = {
    "topk12_a0.5": (12, 0.5),   # all 9 physical edges + the 3 strongest non-physical pairs
    "topk9_a0.6":  (9, 0.6),    # swap only if non-prior |rho| beats prior |rho| by > 0.67
    "topk9_a0.8":  (9, 0.8),    # swap if gap > 0.25
    "topk12_a0.8": (12, 0.8),   # swap if gap > 0.25, plus 3 extra edges
    "topk12_a0.6": (12, 0.6),   # OPTIONAL: expected ~identical to topk12_a0.5 (swap check confirms)
}

# What the notebook runs by default in Stage A (topk12_a0.6 is left out unless
# the swap check shows it differs meaningfully from topk12_a0.5).
DEFAULT_STAGE_A = ["topk12_a0.5", "topk9_a0.6", "topk9_a0.8", "topk12_a0.8"]

LOCKED = "topk9_a0.5"
ALL = {**REFERENCE, **NEW}


def cli_args(label):
    k, a = ALL[label]
    return ["--select", "topk", "--topk", str(k), "--alpha", str(a)]
