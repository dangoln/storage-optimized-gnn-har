"""
Central Configuration — DAGHAR Cross-Dataset GNN-HAR Project
==============================================================
Single source of truth for all paths, hyperparameters, and SO settings.

To switch environments (local vs Colab), update DATA_ROOT below.
All experiments read their settings from get_config().

Notes on design decisions carried over from the UCI-HAR study:
  - GAT uses a lower learning rate (0.001 vs GCN's 0.01) for stable
    attention-head convergence.
  - GAT uses CosineAnnealingLR; GCN does not.
  - SO hyperparameters are FROZEN at the UCI-HAR values on purpose —
    this strengthens the cross-dataset robustness claim (the result is
    "transfer of compression settings", not per-dataset tuning).
"""

import os
import torch


# ─────────────────────────────────────────────────────────────────────────────
# PATHS — the one thing you edit when switching between environments
# ─────────────────────────────────────────────────────────────────────────────

# Path to the DAGHAR standardized_view directory (contains one subfolder
# per dataset: KuHar, MotionSense, RealWorld-Thigh, RealWorld-Waist, UCI,
# WISDM).
#
# Colab default (Drive mounted at /content/drive):
DATA_ROOT = os.environ.get("DATA_PATH", "/content/drive/MyDrive/HAR-Datasets/DAGHAR/standardized_view")

# Local development path (uncomment when running outside Colab):
# DATA_ROOT = "./data/standardized_view"

# Where results, checkpoints, figures, and tables get written.
# On Colab, persist this on Drive so results survive session disconnects.
RESULTS_ROOT = os.environ.get("RESULTS_ROOT", "/content/drive/MyDrive/Thesis/SO_Experiments/Project_DAGHAR/results")
# RESULTS_ROOT = "./results"


# ─────────────────────────────────────────────────────────────────────────────
# FOLDER NAME MAPPING
# ─────────────────────────────────────────────────────────────────────────────
# Maps the logical dataset names used throughout the code to the actual
# folder names on disk. Edit the VALUES if your folder names differ from
# the DAGHAR paper's official names.
#
# Defaults match the DAGHAR paper. If your Drive has e.g. "Realworld-thigh"
# in lowercase instead, change the value (not the key).
#
# If you have extra folders not in DAGHAR (e.g. RealWorld-upperarm — not
# part of the benchmark), just leave them out. They'll be ignored.
DATASET_FOLDER_NAMES = {
    "KuHar":           "KuHar",
    "MotionSense":     "MotionSense",
    "RealWorld-Thigh": "Realworld-thigh",   # case-insensitive filesystem? keep as-is
    "RealWorld-Waist": "Realworld-waist",
    "UCI":             "UCI",
    "WISDM":           "WISDM",
}


# ─────────────────────────────────────────────────────────────────────────────
# Main config dict
# ─────────────────────────────────────────────────────────────────────────────

def get_config():
    """
    Returns a dict with all configuration parameters.

    Used by: experiments/run_lodo.py (Phase 2), create_visualizations.py
    (Phase 5), and the smoke tests (Phase 1).
    """
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    return {
        # ───────────────────────── Paths ─────────────────────────────────────
        "data_root":            DATA_ROOT,
        "results_root":         RESULTS_ROOT,
        "dataset_folder_names": dict(DATASET_FOLDER_NAMES),

        # ───────────────────────── Data / graphs ─────────────────────────────
        # DAGHAR standardized view: 60 timesteps × 6 channels (fixed spec).
        # These constants are duplicated in data/daghar_loader.py but we also
        # echo them here for quick reference and assert'ing during setup.
        "daghar_timesteps": 60,
        "daghar_channels":  6,
        "num_classes":      6,       # DAGHAR standard activity code (0-5)

        "batch_size":           16,
        "knn_neighbors":         5,
        "feature_window_size":   5,  # ±2 timesteps for time-domain features
        "freq_window_size":     15,  # 0.75 s at 20 Hz for FFT features
        "feature_type":       "time", # "time", "freq", or "hybrid" — overridden by CLI

        # ───────────────────────── SO parameters (FROZEN) ────────────────────
        # Kept at UCI-HAR paper values on purpose. Do NOT tune per-dataset —
        # see RQ2 / RQ3 framing. If you need to change these, document why.
        "red_drop_ratio":         0.3,   # RED: drop 30% of edges
        "nc_ratio":               0.5,   # NC:  keep 50% of nodes
        "gs_ratio":               0.7,   # GS:  keep 70% of edges
        "aw_variance_threshold":  0.1,   # AW:  variance threshold

        # ───────────────────────── Training — shared ─────────────────────────
        "epochs":          80,
        "learning_rate":   0.01,      # GCN
        "weight_decay":    5e-4,
        "log_interval":    5,
        "patience":        20,        # early stopping patience
        "hidden_channels": 128,

        # ───────────────────────── Training — GAT overrides ──────────────────
        "gat_learning_rate": 0.001,   # lower LR for stable attention
        "gat_eta_min":       1e-5,    # CosineAnnealingLR floor

        # ───────────────────────── Device & reproducibility ──────────────────
        "device": device,
        "seed":   42,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Convenience helpers
# ─────────────────────────────────────────────────────────────────────────────

def validate_config(cfg, verbose=False):
    """
    Check that the configured data_root actually contains all 6 DAGHAR dataset
    folders (using the folder_map), and that each folder has its three CSVs.

    Returns:
        (is_valid, problems): bool, list of human-readable problem strings
    """
    problems = []
    root  = cfg["data_root"]
    fmap  = cfg["dataset_folder_names"]

    if not os.path.isdir(root):
        problems.append(f"data_root does not exist: {root}")
        return False, problems

    for dataset, folder in fmap.items():
        folder_path = os.path.join(root, folder)
        if verbose:
            status = "✓" if os.path.isdir(folder_path) else "✗"
            print(f"    {status} {dataset:<18} → {folder!r}")
        if not os.path.isdir(folder_path):
            problems.append(
                f"dataset {dataset!r}: folder {folder!r} missing under {root}"
            )
            continue
        for split in ("train", "validation", "test"):
            csv_path = os.path.join(folder_path, f"{split}.csv")
            if not os.path.isfile(csv_path):
                problems.append(
                    f"dataset {dataset!r}: missing {split}.csv in {folder_path}"
                )

    return (len(problems) == 0), problems


def ensure_results_dirs(results_root=None):
    """
    Create the results/ subdirectory tree if it doesn't exist yet.
    Safe to call repeatedly.
    """
    root = results_root or RESULTS_ROOT
    subdirs = [
        "lodo/folds",
        "lodo/summary",
        "lodo/checkpoints",
        "lodo/training_curves",
        "tables",
        "figures",
        "stats",
    ]
    for sub in subdirs:
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    return root


def print_config_summary(config=None):
    """Pretty-print the active config. Useful at the top of every experiment log."""
    cfg = config or get_config()
    print("=" * 60)
    print("  Active configuration")
    print("=" * 60)
    print(f"  data_root    : {cfg['data_root']}")
    print(f"  results_root : {cfg['results_root']}")
    print(f"  device       : {cfg['device']}")
    print(f"  seed         : {cfg['seed']}")
    print(f"  batch_size   : {cfg['batch_size']}")
    print(f"  epochs       : {cfg['epochs']}")
    print(f"  patience     : {cfg['patience']}")
    print(f"  feature_type : {cfg['feature_type']}")
    if cfg['feature_type'] == 'hybrid':
        print(f"  feat_window  : time={cfg['feature_window_size']}, freq={cfg['freq_window_size']}")
    else:
        print(f"  feat_window  : {cfg['freq_window_size'] if cfg['feature_type'] == 'freq' else cfg['feature_window_size']}")
    print(f"  SO ratios    : RED={cfg['red_drop_ratio']}, "
          f"NC={cfg['nc_ratio']}, GS={cfg['gs_ratio']}, "
          f"AW={cfg['aw_variance_threshold']}")
    print("=" * 60)
