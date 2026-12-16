import torch


def get_config():
    """
    Central configuration for all experiments.

    PHASE 1 UPDATES (GAT hyperparameter fix):
    - gat_learning_rate: 0.001  (was 0.01 — lower LR stabilises attention heads)
    - patience: 15              (was 10  — gives GAT more time to recover from dips)
    - epochs: 50                (was 30  — cosine annealing needs full budget to work)
    - GCN keeps learning_rate: 0.01 and is unaffected by the above

    Returns:
        dict with all configuration parameters
    """

    # Device selection for Apple Silicon and CUDA
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"  # Apple Silicon GPU
    else:
        device = "cpu"

    return {
        # -----------------------------
        # Data — DAGHAR-standardized UCI-HAR
        # -----------------------------
        # The path should point at the folder containing train.csv,
        # validation.csv, and test.csv for the standardized UCI view.
        # The loader also accepts a parent folder containing UCIHAR/ inside.
        # DAGHAR-standardized UCIHAR = 6 channels x 60 timesteps,
        # 5 activity classes (sit, stand, walk, upstairs, downstairs).
        # "data_path": "data/DAGHAR/UCIHAR",                                          # local run
        "data_path": "/content/drive/My Drive/HAR-Datasets/DAGHAR/standardized_view/UCIHAR/",         # Colab
        "batch_size": 16,                      # consistent across all experiments
        "val_split": 0.2,                      # 80/20 train/val split
        "knn_neighbors": 5,                    # k-NN edges in graph construction

        # -----------------------------
        # Graph selection
        # -----------------------------
        "graph_type": "baseline",

        # -----------------------------
        # Node feature enrichment
        # -----------------------------
        # Each node gets 9 channels × 7 local-window statistics = 63 features
        # (raw value, local mean, std, min, max, energy, zero-crossing rate)
        # window_size=5 means ±2 timesteps around each node
        "feature_window_size": 5,

        # -----------------------------
        # Storage Optimization parameters
        # -----------------------------
        # Random Edge Dropping (RED)
        "red_drop_ratio": 0.3,    # drop 30% of edges

        # Node Coarsening (NC)
        "nc_ratio": 0.5,          # keep 50% of nodes

        # Graph Sparsification (GS)
        "gs_ratio": 0.7,          # keep 70% of edges

        # Adaptive Windowing (AW)
        "aw_variance_threshold": 0.1,  # variance threshold for keeping nodes

        # -----------------------------
        # Training — shared defaults (GCN uses these directly)
        # -----------------------------
        "epochs": 50,             # increased from 30; cosine annealing needs full budget
        "learning_rate": 0.01,    # GCN learning rate (unchanged)
        "weight_decay": 5e-4,
        "log_interval": 5,        # log every 5 epochs
        "patience": 15,           # increased from 10; gives GAT time to recover from dips
        "hidden_channels": 128,   # matches richer 63-dim node features

        # -----------------------------
        # Training — GAT-specific overrides
        # -----------------------------
        # GAT uses a lower LR so attention heads converge smoothly.
        # run_experiment.py reads this key when model_type == "gat".
        "gat_learning_rate": 0.001,   # was 0.01 — key Phase 1 fix
        # Cosine annealing eta_min: LR floor at end of schedule
        "gat_eta_min": 1e-5,          # was 1e-4 — lower floor suits the longer schedule

        # -----------------------------
        # Device
        # -----------------------------
        "device": device,         # auto-detects: CUDA > MPS > CPU

        # -----------------------------
        # Reproducibility
        # -----------------------------
        "seed": 42
    }
