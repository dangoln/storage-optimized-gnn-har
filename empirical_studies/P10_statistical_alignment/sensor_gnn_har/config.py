"""
P10: Multi-Source Domain Alignment with GNN-centric Architecture
Configuration and hyperparameters.
"""
import os
from dataclasses import dataclass, field
from typing import List, Optional

# ── Dataset Constants ──────────────────────────────────────────────────────────
DAGHAR_DATA_DIR = os.environ.get("DATA_PATH", "/content/drive/My Drive/HAR-Datasets/DAGHAR/standardized_view")
DAGHAR_DATASETS = ["KuHar", "MotionSense", "Realworld-thigh", "Realworld-waist", "UCI", "WISDM"]
ACTIVITY_LABELS = {0: "sit", 1: "stand", 2: "walk",
                   3: "stair up", 4: "stair down", 5: "run"}
NUM_CLASSES = 6
NUM_CHANNELS = 6  # accel x/y/z + gyro x/y/z
WINDOW_SIZE = 60  # timesteps per window (3s @ 20Hz)
SAMPLING_RATE = 20  # Hz

# Which classes each dataset actually contains
DAGHAR_DATASET_CLASSES = {
    "KuHar":           {0, 1, 2, 3, 4, 5},
    "MotionSense":     {0, 1, 2, 3, 4, 5},
    "Realworld-thigh": {0, 1, 2, 3, 4, 5},
    "Realworld-waist": {0, 1, 2, 3, 4, 5},
    "UCI":             {0, 1, 2, 3, 4},
    "WISDM":           {0, 1, 2, 5},
}

# Column names in DAGHAR CSVs
DAGHAR_AXES = ["accel-x", "accel-y", "accel-z", "gyro-x", "gyro-y", "gyro-z"]
DAGHAR_LABEL_COLUMN = "standard activity code"
DAGHAR_TIMESTEPS = 60


@dataclass
class GraphConfig:
    """Sensor graph construction parameters."""
    num_nodes: int = 6  # one per sensor channel
    use_learnable_edges: bool = True
    edge_init_weight: float = 1.0  # initial weight before sigmoid
    # Fixed physics-based edges: (src, dst)
    # Same-modality: accel pairs + gyro pairs
    # Cross-modality: each accel axis to corresponding gyro axis
    fixed_edges: List = field(default_factory=lambda: [
        # Accelerometer internal (0=ax, 1=ay, 2=az)
        (0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1),
        # Gyroscope internal (3=gx, 4=gy, 5=gz)
        (3, 4), (4, 3), (3, 5), (5, 3), (4, 5), (5, 4),
        # Cross-modality (accel_i <-> gyro_i)
        (0, 3), (3, 0), (1, 4), (4, 1), (2, 5), (5, 2),
    ])


@dataclass
class FeatureConfig:
    """Node feature configuration."""
    use_time: bool = True
    use_freq: bool = True  # FFT magnitude
    time_dim: int = 60  # raw timesteps
    freq_dim: int = 30  # FFT magnitude bins
    projection_dim: int = 64  # learned projection output dim
    normalize_per_channel: bool = True  # z-score normalization


@dataclass
class EncoderConfig:
    """CNN encoder configuration."""
    channels: List[int] = field(default_factory=lambda: [32, 64])
    kernel_size: int = 5
    embedding_dim: int = 64
    dropout: float = 0.3
    use_dsbn: bool = True  # domain-specific batch normalization
    num_domains: int = 5  # max source domains in LODO (train on 5, test on 1)


@dataclass
class GNNConfig:
    """GNN layer configuration."""
    hidden_dim: int = 64
    output_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.3
    # GNN variant: 'GCN', 'GAT', 'GraphSAGE', 'GIN'
    variant: str = 'GraphSAGE'
    # GAT-specific
    gat_heads: int = 4


@dataclass
class AlignmentConfig:
    """Domain alignment configuration."""
    method: str = 'coral_mmd'  # 'coral_mmd', 'dann', 'none'
    # CORAL + MMD weights
    coral_weight: float = 1.0
    mmd_weight: float = 1.0
    mmd_kernel: str = 'rbf'  # 'rbf', 'linear', 'poly'
    mmd_bandwidth: Optional[float] = None  # None = median heuristic
    # Multi-source domain weighting
    use_source_weighting: bool = True
    weighting_temperature: float = 1.0  # softmax temperature for weights
    # DANN fallback (for comparison)
    dann_lambda_max: float = 1.0
    # Alignment loss schedule
    alignment_warmup_epochs: int = 5  # ramp up alignment loss over first N epochs


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    lr: float = 0.001
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 15  # early stopping
    scheduler: str = 'cosine'  # 'cosine', 'step', 'none'
    scheduler_T_max: int = 100
    seed: int = 42
    device: str = 'cuda'  # will fallback to cpu if unavailable
    num_workers: int = 2


@dataclass
class SOConfig:
    """Storage optimization configuration."""
    techniques: List[str] = field(default_factory=lambda: [
        'none',  # baseline (no SO)
        'RED',   # Random Edge Dropping
        'GS',    # Graph Sparsification
        'NC',    # Node Coarsening
        'AW',    # Adaptive Windowing
    ])
    red_drop_rate: float = 0.3
    gs_drop_rate: float = 0.3
    nc_reduction_factor: int = 2  # merge pairs
    aw_variance_threshold: float = 0.1  # percentile-based


@dataclass
class ExperimentConfig:
    """Full experiment configuration."""
    name: str = "P10_MultiSourceAlignment"
    data_dir: str = DAGHAR_DATA_DIR
    results_dir: str = "results"
    graph: GraphConfig = field(default_factory=GraphConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    gnn: GNNConfig = field(default_factory=GNNConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    so: SOConfig = field(default_factory=SOConfig)
    gnn_variants: List[str] = field(default_factory=lambda: [
        'GCN', 'GAT', 'GraphSAGE', 'GIN'
    ])

    def get_results_path(self, gnn_variant: str, so_technique: str = 'none',
                         target_dataset: str = '') -> str:
        subdir = os.path.join(self.results_dir, self.name, gnn_variant, so_technique)
        os.makedirs(subdir, exist_ok=True)
        if target_dataset:
            return os.path.join(subdir, f"{target_dataset}.json")
        return subdir
