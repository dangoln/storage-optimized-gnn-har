# P10: Multi-Source Domain Alignment with GNN-centric Architecture

## Overview

This experiment builds on P9's hybrid DANN+SAGE (73.05% LODO accuracy) with five targeted improvements:

1. **CORAL + MMD Alignment** — replaces DANN's adversarial training with direct distributional alignment (more stable across all 4 GNN variants)
2. **Domain-Specific Batch Normalization (DSBN)** — separate BN statistics per source domain, averaged at test time
3. **Learnable Edge Weights** — sigmoid-gated scalar weights on the 6-node sensor graph, trained end-to-end
4. **Multi-Source Domain Weighting** — upweights source domains closer to the distribution centroid
5. **Hybrid Features with Projection** — time+FFT (90d) → z-norm → learned projection (64d)

## Architecture

```
Raw sensor data (B, 6, 60)
        │
        ▼
Node Feature Extraction
  • Time features (60d) + FFT magnitude (30d) = 90d per node
  • Per-channel z-score normalization
  • Learned projection: 90d → 64d
        │
        ▼
CNN Encoder (per-node, shared weights)
  • 2× Conv1d layers [32, 64], kernel=5
  • Domain-Specific BatchNorm (5 sets of BN params)
  • Output: (B, 6, 64) node embeddings
        │
        ▼
Sensor Graph (6 nodes, 18 directed edges)
  • Physics-based: accel pairs + gyro pairs + cross-modality
  • Learnable edge weights: sigmoid(logit) ∈ [0, 1]
        │
        ▼
GNN Message Passing (4 variants)
  • GCN  — weighted spectral convolution
  • GAT  — multi-head attention + edge weight bias
  • SAGE — weighted mean aggregation
  • GIN  — weighted sum aggregation + MLP
  • 2 layers, residual connections, LayerNorm
        │
        ▼
Graph Readout (mean pool over 6 nodes) → (B, 64)
        │
        ├──▶ Activity Classifier: Linear(64→64) → ReLU → Linear(64→6)
        │
        └──▶ Alignment Loss: CORAL + MMD between source domain pairs
             with multi-source weighting (centrality-based)
```

## Evaluation: LODO (Leave-One-Dataset-Out)

6 DAGHAR datasets: KuHar, MotionSense, RealWorld-Thigh, RealWorld-Waist, UCI, WISDM

For each target: train on 5, test on 1. Report mean accuracy across all 6 targets.

## Storage Optimization (Phase 2)

Applied AFTER baseline accuracy target (≥80%) is met:
- **RED**: Random Edge Dropping (30%)
- **GS**: Graph Sparsification (remove 30% weakest edges)
- **NC**: Node Coarsening (merge accel-gyro pairs → 3 super-nodes)
- **AW**: Adaptive Windowing (remove low-variance nodes)

## Usage

### Prerequisites
```bash
pip install torch numpy scikit-learn
```

### Data Preparation
Place DAGHAR datasets in `data/daghar/` with structure:
```
data/daghar/
├── KuHar/         (X.npy, y.npy)
├── MotionSense/
├── RealWorld_thigh/
├── RealWorld_waist/
├── UCI/
└── WISDM/
```
Each X.npy: shape (N, 60, 6), each y.npy: shape (N,) with labels 0-5.

### Phase 1: Baselines (4 GNN variants, no SO)
```bash
# Run all 4 GNN variants
python -m sensor_gnn_har.experiments.run_baselines --data_dir data/daghar

# Run a specific variant
python -m sensor_gnn_har.experiments.run_baselines --data_dir data/daghar --variant GraphSAGE
```

### Ablation Study (identify component contributions)
```bash
# Full ablation (9 configs × 6 LODO targets)
python -m sensor_gnn_har.experiments.run_ablation --data_dir data/daghar

# Single ablation config
python -m sensor_gnn_har.experiments.run_ablation --data_dir data/daghar --config no_dsbn
```

### Phase 2: SO Experiments (after ≥80% baseline)
```bash
# All variants × all SO techniques
python -m sensor_gnn_har.experiments.run_so --data_dir data/daghar

# Specific combination
python -m sensor_gnn_har.experiments.run_so --data_dir data/daghar --variant GraphSAGE --technique NC
```

## Project History

| Phase | Best Acc | Key Innovation |
|-------|----------|---------------|
| P3    | 62.45%   | First LODO evaluation |
| P4    | 70.70%   | Frequency features + expanded GNNs |
| P5    | 67.05%   | Hybrid features (negative result) |
| P6    | 68.51%   | 6-node sensor graph |
| P7    | 70.73%   | DANN domain adaptation |
| P8    | 70.12%   | Backbone optimization (negative) |
| P9    | 73.05%   | Hybrid node features |
| P10   | ???      | Multi-source alignment + DSBN + learnable edges |
