# Project 6: Sensor-Graph + Domain Adaptation for DAGHAR HAR

**Domain-Adaptive Sensor-Graph Neural Networks for Cross-Dataset Human Activity Recognition with Storage Optimization**

## Architecture

```
Input: [60 timesteps x 6 channels] (one 3-second HAR window)

    +---------------------------------------------------------+
    |  Per-Modality 1D CNN Feature Extractor                   |
    |                                                          |
    |  CNN_accel (shared weights):   CNN_gyro (shared weights):|
    |    accel-x: [60] -> [d]          gyro-x: [60] -> [d]    |
    |    accel-y: [60] -> [d]          gyro-y: [60] -> [d]    |
    |    accel-z: [60] -> [d]          gyro-z: [60] -> [d]    |
    +------------------------+--------------------------------+
                             |
                             v
    +---------------------------------------------------------+
    |  Sensor Graph (6 nodes, 30 edges fully-connected)        |
    |                                                          |
    |  Edge types:                                             |
    |    Type 0: intra-accel (ax-ay, ax-az, ay-az)             |
    |    Type 1: intra-gyro  (gx-gy, gx-gz, gy-gz)            |
    |    Type 2: cross-modal (ax-gx, ay-gy, az-gz)             |
    |                                                          |
    |  2 layers of GCN/SAGEConv/GATv2/GIN                      |
    +------------------------+--------------------------------+
                             |
              +--------------+--------------+
              v                             v
    +------------------+     +--------------------------+
    | Activity Head     |     | Domain Head (Phase 2)     |
    | FC -> 6 classes   |     | GRL -> FC -> K datasets   |
    +------------------+     +--------------------------+
```

## Key Design Decisions

1. **Per-modality CNN weights**: Accel (m/s^2) and gyro (rad/s) have different
   physical characteristics. Sharing within modality, separate across modalities.

2. **Physically meaningful edges**: Fixed topology based on sensor physics,
   not k-NN. Makes SO physically interpretable.

3. **Edge type encoding**: 3 types give GNN context about message semantics.

4. **CNNOnly ablation**: Directly measures GNN contribution on 6-node graphs.

5. **GCN included**: For completeness across all 4 GNN architectures (matches P3-P5).

## Quick Start (Colab)

```bash
# 1. Upload project folder to Google Drive

# 2. In Colab notebook:
%cd /content/drive/MyDrive/Thesis/SO_Experiments/Project_DAGHAR_SensorGraph
!python setup_colab.py

# 3. Phase 0: Smoke test (two targets: WISDM + UCI)
!python smoke_test.py

# 4. Phase 1: Full baselines (if smoke test passes)
!bash run_phase1.sh
```

## CLI Reference

```bash
# Smoke test
python smoke_test.py --targets WISDM UCI

# Single LODO fold
python experiments/run_lodo.py --model sensor_graph --gnn sage --target WISDM

# Full 6-target LODO with specific settings
python experiments/run_lodo.py --model sensor_graph --gnn sage --topology full
python experiments/run_lodo.py --model sensor_graph --gnn gatv2 --topology physical
python experiments/run_lodo.py --model sensor_graph --gnn gin
python experiments/run_lodo.py --model sensor_graph --gnn gcn
python experiments/run_lodo.py --model cnn_only

# Override hyperparameters
python experiments/run_lodo.py --model sensor_graph --gnn sage --lr 0.0005 --batch_size 128
```

## Project Structure

```
Project_DAGHAR_SensorGraph/
|
|-- models/
|   |-- sensor_graph.py        # SensorGraphModel + CNNOnlyBaseline
|   |                            (GCN/SAGE/GATv2/GIN via config)
|   +-- da_sensor_graph.py     # Domain-adversarial wrapper (Phase 2)
|
|-- data/
|   +-- daghar_loader.py       # CSV loading + sensor-graph construction
|
|-- training/
|   |-- trainer.py             # Standard training loop
|   |-- dann_trainer.py        # DANN training loop (Phase 2)
|   +-- evaluator.py           # Test evaluation metrics
|
|-- experiments/
|   +-- run_lodo.py            # LODO experiment runner
|
|-- graphs/
|   +-- sensor_so.py           # SO techniques for sensor graphs (Phase 3)
|                                (NC=sensor ablation, RED, GS, AW)
|
|-- utils/
|   |-- config.py              # All configuration + edge topologies
|   |-- gradient_reversal.py   # GRL for DANN (Phase 2)
|   |-- seed.py                # Reproducibility
|   |-- checkpoints.py         # Model saving
|   |-- results_logger.py      # JSON result logging
|   +-- logging.py             # Logging utilities
|
|-- metrics/                   # Primary + secondary metrics
|-- stats/                     # Significance tests
|-- results/                   # Output directory (auto-created)
|
|-- smoke_test.py              # Phase 0 go/no-go test
|-- run_phase1.sh              # Phase 1 run script
|-- setup_colab.py             # Colab environment setup
|-- comparison_all_projects.md # Full P1-P5 results comparison
+-- README.md                  # This file
```

## Phases

| Phase | Duration | Key Output | Go/No-Go |
|-------|----------|-----------|----------|
| 0 | 3-4 days | Smoke test (2 folds: WISDM+UCI) | Mean >= 63%? |
| 1 | ~1 week | Full 6-target baseline (4 GNNs + CNNOnly) | >= 74% mean? |
| 2 | 1-2 weeks | DANN domain adaptation | >= 77% mean? |
| 3 | 2-3 weeks | SO experiments (sensor ablation, RED, GS, AW) | - |
| 4 | ~1 week | Analysis + thesis write-up | - |

## What's Implemented vs Planned

| Component | Status | Phase |
|-----------|--------|-------|
| SensorGraphModel (CNN+GNN) | Ready | 0 |
| CNNOnlyBaseline | Ready | 0 |
| Sensor-graph builder | Ready | 0 |
| LODO experiment runner | Ready | 0-1 |
| Smoke test (2 targets) | Ready | 0 |
| DomainAdversarialSensorGraph | Ready | 2 |
| Gradient Reversal Layer | Ready | 2 |
| DANN Trainer | Ready | 2 |
| DANN experiment runner | Needs integration | 2 |
| Sensor SO (NC/RED/GS/AW) | Ready | 3 |
| SO experiment matrix runner | Needs creation | 3 |
| Visualization scripts | Needs creation | 4 |
