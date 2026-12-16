# Empirical studies

The experiments behind Chapter 4 of the thesis: the sequence that led to the
final model, including the approaches that were tested and not adopted. Those
negative results are part of the evidence that the adopted components are the
right ones.

Each folder keeps the code and the recorded result files of its experiment, and
is named after the experiment label in Table 4.1 of the thesis, so a row of that
table can be traced straight to the code that produced it.

## Map to Table 4.1

| Exp. | Phase | Experiment | Folder | Outcome |
|---|---|---|---|---|
| P1 | I | Storage-optimization operators on UCI-HAR, within-dataset | `P01_so_operators_ucihar/` | starting point |
| P2 | I | Same pipeline on DAGHAR-standardized UCI-HAR | `P02_same_pipeline_daghar/` | results changed with preprocessing |
| P3 | I | Same pipeline under leave-one-dataset-out | `P03_lodo_baseline/` | large cross-dataset gap |
| P4 | II | Frequency features and two further backbones, timestep graph | `P04_P05_frequency_hybrid_features/` | partial recovery |
| P5 | II | Hybrid features, timestep graph | `P04_P05_frequency_hybrid_features/` | not adopted |
| P6 | II | Sensor-as-node graph | `P06_P09_sensor_graph_dann_backbone/` | **adopted** |
| P7 | II | Domain-adversarial training | `P06_P09_sensor_graph_dann_backbone/` | **adopted** |
| P8 | II | Larger GraphSAGE configurations | `P06_P09_sensor_graph_dann_backbone/` | not adopted |
| P9 | II | Hybrid features, sensor graph | `P06_P09_sensor_graph_dann_backbone/` | **adopted** |
| P10 | III | Statistical alignment between source datasets | `P10_statistical_alignment/` | not adopted |
| P11 | III | Temporal pooling: recurrent and attention | `P11_temporal_encoder/` | not adopted |
| P12 | III | Dual-view encoder and per-frequency normalization | `P12_dual_view_norm/` | not adopted |
| P13 | III | Source data augmentation | `P13_source_augmentation/` | not adopted |
| P14 | III | Late fusion with a convolutional branch | `P14_gnn_convnet_late_fusion/` | **adopted** |
| P15 | III | Adaptive batch normalization at test time | `P15_test_time_adaptation/` | not adopted |
| P16 | III | SWAD with MixStyle | `P16_swad_mixstyle/` | not adopted |
| P17 | III | Reference run, target unused | `P17_da_baseline/` | reference |
| P18a | III | Transductive normalization | `P18a_transductive_norm/` | not adopted |
| P18b | III | Source–target CORAL alignment | `P18b_feature_alignment/` | not adopted |
| P21 | IV | Prior-anchored Pearson-blend graph | `../01_generalization_model/P21_PearsonGraph/` | **adopted, final model** |
| P22 | V | Residual Chebyshev spectral convolution | `P22_residual_chebnet/` | not adopted |
| P23 | V | Pseudo-label self-training | `P23_pseudo_label/` | not adopted |
| P24 | VI | Storage optimization of the final model | `../02_so_framework/P24_SO_Compression/` | trade-off study |

Labels P19 and P20 were organizational labels in the research log and contain no
separate experiment.

`P21b_blend_configurations/` holds additional blend-parameter configurations that
support the discussion of the adopted configuration in Section 4.5. It is not a
separate registered experiment and does not appear in Table 4.1.

## Folder names in the original research log

Some experiments were carried out under an earlier numbering whose folder names
do not match the labels in Table 4.1. The folders here follow the thesis labels;
this table records the earlier names, so the two can be reconciled.

| Exp. | Original folder |
|---|---|
| P14 | `Project_SensorGraph_P16a` (fusion run), `Project_ConvNet_DAGHAR` (convolutional branch) |
| P15 | `Project_SensorGraph_P15_TTA` |
| P16 | `Project_SensorGraph_P14_SWAD_MixStyle` — named "P14" under the earlier numbering |

An earlier staging version of the fusion code also exists under the name
`Project_SO_Fusion`. It produced no final result file and is cited in no report,
so it is not included here.

## Running these

Each experiment reads the benchmark through the `DATA_PATH` environment
variable:

```bash
export DATA_PATH=/path/to/DAGHAR/standardized_view
```

The default inside each configuration file is the location the work was
originally run from; setting `DATA_PATH` overrides it.

## Protocols

`protocols/` holds the two protocol notes that define the evaluation used across
these experiments.
