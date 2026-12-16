"""Rebuild Table 4.1 of the thesis from the recorded result files.

Each row names the file and the key the number is read from, so every entry in
the table can be traced to the run that produced it. Nothing is retrained and
the DAGHAR benchmark is not needed.

    python empirical_studies/collect_table41.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

# exp -> (phase, description, reported %, path relative to the repository,
#         key path inside the JSON, "/"-separated because some keys contain dots)
ROWS = [
 ("P1",  "I",  "Storage-optimization operators on UCI-HAR, within-dataset", 91.24,
  "empirical_studies/P01_so_operators_ucihar/results/cv/summary/gat_baseline_cv_summary.json", "mean_accuracy"),
 ("P2",  "I",  "Same pipeline on DAGHAR-standardized UCI-HAR, within-dataset", 91.39,
  "empirical_studies/P02_same_pipeline_daghar/results/cv/summary/all_cv_results.json", "GCN-GS/mean_accuracy"),
 ("P3",  "I",  "Same pipeline under leave-one-dataset-out", 61.60,
  "empirical_studies/P03_lodo_baseline/results/lodo/summary/gcn_baseline_lodo_summary.json", "accuracy_mean"),
 ("P4",  "II", "Frequency features, timestep graph", 70.70,
  "empirical_studies/P04_P05_frequency_hybrid_features/results/P04_freq/lodo/summary/all_lodo_results.json",
  "graphsage_baseline_freq/accuracy_mean"),
 ("P5",  "II", "Hybrid features, timestep graph", 67.05,
  "empirical_studies/P04_P05_frequency_hybrid_features/results/P04_freq/lodo/summary/all_lodo_results.json",
  "gat_baseline_hybrid/accuracy_mean"),
 ("P6",  "II", "Sensor-as-node graph", 68.51, None, None),   # see NOTE_P6 below
 ("P7",  "II", "Domain-adversarial training", 70.73,
  "empirical_studies/P06_P09_sensor_graph_dann_backbone/results/P07_dann/lodo/summary/all_lodo_results.json",
  "dann_sensor_graph_sage/accuracy_mean"),
 ("P8",  "II", "Larger GraphSAGE configurations", 70.12,
  "empirical_studies/P06_P09_sensor_graph_dann_backbone/results/P08_backbone/lodo/summary/all_lodo_results.json",
  "dann_sage_cfgA/accuracy_mean"),
 ("P9",  "II", "Hybrid features, sensor graph", 73.05,
  "empirical_studies/P06_P09_sensor_graph_dann_backbone/results/P09_freqhybrid/lodo/summary/dann_sage_hybrid_lodo_summary.json",
  "accuracy_mean"),
 ("P10", "III","Statistical alignment between source datasets", 67.21,
  "empirical_studies/P10_statistical_alignment/results/P10_MultiSourceAlignment/phase1_combined_summary.json",
  "best_accuracy"),
 ("P11", "III","Temporal pooling: recurrent and attention", 73.11,
  "empirical_studies/P11_temporal_encoder/results/lodo/summary/dann_sage_hybrid_attn_lodo_summary.json", "accuracy_mean"),
 ("P12", "III","Dual-view encoder and per-frequency normalization", 72.16,
  "empirical_studies/P12_dual_view_norm/results/lodo/summary/dann_sage_p12_full_lodo_summary.json", "accuracy_mean"),
 ("P13", "III","Source data augmentation", 70.53,
  "empirical_studies/P13_source_augmentation/results/lodo/summary/dann_sage_p13_aug_strong_lodo_summary.json", "accuracy_mean"),
 ("P14", "III","Late fusion with a convolutional branch", 76.32,
  "empirical_studies/P14_gnn_convnet_late_fusion/run1_fusion/results/fusion_dg.json", "mean_fused_acc"),
 ("P15", "III","Adaptive batch normalization at test time", 75.05,
  "empirical_studies/P15_test_time_adaptation/results/fusion_tta.json", "mean_fused_acc"),
 ("P16", "III","SWAD with MixStyle", 74.84,
  "empirical_studies/P16_swad_mixstyle/results/fusion_swadmix.json", "mean_fused_acc"),
 ("P17", "III","Reference run, target unused", 76.88,
  "empirical_studies/P17_da_baseline/results/baseline_summary.json", "mean_fused_acc"),
 ("P18a","III","Transductive normalization", 76.25,
  "empirical_studies/P18a_transductive_norm/results/p18a_compare.json", "transductive/mean_acc"),
 ("P18b","III","Source-target CORAL alignment", 77.47,
  "empirical_studies/P18b_feature_alignment/results/p18b_seed_report.json", "aggregate/coral_l0.3/mean"),
 ("P21", "IV", "Prior-anchored Pearson-blend graph", 77.96,
  "01_generalization_model/P21_PearsonGraph/results/p21_seed_report.json",
  "aggregate/pearson_topk9_a0.5/mean"),
 ("P22", "V",  "Residual Chebyshev spectral convolution", 77.36,
  "empirical_studies/P22_residual_chebnet/results/p22_seed_report.json", "aggregate/chebnet_K2_b2/mean"),
 ("P23", "V",  "Pseudo-label self-training", 77.87,
  "empirical_studies/P23_pseudo_label/results/p23_seed_report.json", "aggregate/pl_t090_bal/mean"),
]

NOTE_P6 = (
 "P6 reports the best configuration of that experiment, which is the convolutional-only\n"
 "    arm without domain-adversarial training (68.51%); the sensor-graph arm of the same\n"
 "    experiment reached 67.94%, and reaches 70.73% once domain-adversarial training is\n"
 "    added, which is reported as P7. The runs without domain-adversarial training were\n"
 "    not saved as result files, so this row is quoted from the phase report rather than\n"
 "    recomputed here.")

TOL = 0.015


def dig(data, keypath):
    for part in keypath.split("/"):
        data = data[part]
    return float(data)


def as_percent(v):
    return v * 100 if v <= 1.0 else v


def collect():
    rows, ok_count, miss = [], 0, []
    for exp, phase, desc, reported, rel, key in ROWS:
        if rel is None:
            rows.append((exp, phase, desc, reported, None, "phase report"))
            continue
        path = os.path.join(REPO, rel)
        try:
            got = as_percent(dig(json.load(open(path)), key))
        except Exception as e:
            rows.append((exp, phase, desc, reported, None, f"unreadable: {type(e).__name__}"))
            miss.append(exp)
            continue
        match = abs(got - reported) <= TOL
        ok_count += match
        rows.append((exp, phase, desc, reported, got, "match" if match else "DIFFERS"))
    return rows, ok_count, miss


def main():
    rows, ok_count, miss = collect()
    print("=" * 96)
    print("Table 4.1 — rebuilt from the recorded result files")
    print("=" * 96)
    print(f"{'Exp.':<6}{'Phase':<7}{'Experiment':<52}{'Thesis':>8}{'Recorded':>10}  Status")
    print("-" * 96)
    for exp, phase, desc, reported, got, status in rows:
        got_s = f"{got:9.2f}" if got is not None else "        —"
        print(f"{exp:<6}{phase:<7}{desc[:50]:<52}{reported:7.2f}%{got_s}  {status}")
    print("-" * 96)
    checked = sum(1 for r in rows if r[4] is not None)
    print(f"{ok_count} of {checked} rows recomputed from recorded files match the thesis.")
    print(f"\nNOTE on P6:\n    {NOTE_P6}")
    print("\nP24 is a range (73.14-77.97%) over the storage-optimization variants;")
    print("run verify_results.py for those, and for the per-seed detail of P21.")
    return 1 if (ok_count != checked or miss) else 0


if __name__ == "__main__":
    sys.exit(main())
