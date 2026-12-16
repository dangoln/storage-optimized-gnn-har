# Where each reported result comes from

Every table and figure of the thesis, and the file that produces it. Paths are
relative to the repository root. Table and figure numbers follow the submitted
version of the thesis.

`verify_results.py` checks the entries marked **verified** automatically.

---

## Chapter 4 — the final generalization model

| Thesis item | Produced by | Result file |
|---|---|---|
| Five-seed LODO accuracy, 77.96% ± 0.21 **(verified)** | `01_generalization_model/P21_PearsonGraph/p21/run_report.py` | `.../results/sweep/<config>_s<seed>/{gnn,convnet}_<target>.npz` |
| Table 4.10 — source-validation accuracy of candidate graph constructions | `.../p21/run_sweep.py` | `.../results/p21_sweep_winner.json`, `.../results/sweep_cfg/` |
| Table 4.11 — five-seed LODO accuracy of the graph constructions | `.../p21/run_report.py` | `.../results/p21_seed_report.json` |
| Table 4.12 — per-target results, fully connected and prior-anchored **(verified)** | `.../p21/run_report.py` | `.../results/p21_seed_report.json` (`fold_mean`) |
| Figure 4.3 — per-target accuracy of the two graphs | `.../p21/seeds_comparison_viz.py` | `.../results/p21_seed_report.json` |
| Figure 4.4 — confusion matrix of the final system | `.../p21/run_report.py`, `.../p21/gnn_predict.py` | per-fold `.npz` probabilities |
| Macro precision, recall and F1 of the final system | `.../p21/run_report.py` | `.../results/p21_full_metrics.json` |

The fusion weight is chosen per seed as the single shared weight that maximizes
that seed's mean over the six folds, from the fixed grid in `run_report.py`. The
convolutional branch is frozen: its probabilities come from
`01_generalization_model/ConvNet_Branch_Frozen/B_Frozen_Predictions_P18b_SourceOnly/`
and are never retrained by the fusion.

## Chapter 4 — the storage optimization study

| Thesis item | Produced by | Result file |
|---|---|---|
| Table 4.14 — retrain-based variants, accuracy and storage **(verified)** | `02_so_framework/P24_SO_Compression/p24/seed_report_5.py` | `.../results/p24_seed_report_5.json` |
| Table 4.15 — weight compression of the full backbone | `.../p24/compress_eval.py` | `.../results/p24_compression_report.json` |
| Table 4.16 — edge-selection policies at nine edges | `.../p24/edge_budget_multiseed.py` | `.../results/p24_edge_budget_multiseed.json` |
| Figure 4.5 — edge-selection policies at nine, six and three edges | `.../p24/edge_curve.py` | `.../results/p24_edge_curve.json` |
| Figure 4.6 — storage–generalization trade-off **(verified)** | `.../p24/thesis_pareto_figure_v2.py` | `.../results/p24_pareto_points.csv` |
| Combined operators | `.../p24/combined_axis.py` | `.../results/p24_combined_axis.json` |
| Macro precision, recall and F1 of the variants | `.../p24/so_metrics_recompute.py` | `.../results/p24_so_metrics_summary.json` |

Storage is measured on the graph branch only, because the convolutional branch
is frozen and identical at every operating point.

## Chapter 4 — the experiments behind the final system

`empirical_studies/README.md` maps every row of Table 4.1 to its folder. Each
folder keeps its own code and its recorded result files, so any figure in that
table can be traced to the run that produced it.

## Chapter 4 — the earlier storage-optimization measurements

Table 4.3, the storage-optimization operators of Phase I, comes from
`empirical_studies/P01_so_operators_ucihar/` and
`empirical_studies/P02_same_pipeline_daghar/`.

## Chapter 3 — dataset figures

Figures 3.1 and 3.2, the exploratory analysis of the benchmark, come from the
analysis scripts in `empirical_studies/P03_lodo_baseline/`.

---

## A note on numbers found elsewhere in the folder history

The canonical accuracy of the final model is **77.96% ± 0.21 over five seeds**,
which is what `verify_results.py` recomputes and what the thesis reports. An
earlier three-seed figure of 78.10% appears in some internal working notes that
predate the five-seed confirmation. It is superseded and is not used anywhere in
this repository or in the thesis.
