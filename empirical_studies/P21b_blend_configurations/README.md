# P21b — Blend Sweep (extended study of P21 graph construction)

**Parent:** P21_PearsonGraph (not modified). **Protocol:** DG, source-only LODO, same P9 GNN recipe,
same frozen ConvNet branch and fusion as P21. **Decision rule:** `DECISION_RULE.md` (set before running).

## Why
Edge score: `score = α·|ρ| + (1−α)·1[physical prior]`, top-k pairs kept per window.
At α = 0.5, physical pairs score ≥ 0.5 and non-physical ≤ 0.5. With exactly 9 physical pairs and
k = 9, the selected graph is **always** the physical graph (P21 logs: every physical pair kept in
100 % of windows). Any α < 0.5 gives the same graphs as α = 0.5, so it is not tested. Above 0.5, a
non-physical pair replaces a physical one only when `|ρ_non-phys| − |ρ_phys| > (1−α)/α`
(0.67 at α = 0.6, 0.25 at α = 0.8).

## Grid
| Config | k | α | Status | What Pearson does |
|---|---|---|---|---|
| topk9_a0.5 | 9 | 0.5 | P21 locked, reused | nothing — physical graph |
| topk6_a1.0 / topk9_a1.0 / topk12_a1.0 | 6/9/12 | 1.0 | P21, reused | fully data-driven |
| **topk12_a0.5** | 12 | 0.5 | NEW | 9 physical + 3 strongest non-physical pairs |
| **topk9_a0.6** | 9 | 0.6 | NEW (skipped if swap check < 2 %) | rare swaps |
| **topk9_a0.8** | 9 | 0.8 | NEW | frequent swaps |
| **topk12_a0.8** | 12 | 0.8 | NEW | frequent swaps + 3 extra edges |
| topk12_a0.6 | 12 | 0.6 | optional (only if it differs from topk12_a0.5) | ≈ topk12_a0.5 |

## Run (Colab)
Copy this whole folder (including `results/`) to
`/content/drive/MyDrive/Thesis/SO_Experiments/DAGHAR/P20_GraphRevival_DG/P21b_BlendSweep`
and run `notebooks/Run_P21b_BlendSweep_Colab.ipynb` top to bottom. The notebook also accepts the
parent folder spelled `P20_GraphRevivalDG`. Data: `/content/drive/MyDrive/HAR-Datasets/DAGHAR/standardized_view`.

| Step | Time (T4) |
|---|---|
| Sanity check (must print 77.96 ± 0.21 %) | seconds |
| Swap check (CPU) | ~5–10 min |
| Smoke test | ~3 min |
| Stage A: 3–4 configs × seed 42 | ~25 min each |
| Stage B: 4 more seeds of the best new config | ~1.5–2 h |
| Report, Wilcoxon, macro-F1 | seconds |

Everything is resumable per fold — after a disconnect, re-run the mount/setup cells and the cell that stopped.

## Files
| Path | Role |
|---|---|
| `gnn/` | P21 GNN codebase, unchanged copy |
| `p21b/configs.py` | Grid definition (reference + new configs) |
| `p21b/swap_check.py` | Step 0: how much each config changes the graph (no training) |
| `p21b/gnn_predict.py` | P21 `gnn_predict.py`, logic unchanged (root path renamed only) |
| `p21b/run_sweep.py` | Stage A: new configs at seed 42; ranks all 8 on source-val |
| `p21b/run_seeds.py` | Stage B: 5 seeds of the best new config |
| `p21b/run_report.py` | Seed-averaged report, decision rule R1–R3, exact Wilcoxon |
| `p21b/full_metrics.py` | Macro precision / recall / F1 (fused, w = 0.6) |
| `results/sweep/` | Reused P21 cells: `base_s*` (5), `pearson_topk9_a0.5_s*` (5), `pearson_topk9_a1.0_s*` (3) + new Stage B cells |
| `results/sweep_cfg/` | Reused P21 Stage A dumps (4) + new Stage A dumps |
| `results/reference_p21/` | P21 JSON reports, for provenance |
| `_to_delete/` | Stray local files (a `.bak`, a `.DS_Store`, a test report, a pycache) — safe to delete; no need to copy to Drive |

## Outputs to share after the run
`results/p21b_swap_check.json`, `results/p21b_sweep_winner.json`, `results/p21b_seed_report.json`,
`results/p21b_full_metrics_<label>.json`, and the executed notebook.
