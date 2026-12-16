# P21b — Pre-registered decision rule

Written 2026-10-22, **before any P21b training run**. Not to be changed after results are seen.

## Reference
Locked P21 model: Pearson blend, α = 0.5, top-9 → **77.96 ± 0.21 %** fused, 5 seeds {1, 2, 3, 5, 42}.
At these settings the selected graph is always the fixed physical 9-edge graph (the Pearson term never
changes an edge), so the reference is effectively "physical 9-edge graph + GraphSAGE + DANN + ConvNet fusion".

## Selection (protocol-clean, unchanged from P21)
Stage A ranks configs on **mean source-validation accuracy at seed 42**. Target-test accuracy is printed
for the record only and is never used to choose. The best NEW config by source-val goes to Stage B
(5 seeds, same frozen ConvNet probabilities, same fusion convention as P21).

## A NEW config replaces the locked P21 model only if ALL three hold
| Rule | Condition |
|---|---|
| R1 | It beats the locked config on Stage A mean source-val accuracy (seed 42) |
| R2 | Its 5-seed fused mean ≥ 77.96 % + **0.5 pp** (i.e. ≥ 78.46 %) |
| R3 | On **every** LODO fold, its 5-seed fused mean ≥ the locked model's on that fold |

The exact paired Wilcoxon signed-rank test (n = 6 folds) is reported alongside, vs the locked model
and vs the fully connected base. With n = 6, the smallest attainable two-sided p is 0.031, which needs
all six folds to move in the same direction.

## Outcomes
- **All of R1–R3 pass → ADOPT.** The new config becomes the final model; P24 (SO framework) is re-run
  on it; thesis numbers and the graph-construction description are updated.
- **Any rule fails → KEEP P21 LOCKED.** P21b is reported in Ch. 4 as a graph-construction ablation
  (how much Pearson changes the graph vs accuracy). No P24 re-run.

Either way, the thesis description of the final graph is corrected: at α = 0.5, top-9, the blend
reduces to the physical prior graph.
