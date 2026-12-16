# P18a — Transductive Normalization (first DA lever)

**Phase question:** does giving the model the *target's input statistics* (the cheapest
legitimate use of the unlabeled target pool) move the LODO-DA mean above the P17 lower
bound — especially on the hard folds (KuHar, WISDM)?

**The one change vs P17.** Nothing about the model, the training loop, or the labels
changes. The *only* difference is how inputs are normalized:

- **P17 baseline (DG-norm):** z-norm / Standardizer stats fit on **source-train only**.
- **P18a (transductive-norm):** the same stats fit on **source-train ∪ target-unlabeled**.

This is a principled, fit-time version of AdaBN. It uses the target's *features*, never
its labels, and model selection still happens on source-val — so it stays within the
LODO-DA protocol (`../PROTOCOL_DA_LODO.md`). It's the natural first rung because P15's
test-time AdaBN already showed target-statistic adaptation gives **KuHar +11pp** and
**WISDM +9pp** — but as a *test-time* hack it wrecked the easy folds. Doing it at fit
time, with the model trained on the same renormalized inputs, should keep the hard-fold
gain without that collateral damage. If it doesn't, we learn that cheaply and move on.

## Why this is the right first step

- **Cheap:** one run per condition — same compute as P17, no extra training cost.
- **Stable:** no adversarial term (we saw the GNN's val-acc swing wildly under DANN in
  P17), no second loss to balance. Pure input-statistics change.
- **Targeted:** it attacks exactly the failure mode — KuHar's feature distribution being
  far from the source pool.

## How to run (Colab)

`notebooks/Run_P18a_TransNorm_Colab.ipynb`, top to bottom:

1. Mount + setup (same as P17).
2. **DG-norm** dumps (the baseline arm) → `results/probs_dg/`.
3. **Transductive-norm** dumps (`--transductive_norm`) → `results/probs_tn/`.
4. **Compare** → side-by-side per-fold table, mean Δ, and the keep/revert gate.

Shell equivalent:

```bash
# baseline arm (DG-norm)
python -m da_baseline.gnn_predict     --data_path "$DATA_PATH" --targets all --epochs 100
python -m da_baseline.convnet_predict --data_path "$DATA_PATH" --targets all --epochs 100
# DA arm (transductive norm)
python -m da_baseline.gnn_predict     --data_path "$DATA_PATH" --targets all --epochs 100 --transductive_norm
python -m da_baseline.convnet_predict --data_path "$DATA_PATH" --targets all --epochs 100 --transductive_norm
# compare + gate
python da_baseline/run_compare.py
```

> Tip: if you already have trustworthy P17 baseline dumps, you can copy them into
> `results/probs_dg/` and skip re-running the baseline arm.

## Keep / revert gate (decided before the run)

**KEEP** transductive normalization and carry it into P18b **iff**:

- the **fused mean improves by ≥ +1.0pp** over the DG-norm arm, **and**
- **no single fold drops by > 2pp** (the recurring KuHar-collapse failure mode).

Otherwise **REVERT** — transductive norm alone isn't enough — and proceed to **P18b**
(CORAL / MMD feature alignment), which adapts representations, not just input scale.

`run_compare.py` prints the verdict and writes `results/p18a_compare.json`.

## Honesty note

This is still measured as +Δpp over the **P17 source-only lower bound (76.88%)**, under
the identical transductive LODO-DA protocol. It is **not** comparable to the DG numbers
from `P11_P16`. Per-fold GNN accuracy is noisy run-to-run (and KuHar's test set is only
144 windows) — if the gate verdict is borderline, seed-average 2–3 runs before deciding.
