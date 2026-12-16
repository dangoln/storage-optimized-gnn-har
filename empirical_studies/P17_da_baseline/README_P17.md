# P17 — DA Source-Only Baseline (LODO-DA lower bound)

**Scope of this phase (one change):** stand up the transductive **LODO-DA** benchmark
and lock its **lower bound**. We do NOT add any adaptation method here — that is P18.
P17 only (a) builds the target-unlabeled plumbing both models will need, and (b) runs
the project-best hybrid **source-only** to establish the number every future UDA method
is measured against.

Read **`../PROTOCOL_DA_LODO.md`** first — it defines the setting, the leakage rules,
and the DA-vs-DG honesty rule. The short version: in P17+ the target's *unlabeled*
train split is available during training; **target labels are never used** for training
or model selection.

---

## What's in this folder

| Path | Role |
|------|------|
| `gnn/` | The P9 GNN codebase (DANN-over-sources + GraphSAGE + hybrid features). Unchanged except the loader now optionally builds the **target-unlabeled** pool. |
| `convnet/` | The DeepConvLSTM replication (run2_nohann freq recipe, ~74%). Loader + trainer updated for target-unlabeled plumbing and throttled logging. |
| `da_baseline/gnn_predict.py` | Trains the GNN per fold **source-only**, dumps `results/probs/gnn_<target>.npz`. Full training logs every `--log_every` epochs. |
| `da_baseline/convnet_predict.py` | Same for the ConvNet → `results/probs/convnet_<target>.npz`. |
| `da_baseline/run_baseline.py` | Fuses the two (probability averaging, weight sweep), prints the per-fold table + the **DA lower bound**, saves `results/baseline_summary.json`. |
| `setup_colab.py` | Installs PyG, verifies the DAGHAR data path (case-insensitive). |
| `notebooks/Run_P17_DA_Baseline_Colab.ipynb` | End-to-end Colab runner with smoke test, plumbing check, full logs. |

**Carried forward from P16a unchanged:** both model recipes, the subprocess isolation
(GNN and ConvNet have conflicting top-level packages, so each runs with only its own
code on `sys.path`), and the hard **alignment assert** in the fusion step (both models
predict on the same target test windows in the same order, or it stops).

**What's new in P17:**
- `load_target_unlabeled` (GNN) / `with_target_unlabeled=True` (ConvNet) load the
  target `train` split as an **unlabeled** pool, normalized with **source-train stats**
  (so the baseline is numerically identical to DG). In P17 it is loaded and its size
  reported on every fold, but **not used for training** — P18 consumes it.
- Training logs print every 5 epochs by default (`--log_every`): GNN logs
  activity/domain loss, lambda, train acc, val loss/acc; ConvNet logs train/val
  loss + acc + macro-F1. Best-epoch markers (`*`) always print.

---

## How to run (Colab)

Open `notebooks/Run_P17_DA_Baseline_Colab.ipynb` and run top to bottom:

1. Mount Drive, set `PROJECT_PATH` and `DATA_PATH`.
2. `setup_colab.py` — installs PyG, verifies data.
3. **Smoke test** — 1 fold / 2 epochs each side, then fuse: confirms both pipelines
   run, the target-unlabeled pool loads, and the two prob dumps align.
4. **GNN dump** — all 6 folds (source-only).
5. **ConvNet dump** — all 6 folds (source-only).
6. **Fuse + report** — per-fold table, best weight, the DA lower bound.

Or from a shell:

```bash
python -m da_baseline.gnn_predict     --data_path "$DATA_PATH" --targets all --epochs 100 --log_every 5
python -m da_baseline.convnet_predict --data_path "$DATA_PATH" --targets all --epochs 100 --log_every 5
python -m da_baseline.run_baseline
```

Prob dumps are per fold, so a crashed/restarted run resumes without redoing finished folds.

---

## What to expect / gate

The source-only fused mean should land near the **P16a DG fusion (76.3%)** — that is
the point. Read it as:

- **≈ 75–77%** → lower bound confirmed and reproducible. Proceed to **P18** (DANN
  target-align / CORAL / MMD), reported as +Δpp over this number.
- **Materially different from 76%** → investigate the protocol/plumbing before adding
  any adaptation (a baseline that doesn't reproduce DG means something leaked or broke).

Per-fold GNN accuracy swings ±~10pp run-to-run on GPU (non-determinism noted in P16a);
seed-average across a few runs before treating any single fold number as final.

> Reminder: this number is a **lower bound, not a DA result**. DA numbers are not
> comparable to DG numbers from other folders. See `PROTOCOL_DA_LODO.md`.
