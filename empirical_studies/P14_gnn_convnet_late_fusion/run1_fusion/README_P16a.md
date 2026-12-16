# P16(a) — GNN + ConvNet Late Fusion

**Goal:** test whether combining the two best models as a *system* jumps the LODO mean toward the
80% target. P11–P13 showed no single-model, train-time change beats the P9 GNN (73.05%); fusion is the
one remaining high-probability lever in the plan.

**Method:** late fusion by probability averaging. Each model is trained per LODO fold and predicts
per-sample probabilities on the held-out target test set; the two probability vectors are averaged:

```
P_fused = w · P_gnn + (1 − w) · P_convnet      # w swept over {0, 0.3, …, 0.7, 1.0}
```

- **GNN** = P9 best: DANN + GraphSAGE + hybrid features (sensor graph, mean-pool, per-channel norm).
- **ConvNet** = your DeepConvLSTM replication, frequency `run2_nohann` recipe (log magnitude, no Hann
  window, val-accuracy selection) — the ~74% best.

The two models are complementary per fold (ConvNet wins RealWorld-Thigh and WISDM; the GNN wins UCI),
which is what makes fusion worth trying.

---

## How it is built (and why it’s reliable)

The GNN and ConvNet are two separate codebases with conflicting top-level packages. To fuse them
safely, each runs in its **own subprocess** with only its own code on the path, and dumps probabilities
to disk; a pure-numpy fusion step then averages them:

| File | Role |
|------|------|
| `gnn/` | The P9 GNN codebase (reproduces P9 by default — P11/P12/P13 features are off). |
| `convnet/` | Your DeepConvLSTM project (DAGHAR ConvNet replication). |
| `fusion/gnn_predict.py` | Trains the GNN per fold → `results/probs/gnn_<target>.npz` (probs + labels). |
| `fusion/convnet_predict.py` | Trains the ConvNet per fold → `results/probs/convnet_<target>.npz`. |
| `fusion/run_fusion.py` | Loads both, **asserts alignment** (same windows, same order), sweeps `w`, reports per-fold + mean + oracle, saves `results/fusion_summary.json`. |

**Alignment guarantee:** both models load the same target `test.csv` with `shuffle=False`, so the
per-sample order is identical. `run_fusion.py` hard-asserts the two label vectors are equal before
fusing — if anything is misaligned it stops with a clear error rather than producing a wrong number.

Metric: accuracy and **macro-F1 over present classes** (so WISDM’s 4-of-6 classes are handled correctly).

---

## How to run

Open **`notebooks/Run_P16a_Fusion_Colab.ipynb`** and run top to bottom:

1. Mount & paths (set `PROJECT_PATH`).
2. `setup_colab.py` — installs PyG, verifies data (case-insensitive). Re-run first if Colab restarts.
3. **Smoke test** — 1 fold / 2 epochs each, then fuse: confirms both pipelines run and align.
4. **GNN dump** — all 6 folds (~30–40 min).
5. **ConvNet dump** — all 6 folds (~30–40 min).
6. **Fuse + report** — the per-fold table, best weight, and verdict vs P9 / 80%.

```bash
!python -m fusion.gnn_predict     --data_path "$DATA_PATH" --targets all --epochs 100   # or: python fusion/gnn_predict.py
!python -m fusion.convnet_predict --data_path "$DATA_PATH" --targets all --epochs 100
!python fusion/run_fusion.py
```

The probability dumps are saved per fold, so a crashed/restarted run resumes without redoing finished folds.

---

## What to expect / decision

From the P1–13 gap analysis, the per-fold oracle ceiling of {GNN, ConvNet} is ~75%, so a realistic
fused mean is **~74–76%** — a few points over P9, but most likely **short of 80%**. This run produces the
actual number. Read it as:

- **≥ ~75–77%** → fusion is the project’s best result; lock it in as the deliverable accuracy and
  return to the Storage-Optimization contribution against the revised gate.
- **No gain over P9** → the two models are less complementary than expected on these folds; report and move on.

Either way, P16(a) is a *system*, not a pure GNN — note that distinction when reporting.
