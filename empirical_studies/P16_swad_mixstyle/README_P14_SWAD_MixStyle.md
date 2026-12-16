# P14 — SWAD + MixStyle (final bounded supervised DG sweep)

**Goal:** the agreed *last* cheap supervised attempt at 80%. TTA (P15) didn't help; combiner tweaks are
exhausted. SWAD and MixStyle are two well-proven, near-free domain-generalization methods not yet tried.

**Baseline:** ~76% pure-DG GNN+ConvNet fusion (P16a). DAGHAR SOTA ~77–78%.

**This is pure domain generalization** — no target data is used in training or model selection — so the
result is directly comparable to the 76% fusion (unlike the P15 TTA result).

## The two methods (applied to the GNN, then re-fused with the unchanged ConvNet)

- **SWAD** (dense Stochastic Weight Averaging): after a burn-in (back half of training), the GNN's weights
  are snapshotted each epoch and averaged; BatchNorm statistics are then recomputed on the **source-train**
  set for the averaged weights. Flatter minima are known to generalize better across domains. Implemented in
  `fusion/gnn_predict_dg.py`.
- **MixStyle** (`gnn/models/sensor_graph.py`, `MixStyle1d`): during training only, mixes per-sample feature
  statistics (mean/std over time) across the batch, so the encoder can't rely on domain-specific style.
  Config-gated (`mixstyle`, default off → reproduces P9).

| File | Change |
|------|--------|
| `gnn/models/sensor_graph.py` | New `MixStyle1d`; applied in `CNN1DEncoder` after the conv stack (train-only), wired via `mixstyle*` config. |
| `gnn/utils/config.py` | `mixstyle` (False), `mixstyle_p` (0.5), `mixstyle_alpha` (0.1). |
| `fusion/gnn_predict_dg.py` | **New** — train GNN with SWAD (+ `--mixstyle`), BN-recalibrate on train, dump `gnn_swadmix_*`. |
| `fusion/run_fusion.py` | Reused; `--gnn_prefix gnn_swadmix` fuses the new GNN with the ConvNet. |

## How to run

Open **`notebooks/Run_P14_SWAD_MixStyle_Colab.ipynb`**:
1. Mount & paths.
2. `setup_colab.py`.
3. **Reuse** the P15 `gnn_dg_*` (DG baseline) and `convnet_*` dumps (copied in — no retraining).
4. Smoke test (1 fold).
5. Train SWAD+MixStyle GNN, all 6 folds (`gnn_swadmix_*`). ~30–40 min.
6. Fuse baseline (`gnn_dg`) vs SWAD+MixStyle (`gnn_swadmix`) and compare to 80%.

```bash
!python -m fusion.gnn_predict_dg --data_path "$DATA_PATH" --targets all --epochs 100 --mixstyle
!python fusion/run_fusion.py --gnn_prefix gnn_swadmix --label "SWAD+MixStyle fusion" --out results/fusion_swadmix.json
```

To isolate the methods: drop `--mixstyle` for SWAD-only; `--prefix gnn_swad` to keep the files separate.

## Decision (the hard stop)

This is the final supervised sweep regardless of outcome:
- **≥ ~78–80%** → excellent; that's the headline pure-DG result. Seed-average it and write up.
- **~76–77% (most likely)** → confirms the ceiling; lock in the ~76% fusion as the result and **pivot to the
  Storage-Optimization contribution** (the thesis's actual novelty) against a reachable ~75–77% gate.
- **No gain** → same conclusion: consolidate and pivot.

Per the agreement: if this doesn't crack ~78%, we stop chasing accuracy and move to SO — not to SSL.
