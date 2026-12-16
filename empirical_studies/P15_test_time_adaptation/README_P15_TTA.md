# P15 — Test-Time Adaptation (TTA) on the Fusion

**Goal:** the last lever with a real chance of 80%. The combiner study (on the P16a dumps) showed that
reweighting the GNN + ConvNet tops out at ~75.7% while the oracle is 83.9% — the gap is *selection under an
unseen domain*, which fixed combiners can't close. TTA attacks the domain gap directly by adapting to the
**unlabeled target** at inference.

## ⚠️ Reporting caveat (important)

This is **test-time domain ADAPTATION, not domain generalization.** It uses the target's unlabeled windows
at inference, so it is a *different, easier* problem setting than the pure-DG results (P1–P16a). It must be
reported as a **separate number**, never merged with the 75.7% pure-DG fusion. The notebook always reports
both: `gnn_dg` (pure DG, honest baseline) and `gnn_tta` (adapted).

## What it does

- **AdaBN** (primary, parameter-free): recompute the GNN's BatchNorm running statistics on the target's
  unlabeled windows before predicting. Classic, robust TTA; tends to help most exactly where the source/target
  feature statistics differ most — i.e. KuHar.
- **TENT** (optional, `--tent`): minimize prediction entropy on the target, updating only BN affine params.
- The **ConvNet has no BatchNorm**, so AdaBN doesn't apply to it; it stays as-is. We adapt the GNN (the weaker,
  most shift-sensitive side) and re-fuse with the unchanged ConvNet.

The GNN is trained **once per fold**, then both the no-adapt (`gnn_dg_*`) and AdaBN (`gnn_tta_*`)
probabilities are dumped — so the DG-vs-TTA comparison costs no extra training.

| File | Role |
|------|------|
| `fusion/gnn_predict_tta.py` | Train GNN per fold → dump `gnn_dg_*` (DG) and `gnn_tta_*` (AdaBN) [+ `gnn_tent_*` with `--tent`]. |
| `fusion/convnet_predict.py` | ConvNet (run2_nohann), unchanged → `convnet_*`. |
| `fusion/run_fusion.py` | `--gnn_prefix {gnn_dg, gnn_tta}` selects which GNN probs to fuse with the ConvNet; asserts alignment; sweeps weights; reports per-fold/mean/oracle. |

## How to run

Open **`notebooks/Run_P15_TTA_Colab.ipynb`**: setup → smoke (1 fold) → ConvNet dump → GNN-TTA dump →
fuse DG vs TTA + verdict. The final cell prints the GNN-alone DG→AdaBN change (watch KuHar), the
DG-fusion vs TTA-fusion means, the oracle, and whether TTA reaches 80%.

```bash
!python -m fusion.convnet_predict   --data_path "$DATA_PATH" --targets all --epochs 100
!python -m fusion.gnn_predict_tta   --data_path "$DATA_PATH" --targets all --epochs 100   # add --tent for TENT
!python fusion/run_fusion.py --gnn_prefix gnn_dg  --label "Pure-DG fusion"  --out results/fusion_dg.json
!python fusion/run_fusion.py --gnn_prefix gnn_tta --label "TTA fusion (DA)" --out results/fusion_tta.json
```

## What to expect / decision

- **TTA fusion ≥ ~80%** → you have an 80% number — but it is a **DA** result. Report it explicitly as
  "with test-time adaptation", alongside the 75.7% pure-DG fusion, and you've reached the target under that
  (clearly stated) setting.
- **TTA fusion ~76–79%** → still the project best; report DG (75.7%) and TTA (this) as the two headline numbers,
  then return to the Storage-Optimization contribution.
- **No gain** → AdaBN/TENT don't transfer here; the pure-DG fusion (75.7%) stands as the final accuracy result.

Either way: the pure-DG story (≤ 75.7%) is unchanged — TTA is an *additional*, separately-reported result.
