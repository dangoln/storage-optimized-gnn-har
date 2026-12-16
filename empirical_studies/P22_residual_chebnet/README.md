# P22 — Residual ChebNet on Pearson-Weighted Edges

**Parent:** `../PROTOCOL_P20.md`. **Baseline:** the locked P21 winner —
`pearson_topk9_a0.5` + GraphSAGE, **78.10 ± 0.14%** (seeds 42/1/2).
**Inspiration:** Yang et al. 2024 (Mathematics 12:556) — ChebNet + residual blocks.

## The one lever

Swap the backbone GraphSAGE → **Residual ChebNet** (`gnn/models/res_chebnet.py`):
K-order Chebyshev spectral filters in residual blocks
(`h ← ReLU(BN(Cheb(h))) + h`, Yang Fig. 1). Graph construction is frozen at the
P21 winner (per-window Pearson, top-9, α=0.5 blend with physical prior).

**The new information ChebNet gets:** the blended |ρ| scores enter the Chebyshev
Laplacian as **true edge weights** (`data.edge_weight`) — P21 showed SAGE can only
use Pearson as topology, so this is the part of the paper's idea that was left on
the table. `--no_edge_weights` gives the binary-topology ablation to separate the
weight effect from the backbone effect.

Everything else frozen: per-node CNN encoder, edge-type embedding, DANN-over-sources,
hybrid features, mean-pool readout, ConvNet branch, fusion, splits,
selection-on-source-val. DG protocol (no target data).

## What's in this folder

| Path | Role |
|------|------|
| `gnn/` | P21 GNN codebase + `models/res_chebnet.py` (NEW); `data/pearson.py` and the loader gain `return_weights` / `data.edge_weight` support. |
| `p22/gnn_predict.py` | Per-fold trainer, `--backbone {sage,chebnet}`, `--K`, `--blocks`, `--no_edge_weights`. Dumps npz + `val_summary.json`. Resumable. |
| `p22/run_sweep.py` | STAGE A: 4 ChebNet configs at seed 42, winner on **source-val**. |
| `p22/run_seeds.py` | STAGE B: seeds 42/1/2 of the winner; copies the P21 winner cells as `base` (no baseline/ConvNet retraining). |
| `p22/run_report.py` | Seed-averaged fused report + KEEP/REVERT gate vs 78.10 ± 0.14%. |
| `notebooks/Run_P22_ResChebNet_Colab.ipynb` | End-to-end runner. Stage B **asserts** WINNER matches the Stage A source-val pick (guards against the P21 mix-up). |

## Sweep grid (Stage A)

| Config | K | Residual blocks |
|---|---|---|
| `K2_b2` | 2 | 2 |
| `K3_b2` | 3 | 2 |
| `K3_b3` | 3 | 3 |
| `K3_b4` | 3 | 4 (Yang depth) |

## Gate & decision

Seed-mean fused Δ ≥ **+1.0pp** vs 78.10 ± 0.14% AND no fold < −2pp.
KEEP → ChebNet replaces SAGE as the project backbone; run the `--no_edge_weights`
ablation to attribute the gain. REVERT → SAGE stays; record the spectral-vs-spatial
negative result in PROTOCOL_P20.

## Compute budget

Stage A ≈ 4 GNN-only 6-fold runs (~25 min each, T4). Stage B ≈ 2 more. Zero ConvNet
training; zero baseline retraining. Per-epoch logs on every run.
