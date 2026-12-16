# P23 — Pseudo-Label Self-Training (transductive LODO-DA)

**Parent:** `../PROTOCOL_P20.md`. **Baseline:** P21 winner — Pearson topk9 α0.5 +
SAGE, **78.10 ± 0.14%** (DG). **Protocol:** P17 transductive LODO-DA — the target's
unlabeled train split is available; target labels never touch training or selection.

## The lever

Teacher-student self-training, the protocol-legal analogue of Yang et al.'s
1%-labeled fine-tuning (where their real cross-domain gains came from):

1. **Teacher** = P21-winner recipe, source-only, predicts on the target-unlabeled pool.
2. **Pseudo-labels** = confidence threshold τ + optional **median class balance**
   (per predicted class, cap at the median per-class count, top-confidence first) —
   guards against confident-but-wrong floods into classes the target lacks
   (the WISDM 4-of-6-class trap).
3. **Student** = fresh model (reduces confirmation bias), trained on
   source ∪ pseudo-labeled target. PL samples carry `domain=-100` and are **masked
   out of the DANN-over-sources domain loss** (the target is not a source domain).
4. Selection on source-val, as always.

Why this can work where alignment failed: CORAL/MMD/DANN-target match feature
*moments*; self-training exploits target *decision structure* — different failure modes.

## What's in this folder

| Path | Role |
|------|------|
| `gnn/` | P21 GNN codebase; one change — the DANN trainer masks `domain < 0` samples out of the domain loss. |
| `p23/common.py` | Shared config (P21 winner, frozen) + train/predict helpers. |
| `p23/teacher_predict.py` | Per-seed teacher; dumps `tu_<target>.npz` (target-unlabeled probs; true labels stored for DIAGNOSTICS only) + test probs. Cached/reused across configs. |
| `p23/student_predict.py` | PL selection (`--tau`, `--balance`) + fresh student; dumps test probs, **source-val probs** (`gnn_val_*.npz`, unlocks P24 learned fusion), `pl_stats.json` (coverage / per-class counts / diagnostic precision). |
| `p23/run_sweep.py` | STAGE A: 1 teacher + 4 student configs at seed 42, winner on **source-val**. |
| `p23/run_seeds.py` | STAGE B: seeds 42/1/2 of the winner; copies P21 winner cells as `base`. |
| `p23/run_report.py` | Seed-averaged gate vs 78.10 ± 0.14%, with the DG-vs-DA protocol labels printed. |
| `notebooks/Run_P23_PseudoLabel_Colab.ipynb` | End-to-end runner (smoke → Stage A → Stage B → report); WINNER cell asserts against the recorded source-val pick. |

## Sweep grid (Stage A)

| Config | τ | Balance |
|---|---|---|
| `t090_bal` | 0.90 | median (expected sweet spot) |
| `t095_bal` | 0.95 | median (stricter) |
| `t090` | 0.90 | none (balance ablation) |
| `t080_bal` | 0.80 | median (higher coverage) |

## Gate & honesty

Seed-mean fused Δ ≥ **+1.0pp** vs 78.10 ± 0.14% AND no fold < −2pp.
`base` is a DG number; `pl_*` are transductive-DA numbers — always labeled as such
(P17 honesty rule). KEEP → first successful DA lever (P24: second PL round or
learned fusion). REVERT → the DA rung is closed across both families
(alignment + self-training); pivot to the P23+ backlog.

## Compute budget

Stage A ≈ 5 GNN runs (~2 h, T4); Stage B ≈ 4 more (~1.5–2 h). Teachers are cached
per seed and shared across configs. Zero ConvNet/baseline retraining. Per-epoch logs.
