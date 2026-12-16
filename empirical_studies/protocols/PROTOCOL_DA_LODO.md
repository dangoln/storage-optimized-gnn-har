# LODO-DA Protocol — Transductive Domain Adaptation on DAGHAR

This document defines the evaluation protocol for the P17+ phases. Read it before
running anything, and cite it in the thesis when reporting DA numbers. It exists to
prevent the single most damaging mistake we could make here: **comparing DA numbers
to DG numbers as if they were the same task.**

---

## 1. The setting: what changes vs the old DG work (P1–P16)

Everything up to P16 was **Domain Generalization (DG)**: for each LODO fold the target
dataset was *completely invisible* during training. We confirmed the DG ceiling
empirically — P9 pure-GNN = 73.05%, P16a GNN+ConvNet late fusion = 76.32%, oracle
~84% but unreachable by any leakage-free DG combiner. 80%+ is not achievable in DG on
DAGHAR.

P17 onward is **Unsupervised Domain Adaptation (UDA)**, specifically **transductive
multi-source UDA** under a Leave-One-Dataset-Out split. The only thing that changes
from DG is that the target's **unlabeled** data is now available during training:

| | Source labels | Source data | Target data (unlabeled) | Target labels |
|---|:---:|:---:|:---:|:---:|
| **DG (P1–P16)** | ✅ train | ✅ train | ❌ never seen | ❌ test only |
| **DA / UDA (P17+)** | ✅ train | ✅ train | ✅ **train (no labels)** | ❌ test only |

For each fold with target dataset `D`:

- **Source-train** = concat of the 5 non-`D` datasets' `train` splits (labeled).
- **Source-val** = concat of the 5 non-`D` datasets' `validation` splits (labeled) →
  **model selection only** (early stopping / best-epoch).
- **Target-unlabeled** = `D`'s own `train` split, **labels withheld** → used by the
  adaptation objective (DANN target-alignment / CORAL / MMD / contrastive).
- **Target-test** = `D`'s `test` split → **final evaluation only**.

This is a standard, accepted protocol (it is exactly what DANN, CORAL, MMD, MSDA were
designed for). It is fair.

---

## 2. Non-negotiable rules (no leakage, honest numbers)

1. **Target labels are never used for training or model selection.** The target
   `train` split is consumed as features only. Target `test` labels touch nothing but
   the final metric. (The loaders keep target labels in memory for optional
   diagnostics; the training code must never read them.)
2. **Model selection stays on source-val.** We do NOT select epochs/hyperparameters on
   the target — that would be (semi-)supervised DA, a different and weaker claim.
3. **One change per phase, with a written keep/revert gate.** Same discipline that
   carried P1–P16. Fixed **seed 42**. Per-fold accuracy **and macro-F1 over present
   classes only** (WISDM has 4 of 6 classes).
4. **Report DA as a delta over the DA lower bound, not over DG.** See §4.
5. **Normalization.** The P17 baseline normalizes the target-unlabeled pool with
   *source-train* stats, so the baseline is numerically identical to DG. From P18,
   including target-unlabeled in the normalization statistics is permitted (it is a
   legitimate transductive operation) — but if we do, we note it explicitly as part of
   the method, and keep it consistent across compared methods.

---

## 3. The honesty rule (write this in the thesis)

**A DA accuracy does NOT "beat" a DG accuracy. They are different problems.**

We must never write "we improved DAGHAR LODO from 76% to 85%." A reviewer will catch
it instantly: the 85% had access to unlabeled target data that the 76% did not. The
correct framing is:

> "Under identical model and LODO protocol, we quantify how much *unlabeled target
> access* buys over domain generalization: DG fusion = 76.3%; UDA = XX.X%."

The DG results (P9 / P16a) are kept in the thesis as the **lower-bound baseline in the
DA setting** (= the P17 source-only number), which makes the DG-vs-DA gap the central,
honest contribution.

---

## 4. The benchmark ladder (how every result is reported)

For each method, report the per-fold and mean target-test accuracy + macro-F1, plus
the delta over the rung below it:

```
  Rung 0  Source-only LOWER BOUND ............ P17   (≈ DG fusion, ~76%)   <-- baseline
  Rung 1  Classic UDA (DANN-align/CORAL/MMD) .. P18   (first expected jump)
  Rung 2  + (graph) contrastive pretraining ... P19   (representation gain)
  Rung 3  Storage-optimized DA model .......... P20   (accuracy vs storage)
```

Headline numbers are always "Rung k acc, and +Δpp over Rung 0 (source-only)".

---

## 5. Phase roadmap

- **P17 — DA benchmark + protocol + source-only baseline (THIS phase).**
  Establish the transductive plumbing (target-unlabeled loaders, both models) and run
  the hybrid GNN+ConvNet **source-only** to lock the lower bound. Expected ~76%.
  *Deliverable: the folder + this protocol + the lower-bound number.*

- **P18 — classic UDA baselines.** Repurpose the existing DANN head from
  source-vs-source (DG) to source-vs-target (DA); add CORAL and MMD feature-alignment.
  Run on the hybrid. This is where the first real gain is expected.
  *Gate: keep methods that beat Rung 0 on the mean without collapsing KuHar.*

- **P19 — (graph) contrastive pretraining.** Pretrain the encoder on the
  source+target unlabeled pool to learn domain-invariant motion representations, then
  fine-tune the classifier. Only pursued if P18 leaves a gap worth closing.

- **P20 — Storage Optimization on the best DA model.** Quantize / prune / compress the
  winning DA model; report the storage-vs-accuracy trade-off. Keeps the thesis's SO
  identity as a clean, scoped final contribution.

---

## 6. Realistic expectations

Mid-80s mean is a good, achievable DA target; **90% is optimistic** — KuHar (the most
dissimilar domain) will likely still floor the mean. Encouraging prior signal: in the
DG TTA run (P15), crude target-statistics adaptation (AdaBN) gave KuHar **+11pp** and
WISDM **+9pp** — it only failed because it hurt the easy folds *at test time*. Proper
UDA aligns *during* training while preserving source accuracy, so it should capture
KuHar's gain without that collateral damage. That is the mechanistic reason to expect
DA succeeds where DG plateaued.
