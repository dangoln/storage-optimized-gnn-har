# P20 — Graph Revival (Yang-GDA-Inspired) — Umbrella Protocol

**Status:** Active umbrella for the post-DA era (supersedes P17–P19 LODO-DA line).
**Created:** 2026-06-10
**Inspiration:** Yang et al. 2024, *"Domain Adaptation for Sensor-Based HAR with a Graph Convolutional Network"*, Mathematics 12(4):556 (GDA model).

---

## 1. Why P20 exists

P17–P18b established that transductive LODO-DA levers (TransNorm, CORAL, MMD) do **not** beat the source-only baseline on DAGHAR:

| Reference numbers (seed-averaged, seeds 42/1/2) | Fused acc % |
|---|---|
| P17/P18b source-only baseline | **76.87 ± 1.07** |
| P14 DG fusion | 76.32 |
| Oracle (per-fold best) | ~85.4 |
| Best GNN branch alone (DANN-SAGE, P6/P7) | 70.73 |
| ConvNet branch alone | ~74.2 |

P20 returns to DG / partial-DA and attacks the **GNN branch**, which has always trailed the ConvNet. The goal is not necessarily for the GNN to beat the ConvNet — it is to make the GNN branch stronger and more decorrelated so the **fused** number moves toward the oracle headroom.

**Honesty rule (carried over):** any result must state its protocol class. DG (no target data), transductive DA (target-unlabeled), and semi-supervised DA (target labels) are never compared as equals. Yang et al.'s headline gains used 1% labeled target data — we do NOT adopt that; its protocol-legal analogue (pseudo-labeling) is a possible later sub-phase.

## 2. What we take from the Yang et al. paper (and what we don't)

| Component | Adopt? | Reason |
|---|---|---|
| Pearson-correlation adjacency (data-driven graph) | YES → P21 | Never tried; P6 used fixed hand-designed edges |
| ChebNet backbone (K-order spectral) | YES → P22 | Never tried; P6/P8 swept GCN/GAT/GIN/SAGE only |
| Residual graph blocks (anti-over-smoothing) | YES → P22 | Never tried; enables depth without collapse |
| MMD adaptation loss | NO | Failed twice (P10, P18b seed-sweep: −1.21pp) |
| 1% labeled target fine-tuning | NO | Violates protocol; pseudo-labeling is the legal analogue (future sub-phase) |

**Caveat noted upfront:** the paper's graphs have 24–54 channels across body positions; DAGHAR has 6 channels at one position. Expect modest effect sizes from graph-construction changes; the win condition is via fusion.

## 3. Ablation design (strict — one lever per arm)

ConvNet branch, fusion harness, LODO splits, and selection-on-source-val are **frozen** across all arms. GraphSAGE + fixed edges is the control, not automatically retired.

| Arm | Graph construction | Backbone | Isolates |
|---|---|---|---|
| A (control) | fixed edges (P6 style) | GraphSAGE | seed-parity re-run |
| B | Pearson adjacency | GraphSAGE | graph construction (P21) |
| C | fixed edges | Residual ChebNet | backbone (P22) |
| D | Pearson adjacency | Residual ChebNet | combination (only interpretable if B or C passes) |

### Pearson adjacency spec (P21)
- Per-window Pearson correlation matrix over the 6 channels; A_ij = |rho_ij|, optionally thresholded (sweep tau in {0.0, 0.2, 0.4}) and/or blended with prior edge types: A = alpha*A_pearson + (1-alpha)*A_fixed, alpha in {0.5, 1.0}.
- Symmetric normalization D^-1/2 A D^-1/2 before message passing.

### Residual ChebNet spec (P22)
- Chebyshev polynomial filters, K in {2, 3}; 2–4 blocks; each block = ChebConv → norm → ReLU with identity shortcut (F(x) + x).
- Per-node 1D-CNN temporal encoder kept from P6 pipeline.

## 4. Evaluation & gates (unchanged from P18b standards)

- LODO, 6 folds (KuHar, MotionSense, RW-Thigh, RW-Waist, UCI, WISDM); per-fold acc + macro-F1; fused at best shared weight.
- Seeds 42/1/2; report seed mean ± std.
- **Keep gate:** seed-averaged mean Δ ≥ +1.0pp vs Arm A AND no fold < −2pp.
- Per-epoch training logs mandatory; clean folders — only files relevant to the phase.

## 5. Sub-phase index

| Sub-phase | Folder | Lever | Status |
|---|---|---|---|
| P21 | `P21_PearsonGraph/` | Pearson-correlation adjacency (Arm B vs A) | **KEEP — done 2026-06** |
| P22 | `P22_ResChebNet/` | Residual ChebNet backbone on P21 Pearson-weighted edges | **REVERT — done 2026-06** |
| P23 | `P23_PseudoLabel/` | teacher-student pseudo-label self-training (transductive DA) | **REVERT — done 2026-06** |
| P24 | `P24_SO_Compression/` | SO pivot: capacity variants + post-hoc compression + edge-density curve (measurement, no gate) | **active** |

Note (P24 decision record): parameter-free fusion alternatives (confidence gating,
confidence weighting, geometric mean, rank averaging) were evaluated once on the
existing base_s* probs — ALL lose to plain w=0.6 averaging (best alternative −1.4pp).
Learned fusion was therefore not pursued; the SO pivot proceeds per the user's call.

## 6. P21 result (locked)

**`pearson_topk9_a0.5` KEEPS: fused 78.10 ± 0.14% vs base 76.87 ± 1.07% (+1.23pp, worst
fold −0.67pp, seeds 42/1/2).** New project best and the new P20-era baseline.

Findings: (1) pure Pearson topology (alpha=1.0) is net-neutral (+0.11pp, revert) — the
win requires the 50/50 blend with the physical prior; (2) GNN-only jumped 72.32 → 75.19%,
beating the ConvNet branch (~74.2%) for the first time; (3) seed variance collapsed
(±1.07 → ±0.14); (4) KuHar (chronic worst fold) +3.24pp. Config selected on source-val
(82.23%, clear winner there too — selection was protocol-clean).

**All P22+ arms gate against 78.10 ± 0.14% (pearson_topk9_a0.5 + SAGE), not 76.87.**

## 7. P22 result (locked)

**`chebnet_K2_b2` REVERTS: fused 77.36 ± 0.88% vs base 78.10 ± 0.14% (−0.74pp, worst
fold −3.67pp).** SAGE stays the project backbone.

Findings: (1) GNN-only fell 75.19 → 73.03%; (2) seed variance regressed (±0.14 → ±0.88);
(3) source-val MISRANKED the ChebNet grid (K2_b2 best on src-val, worst on target FYI) —
spectral filters overfit source domains; (4) even the best ChebNet config's target FYI
(~74.3%) trails SAGE. Conclusion: on a 6-node single-position weighted graph, Chebyshev
spectral convolution ≤ spatial SAGE aggregation. Yang-GDA adaptation fully adjudicated:
Pearson-blend graph construction KEPT (+1.23pp); ResChebNet REJECTED; MMD REJECTED.

## 8. P23 result (locked) — and the DA rung is now CLOSED

**`pl_t090_bal` REVERTS: fused 77.87 ± 0.49% vs base 78.10 ± 0.14% (−0.23pp, worst
fold KuHar −3.47pp).** No Stage A config showed a hidden win (best PL GNN-only ≈ 75.2%
= base SAGE 75.19%).

Diagnosis (the useful part): pseudo-labeling is *rich-get-richer*. It helped folds
where the teacher was already strong (UCI +2.1, RW-Thigh +0.8) and poisoned the most
shifted fold (KuHar −3.5, despite 92% diagnostic PL precision — biased class coverage
amplifies teacher bias exactly where the teacher is weakest). WISDM PL precision was
only ~62% even with class balancing, confirming the missing-class trap.

**DA-rung verdict (thesis-level negative result):** three independent UDA families —
input/statistic alignment (TransNorm P18a), feature-moment alignment (CORAL/MMD
P10/P18b), and self-training (P23) — all fail to beat source-only +1.0pp on DAGHAR
LODO under a clean protocol. The unlabeled target pool is of no demonstrated use here.
Do NOT revisit single-lever UDA on this benchmark; a second PL round would amplify
the KuHar failure mode.

**Standing project best: 78.10 ± 0.14% (DG, Pearson-blend + SAGE + ConvNet fusion).**

## 9. P24 results (locked) — the storage-accuracy characterization

Seed-averaged (seeds 42/1/2, fused w=0.6, frozen ConvNet):
- **full**: 78.10 ± 0.14% (51.5k params, 0.23 MB)
- **nc-no_gz** (5 channels): **78.15 ± 0.83% — statistical tie; gyro-z is free** (GNN-only
  drops 75.2→72.7 but fusion recovers fully; WISDM fused +3.1pp)
- **tiny** (4.7k params, ~11× smaller): **76.94 ± 0.31% — 98.5% of fused accuracy**

Compression on the seed-42 checkpoints (deterministic given ckpt):
- fp16 and dynamic int8: **lossless** (78.59 / 78.61 vs 78.56)
- **prune50 on full: free** (78.85 fused, slight + within noise); prune70 collapses (75.30→66 GNN)
- Small models are barely prunable (compact prune50 → 66.9 fused; tiny prune50 → 50.1) —
  only the overparameterized model tolerates pruning
- CPU latency 6.2 ms/window (full) / 2.9 (tiny); int8 gives no speedup at this scale

Classic SO suite on the best model (seed 42): edge budget — pearson-k9 ≫ RED-k9
(+13.4pp GNN); GS-cross-first collapses (~39%) → intra-modality edges are the essential
structure; inference-time k=6 (65.7) vs retrained k=6 (71.5) → retraining recovers most
sparsification cost. NC: accel_only 76.37 fused (−2.2); gyro_only 71.40. AW: 60→40
costs 2.4pp fused, 60→30 2.7pp.

**Campaign complete (P20→P24). Next: consolidated write-up / short paper.**
