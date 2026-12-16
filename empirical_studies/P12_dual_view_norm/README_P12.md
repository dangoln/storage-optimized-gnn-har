# P12 — Dual-View Encoder + Gated Fusion + Normalization Upgrade

**Goal:** let the model handle the time and frequency views *natively* instead of gluing them
into one 90-length conv axis, and give it a learned gate to pick the view per feature — plus a
finer normalization. The plan calls this "mostly free hygiene."

**Baseline:** 73.05% mean LODO acc / 68.20% macro-F1 (DANN + SAGE + hybrid, P9 — the carried-forward
mean-pool encoder; P11 showed temporal modelling is not the bottleneck and was reverted).

**Gate:** keep whatever helps. No hard threshold — watch per-fold, especially sit/stand (time-favoured)
vs walk/run/stairs (freq-favoured), and whether KuHar / RealWorld-thigh move.

---

## RESULT & DECISION (run on Colab, seed 42) — REVERT ALL

| Config | Mean acc | vs P9 | Mean F1 | vs P9 | KuHar | UCI |
|---|---|---|---|---|---|---|
| P9 baseline | 73.05% | — | 68.20% | — | 68.75% | 83.48% |
| p12_full (dual-view + per-bin norm) | 72.16% | **−0.89** | 66.32% | −1.88 | 61.81% (−6.9) | 79.28% (−4.2) |
| p12_dualview (encoder only) | 70.35% | −2.70 | 65.25% | −2.95 | 58.33% (−10.4) | 80.72% (−2.8) |
| p12_norm (per-bin norm only) | 69.23% | −3.82 | 64.54% | −3.66 | 65.97% (−2.8) | 73.63% |

**Verdict: REVERT all three.** None beat P9. Per-(bin,channel) norm is strictly harmful (−3.82pp —
it scales away cross-bin magnitude info that actually transfers). Dual-view + gate helps the
source-similar folds (MotionSense +2.3, WISDM +3.4, RW-thigh +1.0) but **collapses KuHar (−7pp) and
UCI (−4pp)**, sinking the mean.

**Finding (P11 + P12 together): added model capacity/specialisation does not help and actively hurts
the hardest target (KuHar).** Every architectural lever tried — BiGRU, attention, dual-view, gated
fusion, per-bin norm — overfits the source domains and fails to transfer to the most dissimilar one.
The 73% ceiling is a **domain-generalisation** problem, not a model-expressiveness one. → stop tuning
the single-model architecture; go to **P13 (augmentation, targets KuHar)** and **P16(a) (GNN+ConvNet
fusion)**, and revise the accuracy target (see thesis note). Baseline stays P9 = 73.05%.

---

## The three changes

1. **Dual-view encoder** (`encoder_mode="dualview"`). Each node's `[time60 | freq30]` vector is split
   and encoded by two separate 1D CNNs in their native axes, rather than one conv over the glued 90.
2. **Gated fusion.** `g = sigmoid(W·[e_time, e_freq])` (per-dimension gate in [0,1]),
   then `e = g·e_time + (1−g)·e_freq`. Not concatenation, not convolution — the model picks the view.
3. **Per-(bin,channel) normalization** (`normalize_mode="per_bin_channel"`). One z-score per
   (feature-bin, channel) instead of one per channel, **fit on source-train only** (stats passed to
   val/test → no target leakage).

Output embedding dim is unchanged (64), so the graph, DANN and readout are untouched.

| File | Change |
|------|--------|
| `models/sensor_graph.py` | New `DualViewEncoder` (drop-in for `CNN1DEncoder`) + `_make_node_encoder()` factory keyed on `encoder_mode`. `SensorGraphModel` and `CNNOnlyBaseline` use the factory. |
| `data/daghar_loader.py` | `build_sensor_graphs` / `build_lodo_sensor_graphs` gain `normalize_mode` (`per_channel` default, `per_bin_channel` for P12). |
| `utils/config.py` | New defaults `encoder_mode="single"`, `dualview_time_len=60`, `normalize_mode="per_channel"` (so P9/P11 reproduce). |
| `experiments/run_freq_experiments.py` | Configs `p12_full` (headline), `p12_dualview` (encoder only), `p12_norm` (norm only). |
| `experiments/smoke_test.py` | Defaults to the dual-view + per-bin recipe; `--encoder_mode` / `--normalize_mode` flags. |

Everything is backward-compatible: defaults reproduce the mean-pool P9/P11 baseline exactly.

---

## How to run

Open **`notebooks/Run_P12_SensorGraph_Colab.ipynb`** and run top to bottom:

1. Mount & paths (set `PROJECT_PATH`) + helpers.
2. `setup_colab.py` — installs PyG, verifies data (case-insensitive). Re-run first if Colab restarts.
3. Smoke test — 1 fold / 2 epochs, confirms the dual-view pipeline.
4. Full run — `p12_full` (all 6 folds, ~30–40 min).
5. Compare + gate vs P9.
6. **OPTIONAL** ablations — `p12_dualview` and `p12_norm` to attribute which change helped.

Equivalent one-liners (run from the project folder):

```bash
!python setup_colab.py
!python -m experiments.smoke_test --target WISDM --epochs 2
!python -m experiments.run_freq_experiments --config p12_full
# optional ablations:
!python -m experiments.run_freq_experiments --config p12_dualview
!python -m experiments.run_freq_experiments --config p12_norm
```

---

## Keep / revert decision (write it down)

P12's gate is "keep whatever helps." Record per-fold acc + macro-F1 vs P9, and whether `p12_full`
beats the baseline on the mean and/or on the freq-favoured folds. If the ablations show only one of
the two changes helps, carry just that one forward. Then proceed to **P13 — source-domain augmentation**
(the expected biggest mover; directly targets KuHar).

## Notes

- Reproduce P9/P11 exactly with `encoder_mode="single"`, `normalize_mode="per_channel"` (the defaults).
- Discipline: fixed seed 42; macro-F1 over present classes only (WISDM has 4 of 6 classes); one phase,
  written keep/revert; verify the eval path before trusting a number.
