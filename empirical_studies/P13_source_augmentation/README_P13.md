# P13 — Source-Domain Augmentation

**Goal:** broaden the five **source** training distributions so the model transfers better to the
unseen target — especially **KuHar**, the fold that floors every mean (62–69%) and that P11/P12 showed
gets *worse* with added model capacity. Augmentation is the plan's expected biggest single-model mover.

**Baseline:** 73.05% mean LODO acc / 68.20% macro-F1 (DANN+SAGE+hybrid, P9). P11 (temporal encoders)
and P12 (dual-view/normalization) were both reverted — architecture is not the lever.

**One change only:** augment the source-train windows. Encoder = mean-pool single CNN, normalization =
per-channel (the P9 defaults). Nothing else changes.

**Gate:** keep per-fold gains, *especially KuHar*. Expect magnitude/time-warp + jitter to help KuHar
(its shift is sampling-rate/demographic, not placement); rotation is deliberately excluded.

---

## What it does

Augmentation is applied to the **five source-train sets only** — never validation, never the held-out
target — so there is no leakage. It acts on the raw `[60, 6]` windows *before* FFT, so the frequency
view reflects the augmented signal. The originals are always kept; `aug_copies` randomly-augmented
passes are appended (so `aug_copies=2` → 3× training data).

Augmentations (`data/augment.py`, numpy, seeded): **jitter** (additive noise), **scaling** (per-channel
gain), **magnitude-warp** (smooth per-channel gain curve), **time-warp** (smooth time-axis distortion),
**time-shift** (small circular shift), **channel-mask** (off by default).

| File | Change |
|------|--------|
| `data/augment.py` | **New** — the augmentation functions + `augment_training_set()`. Unit-tested (shape, finiteness, determinism, originals preserved). |
| `data/daghar_loader.py` | `build_lodo_sensor_graphs` augments the source-train set when `cfg["augment"]` is set (train only). |
| `utils/config.py` | New `augment` (default False) + `aug_*` strength knobs. |
| `experiments/run_freq_experiments.py` | Configs `p13_aug` (headline), `p13_aug_warp`, `p13_aug_strong`; aug flags passed into `base_config`. |
| `experiments/smoke_test.py` | Augmentation on by default (1 pass for speed); `--no-augment` to disable. |

Defaults reproduce P9 exactly (`augment=False`).

---

## How to run

Open **`notebooks/Run_P13_SensorGraph_Colab.ipynb`** and run top to bottom:

1. Mount & paths + helpers.
2. `setup_colab.py` — installs PyG, verifies data. Re-run first if Colab restarts.
3. Smoke test (augment ON, 1 fold, 2 epochs).
4. Full run — `p13_aug` (all 6 folds, ~60–90 min — augmentation triples the train set).
5. Compare + gate vs P9 (KuHar highlighted).
6. **OPTIONAL** strength tuning — `p13_aug_warp` (warp+jitter only) and `p13_aug_strong` (larger, x3).

```bash
!python -m experiments.smoke_test --target WISDM --epochs 2
!python -m experiments.run_freq_experiments --config p13_aug
# optional:
!python -m experiments.run_freq_experiments --config p13_aug_warp
!python -m experiments.run_freq_experiments --config p13_aug_strong
```

Tune strength on the source-val behaviour / KuHar fold; if `p13_aug` overshoots (hurts), try `p13_aug_warp`
or lower the `aug_*` sigmas in `config.py`.

---

## Keep / revert decision (write it down)

Keep the augmentation setting that gives the best mean **and** lifts KuHar without sinking the easy
folds. Record per-fold acc + macro-F1 vs P9. Then proceed to **P16(a) — fuse the (augmented) GNN with
the reproduced ConvNet** (logit-averaging), the highest-probability route toward the target.

## Notes

- Reproduce P9 exactly with `augment=False` (the default).
- Augmentation is **train-only and seeded** — deterministic for a fixed seed, zero target leakage.
- Discipline: fixed seed 42; macro-F1 over present classes only (WISDM has 4/6 classes); one change per
  phase; verify the eval path before trusting a number.
