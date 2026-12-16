# P11 — Temporal Node Encoder (GNN side)

**Goal:** test whether the GNN's bottleneck is temporal modelling, by replacing the
mean pooling inside `CNN1DEncoder` with a **BiGRU last-state** — the one real thing
ConvNet's LSTM does that the sensor-graph doesn't.

**Baseline to beat:** 73.05% mean LODO accuracy (DANN + SAGE + hybrid, P9).
**One change only:** node temporal pooling. Features, graph topology, DANN, and readout
are all unchanged.

---

## RESULT & DECISION (run on Colab, seed 42)

| Variant | Mean acc | vs P9 | RW-Thigh | vs P9 | Mean F1 | KuHar |
|---|---|---|---|---|---|---|
| P9 baseline (mean-pool) | 73.05% | — | 67.39% | — | 68.20% | 68.75% |
| **BiGRU** | 71.29% | **−1.76** | 67.36% | −0.03 | 66.55% | 64.58% (−4.2) |
| **Attention** | 73.11% | +0.06 | 69.36% | +1.97 | 69.01% | 64.58% (−4.2) |

**Verdict: REVERT to mean-pool (`cnn_temporal_pool="avg"`).** A *bidirectional* GRU — a
stronger temporal model than ConvNet's forward LSTM — *hurt* the mean; attention moved it
+0.06pp (inside run-to-run noise). Both temporal poolers dropped KuHar ~4pp.

**Finding: temporal modelling is NOT the GNN's bottleneck** (the plan's "flat" branch). The
73% ceiling is driven by domain shift (KuHar is the universal drag) and view/feature handling,
not per-channel sequence encoding. → proceed to **P12** (dual-view + gated fusion) then **P13**
(augmentation, which directly targets KuHar). The attention idea is superseded by P12's
per-view gating, so nothing is lost by reverting.

> Note: this folder keeps the `temporal_pool` infrastructure (default `avg`), so P9 reproduces
> exactly and the BiGRU/attention variants remain runnable for the record.

---

## What changed in the code

All edits are backward-compatible — default behaviour is unchanged, so P1–P10 still
reproduce exactly. P11 is a single config switch.

| File | Change |
|------|--------|
| `models/sensor_graph.py` | `CNN1DEncoder` gains a `temporal_pool` arg: `"avg"` (mean, = P1–P10 default), `"bigru"` (BiGRU last-state, **P11**), `"attention"` (learned attention pooling). Only the pooling block changes; the conv stack + `proj` (and therefore `embed_dim`) are identical, so everything downstream is untouched. Threaded through `SensorGraphModel` and `CNNOnlyBaseline`. |
| `utils/config.py` | New default `"cnn_temporal_pool": "avg"`. Folder map uses the real Drive names `RealWorld-Thigh` / `RealWorld-Waist` (capital W). **`RESULTS_ROOT` is now auto-derived from the project's own location** (`<this folder>/results`), so results always write next to the code wherever you upload it — no more drift from `PROJECT_PATH`. Only `DATA_ROOT` (the external dataset path) stays hardcoded. |
| `experiments/run_freq_experiments.py` | New configs `hybrid_bigru` (P11) and `hybrid_attn` (alt); flag passed into `base_config`. |
| `data/daghar_loader.py` | Folder names are now resolved **case-insensitively** (`_resolve_folder`), so `RealWorld-Thigh` vs `Realworld-thigh` no longer breaks loading regardless of config/Drive casing. |
| `experiments/smoke_test.py` | **New** — fast 1-fold, 2-epoch end-to-end check (data → BiGRU model → DANN training) to catch path/shape errors before the long run. |
| `setup_colab.py` | Data check uses the same case-insensitive resolver; points to the new smoke test. |

**BiGRU sizing:** hidden = `cnn_embed_dim // 2` per direction → concat of the two final
states = `cnn_embed_dim` (64), reusing `proj` unchanged. Adds only ~25K params.

**Caveat (intentional for P11):** in `hybrid` mode the 90-length axis is
time[60] + freq[30] glued together, so the GRU runs across that boundary even though
freq bins aren't a time continuation. This is fine for a one-change test; **P12** fixes it
properly with native dual-view axes + gated fusion.

---

## How to run

Open **`notebooks/Run_P11_SensorGraph_Colab.ipynb`** in Colab and run top to bottom:

1. **Mount & paths** — set `PROJECT_PATH` to wherever you uploaded this folder (e.g. `.../SO_Experiments/DAGHAR/Project_SensorGraph_P11`). Also defines two helpers: `ensure_pyg()` and `run_module()`.
2. **`setup_colab.py`** — installs PyTorch Geometric, verifies all 6 datasets (case-insensitive). **Re-run this first if Colab ever restarts.**
3. **Smoke test** (`experiments/smoke_test.py`) — 1 fold / 2 epochs, ~1–2 min; confirms the data path and the BiGRU pipeline before the long run.
4. **Full run** — `hybrid_bigru`, all 6 folds, ~30–40 min. Results write to `PROJECT_PATH/results/lodo/`.
5. **Compare + gate** — reads the saved summary and prints the per-fold table vs P9 with the keep/revert verdict.
6. **OPTIONAL** — `hybrid_attn` fallback. **Not part of the main run**; only do it if Cell 5's verdict was REVERT and you want to try attention pooling before moving to P13.

> ⚠️ **Colab session hygiene.** All runs go through `run_module()`, which uses the *same* Python interpreter
> and auto-reinstalls PyG if a recycled session dropped it (this is what caused the earlier
> `ModuleNotFoundError: torch_geometric`). Still: after re-uploading any `.py`, do `Runtime → Restart session`,
> then re-run Cell 2 before any run cell.

Equivalent one-liners if you prefer pasting into an existing notebook (run from the project folder):

```bash
!python setup_colab.py
!python -m experiments.smoke_test --target WISDM --epochs 2
!python -m experiments.run_freq_experiments --config hybrid_bigru
```

---

## Keep / revert decision (write it down)

- **KEEP** if mean LODO accuracy ≥ ~74%, **or** RealWorld-Thigh climbs materially
  (≥ ~2pp over its 67.4% baseline — that's the fold where ConvNet's temporal modelling
  was clearly ahead).
- **REVERT** if flat → the bottleneck isn't temporal modelling. Skip to **P13**
  (source-domain randomization), the likely biggest average-mover.

If BiGRU is borderline, optionally try the lighter `hybrid_attn` config before deciding.

## Notes

- Reproduce P9 exactly any time with `cnn_temporal_pool="avg"` (the default) — nothing about
  the prior phases changed.
- Keep the discipline: fixed seed (42), per-fold acc + macro-F1, one change, verify the
  eval path before trusting the number (P8 = display-key bug, P10 = data-path bug).
