# Storage-Optimized Graph Neural Networks for Cross-Dataset Human Activity Recognition

Code and recorded results for the MSc thesis of the same name.

The work studies cross-dataset domain generalization for sensor-based human
activity recognition with graph neural networks, evaluated leave-one-dataset-out
on the DAGHAR benchmark, and then measures how much of that generalization
survives when the model is made smaller.

**77.96% ± 0.21 leave-one-dataset-out accuracy**, averaged over six held-out
datasets and five random seeds, with no target-domain data used at any point.

---

## Repository layout

```
.
├── 01_generalization_model/      Contribution 1 — the final generalization model
│   ├── P21_PearsonGraph/         graph branch, prior-anchored Pearson-blend graph, late fusion
│   └── ConvNet_Branch_Frozen/    the frozen convolutional branch the fusion consumes
│
├── 02_so_framework/              Contribution 2 — the storage optimization study
│   └── P24_SO_Compression/       retrain-based and inference-based operators, trade-off analysis
│
├── empirical_studies/            the experiments behind Chapter 4, negative results included
│
├── notebooks/                    the results, as executed notebooks
├── scripts/get_daghar.py         fetches the benchmark
├── verify_results.py             recomputes the reported numbers from recorded results
├── project_paths.py              the one place paths are defined
└── RESULTS.md                    each table and figure of the thesis, and the file behind it
```

The two contribution folders hold the work the thesis claims as its
contributions. `empirical_studies/` holds the experiments that led there,
including the approaches that were tested and set aside; those negative results
are part of the argument that the adopted components are the right ones.
`empirical_studies/README.md` maps each folder to its row in Table 4.1.

## Evaluation protocol

DAGHAR `standardized_view`: six datasets (KuHar, MotionSense, RealWorld-Thigh,
RealWorld-Waist, UCI, WISDM), six channels of accelerometer and gyroscope, 60
timesteps at 20 Hz, six activity classes. Leave-one-dataset-out: each dataset is
held out in turn, models are selected on source-validation accuracy only, and
the held-out dataset is never consulted during training or selection.

## Reproducing the results

### Check the reported numbers

Recomputes every reported figure from the per-fold predictions recorded during
the original runs. Needs only numpy — no GPU, no benchmark download.

```bash
pip install numpy
python verify_results.py
```

### Re-evaluate the saved models

Loads the trained checkpoints and re-runs inference. Needs the benchmark.

```bash
python scripts/get_daghar.py
export DATA_PATH=$PWD/data/DAGHAR/standardized_view

cd 02_so_framework/P24_SO_Compression
python -m p24.compress_eval --convnet_dir ../../01_generalization_model/P21_PearsonGraph/results/sweep/base_s42
```

### Retrain from scratch

**The training scripts are resumable: a fold whose output already exists is
skipped.** Since this repository ships the recorded results, a retraining
command run as-is would skip every fold and finish immediately without training
anything. Delete the recorded outputs of the part you want to retrain first.

To retrain the final generalization model over its five seeds:

```bash
python scripts/get_daghar.py
export DATA_PATH=$PWD/data/DAGHAR/standardized_view

cd 01_generalization_model/P21_PearsonGraph
rm -rf results/sweep/pearson_topk9_a0.5_s*          # the recorded five-seed cells
python -m p21.run_seeds --config topk9_a0.5 --seeds 42,1,2,3,5 --epochs 100
python -m p21.run_report
```

`topk9_a0.5` is the adopted configuration. The convolutional branch is frozen
and is not retrained: its recorded predictions are copied into each cell.

To redo the storage optimization study:

```bash
cd 02_so_framework/P24_SO_Compression
rm -rf results/checkpoints                          # the recorded checkpoints
```

then run the notebooks in `02_so_framework/P24_SO_Compression/notebooks/`, which
contain the full sequence of training commands for every operator variant.

> These commands overwrite the recorded result files in your clone. Restore them
> with `git checkout -- .` afterwards, or work on a copy.
>
> Training does not enforce bit-level determinism, so a retrained run agrees with
> the recorded results to within the seed-to-seed spread reported alongside each
> number rather than exactly.

## The data

The DAGHAR benchmark is published by its original authors and is not
redistributed here.

```bash
python scripts/get_daghar.py          # downloads it under data/
python scripts/get_daghar.py --check  # verifies an existing copy
```

Zenodo sometimes refuses automated downloads. If that happens, fetch the one
archive by hand from <https://zenodo.org/records/11992126> and lay it out with:

```bash
python scripts/get_daghar.py --from-zip /path/to/standardized_view.zip
```

The record is pinned to version 1, which is the version every result here was
produced from.

To use a copy that is already on disk, set `DATA_PATH` to the folder containing
the six dataset folders:

```bash
export DATA_PATH=/path/to/DAGHAR/standardized_view
```

> Napoli, O. et al. *A benchmark for domain adaptation and generalization in
> smartphone-based human activity recognition.* Scientific Data 11, 1192 (2024).
> <https://doi.org/10.5281/zenodo.11992126>

## Further detail

`RESULTS.md` maps each table and figure of the thesis to the file that produces
it. `empirical_studies/README.md` maps each experiment folder to its row in
Table 4.1.

## License

MIT, see `LICENSE`. The DAGHAR benchmark carries its own license and is not
included here.
