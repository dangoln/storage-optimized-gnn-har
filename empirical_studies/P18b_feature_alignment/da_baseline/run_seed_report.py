"""
P18b — seed-sweep AGGREGATOR / report.

Reads results/sweep/<label>_s<seed>/ produced by run_seeds.py, fuses GNN+ConvNet per
seed, and reports SEED-AVERAGED accuracy (mean ± std) per condition, the lambda sweep,
per-fold means, the delta vs the source-only baseline, and the keep/revert gate applied
to the *seed-averaged* numbers (so we're no longer fooled by run-to-run noise).

Pure numpy.

Gate: KEEP a condition if its seed-mean fused accuracy beats 'base' by >= +1.0pp AND no
fold's seed-mean drops by > 2pp.
"""
import os, re, json, glob, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P17 = os.path.dirname(HERE)
SWEEP = os.path.join(P17, "results", "sweep")
TARGETS = ["KuHar", "MotionSense", "RealWorld-Thigh", "RealWorld-Waist", "UCI", "WISDM"]
WEIGHTS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]
KEEP_MEAN_PP = 1.0
COLLAPSE_PP = -2.0


def metrics_acc(P, y):
    return float((P.argmax(1) == y).mean())


def load_dir(d):
    out = {}
    for t in TARGETS:
        g = os.path.join(d, f"gnn_{t}.npz")
        c = os.path.join(d, f"convnet_{t}.npz")
        if not (os.path.isfile(g) and os.path.isfile(c)):
            continue
        G, C = np.load(g), np.load(c)
        if not np.array_equal(G["labels"], C["labels"]):
            raise SystemExit(f"[report] alignment error in {d} for {t}")
        out[t] = (G["probs"], C["probs"], G["labels"])
    return out


def fuse_best_w(cond):
    """Per-fold fused acc at the single shared w maximizing this seed's mean."""
    sweep = {w: [] for w in WEIGHTS}
    perfold = {w: {} for w in WEIGHTS}
    for t, (Pg, Pc, y) in cond.items():
        for w in WEIGHTS:
            a = metrics_acc(w * Pg + (1 - w) * Pc, y)
            sweep[w].append(a); perfold[w][t] = a
    best_w = max(WEIGHTS, key=lambda w: np.mean(sweep[w]))
    return best_w, perfold[best_w], float(np.mean(sweep[best_w]))


def discover():
    """Return {label: {seed: dir}} for every complete sweep cell."""
    conds = {}
    for d in sorted(glob.glob(os.path.join(SWEEP, "*_s*"))):
        m = re.match(r"(.+)_s(\d+)$", os.path.basename(d))
        if not m:
            continue
        label, seed = m.group(1), int(m.group(2))
        cond = load_dir(d)
        if len(cond) == len(TARGETS):
            conds.setdefault(label, {})[seed] = cond
    return conds


def aggregate(seed_map):
    """Across seeds: per-fold mean/std and overall mean/std of the fused accuracy."""
    per_fold_vals = {t: [] for t in TARGETS}
    means, ws = [], []
    for seed, cond in sorted(seed_map.items()):
        bw, fold, m = fuse_best_w(cond)
        for t in TARGETS:
            per_fold_vals[t].append(fold[t])
        means.append(m); ws.append(bw)
    fold_mean = {t: float(np.mean(per_fold_vals[t])) for t in TARGETS}
    fold_std = {t: float(np.std(per_fold_vals[t])) for t in TARGETS}
    return {
        "n_seeds": len(means), "seeds": sorted(seed_map),
        "mean": float(np.mean(means)), "std": float(np.std(means)),
        "per_seed_mean": means, "best_w_per_seed": ws,
        "fold_mean": fold_mean, "fold_std": fold_std,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_label", default="base")
    ap.add_argument("--out", default=os.path.join(P17, "results", "p18b_seed_report.json"))
    args = ap.parse_args()

    conds = discover()
    if not conds:
        raise SystemExit(f"[report] no complete sweep cells in {SWEEP} (run run_seeds.py).")
    agg = {label: aggregate(sm) for label, sm in conds.items()}

    base = agg.get(args.base_label)
    bmean = base["mean"] if base else None

    def pct(x): return f"{x*100:5.2f}"
    print("\n" + "=" * 78)
    print("  P18b — SEED-AVERAGED sweep (fused GNN+ConvNet)")
    print("=" * 78)
    print(f"\n  {'condition':16s} {'seeds':>5s} {'mean±std':>14s} {'Δ vs base':>11s}  gate")
    print("  " + "-" * 60)
    # order: base first, then by mean desc
    order = ([args.base_label] if base else []) + \
            sorted([l for l in agg if l != args.base_label],
                   key=lambda l: -agg[l]["mean"])
    gate_rows = {}
    for label in order:
        a = agg[label]
        ms = f"{pct(a['mean'])}±{a['std']*100:4.2f}%"
        if base and label != args.base_label:
            dmean = (a["mean"] - bmean) * 100
            worst = min((a["fold_mean"][t] - base["fold_mean"][t]) * 100 for t in TARGETS)
            keep = (dmean >= KEEP_MEAN_PP) and (worst > COLLAPSE_PP)
            gate_rows[label] = {"delta_pp": dmean, "worst_fold_delta_pp": worst, "keep": keep}
            verdict = "KEEP" if keep else "revert"
            print(f"  {label:16s} {a['n_seeds']:5d} {ms:>14s} {dmean:+9.2f}pp  {verdict}")
        else:
            print(f"  {label:16s} {a['n_seeds']:5d} {ms:>14s} {'(baseline)':>11s}")

    # Per-fold seed-means for the best non-base condition vs base.
    if base and gate_rows:
        best = max(gate_rows, key=lambda l: agg[l]["mean"])
        print(f"\n  Per-fold seed-means — base vs {best}:")
        print(f"  {'fold':16s} {'base':>8s} {best:>12s} {'Δpp':>8s}")
        print("  " + "-" * 48)
        for t in TARGETS:
            b = base["fold_mean"][t]; d = agg[best]["fold_mean"][t]
            print(f"  {t:16s} {pct(b):>7s}% {pct(d):>11s}% {(d-b)*100:+7.2f}")
        print(f"\n  Best DA condition: {best}  "
              f"({pct(agg[best]['mean'])}±{agg[best]['std']*100:.2f}%, "
              f"{gate_rows[best]['delta_pp']:+.2f}pp vs base) -> "
              f"{'KEEP' if gate_rows[best]['keep'] else 'does NOT clear gate'}")
    print("\n  Gate: keep if seed-mean Δ >= +1.0pp AND no fold seed-mean drops > 2pp.")
    print("=" * 78)

    json.dump({"phase": "P18b_seed_sweep", "base_label": args.base_label,
               "aggregate": agg, "gate": gate_rows}, open(args.out, "w"), indent=2)
    print(f"\n  saved {args.out}")


if __name__ == "__main__":
    main()
