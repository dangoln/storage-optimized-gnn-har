"""
P18b — compare the DA lower bound (source-only) vs feature alignment (CORAL/MMD).

Loads two sets of per-fold target-test probability dumps:
  results/probs_dg/     ... source-only baseline (P17 lower bound)         [--base_dir]
  results/probs_align/  ... CORAL/MMD feature alignment (the P18b change)  [--da_dir]

For each it fuses GNN+ConvNet (probability averaging, sweeping w), prints a
side-by-side per-fold table with per-fold and mean DELTA, and applies the keep/revert
gate. Pure numpy.

Keep/revert gate (decided before the run):
  KEEP alignment if the fused mean improves by >= +1.0pp over source-only WITHOUT
  collapsing any single fold by > 2pp. Otherwise REVERT / retune lambda, then P18c (DANN).
"""
import os, sys, json, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P17 = os.path.dirname(HERE)

TARGETS = ["KuHar", "MotionSense", "RealWorld-Thigh", "RealWorld-Waist", "UCI", "WISDM"]
WEIGHTS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]
P17_BASELINE = 0.7688   # P17 source-only fused mean (reference)
KEEP_MEAN_PP = 1.0
COLLAPSE_PP = -2.0


def metrics(P, y):
    pred = P.argmax(1)
    acc = float((pred == y).mean())
    f1s = []
    for c in np.unique(y):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec  = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return acc, float(np.mean(f1s))


def load_cond(probs_dir):
    out = {}
    for t in TARGETS:
        g = os.path.join(probs_dir, f"gnn_{t}.npz")
        c = os.path.join(probs_dir, f"convnet_{t}.npz")
        if not (os.path.isfile(g) and os.path.isfile(c)):
            continue
        G, C = np.load(g), np.load(c)
        Pg, yg, Pc, yc = G["probs"], G["labels"], C["probs"], C["labels"]
        if Pg.shape != Pc.shape or not np.array_equal(yg, yc):
            raise SystemExit(f"[COMPARE] alignment error in {probs_dir} for {t}")
        out[t] = (Pg, Pc, yg)
    return out


def fuse_at_best_w(cond):
    sweep = {w: [] for w in WEIGHTS}
    perfold_w = {w: {} for w in WEIGHTS}
    for t, (Pg, Pc, y) in cond.items():
        for w in WEIGHTS:
            a, _ = metrics(w * Pg + (1 - w) * Pc, y)
            sweep[w].append(a); perfold_w[w][t] = a
    best_w = max(WEIGHTS, key=lambda w: np.mean(sweep[w]))
    return best_w, perfold_w[best_w], float(np.mean(sweep[best_w]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", default=os.path.join(P17, "results", "probs_dg"))
    ap.add_argument("--da_dir", default=os.path.join(P17, "results", "probs_align"))
    ap.add_argument("--base_label", default="source-only")
    ap.add_argument("--da_label", default="align")
    ap.add_argument("--out", default=os.path.join(P17, "results", "p18b_compare.json"))
    args = ap.parse_args()

    base = load_cond(args.base_dir)
    da = load_cond(args.da_dir)
    if not base or not da:
        raise SystemExit("[COMPARE] need both base_dir and da_dir populated "
                         "(run predict with and without --align).")
    common = [t for t in TARGETS if t in base and t in da]

    b_w, b_fold, b_mean = fuse_at_best_w({t: base[t] for t in common})
    d_w, d_fold, d_mean = fuse_at_best_w({t: da[t] for t in common})

    def pct(x): return f"{x*100:6.2f}%"
    bl, dl = args.base_label[:9], args.da_label[:9]
    print("\n" + "=" * 74)
    print(f"  P18b — {args.base_label}  vs  {args.da_label} (feature alignment)")
    print("=" * 74)
    print(f"\n  {'Fold':16s} {bl:>9s} {dl:>9s} {'Δpp':>8s}")
    print("  " + "-" * 46)
    deltas = {}
    for t in common:
        dd = (d_fold[t] - b_fold[t]) * 100
        deltas[t] = dd
        print(f"  {t:16s} {pct(b_fold[t])} {pct(d_fold[t])} {dd:+7.2f}")
    mean_d = (d_mean - b_mean) * 100
    print("  " + "-" * 46)
    print(f"  {'MEAN':16s} {pct(b_mean)} {pct(d_mean)} {mean_d:+7.2f}")
    print(f"\n  Fusion weight (w on GNN): {args.base_label} w={b_w:.1f} | {args.da_label} w={d_w:.1f}")

    worst = min(deltas.values()) if deltas else 0.0
    worst_fold = min(deltas, key=deltas.get) if deltas else None
    keep = (mean_d >= KEEP_MEAN_PP) and (worst > COLLAPSE_PP)
    print("\n  GATE: keep if mean Δ >= +{:.1f}pp AND no fold drops > {:.0f}pp"
          .format(KEEP_MEAN_PP, -COLLAPSE_PP))
    print(f"        mean Δ = {mean_d:+.2f}pp | worst fold = {worst_fold} ({worst:+.2f}pp)")
    print("  VERDICT: " + ("KEEP alignment -> carry into P18c / tune lambda."
                           if keep else
                           "REVERT or retune lambda; if no lambda helps, go to P18c (DANN target)."))
    print(f"\n  Reference: P17 source-only fused mean = {P17_BASELINE*100:.2f}%")
    print("=" * 74)

    json.dump({
        "phase": "P18b_feature_alignment_vs_source_only",
        "base_label": args.base_label, "da_label": args.da_label,
        "folds": common,
        "base": {"best_w": b_w, "mean_acc": b_mean, "per_fold": b_fold},
        "da":   {"best_w": d_w, "mean_acc": d_mean, "per_fold": d_fold},
        "delta_pp": deltas, "mean_delta_pp": mean_d,
        "gate": {"keep_mean_pp": KEEP_MEAN_PP, "collapse_pp": COLLAPSE_PP,
                 "worst_fold": worst_fold, "worst_delta_pp": worst, "keep": keep},
        "reference": {"P17_source_only": P17_BASELINE},
    }, open(args.out, "w"), indent=2)
    print(f"\n  saved {args.out}")


if __name__ == "__main__":
    main()
