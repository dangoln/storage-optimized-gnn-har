"""
P18a — compare the DA lower bound (DG-norm) vs transductive normalization.

Loads two sets of per-fold target-test probability dumps:
  results/probs_dg/  ... source-only baseline (P17 lower bound, DG-norm)
  results/probs_tn/  ... transductive normalization (the P18a change)

For each condition it fuses GNN+ConvNet (probability averaging, sweeping w), then
prints a side-by-side per-fold table with the per-fold and mean DELTA, and applies the
keep/revert gate. Pure numpy.

Keep/revert gate (written before running):
  KEEP transductive norm if it improves the fused mean by >= +1.0pp WITHOUT collapsing
  any single fold by > 2pp (esp. KuHar). Otherwise REVERT and move to P18b (CORAL/MMD).
"""
import os, sys, json, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P17 = os.path.dirname(HERE)

TARGETS = ["KuHar", "MotionSense", "RealWorld-Thigh", "RealWorld-Waist", "UCI", "WISDM"]
WEIGHTS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]
P16A_DG_FUSION = 0.7632
KEEP_MEAN_PP = 1.0      # require >= +1.0pp mean gain to keep
COLLAPSE_PP = -2.0      # no fold may drop more than 2pp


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
    """Return {target: (Pg, Pc, y)} for folds present in probs_dir."""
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
    """Pick the single w (shared across folds) that maximizes mean fused acc.
    Returns (best_w, {target: fused_acc}, mean_acc)."""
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
    ap.add_argument("--dg_dir", default=os.path.join(P17, "results", "probs_dg"))
    ap.add_argument("--tn_dir", default=os.path.join(P17, "results", "probs_tn"))
    ap.add_argument("--out", default=os.path.join(P17, "results", "p18a_compare.json"))
    args = ap.parse_args()

    dg = load_cond(args.dg_dir)
    tn = load_cond(args.tn_dir)
    if not dg or not tn:
        raise SystemExit("[COMPARE] need both probs_dg/ and probs_tn/ populated "
                         "(run gnn/convnet predict with and without --transductive_norm).")
    common = [t for t in TARGETS if t in dg and t in tn]

    dg_w, dg_fold, dg_mean = fuse_at_best_w({t: dg[t] for t in common})
    tn_w, tn_fold, tn_mean = fuse_at_best_w({t: tn[t] for t in common})

    def pct(x): return f"{x*100:6.2f}%"
    print("\n" + "=" * 72)
    print("  P18a — DG-norm (P17 baseline)  vs  TRANSDUCTIVE norm")
    print("=" * 72)
    print(f"\n  {'Fold':16s} {'DG-norm':>9s} {'Trans':>9s} {'Δpp':>8s}")
    print("  " + "-" * 46)
    deltas = {}
    for t in common:
        d = (tn_fold[t] - dg_fold[t]) * 100
        deltas[t] = d
        print(f"  {t:16s} {pct(dg_fold[t])} {pct(tn_fold[t])} {d:+7.2f}")
    mean_d = (tn_mean - dg_mean) * 100
    print("  " + "-" * 46)
    print(f"  {'MEAN':16s} {pct(dg_mean)} {pct(tn_mean)} {mean_d:+7.2f}")
    print(f"\n  Fusion weight (w on GNN): DG-norm w={dg_w:.1f} | Trans w={tn_w:.1f}")

    worst = min(deltas.values()) if deltas else 0.0
    worst_fold = min(deltas, key=deltas.get) if deltas else None
    keep = (mean_d >= KEEP_MEAN_PP) and (worst > COLLAPSE_PP)
    print("\n  GATE: keep if mean Δ >= +{:.1f}pp AND no fold drops > {:.0f}pp"
          .format(KEEP_MEAN_PP, -COLLAPSE_PP))
    print(f"        mean Δ = {mean_d:+.2f}pp | worst fold = {worst_fold} ({worst:+.2f}pp)")
    print("  VERDICT: " + ("KEEP transductive norm -> carry into P18b."
                           if keep else
                           "REVERT -> transductive norm alone insufficient; go to P18b (CORAL/MMD)."))
    print("=" * 72)

    json.dump({
        "phase": "P18a_transductive_norm_vs_DGnorm",
        "folds": common,
        "dg_norm": {"best_w": dg_w, "mean_acc": dg_mean, "per_fold": dg_fold},
        "transductive": {"best_w": tn_w, "mean_acc": tn_mean, "per_fold": tn_fold},
        "delta_pp": deltas, "mean_delta_pp": mean_d,
        "gate": {"keep_mean_pp": KEEP_MEAN_PP, "collapse_pp": COLLAPSE_PP,
                 "worst_fold": worst_fold, "worst_delta_pp": worst, "keep": keep},
        "reference": {"P16a_DG_fusion": P16A_DG_FUSION},
    }, open(args.out, "w"), indent=2)
    print(f"\n  saved {args.out}")


if __name__ == "__main__":
    main()
