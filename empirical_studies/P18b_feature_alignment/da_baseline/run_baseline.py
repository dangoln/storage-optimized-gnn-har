"""
P17 — DA source-only BASELINE driver (the lower bound of the LODO-DA benchmark).

Loads the per-fold target-test probabilities dumped by the GNN and ConvNet
source-only runs, verifies alignment (same samples, same order), and fuses them by
probability averaging:

        P_fused = w * P_gnn + (1 - w) * P_cnn

Reports per-fold and mean accuracy / macro-F1 for the GNN alone, ConvNet alone, the
best fusion, and the per-sample oracle ceiling. Saves results/baseline_summary.json.

IMPORTANT — this is the **DA lower bound**, not a DA result. No target information is
used during training (target-unlabeled is loaded but unused). It should land near the
P16a DG fusion (~76%). Every P18+ UDA method (DANN target-align / CORAL / MMD /
contrastive) is reported as a DELTA over THIS number, under the identical protocol.
DA numbers are NOT comparable to DG numbers from other folders — see PROTOCOL_DA_LODO.md.

Pure-numpy post-processing — no model code, no GPU.
"""
import os, sys, json, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P17 = os.path.dirname(HERE)

TARGETS = ["KuHar", "MotionSense", "RealWorld-Thigh", "RealWorld-Waist", "UCI", "WISDM"]
WEIGHTS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]   # w on the GNN; 0 = ConvNet only, 1 = GNN only
P9_DG_MEAN = 0.7305         # P9 pure-GNN DG baseline (reference)
P16A_DG_FUSION = 0.7632     # P16a DG late-fusion best (the DA lower-bound target)
TARGET = 0.80


def load_fold(probs_dir, target):
    g = os.path.join(probs_dir, f"gnn_{target}.npz")
    c = os.path.join(probs_dir, f"convnet_{target}.npz")
    if not (os.path.isfile(g) and os.path.isfile(c)):
        return None
    G, C = np.load(g), np.load(c)
    Pg, yg = G["probs"], G["labels"]
    Pc, yc = C["probs"], C["labels"]
    # Alignment check: identical sample count and identical label sequence/order.
    if Pg.shape != Pc.shape or yg.shape != yc.shape or not np.array_equal(yg, yc):
        raise SystemExit(
            f"[BASELINE] ALIGNMENT ERROR for {target}: GNN {Pg.shape}/{yg.shape} vs "
            f"ConvNet {Pc.shape}/{yc.shape}, labels_equal={np.array_equal(yg, yc)}.\n"
            f"  The two models must predict on the same target test windows in the same order."
        )
    return Pg, Pc, yg


def metrics(P, y):
    """Accuracy and macro-F1 over the classes PRESENT in y_true (numpy only).
    Averaging over present classes matches the project's reporting convention
    (e.g. WISDM has only 4 of the 6 activity classes)."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs_dir", default=os.path.join(P17, "results", "probs_dg"))
    ap.add_argument("--out", default=os.path.join(P17, "results", "baseline_summary.json"))
    args = ap.parse_args()

    folds = {}
    for t in TARGETS:
        f = load_fold(args.probs_dir, t)
        if f is None:
            print(f"[BASELINE] skipping {t}: missing npz (run gnn_predict & convnet_predict first)")
            continue
        folds[t] = f
    if not folds:
        raise SystemExit("[BASELINE] no folds found.")

    per_fold = {}
    sweep = {w: [] for w in WEIGHTS}
    for t, (Pg, Pc, y) in folds.items():
        rec = {"n": int(len(y))}
        ag, fg = metrics(Pg, y); rec["gnn_acc"], rec["gnn_f1"] = ag, fg
        ac, fc = metrics(Pc, y); rec["cnn_acc"], rec["cnn_f1"] = ac, fc
        rec["weights"] = {}
        for w in WEIGHTS:
            Pf = w * Pg + (1 - w) * Pc
            a, fone = metrics(Pf, y)
            rec["weights"][f"{w:.1f}"] = {"acc": a, "f1": fone}
            sweep[w].append(a)
        oracle = float(((Pg.argmax(1) == y) | (Pc.argmax(1) == y)).mean())
        rec["oracle_acc"] = oracle
        per_fold[t] = rec

    sweep_mean = {f"{w:.1f}": float(np.mean(v)) for w, v in sweep.items()}
    best_w = max(WEIGHTS, key=lambda w: np.mean(sweep[w]))
    mean_gnn = float(np.mean([per_fold[t]["gnn_acc"] for t in per_fold]))
    mean_cnn = float(np.mean([per_fold[t]["cnn_acc"] for t in per_fold]))
    mean_best = sweep_mean[f"{best_w:.1f}"]
    mean_best_f1 = float(np.mean([per_fold[t]["weights"][f"{best_w:.1f}"]["f1"] for t in per_fold]))
    mean_oracle = float(np.mean([per_fold[t]["oracle_acc"] for t in per_fold]))

    summary = {
        "phase": "P17_DA_source_only_baseline (lower bound)",
        "setting": "transductive LODO-DA; target-unlabeled LOADED but UNUSED in P17",
        "targets": list(per_fold.keys()),
        "mean_gnn_acc": mean_gnn, "mean_cnn_acc": mean_cnn,
        "best_weight_on_gnn": best_w, "mean_fused_acc": mean_best,
        "mean_fused_f1": mean_best_f1, "mean_oracle_acc": mean_oracle,
        "weight_sweep_mean_acc": sweep_mean, "per_fold": per_fold,
        "reference": {"P9_DG_gnn": P9_DG_MEAN, "P16a_DG_fusion": P16A_DG_FUSION, "target": TARGET},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(summary, open(args.out, "w"), indent=2)

    # ---- pretty report ----
    def pct(x): return f"{x*100:6.2f}%"
    print("\n" + "=" * 76)
    print("  P17 — DA SOURCE-ONLY BASELINE (lower bound of the LODO-DA benchmark)")
    print("=" * 76)
    print(f"\n  {'Fold':16s} {'GNN':>8s} {'ConvNet':>9s} {'Fused*':>8s} {'Oracle':>8s}")
    print("  " + "-" * 54)
    for t in per_fold:
        r = per_fold[t]
        fused = r["weights"][f"{best_w:.1f}"]["acc"]
        print(f"  {t:16s} {pct(r['gnn_acc'])} {pct(r['cnn_acc'])} {pct(fused)} {pct(r['oracle_acc'])}")
    print("  " + "-" * 54)
    print(f"  {'MEAN':16s} {pct(mean_gnn)} {pct(mean_cnn)} {pct(mean_best)} {pct(mean_oracle)}")
    print(f"\n  Best fusion weight on GNN: w={best_w:.1f}  (ConvNet weight {1-best_w:.1f})")
    print(f"  Fused mean macro-F1: {mean_best_f1*100:.2f}%")
    print("\n  Weight sweep (mean acc):")
    for w in WEIGHTS:
        bar = "  <- best" if w == best_w else ""
        print(f"    w_gnn={w:.1f}: {pct(sweep_mean[f'{w:.1f}'])}{bar}")
    print(f"\n  Reference (DG):  P9 GNN {P9_DG_MEAN*100:.2f}%   P16a fusion {P16A_DG_FUSION*100:.2f}%")
    delta = (mean_best - P16A_DG_FUSION) * 100
    print(f"  Baseline vs P16a DG fusion: {delta:+.2f}pp  "
          f"(should be ~0 — this is the source-only lower bound)")
    print("\n  >>> This is the DA LOWER BOUND. P18+ UDA gains are measured against it.")
    print("  >>> DA numbers are NOT comparable to DG numbers from other folders.")
    print("=" * 76)
    print(f"\n  saved {args.out}")


if __name__ == "__main__":
    main()
