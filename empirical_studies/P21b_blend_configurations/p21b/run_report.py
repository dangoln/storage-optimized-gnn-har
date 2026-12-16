"""
P21b — seed-averaged report + the PRE-REGISTERED decision rule (see DECISION_RULE.md).

Reads results/sweep/<label>_s<seed>/ cells. Fusion follows the P21 convention exactly
(per seed, the single shared GNN weight w in WEIGHTS that maximises that seed's mean),
so the locked P21 row reproduces 77.96 +/- 0.21 %. A fixed-w=0.6 column is printed
alongside for transparency.

Decision rule — a NEW config replaces the locked P21 model only if ALL hold:
  R1  it beat the locked config on Stage A mean source-val (seed 42)
  R2  5-seed fused mean >= locked mean + 0.5 pp
  R3  every LODO fold's 5-seed fused mean >= the locked model's on that fold
Otherwise P21 stays locked and P21b is reported as a graph-construction ablation.

Also: exact paired Wilcoxon signed-rank (n = 6 folds, per-fold 5-seed means) of each
5-seed config vs the locked model and vs the fully connected base.

Output: results/p21b_seed_report.json
"""
import os, re, sys, json, glob, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P21B = os.path.dirname(HERE)
sys.path.insert(0, P21B)
from p21b.configs import ALL, NEW, LOCKED

SWEEP = os.path.join(P21B, "results", "sweep")
TARGETS = ["KuHar", "MotionSense", "RealWorld-Thigh", "RealWorld-Waist", "UCI", "WISDM"]
WEIGHTS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]
FIXED_W = 0.6
R2_MARGIN_PP = 0.5
BASE = "base"
LOCKED_LABEL = f"pearson_{LOCKED}"


def acc(P, y):
    return float((P.argmax(1) == y).mean())


def load_dir(d):
    out = {}
    for t in TARGETS:
        g, c = os.path.join(d, f"gnn_{t}.npz"), os.path.join(d, f"convnet_{t}.npz")
        if not (os.path.isfile(g) and os.path.isfile(c)):
            return None
        G, C = np.load(g), np.load(c)
        if not np.array_equal(G["labels"], C["labels"]):
            raise SystemExit(f"[report] label alignment error in {d} ({t})")
        out[t] = (G["probs"], C["probs"], G["labels"])
    return out


def discover():
    conds = {}
    for d in sorted(glob.glob(os.path.join(SWEEP, "*_s*"))):
        m = re.match(r"(.+)_s(\d+)$", os.path.basename(d))
        if not m:
            continue
        cond = load_dir(d)
        if cond is not None:
            conds.setdefault(m.group(1), {})[int(m.group(2))] = cond
    return conds


def aggregate(seed_map):
    fold, fold_fixed, gfold = ({t: [] for t in TARGETS} for _ in range(3))
    means, means_fixed, ws, gmeans = [], [], [], []
    for s, cond in sorted(seed_map.items()):
        sweep = {w: {t: acc(w * Pg + (1 - w) * Pc, y) for t, (Pg, Pc, y) in cond.items()}
                 for w in WEIGHTS}
        bw = max(WEIGHTS, key=lambda w: np.mean(list(sweep[w].values())))
        g = {t: acc(Pg, y) for t, (Pg, Pc, y) in cond.items()}
        for t in TARGETS:
            fold[t].append(sweep[bw][t]); fold_fixed[t].append(sweep[FIXED_W][t])
            gfold[t].append(g[t])
        means.append(np.mean(list(sweep[bw].values())))
        means_fixed.append(np.mean(list(sweep[FIXED_W].values())))
        ws.append(bw); gmeans.append(np.mean(list(g.values())))
    return {"n_seeds": len(means), "seeds": sorted(seed_map),
            "mean": float(np.mean(means)), "std": float(np.std(means)),
            "mean_fixed_w0.6": float(np.mean(means_fixed)),
            "std_fixed_w0.6": float(np.std(means_fixed)),
            "best_w_per_seed": ws,
            "gnn_only_mean": float(np.mean(gmeans)), "gnn_only_std": float(np.std(gmeans)),
            "fold_mean": {t: float(np.mean(fold[t])) for t in TARGETS},
            "fold_mean_fixed_w0.6": {t: float(np.mean(fold_fixed[t])) for t in TARGETS},
            "gnn_fold_mean": {t: float(np.mean(gfold[t])) for t in TARGETS}}


def _ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def wilcoxon_exact(a, b):
    d = [x - y for x, y in zip(a, b) if x != y]
    n = len(d)
    if n == 0:
        return {"n": 0, "p_two_sided_exact": 1.0}
    rk = _ranks([abs(x) for x in d])
    wp = sum(r for r, x in zip(rk, d) if x > 0); wm = sum(rk) - wp
    stat = min(wp, wm); cnt = 0
    for signs in itertools.product([0, 1], repeat=n):
        s = sum(r for r, z in zip(rk, signs) if z)
        if min(s, sum(rk) - s) <= stat + 1e-12:
            cnt += 1
    return {"n": n, "W": stat, "W_plus": wp, "W_minus": wm,
            "p_two_sided_exact": cnt / 2 ** n}


def main():
    conds = discover()
    agg = {l: aggregate(sm) for l, sm in conds.items()}
    if BASE not in agg or LOCKED_LABEL not in agg:
        raise SystemExit("[report] base / locked P21 cells missing from results/sweep")
    base, locked = agg[BASE], agg[LOCKED_LABEL]
    winner_file = os.path.join(P21B, "results", "p21b_sweep_winner.json")
    stage_a = json.load(open(winner_file))["configs"] if os.path.isfile(winner_file) else {}

    pct = lambda x: f"{x*100:6.2f}"
    print("\n" + "=" * 96)
    print("  P21b — SEED-AVERAGED REPORT (fused = GNN + frozen ConvNet, P21 fusion convention)")
    print("=" * 96)
    print(f"  {'condition':22s} {'seeds':>5s} {'fused mean±std':>15s} {'fused@w0.6':>11s} "
          f"{'GNN-only':>9s} {'Δ vs base':>10s} {'Δ vs P21':>9s}")
    print("  " + "-" * 90)
    order = [BASE, LOCKED_LABEL] + sorted([l for l in agg if l not in (BASE, LOCKED_LABEL)],
                                          key=lambda l: -agg[l]["mean"])
    for l in order:
        a = agg[l]
        db = "" if l == BASE else f"{(a['mean']-base['mean'])*100:+8.2f}pp"
        dl = "" if l in (BASE, LOCKED_LABEL) else f"{(a['mean']-locked['mean'])*100:+7.2f}pp"
        tag = {BASE: "  (fully connected)", LOCKED_LABEL: "  (P21 locked)"}.get(l, "")
        print(f"  {l:22s} {a['n_seeds']:5d} {pct(a['mean'])}±{a['std']*100:4.2f}% "
              f"{pct(a['mean_fixed_w0.6'])}% {pct(a['gnn_only_mean'])}% {db:>10s} {dl:>9s}{tag}")
    print(f"\n  Sanity: locked P21 row should read 77.96 ± 0.21 % -> "
          f"{locked['mean']*100:.2f} ± {locked['std']*100:.2f} %")

    # Per-fold table for every 5-seed NEW config
    cands = [l for l in agg if l.startswith("pearson_") and l[8:] in NEW and agg[l]["n_seeds"] >= 5]
    out = {"phase": "P21b_blend_sweep", "aggregate": agg, "decision": {}, "wilcoxon": {}}
    for l in cands:
        a = agg[l]; cfg = l[8:]
        print(f"\n  Per-fold fused 5-seed means — {l} vs P21 locked vs base")
        print(f"  {'fold':16s} {'base':>8s} {'P21':>8s} {cfg:>12s} {'Δ vs P21':>9s}  "
              f"{'GNN P21':>8s} {'GNN new':>8s}")
        print("  " + "-" * 76)
        for t in TARGETS:
            print(f"  {t:16s} {pct(base['fold_mean'][t])}% {pct(locked['fold_mean'][t])}% "
                  f"{pct(a['fold_mean'][t]):>11s}% {(a['fold_mean'][t]-locked['fold_mean'][t])*100:+8.2f}  "
                  f"{pct(locked['gnn_fold_mean'][t])}% {pct(a['gnn_fold_mean'][t])}%")
        # Decision rule
        sv_new = stage_a.get(cfg, {}).get("src_val"); sv_lock = stage_a.get(LOCKED, {}).get("src_val")
        r1 = (sv_new is not None and sv_lock is not None and sv_new > sv_lock)
        d_mean = (a["mean"] - locked["mean"]) * 100
        r2 = d_mean >= R2_MARGIN_PP
        worst = min((a["fold_mean"][t] - locked["fold_mean"][t]) * 100 for t in TARGETS)
        r3 = worst >= 0.0
        adopt = r1 and r2 and r3
        out["decision"][l] = {"R1_beats_locked_on_source_val": r1,
                              "src_val_new": sv_new, "src_val_locked": sv_lock,
                              "R2_delta_mean_pp": d_mean, "R2_pass": r2,
                              "R3_worst_fold_delta_pp": worst, "R3_pass": r3,
                              "ADOPT": adopt}
        w = {}
        for ref_name, ref in [("vs_P21_locked", locked), ("vs_base", base)]:
            for key, lab in [("fold_mean", "fused"), ("gnn_fold_mean", "gnn_only")]:
                w[f"{ref_name}_{lab}"] = wilcoxon_exact([a[key][t] for t in TARGETS],
                                                        [ref[key][t] for t in TARGETS])
        out["wilcoxon"][l] = w
        yn = lambda b: "PASS" if b else "fail"
        print(f"\n  DECISION RULE for {cfg}:")
        sv_s = (f"{sv_new*100:.2f}% vs {sv_lock*100:.2f}%" if r1 or sv_new else "n/a")
        print(f"    R1 beats locked on Stage A source-val ... {yn(r1)}  ({sv_s})")
        print(f"    R2 5-seed mean >= locked + {R2_MARGIN_PP} pp ...... {yn(r2)}  ({d_mean:+.2f} pp)")
        print(f"    R3 no fold below locked ................. {yn(r3)}  (worst fold {worst:+.2f} pp)")
        print(f"    Wilcoxon vs P21 (fused) p = {w['vs_P21_locked_fused']['p_two_sided_exact']:.4f}   "
              f"vs base (fused) p = {w['vs_base_fused']['p_two_sided_exact']:.4f}   "
              f"(n=6: smallest attainable p = 0.031)")
        print(f"    => {'ADOPT as the new final model (P24 must be re-run on it)' if adopt else 'KEEP P21 LOCKED — report P21b as a graph-construction ablation'}")
    if not cands:
        print("\n  No NEW config has 5 complete seeds yet — run Stage B.")
    out["locked_sanity"] = {"mean": locked["mean"], "std": locked["std"]}
    p = os.path.join(P21B, "results", "p21b_seed_report.json")
    json.dump(out, open(p, "w"), indent=2)
    print("=" * 96 + f"\n  saved {p}")


if __name__ == "__main__":
    main()
