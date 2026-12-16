"""
P21b — macro precision / recall / F1 for a 5-seed config (same computation as the
P21 metrics cell; fused at w = 0.6). No retraining.

Usage: python -m p21b.full_metrics --label pearson_topk12_a0.5
Output: results/p21b_full_metrics_<label>.json
"""
import os, re, glob, json, argparse
import numpy as np
from sklearn.metrics import precision_recall_fscore_support

HERE = os.path.dirname(os.path.abspath(__file__))
P21B = os.path.dirname(HERE)
SWEEP = os.path.join(P21B, "results", "sweep")
TARGETS = ["KuHar", "MotionSense", "RealWorld-Thigh", "RealWorld-Waist", "UCI", "WISDM"]
FUSED_W = 0.6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    args = ap.parse_args()
    dirs = sorted(glob.glob(os.path.join(SWEEP, f"{args.label}_s*")))
    seeds = [int(re.search(r"_s(\d+)$", d).group(1)) for d in dirs]
    print(f"{args.label}: seeds {seeds}")
    per_seed = {}
    for d, s in zip(dirs, seeds):
        fm, P_all, Y_all = {}, [], []
        for t in TARGETS:
            G, C = np.load(os.path.join(d, f"gnn_{t}.npz")), np.load(os.path.join(d, f"convnet_{t}.npz"))
            y = G["labels"]; pr = (FUSED_W * G["probs"] + (1 - FUSED_W) * C["probs"]).argmax(1)
            p, r, f, _ = precision_recall_fscore_support(y, pr, labels=np.unique(y),
                                                         average="macro", zero_division=0)
            fm[t] = {"precision": p * 100, "recall": r * 100, "f1": f * 100,
                     "accuracy": float((pr == y).mean() * 100), "n": int(len(y))}
            P_all.append(pr); Y_all.append(y)
        y, pr = np.concatenate(Y_all), np.concatenate(P_all)
        p, r, f, _ = precision_recall_fscore_support(y, pr, labels=np.unique(y),
                                                     average="macro", zero_division=0)
        fm["OVERALL"] = {"precision": p * 100, "recall": r * 100, "f1": f * 100,
                         "accuracy": float((pr == y).mean() * 100)}
        per_seed[s] = fm
    print(f"\n{'Fold':18s} {'Acc':>7s} {'Prec':>7s} {'Rec':>7s} {'F1':>12s}  (macro, mean over {len(seeds)} seeds)")
    summ = {}
    for t in TARGETS + ["OVERALL"]:
        g = lambda k: [per_seed[s][t][k] for s in seeds]
        summ[t] = {"acc_mean": np.mean(g("accuracy")), "acc_std": np.std(g("accuracy")),
                   "prec_mean": np.mean(g("precision")), "rec_mean": np.mean(g("recall")),
                   "f1_mean": np.mean(g("f1")), "f1_std": np.std(g("f1"))}
        r = summ[t]
        print(f"  {t:16s} {r['acc_mean']:6.2f}% {r['prec_mean']:6.2f}% {r['rec_mean']:6.2f}% "
              f"{r['f1_mean']:6.2f}%±{r['f1_std']:.2f}")
    out = os.path.join(P21B, "results", f"p21b_full_metrics_{args.label}.json")
    json.dump({"label": args.label, "seeds": seeds, "fused_w": FUSED_W,
               "per_seed": per_seed, "seed_avg_summary": summ},
              open(out, "w"), indent=2, default=float)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
