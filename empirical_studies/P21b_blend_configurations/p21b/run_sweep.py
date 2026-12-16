"""
P21b — STAGE A: train the NEW blend configs at seed 42 and rank ALL configs
(new + the 4 P21 reference configs) on mean SOURCE-VAL accuracy.

Same protocol as P21 Stage A: selection on source-val only, target-test printed
for the record but never used to choose. P21 reference dumps are already in
results/sweep_cfg/ and are not retrained.

Resumable per fold (gnn_predict skips folds already saved).

Usage:
  python -m p21b.run_sweep --data_path "$DATA_PATH" --configs topk12_a0.5,topk9_a0.8
  python -m p21b.run_sweep --report_only
"""
import os, sys, json, argparse, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P21B = os.path.dirname(HERE)
sys.path.insert(0, P21B)
from p21b.configs import ALL, NEW, REFERENCE, LOCKED, DEFAULT_STAGE_A, cli_args

SWEEP_CFG = os.path.join(P21B, "results", "sweep_cfg")
TARGETS = ["KuHar", "MotionSense", "RealWorld-Thigh", "RealWorld-Waist", "UCI", "WISDM"]


def report():
    rows = {}
    print("\n" + "=" * 80)
    print("  P21b STAGE A — blend sweep (seed 42)")
    print("  SELECTION METRIC = mean best source-val acc (target-test shown FYI only)")
    print("=" * 80)
    print(f"\n  {'config':13s} {'k':>3s} {'alpha':>6s} {'src-val mean':>13s} "
          f"{'tgt-test GNN (FYI)':>19s}  origin")
    print("  " + "-" * 70)
    for c in ALL:
        d = os.path.join(SWEEP_CFG, c)
        vp = os.path.join(d, "val_summary.json")
        if not os.path.isfile(vp):
            continue
        vals = json.load(open(vp))
        if not all(t in vals for t in TARGETS):
            print(f"  {c:13s}  (incomplete: {len(vals)}/{len(TARGETS)} folds)")
            continue
        sv = float(np.mean([vals[t] for t in TARGETS]))
        accs = []
        for t in TARGETS:
            z = np.load(os.path.join(d, f"gnn_{t}.npz"))
            accs.append(float((z["probs"].argmax(1) == z["labels"]).mean()))
        rows[c] = {"src_val": sv, "tgt_test_gnn_fyi": float(np.mean(accs))}
        k, a = ALL[c]
        origin = "P21 (locked)" if c == LOCKED else ("P21" if c in REFERENCE else "P21b NEW")
        print(f"  {c:13s} {k:3d} {a:6.2f} {sv*100:12.2f}% {np.mean(accs)*100:18.2f}%  {origin}")
    if not rows:
        print("  no complete configs yet"); return
    overall = max(rows, key=lambda c: rows[c]["src_val"])
    new_done = [c for c in rows if c in NEW]
    best_new = max(new_done, key=lambda c: rows[c]["src_val"]) if new_done else None
    print(f"\n  Overall source-val winner : {overall}")
    if best_new:
        dv = (rows[best_new]["src_val"] - rows[LOCKED]["src_val"]) * 100
        print(f"  Best NEW config           : {best_new}  ({dv:+.2f} pp source-val vs P21 locked)")
        print(f"  -> Stage B runs 5 seeds of {best_new}.")
        if dv <= 0:
            print("     NOTE: it does not beat the locked model on source-val, so it cannot be")
            print("     adopted (decision rule 1). Stage B then only fills the ablation table —")
            print("     you may skip it if time is short.")
    print("=" * 80)
    json.dump({"overall_winner": overall, "best_new": best_new, "locked": LOCKED,
               "configs": rows},
              open(os.path.join(P21B, "results", "p21b_sweep_winner.json"), "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default=os.environ.get("DATA_PATH"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--configs", default=",".join(DEFAULT_STAGE_A))
    ap.add_argument("--report_only", action="store_true")
    args = ap.parse_args()

    if not args.report_only:
        configs = [c for c in args.configs.split(",") if c]
        for c in configs:
            if c not in NEW:
                raise SystemExit(f"'{c}' is not a NEW P21b config (choose from {list(NEW)})")
        for c in configs:
            out_dir = os.path.join(SWEEP_CFG, c)
            cmd = [sys.executable, "-m", "p21b.gnn_predict",
                   "--data_path", args.data_path, "--targets", "all",
                   "--epochs", str(args.epochs), "--log_every", str(args.log_every),
                   "--seed", str(args.seed), "--edge_mode", "pearson",
                   "--out_dir", out_dir] + cli_args(c)
            print(f"\n>>> [{c}] {' '.join(cmd[2:])}", flush=True)
            subprocess.run(cmd, cwd=P21B, check=True)
    report()


if __name__ == "__main__":
    main()
