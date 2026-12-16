"""
P22 — STAGE A: ResChebNet config sweep at one seed, SELECTED ON SOURCE-VAL.

Grid (4 configs, each ≈ one 6-fold GNN-only run):
    K2_b2 : ChebConv K=2, 2 residual blocks  (cheapest)
    K3_b2 : ChebConv K=3, 2 residual blocks  (paper-like receptive field)
    K3_b3 : ChebConv K=3, 3 residual blocks
    K3_b4 : ChebConv K=3, 4 residual blocks  (Yang Fig. 1 depth)

All on the frozen P21-winner graphs (pearson topk9 alpha0.5) with |rho| edge
weights. Winner picked on mean best source-val accuracy; target-test printed
FYI only. Each cell is resumable.
"""
import os, sys, json, argparse, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P22 = os.path.dirname(HERE)
SWEEP_CFG = os.path.join(P22, "results", "sweep_cfg")
TARGETS = ["KuHar", "MotionSense", "RealWorld-Thigh", "RealWorld-Waist", "UCI", "WISDM"]

GRID = {
    "K2_b2": ["--K", "2", "--blocks", "2"],
    "K3_b2": ["--K", "3", "--blocks", "2"],
    "K3_b3": ["--K", "3", "--blocks", "3"],
    "K3_b4": ["--K", "3", "--blocks", "4"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default=os.environ.get("DATA_PATH"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--configs", default="all",
                    help="comma-separated subset of: " + ",".join(GRID))
    args = ap.parse_args()

    configs = list(GRID) if args.configs == "all" else args.configs.split(",")
    for c in configs:
        if c not in GRID:
            raise SystemExit(f"unknown config '{c}' (choose from {list(GRID)})")

    for c in configs:
        out_dir = os.path.join(SWEEP_CFG, c)
        cmd = [sys.executable, "-m", "p22.gnn_predict",
               "--data_path", args.data_path, "--targets", "all",
               "--epochs", str(args.epochs), "--log_every", str(args.log_every),
               "--seed", str(args.seed), "--backbone", "chebnet",
               "--out_dir", out_dir] + GRID[c]
        print(f"\n>>> [{c}] {' '.join(cmd[2:])}", flush=True)
        subprocess.run(cmd, cwd=P22, check=True)

    print("\n" + "=" * 74)
    print("  P22 STAGE A — ResChebNet config sweep (seed 42)")
    print("  SELECTION METRIC = mean best source-val acc (target-test shown FYI only)")
    print("=" * 74)
    print(f"\n  {'config':10s} {'src-val mean':>13s} {'tgt-test mean (FYI)':>20s}")
    print("  " + "-" * 46)
    rows = {}
    for c in sorted(GRID):
        d = os.path.join(SWEEP_CFG, c)
        vp = os.path.join(d, "val_summary.json")
        if not os.path.isfile(vp):
            continue
        vals = json.load(open(vp))
        if len(vals) < len(TARGETS):
            print(f"  {c:10s}  (incomplete: {len(vals)}/{len(TARGETS)} folds)")
            continue
        sv = float(np.mean([vals[t] for t in TARGETS]))
        accs = []
        for t in TARGETS:
            z = np.load(os.path.join(d, f"gnn_{t}.npz"))
            accs.append(float((z["probs"].argmax(1) == z["labels"]).mean()))
        tt = float(np.mean(accs))
        rows[c] = sv
        print(f"  {c:10s} {sv*100:12.2f}% {tt*100:19.2f}%")
    if rows:
        best = max(rows, key=rows.get)
        print(f"\n  WINNER (by source-val): {best}")
        print(f"  -> Stage B: set WINNER = \"{best}\" in the notebook and run the next cell")
        json.dump({"winner": best, "src_val": rows},
                  open(os.path.join(P22, "results", "p22_sweep_winner.json"), "w"), indent=2)
    print("=" * 74)


if __name__ == "__main__":
    main()
