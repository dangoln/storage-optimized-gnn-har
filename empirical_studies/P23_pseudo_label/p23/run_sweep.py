"""
P23 — STAGE A: pseudo-label config sweep at seed 42, SELECTED ON SOURCE-VAL.

Trains ONE shared teacher (reused across configs), then 4 students:
    t090_bal : tau=0.90, median class balance   (expected sweet spot)
    t095_bal : tau=0.95, median class balance   (stricter)
    t090     : tau=0.90, no balance             (balance ablation)
    t080_bal : tau=0.80, median class balance   (higher coverage)

Winner picked on mean best source-val accuracy; target-test printed FYI only.
Every cell is resumable.
"""
import os, sys, json, argparse, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P23 = os.path.dirname(HERE)
SWEEP_CFG = os.path.join(P23, "results", "sweep_cfg")
TARGETS = ["KuHar", "MotionSense", "RealWorld-Thigh", "RealWorld-Waist", "UCI", "WISDM"]

GRID = {
    "t090_bal": ["--tau", "0.90", "--balance", "median"],
    "t095_bal": ["--tau", "0.95", "--balance", "median"],
    "t090":     ["--tau", "0.90", "--balance", "none"],
    "t080_bal": ["--tau", "0.80", "--balance", "median"],
}


def _teacher_complete(seed):
    d = os.path.join(P23, "results", "teacher", f"s{seed}")
    return all(os.path.isfile(os.path.join(d, f"tu_{t}.npz")) for t in TARGETS)


def ensure_teacher(seed, data_path, epochs, log_every):
    if _teacher_complete(seed):
        print(f"[sweep] teacher s{seed}: complete — reusing", flush=True)
        return
    cmd = [sys.executable, "-m", "p23.teacher_predict",
           "--data_path", data_path, "--targets", "all",
           "--epochs", str(epochs), "--log_every", str(log_every),
           "--seed", str(seed)]
    print(f"\n>>> [teacher s{seed}] {' '.join(cmd[2:])}", flush=True)
    subprocess.run(cmd, cwd=P23, check=True)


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

    ensure_teacher(args.seed, args.data_path, args.epochs, args.log_every)

    for c in configs:
        out_dir = os.path.join(SWEEP_CFG, c)
        cmd = [sys.executable, "-m", "p23.student_predict",
               "--data_path", args.data_path, "--targets", "all",
               "--epochs", str(args.epochs), "--log_every", str(args.log_every),
               "--seed", str(args.seed), "--out_dir", out_dir] + GRID[c]
        print(f"\n>>> [{c}] {' '.join(cmd[2:])}", flush=True)
        subprocess.run(cmd, cwd=P23, check=True)

    print("\n" + "=" * 78)
    print("  P23 STAGE A — pseudo-label config sweep (seed 42)")
    print("  SELECTION METRIC = mean best source-val acc (target-test shown FYI only)")
    print("=" * 78)
    print(f"\n  {'config':10s} {'src-val mean':>13s} {'tgt-test mean (FYI)':>20s} "
          f"{'PL coverage':>12s} {'PL prec (diag)':>15s}")
    print("  " + "-" * 64)
    rows = {}
    for c in sorted(GRID):
        d = os.path.join(SWEEP_CFG, c)
        vp = os.path.join(d, "val_summary.json")
        pp = os.path.join(d, "pl_stats.json")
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
        cov = prec = float("nan")
        if os.path.isfile(pp):
            st = json.load(open(pp))
            cov = float(np.mean([st[t]["coverage"] for t in TARGETS if t in st]))
            prec = float(np.mean([st[t]["precision_diagnostic"] for t in TARGETS if t in st]))
        rows[c] = sv
        print(f"  {c:10s} {sv*100:12.2f}% {tt*100:19.2f}% {cov*100:11.1f}% {prec*100:14.1f}%")
    if rows:
        best = max(rows, key=rows.get)
        print(f"\n  WINNER (by source-val): {best}")
        print(f"  -> Stage B: set WINNER = \"{best}\" in the notebook and run the next cell")
        json.dump({"winner": best, "src_val": rows},
                  open(os.path.join(P23, "results", "p23_sweep_winner.json"), "w"), indent=2)
    print("=" * 78)


if __name__ == "__main__":
    main()
