"""
P23 — STAGE B: seed-average the winning PL config vs the P21 baseline.

Builds results/sweep/<label>_s<seed>/ for run_report.py:

  base_s42 / base_s1 / base_s2
      COPIED from the P21 winner cells `pearson_topk9_a0.5_s*` (78.10 ± 0.14%),
      including per-seed ConvNet probs (frozen branch).

  pl_<cfg>_s42 / _s1 / _s2
      Teacher (per seed, cached) + student retrained. Seed 42's student is
      reused from Stage A if the config matches. ConvNet npz copied from the
      same seed's base cell.

PROTOCOL: base is DG; pl_* is transductive LODO-DA (target-unlabeled used).
The delta is the legitimate DA-over-source-only gain under the P17 protocol.
Resumable.
"""
import os, sys, glob, shutil, argparse, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
P23 = os.path.dirname(HERE)
SWEEP = os.path.join(P23, "results", "sweep")
SWEEP_CFG = os.path.join(P23, "results", "sweep_cfg")
TARGETS = ["KuHar", "MotionSense", "RealWorld-Thigh", "RealWorld-Waist", "UCI", "WISDM"]

DEFAULT_P21 = os.path.normpath(os.path.join(
    P23, "..", "P21_PearsonGraph", "results", "sweep"))
P21_WINNER_LABEL = "pearson_topk9_a0.5"

GRID = {
    "t090_bal": ["--tau", "0.90", "--balance", "median"],
    "t095_bal": ["--tau", "0.95", "--balance", "median"],
    "t090":     ["--tau", "0.90", "--balance", "none"],
    "t080_bal": ["--tau", "0.80", "--balance", "median"],
}


def _has(d, prefix):
    # exact per-target files (a glob would falsely count the gnn_val_* dumps)
    return all(os.path.isfile(os.path.join(d, f"{prefix}_{t}.npz")) for t in TARGETS)


def _copy_npz(src, dst, prefix):
    os.makedirs(dst, exist_ok=True)
    n = 0
    for f in glob.glob(os.path.join(src, f"{prefix}_*.npz")):
        shutil.copy2(f, dst); n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default=os.environ.get("DATA_PATH"))
    ap.add_argument("--config", required=True, choices=list(GRID))
    ap.add_argument("--seeds", default="42,1,2", help="comma-separated seeds")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--p21_sweep", default=DEFAULT_P21,
                    help="path to P21 results/sweep (pearson_topk9_a0.5_s* cells)")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    label = f"pl_{args.config}"

    # 1) Reuse the P21-winner cells as baseline — no retraining.
    for s in seeds:
        src = os.path.join(args.p21_sweep, f"{P21_WINNER_LABEL}_s{s}")
        dst = os.path.join(SWEEP, f"base_s{s}")
        if _has(dst, "gnn") and _has(dst, "convnet"):
            print(f"[reuse] base_s{s}: already present", flush=True)
            continue
        if not (_has(src, "gnn") and _has(src, "convnet")):
            raise SystemExit(
                f"[reuse] P21 winner cell incomplete or missing: {src}\n"
                f"        Point --p21_sweep at the P21 results/sweep folder.")
        n = _copy_npz(src, dst, "gnn") + _copy_npz(src, dst, "convnet")
        print(f"[reuse] base_s{s}: copied {n} npz from P21 ({P21_WINNER_LABEL})", flush=True)

    # 2) Teacher + student per seed.
    for s in seeds:
        # teacher (cached per seed)
        tdir = os.path.join(P23, "results", "teacher", f"s{s}")
        if not all(os.path.isfile(os.path.join(tdir, f"tu_{t}.npz")) for t in TARGETS):
            cmd = [sys.executable, "-m", "p23.teacher_predict",
                   "--data_path", args.data_path, "--targets", "all",
                   "--epochs", str(args.epochs), "--log_every", str(args.log_every),
                   "--seed", str(s)]
            print(f"\n>>> [teacher s{s}] {' '.join(cmd[2:])}", flush=True)
            subprocess.run(cmd, cwd=P23, check=True)
        else:
            print(f"[skip] teacher s{s}: complete", flush=True)

        # student
        cell = os.path.join(SWEEP, f"{label}_s{s}")
        stage_a = os.path.join(SWEEP_CFG, args.config)
        if s == 42 and not _has(cell, "gnn") and _has(stage_a, "gnn"):
            n = _copy_npz(stage_a, cell, "gnn")
            # carry the source-val dumps too (P24 learned fusion)
            for f in glob.glob(os.path.join(stage_a, "gnn_val_*.npz")):
                shutil.copy2(f, cell)
            print(f"[reuse] {label}_s42: copied {n} gnn npz from Stage A", flush=True)
        if not _has(cell, "gnn"):
            cmd = [sys.executable, "-m", "p23.student_predict",
                   "--data_path", args.data_path, "--targets", "all",
                   "--epochs", str(args.epochs), "--log_every", str(args.log_every),
                   "--seed", str(s), "--out_dir", cell] + GRID[args.config]
            print(f"\n>>> [{label} s{s}] {' '.join(cmd[2:])}", flush=True)
            subprocess.run(cmd, cwd=P23, check=True)
        else:
            print(f"[skip] {label}_s{s}: gnn complete", flush=True)
        if not _has(cell, "convnet"):
            n = _copy_npz(os.path.join(SWEEP, f"base_s{s}"), cell, "convnet")
            print(f"[reuse] {label}_s{s}: copied {n} convnet npz (frozen branch, seed {s})",
                  flush=True)

    print("\nDone. Now run:  python -m p23.run_report", flush=True)


if __name__ == "__main__":
    main()
