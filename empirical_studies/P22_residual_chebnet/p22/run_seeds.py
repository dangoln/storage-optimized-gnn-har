"""
P22 — STAGE B: seed-average the winning ChebNet config vs the P21 baseline.

Builds results/sweep/<label>_s<seed>/ for run_report.py:

  base_s42 / base_s1 / base_s2
      COPIED from the P21 sweep cells `pearson_topk9_a0.5_s*` (the locked P21
      winner: Pearson graphs + SAGE, 78.10 ± 0.14%) — including the per-seed
      ConvNet probs (frozen branch). Nothing baseline retrains.

  chebnet_<cfg>_s42 / _s1 / _s2
      GNN retrained with ResChebNet (seed 42 reused from Stage A if matching).
      ConvNet npz copied from the same seed's base cell.

Resumable: complete cells are skipped.
"""
import os, sys, glob, shutil, argparse, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
P22 = os.path.dirname(HERE)
SWEEP = os.path.join(P22, "results", "sweep")
SWEEP_CFG = os.path.join(P22, "results", "sweep_cfg")
TARGETS = ["KuHar", "MotionSense", "RealWorld-Thigh", "RealWorld-Waist", "UCI", "WISDM"]

# P21 sweep cells (the new baseline lives there), relative to the PROJECTS tree.
DEFAULT_P21 = os.path.normpath(os.path.join(
    P22, "..", "P21_PearsonGraph", "results", "sweep"))
P21_WINNER_LABEL = "pearson_topk9_a0.5"

GRID = {
    "K2_b2": ["--K", "2", "--blocks", "2"],
    "K3_b2": ["--K", "3", "--blocks", "2"],
    "K3_b3": ["--K", "3", "--blocks", "3"],
    "K3_b4": ["--K", "3", "--blocks", "4"],
}


def _has(d, prefix):
    return len(glob.glob(os.path.join(d, f"{prefix}_*.npz"))) >= len(TARGETS)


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
    label = f"chebnet_{args.config}"

    # 1) Reuse the P21-winner cells as the new baseline — no retraining.
    for s in seeds:
        src = os.path.join(args.p21_sweep, f"{P21_WINNER_LABEL}_s{s}")
        dst = os.path.join(SWEEP, f"base_s{s}")
        if _has(dst, "gnn") and _has(dst, "convnet"):
            print(f"[reuse] base_s{s}: already present", flush=True)
            continue
        if not (_has(src, "gnn") and _has(src, "convnet")):
            raise SystemExit(
                f"[reuse] P21 winner cell incomplete or missing: {src}\n"
                f"        Point --p21_sweep at the P21 results/sweep folder "
                f"(it must contain {P21_WINNER_LABEL}_s{s} with 6 gnn_*.npz + 6 convnet_*.npz).")
        n = _copy_npz(src, dst, "gnn") + _copy_npz(src, dst, "convnet")
        print(f"[reuse] base_s{s}: copied {n} npz from P21 ({P21_WINNER_LABEL})", flush=True)

    # 2) ChebNet arm per seed.
    for s in seeds:
        cell = os.path.join(SWEEP, f"{label}_s{s}")
        stage_a = os.path.join(SWEEP_CFG, args.config)
        if s == 42 and not _has(cell, "gnn") and _has(stage_a, "gnn"):
            n = _copy_npz(stage_a, cell, "gnn")
            print(f"[reuse] {label}_s42: copied {n} gnn npz from Stage A", flush=True)
        if not _has(cell, "gnn"):
            cmd = [sys.executable, "-m", "p22.gnn_predict",
                   "--data_path", args.data_path, "--targets", "all",
                   "--epochs", str(args.epochs), "--log_every", str(args.log_every),
                   "--seed", str(s), "--backbone", "chebnet",
                   "--out_dir", cell] + GRID[args.config]
            print(f"\n>>> [{label} s{s}] {' '.join(cmd[2:])}", flush=True)
            subprocess.run(cmd, cwd=P22, check=True)
        else:
            print(f"[skip] {label}_s{s}: gnn complete", flush=True)
        if not _has(cell, "convnet"):
            n = _copy_npz(os.path.join(SWEEP, f"base_s{s}"), cell, "convnet")
            print(f"[reuse] {label}_s{s}: copied {n} convnet npz (frozen branch, seed {s})",
                  flush=True)

    print("\nDone. Now run:  python -m p22.run_report", flush=True)


if __name__ == "__main__":
    main()
