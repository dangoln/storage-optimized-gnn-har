"""
P21b — STAGE B: 5-seed run {42, 1, 2, 3, 5} of one config (default: the best NEW
config from Stage A), fused with the SAME frozen per-seed ConvNet probabilities used
by P21 (already in results/sweep/base_s*/convnet_*.npz — copied from P21, nothing
retrained on the ConvNet side).

Seed 42 is reused from Stage A. Resumable per fold.

Usage:
  python -m p21b.run_seeds --data_path "$DATA_PATH"                 # best NEW config
  python -m p21b.run_seeds --data_path "$DATA_PATH" --config topk12_a0.5
"""
import os, sys, glob, json, shutil, argparse, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
P21B = os.path.dirname(HERE)
sys.path.insert(0, P21B)
from p21b.configs import NEW, cli_args

SWEEP = os.path.join(P21B, "results", "sweep")
SWEEP_CFG = os.path.join(P21B, "results", "sweep_cfg")
TARGETS = ["KuHar", "MotionSense", "RealWorld-Thigh", "RealWorld-Waist", "UCI", "WISDM"]


def _has(d, prefix):
    return all(os.path.isfile(os.path.join(d, f"{prefix}_{t}.npz")) for t in TARGETS)


def _copy(src, dst, prefix):
    os.makedirs(dst, exist_ok=True)
    for t in TARGETS:
        shutil.copy2(os.path.join(src, f"{prefix}_{t}.npz"), dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default=os.environ.get("DATA_PATH"))
    ap.add_argument("--config", default=None, help="default: best_new from Stage A")
    ap.add_argument("--seeds", default="42,1,2,3,5")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--log_every", type=int, default=10)
    args = ap.parse_args()

    cfg = args.config
    if cfg is None:
        wp = os.path.join(P21B, "results", "p21b_sweep_winner.json")
        if not os.path.isfile(wp):
            raise SystemExit("Run Stage A first (results/p21b_sweep_winner.json missing).")
        cfg = json.load(open(wp))["best_new"]
    if cfg not in NEW:
        raise SystemExit(f"'{cfg}' is not a NEW P21b config")
    label = f"pearson_{cfg}"
    seeds = [int(s) for s in args.seeds.split(",")]
    print(f"[P21b Stage B] config = {cfg}  seeds = {seeds}", flush=True)

    for s in seeds:
        base = os.path.join(SWEEP, f"base_s{s}")
        if not _has(base, "convnet"):
            raise SystemExit(f"missing frozen ConvNet probs in {base} (should be copied from P21)")
        cell = os.path.join(SWEEP, f"{label}_s{s}")
        stage_a = os.path.join(SWEEP_CFG, cfg)
        if s == 42 and not _has(cell, "gnn") and _has(stage_a, "gnn"):
            _copy(stage_a, cell, "gnn")
            print(f"[reuse] {label}_s42: GNN dumps copied from Stage A", flush=True)
        if not _has(cell, "gnn"):
            cmd = [sys.executable, "-m", "p21b.gnn_predict",
                   "--data_path", args.data_path, "--targets", "all",
                   "--epochs", str(args.epochs), "--log_every", str(args.log_every),
                   "--seed", str(s), "--edge_mode", "pearson",
                   "--out_dir", cell] + cli_args(cfg)
            print(f"\n>>> [{label} s{s}] {' '.join(cmd[2:])}", flush=True)
            subprocess.run(cmd, cwd=P21B, check=True)
        else:
            print(f"[skip] {label}_s{s}: GNN complete", flush=True)
        if not _has(cell, "convnet"):
            _copy(base, cell, "convnet")
            print(f"[reuse] {label}_s{s}: frozen ConvNet probs (seed {s}) copied", flush=True)
    print("\nDone. Now run:  python -m p21b.run_report", flush=True)


if __name__ == "__main__":
    main()
