"""
P18b — seed × lambda sweep ORCHESTRATOR.

Single-seed deltas are now inside seed/GPU noise (~0.8pp), so CORAL must be judged on
seed-averaged numbers. This script runs every (condition, seed) cell of the sweep and
dumps per-fold target-test probabilities into structured directories:

    results/sweep/base_s<seed>/            ... source-only baseline
    results/sweep/coral_l<lambda>_s<seed>/ ... CORAL at that lambda

It subprocesses the existing per-model runners (each in its own clean interpreter, so
the GNN/ConvNet codebases never collide), and is RESUMABLE — a cell whose 12 npz files
already exist is skipped, so a crashed/restarted run continues where it left off.

By default it also REUSES the already-finished single runs as seed 42:
    results/probs_dg/    -> results/sweep/base_s42/
    results/probs_align/ -> results/sweep/coral_l1.0_s42/   (that run was CORAL λ=1)

Compute is large (each cell ≈ one full 6-fold GNN+ConvNet arm). Control it with
--seeds and --lambdas. A compute-saving recipe: first pick λ at one seed
(--seeds 42 --lambdas 0.3,1,3), then seed-average only the winner
(--seeds 1,2 --lambdas <best>). Analyse with run_seed_report.py.
"""
import os, sys, glob, shutil, argparse, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
P17 = os.path.dirname(HERE)
SWEEP = os.path.join(P17, "results", "sweep")
TARGETS = ["KuHar", "MotionSense", "RealWorld-Thigh", "RealWorld-Waist", "UCI", "WISDM"]


def _complete(d):
    """A cell is complete if all 6 gnn_ and 6 convnet_ npz are present."""
    if not os.path.isdir(d):
        return False
    g = len(glob.glob(os.path.join(d, "gnn_*.npz")))
    c = len(glob.glob(os.path.join(d, "convnet_*.npz")))
    return g >= len(TARGETS) and c >= len(TARGETS)


def _run(module, out_dir, seed, data_path, epochs, log_every, align=None, lam=None):
    cmd = [sys.executable, "-m", f"da_baseline.{module}",
           "--data_path", data_path, "--targets", "all",
           "--epochs", str(epochs), "--log_every", str(log_every),
           "--seed", str(seed), "--out_dir", out_dir]
    if align and align != "none":
        cmd += ["--align", align, "--align_lambda", str(lam)]
    print(f"\n>>> {' '.join(cmd[2:])}", flush=True)
    subprocess.run(cmd, cwd=P17, check=True)


def _maybe_reuse(label, seed, src_dir, dst_dir):
    """Seed an existing finished run into the sweep tree (copy, don't move)."""
    if _complete(dst_dir) or not _complete(src_dir):
        return
    os.makedirs(dst_dir, exist_ok=True)
    for f in glob.glob(os.path.join(src_dir, "*.npz")):
        shutil.copy2(f, dst_dir)
    print(f"[reuse] {label} s{seed}: copied {src_dir} -> {dst_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default=os.environ.get("DATA_PATH"))
    ap.add_argument("--seeds", default="42,1,2", help="comma-separated seeds")
    ap.add_argument("--lambdas", default="0.3,1,3", help="comma-separated CORAL lambdas")
    ap.add_argument("--align", choices=["coral", "mmd"], default="coral")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--no_baseline", action="store_true", help="skip the source-only arm")
    ap.add_argument("--no_reuse", action="store_true",
                    help="don't seed existing probs_dg/probs_align as seed 42")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]
    os.makedirs(SWEEP, exist_ok=True)

    # Build the list of (label, align, lam) conditions.
    conditions = ([] if args.no_baseline else [("base", "none", None)])
    conditions += [(f"{args.align}_l{lam:g}", args.align, lam) for lam in lambdas]

    # Reuse the already-finished single runs as seed 42.
    if not args.no_reuse and 42 in seeds:
        if not args.no_baseline:
            _maybe_reuse("base", 42, os.path.join(P17, "results", "probs_dg"),
                         os.path.join(SWEEP, "base_s42"))
        if args.align == "coral" and 1.0 in lambdas:
            _maybe_reuse("coral_l1", 42, os.path.join(P17, "results", "probs_align"),
                         os.path.join(SWEEP, "coral_l1_s42"))

    total = len(conditions) * len(seeds)
    done = 0
    for (label, align, lam) in conditions:
        for seed in seeds:
            done += 1
            out_dir = os.path.join(SWEEP, f"{label}_s{seed}")
            tag = f"[{done}/{total}] {label} seed={seed}"
            if _complete(out_dir):
                print(f"{tag}: already complete -> skip", flush=True)
                continue
            print(f"\n========== {tag} ==========", flush=True)
            _run("gnn_predict", out_dir, seed, args.data_path,
                 args.epochs, args.log_every, align, lam)
            _run("convnet_predict", out_dir, seed, args.data_path,
                 args.epochs, args.log_every, align, lam)

    print("\n[run_seeds] sweep complete. Analyse with: python da_baseline/run_seed_report.py", flush=True)


if __name__ == "__main__":
    main()
