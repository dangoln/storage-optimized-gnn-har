"""Regenerate the headline results of the thesis from the recorded result files.

No GPU, no DAGHAR benchmark, no retraining: the per-fold prediction files
recorded during the original runs are enough to recompute every number this
script checks. On a laptop it finishes in seconds.

What it checks
--------------
1. The final generalization model: five-seed leave-one-dataset-out accuracy of
   the fused system, recomputed from the recorded per-fold probabilities, and
   its six per-target means.
2. The storage optimization study: the five-seed accuracy of each operator
   variant, read from the recorded seed report.
3. The storage--generalization trade-off points behind the Pareto figure.

Usage
-----
    python verify_results.py            # check everything
    python verify_results.py --verbose  # also show the original report output
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile

import project_paths as PP

TOL = 0.05          # percentage points; recorded files are deterministic, so this is tight
FINAL = "pearson_topk9_a0.5"

# Values as reported in the thesis.
EXPECT_FINAL = {"mean": 77.96, "std": 0.21}
EXPECT_FOLDS = {"KuHar": 67.50, "MotionSense": 87.06, "RealWorld-Thigh": 74.93,
                "RealWorld-Waist": 76.49, "UCI": 86.38, "WISDM": 75.38}
EXPECT_SO = {"full": 77.96, "no_gz": 77.97, "tiny": 76.97, "aw40": 76.89,
             "accel_only": 76.85, "aw30": 75.73, "gyro_only": 73.14}

results = []


def check(label, got, want, tol=TOL, unit="%"):
    ok = got is not None and abs(got - want) <= tol
    results.append(ok)
    got_s = "missing" if got is None else f"{got:6.2f}{unit}"
    print(f"  {'PASS' if ok else 'FAIL'}  {label:<34} {got_s}   thesis {want:6.2f}{unit}")
    return ok


def recompute_final_model(verbose=False):
    """Run the original seed report over the recorded probabilities."""
    print("\n1. Final generalization model — recomputed from recorded per-fold probabilities")
    script = os.path.join(PP.P21_DIR, "p21", "run_report.py")
    if not os.path.isfile(script):
        print("  FAIL  run_report.py not found"); results.append(False); return
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "seed_report.json")
        proc = subprocess.run([sys.executable, script, "--out", out],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            print("  FAIL  report failed:\n" + proc.stderr[-800:])
            results.append(False); return
        if verbose:
            print("\n".join("    " + l for l in proc.stdout.splitlines()))
        agg = json.load(open(out))["aggregate"]
    if FINAL not in agg:
        print(f"  FAIL  condition {FINAL} absent"); results.append(False); return
    a = agg[FINAL]
    print(f"  recomputed from {a['n_seeds']} seeds {a['seeds']}")
    check("five-seed LODO accuracy", a["mean"] * 100, EXPECT_FINAL["mean"])
    check("standard deviation across seeds", a["std"] * 100, EXPECT_FINAL["std"])
    print("  per-target means:")
    for t, want in EXPECT_FOLDS.items():
        check(f"  {t}", a["fold_mean"].get(t, 0) * 100, want)


def check_storage_study():
    """Read the recorded five-seed storage-optimization report."""
    print("\n2. Storage optimization study — recorded five-seed report")
    if not os.path.isfile(PP.P24_SEED_REPORT):
        print("  FAIL  seed report not found"); results.append(False); return
    arms = json.load(open(PP.P24_SEED_REPORT))["arms"]
    # the reference arm is recorded as "full (P21 winner)", so match on the leading token
    index = {k.split(" ")[0]: v for k, v in arms.items()}
    for name, want in EXPECT_SO.items():
        entry = arms.get(name) or index.get(name)
        check(name, entry["fused_mean"] * 100 if entry else None, want)


def check_pareto_points():
    """Check the trade-off points that the Pareto figure is drawn from."""
    print("\n3. Storage--generalization trade-off points")
    if not os.path.isfile(PP.P24_PARETO_CSV):
        print("  FAIL  pareto points not found"); results.append(False); return
    rows = list(csv.DictReader(open(PP.P24_PARETO_CSV)))
    front = sorted(r["label"] for r in rows if r["on_frontier"] == "True")
    for r in rows:
        want = EXPECT_SO.get(r["label"])
        if want is not None:
            check(f"{r['label']} ({float(r['gnn_kb']):.1f} KB)",
                  float(r["fused_acc_pct"]), want)
    ok = front == ["no_gz", "tiny"]
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  Pareto frontier{'':<23} {front}   thesis ['no_gz', 'tiny']")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verbose", action="store_true",
                    help="also print the original seed report output")
    args = ap.parse_args()

    print("=" * 78)
    print("Verifying the reported results from the recorded result files")
    print("=" * 78)
    print(f"  repository : {os.path.basename(PP.REPO_ROOT)}")
    print(f"  benchmark  : not needed for this check"
          f"{' (a copy is present)' if PP.data_available() else ''}")

    recompute_final_model(args.verbose)
    check_storage_study()
    check_pareto_points()

    print("\n" + "=" * 78)
    failed = results.count(False)
    if failed:
        print(f"{failed} of {len(results)} checks FAILED")
    else:
        print(f"All {len(results)} checks passed — recorded results match the thesis.")
    print("=" * 78)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
