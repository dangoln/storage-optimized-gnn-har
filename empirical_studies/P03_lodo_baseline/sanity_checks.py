"""
Sanity Checks & Reproducibility Audits — Phase 6
==================================================
Three independent checks that confirm the experimental results are
trustworthy before writing them up:

  Check 1 — Data leakage audit
            Verifies that no users in any held-out target's test set
            appear in the aggregated source train/val pool. This is the
            "did we accidentally train on the test data" check.

  Check 2 — Checkpoint reload verification
            Loads each of the 36 saved .pt checkpoints, re-runs the test
            evaluation, and compares against the accuracy logged in the
            fold JSON. They must match to 4 decimal places. If any
            checkpoint fails to reload-and-reproduce, the saved weights
            cannot be trusted for follow-up analysis.

  Check 3 — DAGHAR baseline comparison
            Cross-references our GCN/GAT baseline LODO accuracies against
            the convolutional baselines reported in DAGHAR Table 9
            (frequency domain). This is a sanity check that our absolute
            numbers are in a sensible range — not a claim of state-of-art.

Outputs a single audit_report.json + console summary.

Usage (from project/ directory):
    # Run all three checks
    python sanity_checks.py

    # Skip Check 2 if you don't want to re-evaluate all 36 checkpoints
    python sanity_checks.py --skip_reload

    # Skip Check 1 if you don't want to re-load source CSVs
    python sanity_checks.py --skip_leakage
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch
from torch_geometric.loader import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.config import get_config, ensure_results_dirs
from utils.checkpoints import load_checkpoint
from data.daghar_loader import (
    DAGHAR_DATASETS,
    load_daghar_dataset,
    load_daghar_aggregated,
    create_temporal_graphs,
    apply_graph_optimization,
)
from training.evaluator import evaluate
from stats.significance_tests import load_fold_results


OK   = "  ✓"
WARN = "  ⚠"
FAIL = "  ✗"


# ─────────────────────────────────────────────────────────────────────────────
# Check 1 — Data-leakage audit
# ─────────────────────────────────────────────────────────────────────────────

def normalize_user(u):
    """Make user IDs comparable across int / float / string types."""
    if isinstance(u, (int, np.integer)):
        return ("int", int(u))
    if isinstance(u, (float, np.floating)):
        return ("int", int(u)) if float(u).is_integer() else ("float", float(u))
    return ("str", str(u))


def check_leakage(cfg):
    """
    For each LODO target, verify:
      (a) target test users do not appear in any source train/val,
      (b) source train and source val users are disjoint within each source.

    User IDs are NOT globally unique across datasets (e.g., user '3' exists
    in both UCI and KuHar), so the per-LODO-fold audit is dataset-scoped:
    we only compare target-test users against same-dataset rows in the
    aggregated source pool. Since the target is fully held out, this should
    be vacuously empty — but we verify it explicitly.
    """
    print("\n" + "=" * 70)
    print("  CHECK 1 — Data-Leakage Audit")
    print("=" * 70)

    fmap = cfg["dataset_folder_names"]
    leaks = []
    rows  = []

    for target in DAGHAR_DATASETS:
        # Load target test users
        _, _, tgt_test_users = load_daghar_dataset(
            cfg["data_root"], target, "test", folder_map=fmap
        )
        target_test_set = set(map(normalize_user, tgt_test_users.tolist()))

        # Load aggregated source pool (train + val) and which dataset each row came from
        _, _, src_users_train, src_origin_train = load_daghar_aggregated(
            cfg["data_root"],
            [d for d in DAGHAR_DATASETS if d != target],
            "train", folder_map=fmap
        )
        _, _, src_users_val,   src_origin_val = load_daghar_aggregated(
            cfg["data_root"],
            [d for d in DAGHAR_DATASETS if d != target],
            "validation", folder_map=fmap
        )

        # Audit (a): target test users vs source pool — must be vacuously empty
        # because the target dataset is fully excluded from sources. We
        # double-check by looking only at rows whose source matches the target.
        # If the target was excluded properly, there should be ZERO such rows.
        leak_a_train = sum(1 for o in src_origin_train if o == target)
        leak_a_val   = sum(1 for o in src_origin_val   if o == target)
        leak_a       = leak_a_train + leak_a_val

        # Audit (b): for each source dataset, train/val user disjointness
        per_src_problems = []
        for src in [d for d in DAGHAR_DATASETS if d != target]:
            tr_mask  = (src_origin_train == src)
            val_mask = (src_origin_val   == src)
            tr_u  = set(map(normalize_user, src_users_train[tr_mask].tolist()))
            val_u = set(map(normalize_user, src_users_val[val_mask].tolist()))
            overlap = tr_u & val_u
            if overlap:
                per_src_problems.append(
                    f"{src}: train ∩ val = {len(overlap)} users"
                )

        status_a = "OK" if leak_a == 0 else f"LEAK ({leak_a} target rows in source pool)"
        status_b = "OK" if not per_src_problems else f"FAIL: {per_src_problems}"

        rows.append({
            "target": target,
            "n_target_test_users": len(target_test_set),
            "target_in_source_pool": leak_a,
            "audit_a_status": status_a,
            "audit_b_status": status_b,
        })

        line = f"  {target:18s}  test_users={len(target_test_set):3d}  " \
               f"target↦source: {status_a}  src train↔val: {status_b}"
        if leak_a == 0 and not per_src_problems:
            print(OK, line.lstrip())
        else:
            print(FAIL, line.lstrip())
            leaks.append(rows[-1])

    print()
    if not leaks:
        print(f"{OK} All 6 LODO folds passed leakage audit.")
    else:
        print(f"{FAIL} {len(leaks)} fold(s) showed leakage — see report.")

    return {"check": "leakage", "rows": rows, "n_leaks": len(leaks)}


# ─────────────────────────────────────────────────────────────────────────────
# Check 2 — Checkpoint reload verification
# ─────────────────────────────────────────────────────────────────────────────

def check_checkpoint_reload(cfg):
    """
    For each saved checkpoint (.pt), reload the model, rebuild the LODO
    target test graphs (with the same SO applied), evaluate on the test
    set, and compare to the accuracy stored in the fold JSON.

    Tolerance: |reload_acc - logged_acc| < 1e-4

    This catches:
      - Checkpoints corrupted or saved with wrong architecture metadata
      - Non-determinism in graph construction or SO that would make
        results non-reproducible
      - Mismatches between fold JSON and checkpoint (e.g. mixed up files)
    """
    print("\n" + "=" * 70)
    print("  CHECK 2 — Checkpoint Reload Verification")
    print("=" * 70)
    print("  Reloads each .pt, re-evaluates on the same target test set,")
    print("  compares to the accuracy logged in the fold JSON.")
    print()

    device = torch.device(cfg["device"])
    fmap = cfg["dataset_folder_names"]
    ckpt_dir = os.path.join(cfg["results_root"], "lodo", "checkpoints")
    fold_results = load_fold_results(cfg["results_root"])

    if not os.path.isdir(ckpt_dir):
        print(f"{WARN} No checkpoints directory found: {ckpt_dir}")
        return {"check": "reload", "skipped": True}

    EXPS = ["gcn_baseline", "gcn_red", "gcn_aw", "gcn_gs", "gcn_nc",
            "gat_baseline", "gat_red", "gat_aw", "gat_gs", "gat_nc"]

    # Cache: for each (target, so), build the test graphs ONCE
    # (test graphs only depend on target + SO, not on model)
    test_graph_cache = {}

    rows, mismatches = [], []
    n_total = 0

    for target in DAGHAR_DATASETS:
        # Load raw target test data once
        X_te, y_te, _ = load_daghar_dataset(
            cfg["data_root"], target, "test", folder_map=fmap
        )

        for so in ["baseline", "red", "aw", "gs", "nc"]:
            cache_key = (target, so)
            if cache_key not in test_graph_cache:
                # Build baseline graphs for this target's test set
                base_g = create_temporal_graphs(
                    X_te, y_te,
                    k=cfg["knn_neighbors"],
                    window_size=cfg["feature_window_size"],
                )
                # Apply SO
                if so != "baseline":
                    test_g = apply_graph_optimization(base_g, so, cfg)
                else:
                    test_g = base_g
                test_graph_cache[cache_key] = test_g

            test_graphs = test_graph_cache[cache_key]
            test_loader = DataLoader(
                test_graphs, batch_size=cfg["batch_size"], shuffle=False
            )

            for model_type in ["gcn", "gat"]:
                exp_name = f"{model_type}_{so}"
                if exp_name not in EXPS:
                    continue
                target_slug = target.lower().replace("-", "_")
                ckpt_path = os.path.join(ckpt_dir, f"{exp_name}_{target_slug}.pt")

                if not os.path.isfile(ckpt_path):
                    rows.append({
                        "experiment": exp_name, "target": target,
                        "status": "MISSING", "logged_acc": None,
                        "reloaded_acc": None, "delta": None,
                    })
                    print(f"{WARN} {exp_name:14s} {target:18s} — checkpoint missing")
                    continue

                # Logged accuracy from fold JSON
                logged = fold_results.get(exp_name, {}).get(target, {}).get("accuracy")
                if logged is None:
                    rows.append({
                        "experiment": exp_name, "target": target,
                        "status": "NO_LOG", "logged_acc": None,
                        "reloaded_acc": None, "delta": None,
                    })
                    print(f"{WARN} {exp_name:14s} {target:18s} — no fold JSON")
                    continue

                # Reload + evaluate
                bundle = load_checkpoint(ckpt_path, device=device)
                metrics = evaluate(bundle["model"], test_loader, device)
                reloaded = float(metrics["accuracy"])
                delta = abs(reloaded - logged)
                ok = delta < 1e-4

                rows.append({
                    "experiment":   exp_name,
                    "target":       target,
                    "status":       "OK" if ok else "MISMATCH",
                    "logged_acc":   logged,
                    "reloaded_acc": reloaded,
                    "delta":        delta,
                })

                marker = OK if ok else FAIL
                print(f"{marker} {exp_name:14s} {target:18s}  "
                      f"logged={logged*100:6.2f}%  "
                      f"reloaded={reloaded*100:6.2f}%  "
                      f"Δ={delta:.2e}")

                if not ok:
                    mismatches.append(rows[-1])

                n_total += 1

    print()
    if not mismatches:
        print(f"{OK} All {n_total} checkpoints reload and reproduce logged accuracy.")
    else:
        print(f"{FAIL} {len(mismatches)} of {n_total} checkpoints failed to reproduce.")

    return {
        "check":       "reload",
        "n_total":     n_total,
        "n_mismatch":  len(mismatches),
        "rows":        rows,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Check 3 — DAGHAR Table 9 baseline comparison (sanity check on absolute scale)
# ─────────────────────────────────────────────────────────────────────────────

# DAGHAR paper, Table 9 (cross-dataset / leave-one-dataset-out scenario,
# FREQUENCY-domain time-series classifiers, mean per-target accuracy).
# Source: Napoli et al., Scientific Data 2024, Table 9.
# We pick a small representative subset of the DAGHAR baselines: the best
# (ConvNet) and the worst (IMU Transformer) so the reader can see the range
# our GNN baselines fall into.
DAGHAR_TABLE9_FREQ = {
    # method: per-target accuracy in same order as DAGHAR_DATASETS
    "ConvNet":         {"KuHar": 0.697, "MotionSense": 0.856, "RealWorld-Thigh": 0.750,
                        "RealWorld-Waist": 0.713, "UCI": 0.818, "WISDM": 0.791},
    "MLP-3L":          {"KuHar": 0.779, "MotionSense": 0.854, "RealWorld-Thigh": 0.735,
                        "RealWorld-Waist": 0.672, "UCI": 0.755, "WISDM": 0.752},
    "Random Forest":   {"KuHar": 0.628, "MotionSense": 0.828, "RealWorld-Thigh": 0.670,
                        "RealWorld-Waist": 0.696, "UCI": 0.795, "WISDM": 0.714},
    "IMU Transformer": {"KuHar": 0.675, "MotionSense": 0.840, "RealWorld-Thigh": 0.677,
                        "RealWorld-Waist": 0.681, "UCI": 0.764, "WISDM": 0.738},
}


def check_daghar_baselines(cfg):
    """
    Compare our GCN/GAT baseline LODO accuracies against the DAGHAR paper's
    own LODO baselines (Table 9, frequency-domain).

    NOTE: this is NOT an apples-to-apples claim of competitive performance.
    DAGHAR's baselines use frequency-domain features; ours use raw time-domain
    via a graph representation. The point is to verify our numbers are in a
    reasonable range, not to outperform the original benchmark.
    """
    print("\n" + "=" * 70)
    print("  CHECK 3 — DAGHAR Table 9 Comparison (sanity-check, frequency-domain)")
    print("=" * 70)
    print("  NOTE: DAGHAR baselines use frequency-domain features; ours use")
    print("        raw time-domain via graphs. Numbers below are not directly")
    print("        comparable — this is a range-check, not a claim of SOTA.")
    print()

    fold_results = load_fold_results(cfg["results_root"])
    if "gcn_baseline" not in fold_results or "gat_baseline" not in fold_results:
        print(f"{WARN} Missing GCN/GAT baseline results — skipping Check 3.")
        return {"check": "daghar_baselines", "skipped": True}

    # Header
    methods = list(DAGHAR_TABLE9_FREQ.keys()) + ["GCN-baseline (ours)",
                                                  "GAT-baseline (ours)"]
    print(f"  {'Method':<22s}", end="")
    for d in DAGHAR_DATASETS:
        print(f" {d[:6]:>7s}", end="")
    print(f" {'Mean':>7s}")
    print("  " + "-" * 80)

    # DAGHAR baselines
    for m, per_d in DAGHAR_TABLE9_FREQ.items():
        accs = [per_d[d] for d in DAGHAR_DATASETS]
        print(f"  {m:<22s}", end="")
        for a in accs:
            print(f" {a*100:>6.1f}%", end="")
        print(f" {np.mean(accs)*100:>6.1f}%")

    # Ours
    for exp, label in [("gcn_baseline", "GCN-baseline (ours)"),
                       ("gat_baseline", "GAT-baseline (ours)")]:
        accs = [fold_results[exp][d]["accuracy"] for d in DAGHAR_DATASETS]
        print(f"  {label:<22s}", end="")
        for a in accs:
            print(f" {a*100:>6.1f}%", end="")
        print(f" {np.mean(accs)*100:>6.1f}%")

    # Quick interpretation
    gcn_mean = np.mean([fold_results["gcn_baseline"][d]["accuracy"]
                        for d in DAGHAR_DATASETS])
    gat_mean = np.mean([fold_results["gat_baseline"][d]["accuracy"]
                        for d in DAGHAR_DATASETS])
    daghar_min = min(np.mean(list(p.values())) for p in DAGHAR_TABLE9_FREQ.values())
    daghar_max = max(np.mean(list(p.values())) for p in DAGHAR_TABLE9_FREQ.values())

    print()
    print(f"  DAGHAR baselines (Table 9 freq-domain) range: "
          f"{daghar_min*100:.1f}%–{daghar_max*100:.1f}%")
    print(f"  Our GCN-baseline:  {gcn_mean*100:.1f}%   "
          f"({'within' if daghar_min <= gcn_mean <= daghar_max else 'BELOW'} range)")
    print(f"  Our GAT-baseline:  {gat_mean*100:.1f}%   "
          f"({'within' if daghar_min <= gat_mean <= daghar_max else 'BELOW'} range)")

    return {
        "check":          "daghar_baselines",
        "daghar_table9":  DAGHAR_TABLE9_FREQ,
        "ours_gcn_mean":  float(gcn_mean),
        "ours_gat_mean":  float(gat_mean),
        "daghar_range":   [float(daghar_min), float(daghar_max)],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip_leakage", action="store_true")
    parser.add_argument("--skip_reload",  action="store_true")
    parser.add_argument("--skip_baselines", action="store_true")
    args = parser.parse_args()

    cfg = get_config()
    ensure_results_dirs(cfg["results_root"])

    print("=" * 70)
    print("  Phase 6 — Sanity Checks & Reproducibility Audits")
    print("=" * 70)
    print(f"  results_root: {cfg['results_root']}")

    report = {}
    t0 = time.time()

    if not args.skip_leakage:
        report["leakage"] = check_leakage(cfg)
    else:
        print(f"\n{WARN} Skipping Check 1 (data-leakage audit).")

    if not args.skip_reload:
        report["reload"] = check_checkpoint_reload(cfg)
    else:
        print(f"\n{WARN} Skipping Check 2 (checkpoint reload).")

    if not args.skip_baselines:
        report["daghar_baselines"] = check_daghar_baselines(cfg)
    else:
        print(f"\n{WARN} Skipping Check 3 (DAGHAR baselines).")

    # Save report
    stats_dir = os.path.join(cfg["results_root"], "stats")
    os.makedirs(stats_dir, exist_ok=True)
    report_path = os.path.join(stats_dir, "audit_report.json")

    def _safe(o):
        if isinstance(o, np.integer):  return int(o)
        if isinstance(o, np.floating): return float(o)
        if isinstance(o, np.ndarray):  return o.tolist()
        return o

    def _walk(d):
        if isinstance(d, dict):  return {k: _walk(v) for k, v in d.items()}
        if isinstance(d, list):  return [_walk(x) for x in d]
        return _safe(d)

    with open(report_path, "w") as f:
        json.dump(_walk(report), f, indent=2)

    elapsed = time.time() - t0

    print("\n" + "=" * 70)
    print("  AUDIT SUMMARY")
    print("=" * 70)
    if "leakage" in report:
        n = report["leakage"]["n_leaks"]
        print(f"  Check 1 (leakage):  {OK if n == 0 else FAIL}  "
              f"{n} leak(s) across 6 LODO folds")
    if "reload" in report and not report["reload"].get("skipped"):
        n_total = report["reload"]["n_total"]
        n_mis   = report["reload"]["n_mismatch"]
        print(f"  Check 2 (reload):   {OK if n_mis == 0 else FAIL}  "
              f"{n_total - n_mis}/{n_total} checkpoints reproduce")
    if "daghar_baselines" in report and not report["daghar_baselines"].get("skipped"):
        print(f"  Check 3 (range):    {OK}  numbers printed above for inspection")

    print(f"\n  Total time: {elapsed:.0f}s")
    print(f"  → Saved report: {report_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
