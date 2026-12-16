"""
Statistical Significance Tests — DAGHAR LODO
==============================================
Paired t-tests + Cohen's d on per-target accuracies for the key
LODO comparisons.

Same convention as the UCI-HAR paper:
  - Effect size (Cohen's d) is the primary reported statistic.
  - p-values are secondary because n=6 LODO targets gives weak
    statistical power.
  - We do NOT apply Bonferroni here: with n=6 it would crush all
    findings; instead we report raw p-values and let effect sizes
    drive the discussion.

Comparisons performed (paired across the 6 target datasets):
  - GAT-baseline vs GCN-baseline       (does attention help under shift?)
  - GCN-NC      vs GCN-baseline        (does NC regularize GCN?)
  - GCN-GS      vs GCN-baseline        (does GS regularize GCN?)
  - GAT-NC      vs GAT-baseline        (does NC regularize GAT?)
  - GAT-GS      vs GAT-baseline        (does GS regularize GAT?)
  - GCN-NC      vs GAT-NC              (which model handles NC better?)
  - GCN-GS      vs GAT-GS              (which model handles GS better?)
  - GCN-NC      vs GAT-baseline        (best vs canonical)
"""

import os
import sys
import json
import numpy as np
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.config import get_config
from data.daghar_loader import DAGHAR_DATASETS


# ─────────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_fold_results(results_root):
    """
    Load all per-fold JSONs into a nested dict:
        results[experiment_name][target_dataset] = fold_dict
    """
    folds_dir = os.path.join(results_root, "lodo", "folds")
    if not os.path.isdir(folds_dir):
        raise FileNotFoundError(f"No folds dir: {folds_dir}")

    out = {}
    for fname in sorted(os.listdir(folds_dir)):
        if not fname.endswith(".json"):
            continue
        with open(os.path.join(folds_dir, fname)) as f:
            d = json.load(f)
        exp = d["experiment_name"]
        tgt = d["target_dataset"]
        out.setdefault(exp, {})[tgt] = d
    return out


def acc_vector(results, exp_name, targets=None):
    """Return per-target accuracy array in target order."""
    targets = targets or DAGHAR_DATASETS
    return np.array([results[exp_name][t]["accuracy"] for t in targets])


# ─────────────────────────────────────────────────────────────────────────────
# Statistics
# ─────────────────────────────────────────────────────────────────────────────

def cohen_d_paired(a, b):
    """
    Cohen's d for paired samples: mean(a-b) / std(a-b, ddof=1).
    Returns 0 if std is 0.
    """
    diff = a - b
    sd = diff.std(ddof=1)
    if sd == 0:
        return 0.0
    return diff.mean() / sd


def interpret_d(d):
    """Standard Cohen's d interpretation."""
    a = abs(d)
    if a < 0.2:
        return "negligible"
    if a < 0.5:
        return "small"
    if a < 0.8:
        return "medium"
    return "large"


def paired_test(name_a, name_b, a, b):
    """
    One paired comparison.
    Returns dict with: comparison, mean_a, mean_b, mean_diff, t, p, d, interp
    """
    diff = a - b
    t_stat, p_val = stats.ttest_rel(a, b)
    d = cohen_d_paired(a, b)
    return {
        "comparison":  f"{name_a} vs {name_b}",
        "n":           len(a),
        "mean_a":      float(a.mean()),
        "mean_b":      float(b.mean()),
        "mean_diff":   float(diff.mean()),
        "t":           float(t_stat),
        "p":           float(p_val),
        "cohen_d":     float(d),
        "effect_size": interpret_d(d),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

COMPARISONS = [
    # ── Attention vs no-attention under domain shift ───────────────────────
    ("gat_baseline", "gcn_baseline"),  # does attention help cross-dataset?

    # ── Does each SO technique regularize GCN? ─────────────────────────────
    ("gcn_red",      "gcn_baseline"),  # random edge dropping
    ("gcn_aw",       "gcn_baseline"),  # adaptive windowing (node drop)
    ("gcn_gs",       "gcn_baseline"),  # graph sparsification (edge pick)
    ("gcn_nc",       "gcn_baseline"),  # node coarsening (merge)

    # ── Does each SO technique regularize GAT? ─────────────────────────────
    ("gat_red",      "gat_baseline"),
    ("gat_aw",       "gat_baseline"),
    ("gat_gs",       "gat_baseline"),
    ("gat_nc",       "gat_baseline"),

    # ── Which architecture handles each SO technique better? ───────────────
    ("gcn_red",      "gat_red"),
    ("gcn_aw",       "gat_aw"),
    ("gcn_gs",       "gat_gs"),
    ("gcn_nc",       "gat_nc"),

    # ── Best-SO vs uncompressed baselines (the "compression-for-free" test)
    ("gcn_nc",       "gat_baseline"),  # best compressed vs canonical baseline
]


def main():
    cfg = get_config()
    results_root = cfg["results_root"]

    print("=" * 70)
    print("  Statistical Significance Tests — DAGHAR LODO")
    print("=" * 70)

    results = load_fold_results(results_root)

    print(f"  Loaded fold results for {len(results)} experiments")
    for exp, fold_dict in results.items():
        print(f"    {exp:18s}  → {len(fold_dict)} targets")
    print()

    # Run comparisons
    rows = []
    print(f"  {'Comparison':<35} {'mean Δ':>9} {'t':>7} {'p':>7} "
          f"{'d':>7} {'effect':>11}")
    print("  " + "-" * 80)

    for a_name, b_name in COMPARISONS:
        if a_name not in results or b_name not in results:
            print(f"  ⚠ skipping {a_name} vs {b_name} (missing data)")
            continue

        a = acc_vector(results, a_name)
        b = acc_vector(results, b_name)
        row = paired_test(a_name, b_name, a, b)
        rows.append(row)

        print(f"  {row['comparison']:<35} "
              f"{row['mean_diff']*100:>+8.2f}% "
              f"{row['t']:>+7.2f} "
              f"{row['p']:>7.4f} "
              f"{row['cohen_d']:>+7.2f} "
              f"{row['effect_size']:>11s}")

    # Save report
    stats_dir = os.path.join(results_root, "stats")
    os.makedirs(stats_dir, exist_ok=True)
    report_path = os.path.join(stats_dir, "significance_report.json")
    with open(report_path, "w") as f:
        json.dump({
            "n_targets":    6,
            "method":       "paired t-test on per-target accuracies",
            "comparisons":  rows,
            "note":         "Effect size (Cohen's d) is the primary statistic; "
                           "with n=6 targets, p-values have weak power.",
        }, f, indent=2)

    print(f"\n  → Saved: {report_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
