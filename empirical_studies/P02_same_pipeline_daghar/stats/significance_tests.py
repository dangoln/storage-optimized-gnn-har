"""
Statistical Significance Testing — Phase 3
============================================
Runs paired t-tests across 5 CV folds for all 8 SO vs baseline comparisons.
Applies Bonferroni correction for multiple comparisons.

Design:
- Each SO technique is compared against its matching baseline model
  (GCN-RED vs GCN-BASELINE, GAT-RED vs GAT-BASELINE, etc.)
- Paired t-test is appropriate because each fold sees the same data split,
  so fold-level differences are correlated across technique/baseline pairs
- 8 comparisons total (4 techniques × 2 models), Bonferroni α = 0.05/8 = 0.00625
- Both accuracy and F1-macro are tested; accuracy is the primary metric
- Effect size (Cohen's d) reported alongside p-values

Significance markers:
  ***  p < 0.001  (after Bonferroni)
  **   p < 0.01
  *    p < 0.05
  †    p < 0.10  (trend, not significant)
  ns   not significant

Run from project root:
    python stats/significance_tests.py

Output:
    stats/significance_report.json   — machine-readable full results
    (also prints a publication-ready summary table to stdout)
"""

import json
import os
import sys
import numpy as np
from scipy import stats
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────

CV_SUMMARY_PATH = "results/cv/summary/all_cv_results.json"
OUTPUT_PATH     = "stats/significance_report.json"

# 8 comparisons: each SO technique vs its matching baseline model
COMPARISONS = [
    # (SO experiment,   baseline experiment,     label for table)
    ("GCN-RED",      "GCN-BASELINE",  "GCN: RED vs Baseline"),
    ("GAT-RED",      "GAT-BASELINE",  "GAT: RED vs Baseline"),
    ("GCN-NC",       "GCN-BASELINE",  "GCN: NC  vs Baseline"),
    ("GAT-NC",       "GAT-BASELINE",  "GAT: NC  vs Baseline"),
    ("GCN-GS",       "GCN-BASELINE",  "GCN: GS  vs Baseline"),
    ("GAT-GS",       "GAT-BASELINE",  "GAT: GS  vs Baseline"),
    ("GCN-AW",       "GCN-BASELINE",  "GCN: AW  vs Baseline"),
    ("GAT-AW",       "GAT-BASELINE",  "GAT: AW  vs Baseline"),
]

N_COMPARISONS  = len(COMPARISONS)   # 8
ALPHA_NOMINAL  = 0.05
ALPHA_BONF     = ALPHA_NOMINAL / N_COMPARISONS   # 0.00625


# ── Helpers ───────────────────────────────────────────────────────────────────

def sig_marker(p_corrected):
    """Return significance marker based on Bonferroni-corrected p-value."""
    if p_corrected < 0.001:
        return "***"
    elif p_corrected < 0.01:
        return "**"
    elif p_corrected < 0.05:
        return "*"
    elif p_corrected < 0.10:
        return "†"
    else:
        return "ns"


def cohens_d(a, b):
    """
    Cohen's d for paired samples.
    d = mean(diff) / std(diff)
    Interpretation: 0.2 small, 0.5 medium, 0.8 large
    """
    diff = np.array(a) - np.array(b)
    if diff.std(ddof=1) == 0:
        return 0.0
    return float(diff.mean() / diff.std(ddof=1))


def effect_label(d):
    """Qualitative label for Cohen's d."""
    d = abs(d)
    if d < 0.2:
        return "negligible"
    elif d < 0.5:
        return "small"
    elif d < 0.8:
        return "medium"
    else:
        return "large"


def run_paired_ttest(so_accs, base_accs):
    """
    Run a two-tailed paired t-test.
    Returns t-statistic, raw p-value, and 95% CI on the mean difference.
    """
    so   = np.array(so_accs)
    base = np.array(base_accs)
    diff = so - base

    t_stat, p_raw = stats.ttest_rel(so, base)

    # 95% CI on mean difference using t-distribution
    n   = len(diff)
    se  = diff.std(ddof=1) / np.sqrt(n)
    t_crit = stats.t.ppf(0.975, df=n - 1)
    ci_lo  = diff.mean() - t_crit * se
    ci_hi  = diff.mean() + t_crit * se

    return float(t_stat), float(p_raw), float(ci_lo), float(ci_hi)


# ── Main ──────────────────────────────────────────────────────────────────────

def run_significance_tests():
    # Load CV results
    if not os.path.exists(CV_SUMMARY_PATH):
        raise FileNotFoundError(
            f"CV results not found at {CV_SUMMARY_PATH}\n"
            "Run Phase 2 experiments first."
        )

    with open(CV_SUMMARY_PATH) as f:
        cv = json.load(f)

    Path("stats").mkdir(exist_ok=True)

    results = []

    for so_key, base_key, label in COMPARISONS:
        if so_key not in cv or base_key not in cv:
            print(f"  WARNING: {so_key} or {base_key} not found — skipping")
            continue

        so_accs   = cv[so_key]["fold_accuracies"]
        base_accs = cv[base_key]["fold_accuracies"]
        so_f1s    = cv[so_key]["fold_f1s"]
        base_f1s  = cv[base_key]["fold_f1s"]

        # Accuracy test
        t_acc, p_acc_raw, ci_lo_acc, ci_hi_acc = run_paired_ttest(
            so_accs, base_accs
        )
        p_acc_bonf = min(p_acc_raw * N_COMPARISONS, 1.0)

        # F1 test
        t_f1, p_f1_raw, ci_lo_f1, ci_hi_f1 = run_paired_ttest(
            so_f1s, base_f1s
        )
        p_f1_bonf = min(p_f1_raw * N_COMPARISONS, 1.0)

        # Effect sizes
        d_acc = cohens_d(so_accs, base_accs)
        d_f1  = cohens_d(so_f1s,  base_f1s)

        # Mean difference (SO minus baseline, in percentage points)
        mean_diff_acc = (np.mean(so_accs) - np.mean(base_accs)) * 100
        mean_diff_f1  = (np.mean(so_f1s)  - np.mean(base_f1s))  * 100

        result = {
            "comparison":      label,
            "so_experiment":   so_key,
            "base_experiment": base_key,

            # Accuracy
            "so_mean_acc":     float(np.mean(so_accs)   * 100),
            "base_mean_acc":   float(np.mean(base_accs) * 100),
            "mean_diff_acc":   float(mean_diff_acc),
            "ci_lo_acc":       float(ci_lo_acc * 100),
            "ci_hi_acc":       float(ci_hi_acc * 100),
            "t_acc":           float(t_acc),
            "p_acc_raw":       float(p_acc_raw),
            "p_acc_bonf":      float(p_acc_bonf),
            "sig_acc":         sig_marker(p_acc_bonf),
            "cohens_d_acc":    float(d_acc),
            "effect_acc":      effect_label(d_acc),

            # F1
            "so_mean_f1":      float(np.mean(so_f1s)    * 100),
            "base_mean_f1":    float(np.mean(base_f1s)  * 100),
            "mean_diff_f1":    float(mean_diff_f1),
            "ci_lo_f1":        float(ci_lo_f1 * 100),
            "ci_hi_f1":        float(ci_hi_f1 * 100),
            "t_f1":            float(t_f1),
            "p_f1_raw":        float(p_f1_raw),
            "p_f1_bonf":       float(p_f1_bonf),
            "sig_f1":          sig_marker(p_f1_bonf),
            "cohens_d_f1":     float(d_f1),
            "effect_f1":       effect_label(d_f1),

            # Fold-level data (for audit)
            "so_fold_accs":    [round(a * 100, 4) for a in so_accs],
            "base_fold_accs":  [round(a * 100, 4) for a in base_accs],
            "diff_fold_accs":  [round((s - b) * 100, 4)
                                for s, b in zip(so_accs, base_accs)],
        }
        results.append(result)

    # Save JSON report
    report = {
        "n_comparisons":    N_COMPARISONS,
        "alpha_nominal":    ALPHA_NOMINAL,
        "alpha_bonferroni": ALPHA_BONF,
        "correction":       "Bonferroni",
        "test":             "paired t-test (two-tailed)",
        "n_folds":          5,
        "note": (
            "With only 5 folds the paired t-test has 4 degrees of freedom, "
            "giving low statistical power. Results should be interpreted "
            "alongside effect sizes and confidence intervals. "
            "Significance does not imply practical importance."
        ),
        "comparisons": results,
    }

    with open(OUTPUT_PATH, "w") as f:
        json.dump(report, f, indent=2)

    print(f"✓ Significance report saved → {OUTPUT_PATH}")
    return report


def print_significance_table(report):
    """Print a publication-ready significance summary."""
    sep = "=" * 80
    print()
    print(sep)
    print("STATISTICAL SIGNIFICANCE TESTING — Phase 3")
    print(f"Paired t-test  |  Bonferroni correction  "
          f"|  α = {report['alpha_nominal']}  "
          f"|  α_bonf = {report['alpha_bonferroni']:.5f}  "
          f"|  n = {report['n_folds']} folds")
    print(sep)
    print()

    print(f"  {'Comparison':<26} {'Δ Acc':>7}  {'95% CI':>16}  "
          f"{'p (raw)':>9}  {'p (Bonf)':>9}  {'Sig':>4}  "
          f"{'d':>6}  {'Effect'}")
    print("-" * 80)

    for r in report["comparisons"]:
        ci_str = f"[{r['ci_lo_acc']:+.2f}, {r['ci_hi_acc']:+.2f}]"
        print(f"  {r['comparison']:<26} "
              f"{r['mean_diff_acc']:>+6.2f}%  "
              f"{ci_str:>16}  "
              f"{r['p_acc_raw']:>9.4f}  "
              f"{r['p_acc_bonf']:>9.4f}  "
              f"{r['sig_acc']:>4}  "
              f"{r['cohens_d_acc']:>+6.3f}  "
              f"{r['effect_acc']}")

    print("-" * 80)
    print()
    print("  Significance markers (Bonferroni-corrected p-value):")
    print("    ***  p < 0.001    **  p < 0.01    *  p < 0.05")
    print("    †    p < 0.10 (trend)    ns  not significant")
    print()
    print("  Δ Acc = SO mean accuracy − Baseline mean accuracy (pp)")
    print("  95% CI = confidence interval on mean difference")
    print("  d = Cohen's d (paired);  |d|: <0.2 negligible, 0.2–0.5 small,")
    print("                            0.5–0.8 medium, >0.8 large")
    print()

    # Low-power caveat
    print("  ⚠  LOW-POWER NOTE: 5 folds → df=4 → limited statistical power.")
    print("     A non-significant result does not mean no effect exists.")
    print("     Interpret alongside effect sizes and confidence intervals.")
    print()

    print(sep)
    print()

    # Summary by technique
    print("SUMMARY BY TECHNIQUE (accuracy, Bonferroni-corrected)")
    print("-" * 80)
    techniques = ["RED", "NC", "GS", "AW"]
    for tech in techniques:
        gcn = next((r for r in report["comparisons"]
                    if f"GCN: {tech}" in r["comparison"]), None)
        gat = next((r for r in report["comparisons"]
                    if f"GAT: {tech}" in r["comparison"]), None)
        if not gcn or not gat:
            continue
        print(f"  {tech}:")
        print(f"    GCN  Δ={gcn['mean_diff_acc']:+.2f}%  "
              f"p_bonf={gcn['p_acc_bonf']:.4f}  {gcn['sig_acc']}  "
              f"d={gcn['cohens_d_acc']:+.3f} ({gcn['effect_acc']})")
        print(f"    GAT  Δ={gat['mean_diff_acc']:+.2f}%  "
              f"p_bonf={gat['p_acc_bonf']:.4f}  {gat['sig_acc']}  "
              f"d={gat['cohens_d_acc']:+.3f} ({gat['effect_acc']})")
        print()

    print(sep)


if __name__ == "__main__":
    report = run_significance_tests()
    print_significance_table(report)
    print(f"Full report → {OUTPUT_PATH}")
    print()
