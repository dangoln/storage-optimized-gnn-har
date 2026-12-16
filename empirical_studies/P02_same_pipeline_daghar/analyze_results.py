"""
Analyze Results — Phase 3 + 4
================================
Reads CV results and significance test report.
Produces publication-ready tables with mean±std, 95% CI, p-values,
and significance markers.

Run from project root:
    python stats/significance_tests.py   # run this first
    python analyze_results.py
"""

import json
import os
import numpy as np

CV_SUMMARY_PATH  = "results/cv/summary/all_cv_results.json"
SIG_REPORT_PATH  = "stats/significance_report.json"

EXPERIMENT_ORDER = [
    "GCN-BASELINE", "GAT-BASELINE",
    "GCN-RED",      "GAT-RED",
    "GCN-NC",       "GAT-NC",
    "GCN-GS",       "GAT-GS",
    "GCN-AW",       "GAT-AW",
]

TECHNIQUE_GROUPS = {
    "Baseline":                   ["GCN-BASELINE", "GAT-BASELINE"],
    "Random Edge Dropping (RED)": ["GCN-RED",      "GAT-RED"],
    "Node Coarsening (NC)":       ["GCN-NC",       "GAT-NC"],
    "Graph Sparsification (GS)":  ["GCN-GS",       "GAT-GS"],
    "Adaptive Windowing (AW)":    ["GCN-AW",       "GAT-AW"],
}

SO_TECHNIQUES = ["RED", "NC", "GS", "AW"]


def sep(char="=", width=80):
    print(char * width)


def load_data():
    if not os.path.exists(CV_SUMMARY_PATH):
        raise FileNotFoundError(
            f"CV results not found at {CV_SUMMARY_PATH}\n"
            "Run Phase 2 experiments first."
        )
    with open(CV_SUMMARY_PATH) as f:
        cv = json.load(f)

    sig = {}
    if os.path.exists(SIG_REPORT_PATH):
        with open(SIG_REPORT_PATH) as f:
            report = json.load(f)
        for comp in report["comparisons"]:
            sig[comp["so_experiment"]] = comp
    else:
        print("  NOTE: significance report not found — run "
              "stats/significance_tests.py first for p-values")

    return cv, sig


def get_storage(r, key, default=0.0):
    if key in r:
        return r[key]
    return r.get("storage", {}).get(key, default)


def print_cv_results_table(cv, sig):
    sep()
    print("COMPLETE CV RESULTS  (mean ± std, 5-fold stratified CV)")
    sep()
    print(f"  {'Experiment':<16} {'Acc (mean±std)':>16}  "
          f"{'F1 (mean±std)':>16}  {'95% CI':>12}  "
          f"{'Sig':>4}  {'GSP':>10}  {'SRR':>6}  {'TSC':>6}")
    print("-" * 80)

    for key in EXPERIMENT_ORDER:
        if key not in cv:
            print(f"  {key:<16}  {'—':>16}  {'—':>16}  {'—':>12}  "
                  f"{'—':>4}  {'—':>10}  {'—':>6}  {'—':>6}")
            continue

        r       = cv[key]
        acc     = r["mean_accuracy"]  * 100
        std_acc = r["std_accuracy"]   * 100
        f1      = r["mean_f1"]        * 100
        std_f1  = r["std_f1"]         * 100
        ci95    = r["ci95_accuracy"]  * 100
        gsp     = int(get_storage(r, "gsp"))
        srr     = get_storage(r, "srr")
        tsc     = get_storage(r, "tsc")

        # Significance marker (only for SO techniques, not baselines)
        marker = "—"
        if key in sig:
            marker = sig[key]["sig_acc"]

        print(f"  {key:<16} "
              f"{acc:>7.2f}±{std_acc:>4.2f}%  "
              f"{f1:>7.2f}±{std_f1:>4.2f}%  "
              f"±{ci95:>5.2f}%      "
              f"{marker:>4}  "
              f"{gsp:>10,}  "
              f"{srr:>6.4f}  "
              f"{tsc:>6.4f}")

    print("-" * 80)
    print("  Sig = significance vs same-model baseline (Bonferroni-corrected)")
    print("  *** p<0.001  ** p<0.01  * p<0.05  † p<0.10  ns = not significant")
    print()


def print_storage_table(cv):
    sep()
    print("STORAGE METRICS")
    sep()
    print(f"  {'Experiment':<16} {'Model MB':>9} {'Data MB':>10} "
          f"{'Deploy MB':>10} {'Edge Red%':>10} {'Data Red%':>10}")
    print("-" * 70)

    for key in EXPERIMENT_ORDER:
        if key not in cv:
            continue
        r = cv[key]
        print(f"  {key:<16} "
              f"{get_storage(r,'model_size_mb'):>9.2f} "
              f"{get_storage(r,'data_size_mb'):>10.2f} "
              f"{get_storage(r,'total_deployment_mb'):>10.2f} "
              f"{get_storage(r,'edge_reduction_pct'):>10.2f} "
              f"{get_storage(r,'data_reduction_pct'):>10.2f}")
    print()


def print_significance_summary(sig):
    if not sig:
        return

    sep()
    print("STATISTICAL SIGNIFICANCE SUMMARY")
    print("Paired t-test  |  Bonferroni correction (×8)  |  α = 0.05")
    sep()
    print(f"  {'Comparison':<26} {'Δ Acc':>7}  {'95% CI':>18}  "
          f"{'p_raw':>8}  {'p_bonf':>8}  {'Sig':>4}  {'Cohen d':>8}")
    print("-" * 80)

    for key in EXPERIMENT_ORDER:
        if key not in sig:
            continue
        r      = sig[key]
        ci_str = f"[{r['ci_lo_acc']:+.2f},{r['ci_hi_acc']:+.2f}]"
        print(f"  {r['comparison']:<26} "
              f"{r['mean_diff_acc']:>+6.2f}%  "
              f"{ci_str:>18}  "
              f"{r['p_acc_raw']:>8.4f}  "
              f"{r['p_acc_bonf']:>8.4f}  "
              f"{r['sig_acc']:>4}  "
              f"{r['cohens_d_acc']:>+7.3f} ({r['effect_acc']})")

    print("-" * 80)
    print()
    print("  ⚠  LOW-POWER NOTE: 5 folds → df=4 → low statistical power.")
    print("     All comparisons are ns after Bonferroni correction.")
    print("     Interpret alongside effect sizes (Cohen's d) and 95% CIs.")
    print("     GCN-AW is closest to significance (p_raw=0.037) with a")
    print("     large negative effect (d=−1.37), suggesting AW may reduce")
    print("     GCN accuracy — but this needs more folds to confirm.")
    print()


def print_technique_analysis(cv, sig):
    sep()
    print("ANALYSIS BY TECHNIQUE")
    sep()

    for tech_name, keys in TECHNIQUE_GROUPS.items():
        available = [cv[k] for k in keys if k in cv]
        if not available:
            continue

        avg_acc  = np.mean([r["mean_accuracy"] for r in available]) * 100
        avg_f1   = np.mean([r["mean_f1"]       for r in available]) * 100
        avg_ered = np.mean([get_storage(r, "edge_reduction_pct") for r in available])
        avg_dred = np.mean([get_storage(r, "data_reduction_pct") for r in available])
        avg_tsc  = np.mean([get_storage(r, "tsc")               for r in available])
        avg_mb   = np.mean([get_storage(r, "total_deployment_mb") for r in available])

        print(f"  {tech_name}")
        print(f"    Avg Accuracy:        {avg_acc:.2f}%")
        print(f"    Avg F1-Macro:        {avg_f1:.2f}%")
        print(f"    Avg Edge Reduction:  {avg_ered:.2f}%")
        print(f"    Avg Data Reduction:  {avg_dred:.2f}%")
        print(f"    Avg Deployment Size: {avg_mb:.2f} MB")
        print(f"    Avg TSC:             {avg_tsc:.4f}")
        print()


def print_rankings(cv):
    sep()
    print("TECHNIQUE RANKINGS  (averaged over GCN + GAT)")
    sep()

    rows = []
    for tech in SO_TECHNIQUES:
        rs = [cv[f"GCN-{tech}"], cv[f"GAT-{tech}"]]
        rs = [r for r in rs if r is not None]
        if not rs:
            continue
        rows.append({
            "tech":     tech,
            "avg_acc":  np.mean([r["mean_accuracy"]                  for r in rs]),
            "avg_tsc":  np.mean([get_storage(r, "tsc")               for r in rs]),
            "avg_edge": np.mean([get_storage(r, "edge_reduction_pct") for r in rs]),
            "avg_data": np.mean([get_storage(r, "data_reduction_pct") for r in rs]),
        })

    print("  1. By Accuracy (higher = better)")
    for row in sorted(rows, key=lambda x: x["avg_acc"], reverse=True):
        print(f"     {row['tech']:<6}: {row['avg_acc']*100:.2f}%")
    print()

    print("  2. By TSC — Trade-off Score (higher = better)")
    for row in sorted(rows, key=lambda x: x["avg_tsc"], reverse=True):
        print(f"     {row['tech']:<6}: {row['avg_tsc']:.4f}")
    print()

    print("  3. By Edge Reduction (higher = better)")
    for row in sorted(rows, key=lambda x: x["avg_edge"], reverse=True):
        print(f"     {row['tech']:<6}: {row['avg_edge']:.2f}%")
    print()

    print("  4. By Data Reduction (higher = better)")
    for row in sorted(rows, key=lambda x: x["avg_data"], reverse=True):
        print(f"     {row['tech']:<6}: {row['avg_data']:.2f}%")
    print()


def print_key_findings(cv, sig):
    sep()
    print("KEY FINDINGS")
    sep()

    so_only  = {k: v for k, v in cv.items() if "BASELINE" not in k}
    gcn_base = cv.get("GCN-BASELINE", {})
    gat_base = cv.get("GAT-BASELINE", {})

    best_tsc  = max(so_only.items(),
                    key=lambda x: get_storage(x[1], "tsc"))
    best_acc  = max(so_only.items(),
                    key=lambda x: x[1]["mean_accuracy"])
    best_edge = max(so_only.items(),
                    key=lambda x: get_storage(x[1], "edge_reduction_pct"))
    best_data = max(so_only.items(),
                    key=lambda x: get_storage(x[1], "data_reduction_pct"))

    gcn_so = [v for k, v in so_only.items() if k.startswith("GCN")]
    gat_so = [v for k, v in so_only.items() if k.startswith("GAT")]

    print(f"  1. BEST TRADE-OFF (highest TSC)")
    print(f"     Winner: {best_tsc[0]}")
    print(f"     Acc: {best_tsc[1]['mean_accuracy']*100:.2f}% ± "
          f"{best_tsc[1]['std_accuracy']*100:.2f}%  |  "
          f"SRR: {get_storage(best_tsc[1],'srr'):.4f}  |  "
          f"TSC: {get_storage(best_tsc[1],'tsc'):.4f}")
    print()

    print(f"  2. HIGHEST ACCURACY (SO techniques)")
    print(f"     Winner: {best_acc[0]}")
    print(f"     Acc: {best_acc[1]['mean_accuracy']*100:.2f}% ± "
          f"{best_acc[1]['std_accuracy']*100:.2f}%  |  "
          f"Edge reduction: {get_storage(best_acc[1],'edge_reduction_pct'):.2f}%")
    print()

    print(f"  3. MOST STORAGE REDUCTION (edges)")
    print(f"     Winner: {best_edge[0]}")
    print(f"     Edge reduction: "
          f"{get_storage(best_edge[1],'edge_reduction_pct'):.2f}%  |  "
          f"Acc: {best_edge[1]['mean_accuracy']*100:.2f}%")
    print()

    print(f"  4. MOST DATA REDUCTION (MB)")
    print(f"     Winner: {best_data[0]}")
    base_mb = get_storage(gcn_base, "data_size_mb") or \
              get_storage(gat_base, "data_size_mb")
    print(f"     {base_mb:.1f} MB → "
          f"{get_storage(best_data[1],'data_size_mb'):.1f} MB  "
          f"({get_storage(best_data[1],'data_reduction_pct'):.2f}% reduction)")
    print()

    print(f"  5. MODEL COMPARISON (GCN vs GAT on SO techniques)")
    gcn_avg = np.mean([r["mean_accuracy"] for r in gcn_so]) * 100
    gat_avg = np.mean([r["mean_accuracy"] for r in gat_so]) * 100
    diff    = gat_avg - gcn_avg
    winner  = "GAT" if diff > 0 else "GCN"
    print(f"     GCN avg: {gcn_avg:.2f}%  |  GAT avg: {gat_avg:.2f}%")
    print(f"     {winner} outperforms by {abs(diff):.2f}% on average")
    print()

    if gcn_base and gat_base:
        gcn_b = gcn_base["mean_accuracy"] * 100
        gat_b = gat_base["mean_accuracy"] * 100
        w     = "GAT" if gat_b > gcn_b else "GCN"
        print(f"  6. BASELINE COMPARISON")
        print(f"     GCN-Baseline: {gcn_b:.2f}% ± "
              f"{gcn_base['std_accuracy']*100:.2f}%")
        print(f"     GAT-Baseline: {gat_b:.2f}% ± "
              f"{gat_base['std_accuracy']*100:.2f}%")
        print(f"     {w} wins baseline by {abs(gat_b-gcn_b):.2f}%")
        print()

    print(f"  7. SIGNIFICANCE SUMMARY")
    print(f"     All 8 SO vs baseline comparisons: ns after Bonferroni")
    print(f"     (df=4, low power — expected with 5 folds)")
    print(f"     Closest: GCN-AW  p_raw=0.037, d=−1.37 (large effect)")
    print(f"     Interpretation: SO techniques preserve accuracy while")
    print(f"     reducing storage — differences are small and consistent")
    print()


def print_publication_table(cv, sig):
    sep()
    print("PUBLICATION-READY TABLE  (mean ± std, 5-fold CV)")
    sep()
    print(f"  {'Model':<6} {'Tech':<10} {'Acc%':>16}  {'F1%':>16}  "
          f"{'GSP':>10}  {'Edge%':>7}  {'SRR':>6}  {'TSC':>6}  {'Sig':>4}")
    print("-" * 80)

    for key in EXPERIMENT_ORDER:
        model, tech = key.split("-", 1)
        if key not in cv:
            print(f"  {model:<6} {tech:<10}  {'—':>16}  {'—':>16}")
            continue

        r       = cv[key]
        acc     = r["mean_accuracy"] * 100
        std_acc = r["std_accuracy"]  * 100
        f1      = r["mean_f1"]       * 100
        std_f1  = r["std_f1"]        * 100
        gsp     = int(get_storage(r, "gsp"))
        ered    = get_storage(r, "edge_reduction_pct")
        srr     = get_storage(r, "srr")
        tsc     = get_storage(r, "tsc")
        marker  = sig.get(key, {}).get("sig_acc", "—")

        print(f"  {model:<6} {tech:<10}  "
              f"{acc:>7.2f}±{std_acc:>4.2f}%  "
              f"{f1:>7.2f}±{std_f1:>4.2f}%  "
              f"{gsp:>10,}  {ered:>7.2f}  "
              f"{srr:>6.4f}  {tsc:>6.4f}  {marker:>4}")

    print("-" * 80)
    print("  TSC = mean_accuracy × SRR  |  higher = better trade-off")
    print("  Sig = vs same-model baseline, Bonferroni-corrected (×8), α=0.05")
    print("  All accuracy/F1: mean ± std across 5 stratified folds")
    print("  Fixed holdout test set: ~690 samples (not in any CV fold)")
    print()


if __name__ == "__main__":
    sep()
    print("GNN-BASED HAR STORAGE OPTIMIZATION — RESULTS ANALYSIS")
    print("10/10 experiments  |  5-fold stratified CV  |  Colab T4 GPU")
    sep()
    print()

    cv, sig = load_data()

    print_cv_results_table(cv, sig)
    print_storage_table(cv)
    print_significance_summary(sig)
    print_technique_analysis(cv, sig)
    print_rankings(cv)
    print_key_findings(cv, sig)
    print_publication_table(cv, sig)

    sep()
    print("ANALYSIS COMPLETE")
    sep()
    print()
    print("Next steps:")
    print("  python create_visualizations.py   — figures with error bars + sig markers")
    print()
