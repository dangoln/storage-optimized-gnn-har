"""
LODO Results Analyzer — Phase 4
=================================
Generates the four publication tables from the 36 fold-result JSONs:

  T1 — Dataset summary (samples, users, classes per dataset)
  T2 — Main LODO results (accuracy + F1 per target × experiment)
  T3 — Storage-accuracy trade-off summary
  T4 — Statistical comparisons (calls stats/significance_tests.py)

Outputs:
  - Pretty-printed tables to stdout
  - CSV files in results/tables/
  - LaTeX-ready .tex files in results/tables/

Usage (from project/ directory):
    python analyze_lodo.py
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.config import get_config, ensure_results_dirs
from data.daghar_loader import (
    DAGHAR_DATASETS, DAGHAR_DATASET_CLASSES, DAGHAR_ACTIVITY_NAMES,
    load_daghar_dataset,
)
from stats.significance_tests import (
    load_fold_results, acc_vector, paired_test, COMPARISONS,
)


# Display order for experiments in tables.
# Ordered by SO technique (Baseline, RED, AW, GS, NC) for each model.
# This ordering — from no compression through increasing SRR — makes the
# Pareto structure readable in every table and figure.
EXPERIMENT_ORDER = [
    ("gcn_baseline", "GCN", "Baseline"),
    ("gcn_red",      "GCN", "RED"),
    ("gcn_aw",       "GCN", "AW"),
    ("gcn_gs",       "GCN", "GS"),
    ("gcn_nc",       "GCN", "NC"),
    ("gat_baseline", "GAT", "Baseline"),
    ("gat_red",      "GAT", "RED"),
    ("gat_aw",       "GAT", "AW"),
    ("gat_gs",       "GAT", "GS"),
    ("gat_nc",       "GAT", "NC"),
]


# ─────────────────────────────────────────────────────────────────────────────
# T1 — Dataset summary
# ─────────────────────────────────────────────────────────────────────────────

def build_table_t1(cfg):
    """Per-dataset: train/val/test sample counts + users + classes."""
    fmap = cfg["dataset_folder_names"]
    rows = []
    for ds in DAGHAR_DATASETS:
        row = {"Dataset": ds}
        for split in ("train", "validation", "test"):
            X, y, users = load_daghar_dataset(
                cfg["data_root"], ds, split, folder_map=fmap
            )
            row[f"N_{split}"]     = len(y)
            row[f"users_{split}"] = len(set(users.tolist()))
        row["classes"]   = len(DAGHAR_DATASET_CLASSES[ds])
        row["class_set"] = sorted(DAGHAR_DATASET_CLASSES[ds])
        rows.append(row)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# T2 — Main LODO results
# ─────────────────────────────────────────────────────────────────────────────

def build_table_t2(results):
    """Per-experiment per-target accuracy and F1."""
    rows = []
    for exp_key, model_label, so_label in EXPERIMENT_ORDER:
        if exp_key not in results:
            continue
        accs, f1s = [], []
        row = {"Model": model_label, "SO": so_label}
        for target in DAGHAR_DATASETS:
            d = results[exp_key].get(target)
            if d is None:
                row[f"{target}_acc"] = None
                row[f"{target}_f1"]  = None
                continue
            row[f"{target}_acc"] = d["accuracy"] * 100
            row[f"{target}_f1"]  = d["f1_macro"] * 100
            accs.append(d["accuracy"])
            f1s.append(d["f1_macro"])

        row["mean_acc"] = float(np.mean(accs)) * 100 if accs else None
        row["std_acc"]  = float(np.std(accs, ddof=1)) * 100 if len(accs) > 1 else None
        row["mean_f1"]  = float(np.mean(f1s)) * 100 if f1s else None
        row["std_f1"]   = float(np.std(f1s, ddof=1)) * 100 if len(f1s) > 1 else None
        rows.append(row)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# T3 — Storage-accuracy trade-off
# ─────────────────────────────────────────────────────────────────────────────

def build_table_t3(results):
    """Per-experiment storage metrics + mean accuracy/F1 + TSC."""
    rows = []
    for exp_key, model_label, so_label in EXPERIMENT_ORDER:
        if exp_key not in results:
            continue
        # All folds for one experiment share the same SRR (independent of target)
        # but deployment_mb varies slightly. Take means across folds.
        folds = list(results[exp_key].values())
        accs   = [d["accuracy"] for d in folds]
        f1s    = [d["f1_macro"] for d in folds]
        srrs   = [d.get("srr", 0.0) for d in folds]
        gsps   = [d.get("gsp", 0)   for d in folds]
        deploy = [d.get("total_deployment_mb", 0) for d in folds]
        edge_red = [d.get("edge_reduction_pct", 0) for d in folds]

        mean_acc = float(np.mean(accs))
        mean_srr = float(np.mean(srrs))
        rows.append({
            "Model":           model_label,
            "SO":              so_label,
            "Mean_Acc":        mean_acc * 100,
            "Std_Acc":         float(np.std(accs, ddof=1)) * 100 if len(accs) > 1 else 0.0,
            "Mean_F1":         float(np.mean(f1s)) * 100,
            "Std_F1":          float(np.std(f1s, ddof=1)) * 100 if len(f1s) > 1 else 0.0,
            "Mean_GSP":        float(np.mean(gsps)),
            "Mean_Deploy_MB":  float(np.mean(deploy)),
            "SRR":             mean_srr,
            "Edge_Red_Pct":    float(np.mean(edge_red)),
            "TSC":             mean_acc * mean_srr,   # accuracy × SRR
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# T4 — Statistical comparisons
# ─────────────────────────────────────────────────────────────────────────────

def build_table_t4(results):
    """Paired t-test + Cohen's d for the key comparisons."""
    rows = []
    for a_name, b_name in COMPARISONS:
        if a_name not in results or b_name not in results:
            continue
        a = acc_vector(results, a_name)
        b = acc_vector(results, b_name)
        r = paired_test(a_name, b_name, a, b)
        rows.append({
            "Comparison":  r["comparison"],
            "Mean_A_pct":  r["mean_a"] * 100,
            "Mean_B_pct":  r["mean_b"] * 100,
            "Mean_Diff":   r["mean_diff"] * 100,
            "t":           r["t"],
            "p":           r["p"],
            "Cohen_d":     r["cohen_d"],
            "Effect_Size": r["effect_size"],
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Pretty printing
# ─────────────────────────────────────────────────────────────────────────────

def print_t1(df):
    print("\n" + "=" * 90)
    print("  T1 — Dataset Summary")
    print("=" * 90)
    print(f"  {'Dataset':<18} {'N_train':>8} {'N_val':>6} {'N_test':>7} "
          f"{'#users':>10} {'#cls':>5}  Classes")
    print("  " + "-" * 88)
    for _, r in df.iterrows():
        users = f"{r['users_train']}/{r['users_validation']}/{r['users_test']}"
        print(f"  {r['Dataset']:<18} {r['N_train']:>8d} {r['N_validation']:>6d} "
              f"{r['N_test']:>7d} {users:>10s} {r['classes']:>5d}  {r['class_set']}")
    print()


def print_t2(df):
    print("\n" + "=" * 110)
    print("  T2 — Main LODO Results: Accuracy (%) per (model × SO × target)")
    print("=" * 110)
    cols = ["Model", "SO"] + [f"{d}_acc" for d in DAGHAR_DATASETS] + ["mean_acc", "std_acc"]
    short_targets = {"KuHar":"KH", "MotionSense":"MS", "RealWorld-Thigh":"RW-T",
                     "RealWorld-Waist":"RW-W", "UCI":"UCI", "WISDM":"WDM"}

    # Header
    line = f"  {'Model':<6} {'SO':<10}"
    for d in DAGHAR_DATASETS:
        line += f" {short_targets[d]:>6}"
    line += f"  {'Mean':>6} {'±std':>6}"
    print(line)
    print("  " + "-" * 78)

    for _, r in df.iterrows():
        line = f"  {r['Model']:<6} {r['SO']:<10}"
        for d in DAGHAR_DATASETS:
            v = r.get(f"{d}_acc")
            line += f" {v:>6.2f}" if v is not None else "    --"
        line += f"  {r['mean_acc']:>6.2f} ±{r['std_acc']:>4.2f}"
        print(line)

    # Same again for F1
    print("\n  --- F1-Macro (%) ---")
    line = f"  {'Model':<6} {'SO':<10}"
    for d in DAGHAR_DATASETS:
        line += f" {short_targets[d]:>6}"
    line += f"  {'Mean':>6} {'±std':>6}"
    print(line)
    print("  " + "-" * 78)
    for _, r in df.iterrows():
        line = f"  {r['Model']:<6} {r['SO']:<10}"
        for d in DAGHAR_DATASETS:
            v = r.get(f"{d}_f1")
            line += f" {v:>6.2f}" if v is not None else "    --"
        line += f"  {r['mean_f1']:>6.2f} ±{r['std_f1']:>4.2f}"
        print(line)
    print()


def print_t3(df):
    print("\n" + "=" * 110)
    print("  T3 — Storage-Accuracy Trade-off Summary (means across 6 LODO targets)")
    print("=" * 110)
    print(f"  {'Model':<6} {'SO':<10} {'Acc%':>8} {'F1%':>8} "
          f"{'GSP':>13} {'Deploy_MB':>10} {'SRR':>7} {'Edge%':>7} {'TSC':>7}")
    print("  " + "-" * 95)
    for _, r in df.iterrows():
        print(f"  {r['Model']:<6} {r['SO']:<10} "
              f"{r['Mean_Acc']:>7.2f}±{r['Std_Acc']:>4.2f} "
              f"{r['Mean_F1']:>7.2f}±{r['Std_F1']:>4.2f} "
              f"{r['Mean_GSP']:>13,.0f} {r['Mean_Deploy_MB']:>10.1f} "
              f"{r['SRR']:>7.4f} {r['Edge_Red_Pct']:>6.2f}% {r['TSC']:>7.4f}")
    print()


def print_t4(df):
    print("\n" + "=" * 100)
    print("  T4 — Statistical Comparisons (paired t-test, n=6 LODO targets)")
    print("  Note: with n=6, p-values have weak power. Effect size (d) is primary.")
    print("=" * 100)
    print(f"  {'Comparison':<32} {'Δ Acc':>8} {'t':>8} {'p':>8} {'d':>8}  {'Effect':<12}")
    print("  " + "-" * 90)
    for _, r in df.iterrows():
        sig = ""
        if r["p"] < 0.001:  sig = "***"
        elif r["p"] < 0.01: sig = "**"
        elif r["p"] < 0.05: sig = "*"
        print(f"  {r['Comparison']:<32} "
              f"{r['Mean_Diff']:>+7.2f}% "
              f"{r['t']:>+8.2f} "
              f"{r['p']:>7.4f}{sig:<3s} "
              f"{r['Cohen_d']:>+8.2f}  {r['Effect_Size']:<12s}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Output writers (CSV + LaTeX)
# ─────────────────────────────────────────────────────────────────────────────

def df_to_latex(df, caption, label, float_fmt="%.2f"):
    """Compact LaTeX booktabs table."""
    return df.to_latex(
        index=False, float_format=float_fmt,
        caption=caption, label=label,
        escape=False, na_rep="--",
    )


def save_tables(t1, t2, t3, t4, results_root):
    tables_dir = os.path.join(results_root, "tables")
    os.makedirs(tables_dir, exist_ok=True)

    for name, df, caption in [
        ("T1_dataset_summary", t1, "Dataset summary for the DAGHAR benchmark."),
        ("T2_main_lodo_results", t2, "LODO accuracy and F1-macro per target dataset."),
        ("T3_storage_tradeoff", t3, "Storage-accuracy trade-off across SO techniques."),
        ("T4_statistical_tests", t4, "Paired statistical comparisons across LODO targets."),
    ]:
        csv_path = os.path.join(tables_dir, f"{name}.csv")
        tex_path = os.path.join(tables_dir, f"{name}.tex")
        df.to_csv(csv_path, index=False)
        with open(tex_path, "w") as f:
            f.write(df_to_latex(df, caption, f"tab:{name.lower()}"))
        print(f"  → {csv_path}")
        print(f"  → {tex_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip_t1", action="store_true",
                        help="Skip T1 (dataset summary requires re-loading CSVs)")
    args = parser.parse_args()

    cfg = get_config()
    ensure_results_dirs(cfg["results_root"])

    print("=" * 70)
    print("  DAGHAR LODO Results Analysis — Phase 4")
    print("=" * 70)
    print(f"  results_root: {cfg['results_root']}")

    # Load fold results
    results = load_fold_results(cfg["results_root"])

    if not results:
        folds_dir = os.path.join(cfg["results_root"], "lodo", "folds")
        print(f"\n  ✗ No fold result JSONs found in: {folds_dir}")
        print("\n  Diagnostic — what's actually there:")
        if os.path.isdir(folds_dir):
            files = sorted(os.listdir(folds_dir))
            print(f"    Directory exists, contains {len(files)} entries:")
            for f in files[:20]:
                print(f"      {f}")
            if len(files) > 20:
                print(f"      ... and {len(files) - 20} more")
        else:
            print(f"    Directory does NOT exist.")
            parent = os.path.dirname(folds_dir)
            if os.path.isdir(parent):
                print(f"    Parent dir contents: {sorted(os.listdir(parent))}")
            else:
                print(f"    Parent dir also missing: {parent}")
        sys.exit(1)

    n_targets = len(next(iter(results.values())))
    print(f"  Loaded results for {len(results)} experiments × "
          f"{n_targets} targets")

    # Build tables
    if not args.skip_t1:
        print("\n  Building T1 (re-loading dataset CSVs to count samples/users)...")
        t1 = build_table_t1(cfg)
        print_t1(t1)
    else:
        t1 = pd.DataFrame()
        print("\n  Skipped T1.")

    t2 = build_table_t2(results)
    print_t2(t2)

    t3 = build_table_t3(results)
    print_t3(t3)

    t4 = build_table_t4(results)
    print_t4(t4)

    # Save everything
    print("\n  Saving tables to disk...")
    save_tables(t1, t2, t3, t4, cfg["results_root"])

    # Headline takeaways
    print("\n" + "=" * 70)
    print("  HEADLINE FINDINGS")
    print("=" * 70)
    best_idx = t3["Mean_Acc"].idxmax()
    best = t3.iloc[best_idx]
    print(f"  Best (model, SO):   {best['Model']}-{best['SO']}  "
          f"({best['Mean_Acc']:.2f}% mean accuracy)")
    print(f"  Best TSC:           {t3.loc[t3['TSC'].idxmax(), 'Model']}-"
          f"{t3.loc[t3['TSC'].idxmax(), 'SO']}  "
          f"(TSC={t3['TSC'].max():.4f})")

    gcn_base = t3[(t3['Model']=='GCN') & (t3['SO']=='Baseline')]['Mean_Acc'].iloc[0]
    gat_base = t3[(t3['Model']=='GAT') & (t3['SO']=='Baseline')]['Mean_Acc'].iloc[0]
    print(f"  GCN-baseline:       {gcn_base:.2f}%")
    print(f"  GAT-baseline:       {gat_base:.2f}%")
    print(f"  GAT advantage:      {gat_base - gcn_base:+.2f} pp")
    print("=" * 70)


if __name__ == "__main__":
    main()
