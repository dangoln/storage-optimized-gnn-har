"""
Visualization Script — Phase 3 + 4
=====================================
Reads CV results and significance report.
Generates 6 publication-quality figures (300 DPI) with:
- Error bars (std across 5 folds)
- Significance markers (*/**/***/ns) on bar charts
- Updated trade-off scatter with CI bars

Run from project root:
    python stats/significance_tests.py   # run first
    python create_visualizations.py
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ── Style ─────────────────────────────────────────────────────────────────────
sns.set_style("whitegrid")
plt.rcParams.update({
    "font.family":      "sans-serif",
    "font.size":        10,
    "axes.titlesize":   12,
    "axes.titleweight": "bold",
    "figure.dpi":       150,
})

GCN_COLOR = "#2E86AB"
GAT_COLOR = "#A23B72"
TECH_COLORS = {
    "RED": "#F18F01",
    "NC":  "#C73E1D",
    "GS":  "#3B1F2B",
    "AW":  "#44BBA4",
}

OUTPUT_DIR      = "results/figures"
CV_PATH         = "results/cv/summary/all_cv_results.json"
SIG_PATH        = "stats/significance_report.json"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Data loading ──────────────────────────────────────────────────────────────

def load_data():
    with open(CV_PATH) as f:
        cv = json.load(f)

    sig = {}
    if os.path.exists(SIG_PATH):
        with open(SIG_PATH) as f:
            report = json.load(f)
        for comp in report["comparisons"]:
            sig[comp["so_experiment"]] = comp

    return cv, sig


def get(r, key, default=0.0):
    if key in r:
        return r[key]
    return r.get("storage", {}).get(key, default)


def build_flat(cv, sig):
    """Flatten CV + sig into one dict keyed by experiment name."""
    out = {}
    for key, r in cv.items():
        model, tech = key.split("-", 1)
        out[key] = {
            "accuracy":     r["mean_accuracy"] * 100,
            "std_accuracy": r["std_accuracy"]  * 100,
            "f1":           r["mean_f1"]       * 100,
            "std_f1":       r["std_f1"]        * 100,
            "ci95":         r["ci95_accuracy"] * 100,
            "edge_red":     get(r, "edge_reduction_pct"),
            "data_red":     get(r, "data_reduction_pct"),
            "gsp":          get(r, "gsp"),
            "data_mb":      get(r, "data_size_mb"),
            "deploy_mb":    get(r, "total_deployment_mb"),
            "srr":          get(r, "srr"),
            "tsc":          get(r, "tsc"),
            "model":        model,
            "tech":         tech,
            "sig_acc":      sig.get(key, {}).get("sig_acc", ""),
            "p_bonf":       sig.get(key, {}).get("p_acc_bonf", 1.0),
            "cohens_d":     sig.get(key, {}).get("cohens_d_acc", 0.0),
        }
    return out


def load_curves(name):
    path = (f"results/training_curves/"
            f"{name.lower().replace('-','_')}_curves.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def add_sig_marker(ax, x, y, marker, fontsize=11, offset=0.25):
    """Add significance marker above a bar."""
    if marker and marker not in ("ns", "—", ""):
        ax.text(x, y + offset, marker, ha="center", va="bottom",
                fontsize=fontsize, fontweight="bold", color="#333333")


# ── Figure 1: Accuracy vs Edge Reduction scatter with error bars ──────────────
def fig_tradeoff(R):
    fig, ax = plt.subplots(figsize=(8, 5.5))

    so_only = {k: v for k, v in R.items() if v["tech"] != "BASELINE"}

    offsets = {
        "GCN-RED": (-8, 5), "GAT-RED": (6, 5),
        "GCN-NC":  (6, -9), "GAT-NC":  (6, 5),
        "GCN-GS":  (-8,-9), "GAT-GS":  (6, 5),
        "GCN-AW":  (-8, 5), "GAT-AW":  (6,-9),
    }

    for name, r in so_only.items():
        color  = GCN_COLOR if r["model"] == "GCN" else GAT_COLOR
        marker = "o"       if r["model"] == "GCN" else "s"
        ax.errorbar(
            r["edge_red"], r["accuracy"],
            yerr=r["std_accuracy"],
            fmt=marker, color=color, markersize=10, capsize=4,
            alpha=0.85, markeredgecolor="white", markeredgewidth=1.2,
            zorder=3,
        )
        ox, oy = offsets.get(name, (6, 5))
        # Include sig marker in label if significant
        label = r["tech"]
        if r["sig_acc"] and r["sig_acc"] not in ("ns", "—", ""):
            label = f"{r['tech']}{r['sig_acc']}"
        ax.annotate(
            label, (r["edge_red"], r["accuracy"]),
            xytext=(ox, oy), textcoords="offset points",
            fontsize=9, fontweight="bold",
            color=TECH_COLORS.get(r["tech"], "#333333"),
        )

    # Baseline reference lines
    for key, color, yoffset, align in [
        ("GCN-BASELINE", GCN_COLOR, +0.2, "right"),
        ("GAT-BASELINE", GAT_COLOR, -0.5, "right"),
    ]:
        if key in R:
            ax.axhline(R[key]["accuracy"], color=color,
                       linestyle="--", alpha=0.4, lw=1)
            model = key.split("-")[0]
            ax.text(66, R[key]["accuracy"] + yoffset,
                    f"{model} baseline", color=color,
                    fontsize=8, alpha=0.7, ha=align)

    ax.set_xlabel("Edge Reduction (%)", fontsize=11)
    ax.set_ylabel("Test Accuracy (%) — mean ± std", fontsize=11)
    ax.set_title(
        "Figure 1: Accuracy vs Storage Reduction Trade-off\n"
        "(error bars = std across 5 folds; "
        "superscripts = significance vs baseline)"
    )
    ax.set_xlim(-2, 72)
    ax.set_ylim(85, 95)
    ax.grid(True, alpha=0.3)

    gcn_p = mpatches.Patch(color=GCN_COLOR, label="GCN")
    gat_p = mpatches.Patch(color=GAT_COLOR, label="GAT")
    ax.legend(handles=[gcn_p, gat_p], loc="lower right", fontsize=10)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig1_accuracy_vs_reduction.png")
    plt.savefig(path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 2: Grouped accuracy bars with error bars + sig markers ─────────────
def fig_accuracy_bars(R):
    techniques = ["RED", "NC", "GS", "AW"]
    x = np.arange(len(techniques))
    w = 0.35

    gcn_acc = [R.get(f"GCN-{t}", {}).get("accuracy",     0) for t in techniques]
    gcn_std = [R.get(f"GCN-{t}", {}).get("std_accuracy", 0) for t in techniques]
    gat_acc = [R.get(f"GAT-{t}", {}).get("accuracy",     0) for t in techniques]
    gat_std = [R.get(f"GAT-{t}", {}).get("std_accuracy", 0) for t in techniques]
    gcn_sig = [R.get(f"GCN-{t}", {}).get("sig_acc",     "") for t in techniques]
    gat_sig = [R.get(f"GAT-{t}", {}).get("sig_acc",     "") for t in techniques]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    bars1 = ax.bar(x - w / 2, gcn_acc, w, yerr=gcn_std, capsize=4,
                   label="GCN", color=GCN_COLOR, alpha=0.85, edgecolor="white")
    bars2 = ax.bar(x + w / 2, gat_acc, w, yerr=gat_std, capsize=4,
                   label="GAT", color=GAT_COLOR, alpha=0.85, edgecolor="white")

    # Baseline reference lines
    for key, color, lbl in [
        ("GCN-BASELINE", GCN_COLOR, "GCN baseline"),
        ("GAT-BASELINE", GAT_COLOR, "GAT baseline"),
    ]:
        if key in R:
            ax.axhline(R[key]["accuracy"], color=color,
                       linestyle="--", alpha=0.4, lw=1.2, label=lbl)

    # Value labels + significance markers
    for bar, std, sig_m in zip(bars1, gcn_std, gcn_sig):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + std + 0.12,
                f"{h:.1f}", ha="center", va="bottom", fontsize=8)
        add_sig_marker(ax, bar.get_x() + bar.get_width() / 2,
                       h + std + 0.35, sig_m, offset=0)

    for bar, std, sig_m in zip(bars2, gat_std, gat_sig):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + std + 0.12,
                f"{h:.1f}", ha="center", va="bottom", fontsize=8)
        add_sig_marker(ax, bar.get_x() + bar.get_width() / 2,
                       h + std + 0.35, sig_m, offset=0)

    ax.set_xlabel("Storage Optimization Technique", fontsize=11)
    ax.set_ylabel("Test Accuracy (%) — mean ± std", fontsize=11)
    ax.set_title(
        "Figure 2: Accuracy Comparison Across SO Techniques\n"
        "(error bars = std; significance markers vs same-model baseline, "
        "Bonferroni-corrected)"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(techniques)
    ax.set_ylim(85, 96)
    ax.legend(fontsize=9, ncol=2)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig2_accuracy_comparison.png")
    plt.savefig(path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 3: TSC horizontal ranking bars ─────────────────────────────────────
def fig_tsc_ranking(R):
    so_only = {k: v for k, v in R.items() if v["tech"] != "BASELINE"}
    items   = sorted(so_only.items(), key=lambda x: x[1]["tsc"])
    names   = [k for k, _ in items]
    tscs    = [v["tsc"]  for _, v in items]
    colors  = [GCN_COLOR if v["model"] == "GCN" else GAT_COLOR
               for _, v in items]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    bars = ax.barh(names, tscs, color=colors, alpha=0.85, edgecolor="white")

    for bar, val, (_, v) in zip(bars, tscs, items):
        label = f"{val:.4f}"
        if v["sig_acc"] and v["sig_acc"] not in ("ns", "—", ""):
            label += f"  {v['sig_acc']}"
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                label, ha="left", va="center", fontsize=9)

    ax.set_xlabel("TSC  (Mean Accuracy × SRR)", fontsize=11)
    ax.set_title(
        "Figure 3: Trade-off Score Coefficient (TSC) Ranking\n"
        "(higher = better balance of accuracy and storage savings)"
    )
    ax.set_xlim(0, max(tscs) * 1.18 + 0.02)
    ax.grid(axis="x", alpha=0.3)

    gcn_p = mpatches.Patch(color=GCN_COLOR, label="GCN")
    gat_p = mpatches.Patch(color=GAT_COLOR, label="GAT")
    ax.legend(handles=[gcn_p, gat_p], fontsize=10, loc="lower right")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig3_tsc_ranking.png")
    plt.savefig(path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 4: Deployment size bar chart ───────────────────────────────────────
def fig_deployment_size(R):
    order   = [k for k in [
        "GCN-BASELINE","GCN-RED","GCN-NC","GCN-GS","GCN-AW",
        "GAT-BASELINE","GAT-RED","GAT-NC","GAT-GS","GAT-AW",
    ] if k in R]
    labels  = [k.replace("BASELINE", "Base") for k in order]
    deploy  = [R[k]["deploy_mb"] for k in order]
    colors_ = [GCN_COLOR if "GCN" in k else GAT_COLOR for k in order]

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(labels, deploy, color=colors_, alpha=0.85, edgecolor="white")

    for bar, val in zip(bars, deploy):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.0f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_ylabel("Total Deployment Size (MB)", fontsize=11)
    ax.set_title(
        "Figure 4: Total Deployment Size by Experiment\n"
        "(model file + graph data; lower = less storage needed)"
    )
    ax.set_ylim(0, max(deploy) * 1.15)
    plt.xticks(rotation=30, ha="right")
    ax.grid(axis="y", alpha=0.3)

    gcn_p = mpatches.Patch(color=GCN_COLOR, label="GCN")
    gat_p = mpatches.Patch(color=GAT_COLOR, label="GAT")
    ax.legend(handles=[gcn_p, gat_p], fontsize=10)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig4_deployment_size.png")
    plt.savefig(path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 5: Training curves grid ────────────────────────────────────────────
def fig_training_curves(R):
    experiments = [
        ("GCN-BASELINE","GCN-Baseline"),("GAT-BASELINE","GAT-Baseline"),
        ("GCN-RED","GCN-RED"),          ("GAT-RED","GAT-RED"),
        ("GCN-NC","GCN-NC"),            ("GAT-NC","GAT-NC"),
        ("GCN-GS","GCN-GS"),            ("GAT-GS","GAT-GS"),
        ("GCN-AW","GCN-AW"),            ("GAT-AW","GAT-AW"),
    ]

    fig, axes = plt.subplots(2, 5, figsize=(18, 7), sharey=True)
    axes = axes.flatten()

    for idx, (json_name, label) in enumerate(experiments):
        ax    = axes[idx]
        color = GCN_COLOR if "GCN" in label else GAT_COLOR
        c     = load_curves(json_name)

        if c:
            ep = c["epochs"]
            ax.plot(ep, [a * 100 for a in c["train_accuracy"]],
                    color=color, alpha=0.5, linestyle="--", lw=1.2,
                    label="Train")
            ax.plot(ep, [a * 100 for a in c["val_accuracy"]],
                    color=color, lw=1.8, label="Val")
            ax.set_ylim(70, 100)
        else:
            key = json_name
            if key in R:
                acc = R[key]["accuracy"]
                ax.axhline(acc, color=color, lw=1.5, alpha=0.6)
                ax.text(25, acc + 1, f"{acc:.1f}%",
                        ha="center", fontsize=8, color=color)
            ax.set_ylim(70, 100)
            ax.text(25, 78, "single-run\ncurve shown",
                    ha="center", fontsize=8, color="gray", alpha=0.7)

        ax.set_title(label, fontsize=9, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=8)
        if idx % 5 == 0:
            ax.set_ylabel("Accuracy (%)", fontsize=8)
        ax.grid(alpha=0.3)
        if c:
            ax.legend(fontsize=7, loc="lower right")

    fig.suptitle(
        "Figure 5: Training and Validation Accuracy Curves\n"
        "(solid = validation, dashed = training)",
        fontsize=11, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig5_training_curves.png")
    plt.savefig(path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 6: Stability (std across folds) ────────────────────────────────────
def fig_stability(R):
    order   = [k for k in [
        "GCN-BASELINE","GAT-BASELINE",
        "GCN-RED","GAT-RED","GCN-NC","GAT-NC",
        "GCN-GS","GAT-GS","GCN-AW","GAT-AW",
    ] if k in R]
    labels  = [k.replace("BASELINE", "Base") for k in order]
    stds    = [R[k]["std_accuracy"] for k in order]
    colors_ = [GCN_COLOR if "GCN" in k else GAT_COLOR for k in order]

    fig, ax = plt.subplots(figsize=(11, 4.5))
    bars = ax.bar(labels, stds, color=colors_, alpha=0.85, edgecolor="white")

    for bar, val in zip(bars, stds):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.2f}%", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Std of Accuracy across 5 folds (%)", fontsize=11)
    ax.set_title(
        "Figure 6: Result Stability Across CV Folds\n"
        "(lower std = more consistent performance)"
    )
    ax.set_ylim(0, max(stds) * 1.3)
    plt.xticks(rotation=30, ha="right")
    ax.grid(axis="y", alpha=0.3)

    gcn_p = mpatches.Patch(color=GCN_COLOR, label="GCN")
    gat_p = mpatches.Patch(color=GAT_COLOR, label="GAT")
    ax.legend(handles=[gcn_p, gat_p], fontsize=10)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig6_stability.png")
    plt.savefig(path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 7: Effect sizes (Cohen's d) ────────────────────────────────────────
def fig_effect_sizes(R, sig):
    if not sig:
        print("  Skipping fig7 — significance report not available")
        return

    comparisons = [
        ("GCN-RED","GCN: RED"), ("GAT-RED","GAT: RED"),
        ("GCN-NC", "GCN: NC"),  ("GAT-NC", "GAT: NC"),
        ("GCN-GS", "GCN: GS"),  ("GAT-GS", "GAT: GS"),
        ("GCN-AW", "GCN: AW"),  ("GAT-AW", "GAT: AW"),
    ]

    labels = [lbl for _, lbl in comparisons]
    ds     = [sig[key]["cohens_d_acc"] for key, _ in comparisons
              if key in sig]
    labels = [lbl for (key, lbl) in comparisons if key in sig]
    colors_ = [GCN_COLOR if "GCN" in l else GAT_COLOR for l in labels]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.barh(labels, ds, color=colors_, alpha=0.85, edgecolor="white")

    # Threshold lines
    for x_val, style, label in [
        (-0.2, ":", "small (−0.2)"),
        (-0.5, "--", "medium (−0.5)"),
        (-0.8, "-.", "large (−0.8)"),
    ]:
        ax.axvline(x_val, color="gray", linestyle=style, alpha=0.5,
                   linewidth=1, label=label)
    ax.axvline(0, color="black", linewidth=0.8, alpha=0.3)

    for bar, val in zip(bars, ds):
        ax.text(val - 0.03 if val < 0 else val + 0.03,
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.3f}", ha="right" if val < 0 else "left",
                va="center", fontsize=9)

    ax.set_xlabel("Cohen's d  (negative = SO worse than baseline)", fontsize=11)
    ax.set_title(
        "Figure 7: Effect Sizes (Cohen's d) — SO vs Baseline\n"
        "(paired; |d|: <0.2 negligible, 0.2–0.5 small, "
        "0.5–0.8 medium, >0.8 large)"
    )
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    gcn_p = mpatches.Patch(color=GCN_COLOR, label="GCN")
    gat_p = mpatches.Patch(color=GAT_COLOR, label="GAT")
    handles, labs = ax.get_legend_handles_labels()
    ax.legend(handles=handles + [gcn_p, gat_p],
              labels=labs + ["GCN", "GAT"],
              fontsize=8, loc="lower right")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig7_effect_sizes.png")
    plt.savefig(path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"  Saved: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print()
    print("=" * 64)
    print("Generating Visualizations — Phase 3+4 (CV + significance)")
    print("=" * 64)
    print()

    cv, sig = load_data()
    R = build_flat(cv, sig)

    fig_tradeoff(R)
    fig_accuracy_bars(R)
    fig_tsc_ranking(R)
    fig_deployment_size(R)
    fig_training_curves(R)
    fig_stability(R)
    fig_effect_sizes(R, sig)

    print()
    print("=" * 64)
    print(f"All figures saved to: {OUTPUT_DIR}")
    print("=" * 64)
    print()
    print("Figures:")
    print("  fig1 — trade-off scatter + error bars")
    print("  fig2 — accuracy bars + error bars + sig markers")
    print("  fig3 — TSC ranking")
    print("  fig4 — deployment size")
    print("  fig5 — training curves")
    print("  fig6 — stability (std across folds)")
    print("  fig7 — effect sizes (Cohen's d)  ← NEW")
    print()
