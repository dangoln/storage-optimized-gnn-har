"""
generate_additional_visualizations.py
---------------------------------------
Generates three additional figures to supplement the main visualization
suite (create_visualizations.py) for the SO-GNN-UCIHAR paper.

Figures produced:
    fig5_training_curves_2x5.png   — 2×5 grid of Fold-1 training curves
                                     (GCN row / GAT row, all 5 techniques)
    fig8_confusion_matrices_all.png — 2×5 grid of mean CV-averaged
                                      row-normalised confusion matrices
    fig9_memory_paradox.png         — Scatter: static deployment size vs.
                                      peak inference RAM (storage paradox)

Usage:
    python generate_additional_visualizations.py
    (run from the project root, i.e. the same directory that contains
     results/, stats/, models/, etc.)

Dependencies: matplotlib, numpy  (already required by create_visualizations.py)
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

# ── Paths ─────────────────────────────────────────────────────────────────
FOLDS_DIR   = os.path.join("results", "cv", "folds")
SUMMARY_DIR = os.path.join("results", "cv", "summary")
OUTPUT_DIR  = os.path.join("results", "figures")

N_FOLDS       = 5
CLASS_LABELS  = ["WK", "WU", "WD", "SI", "ST", "LA"]
TECHNIQUE_ORDER = ["Baseline", "RED", "NC", "GS", "AW"]

TECH_COLORS = {
    "Baseline": "#333333",
    "RED":      "#d62728",
    "NC":       "#1f77b4",
    "GS":       "#2ca02c",
    "AW":       "#ff7f0e",
}
ARCH_MARKERS = {"GCN": "o", "GAT": "s"}

# ── Shared helpers ─────────────────────────────────────────────────────────

def load_cv_summary() -> dict:
    path = os.path.join(SUMMARY_DIR, "all_cv_results.json")
    with open(path) as f:
        return json.load(f)


def load_mean_cm(config_key: str) -> np.ndarray:
    """
    Load confusion matrices from all 5 CV folds for *config_key*, normalise
    each by row (recall), and return the element-wise mean across folds.
    Shape: (6, 6) float in [0, 1].
    """
    cms = []
    for fold_idx in range(N_FOLDS):
        path = os.path.join(FOLDS_DIR, f"{config_key}_fold{fold_idx}.json")
        with open(path) as f:
            d = json.load(f)
        cm = np.array(d["metrics"]["confusion_matrix"], dtype=float)
        row_sums = cm.sum(axis=1, keepdims=True)
        cms.append(np.where(row_sums > 0, cm / row_sums, 0.0))
    return np.mean(cms, axis=0)


# ══════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Training Curves  (2 rows × 5 cols)
# ══════════════════════════════════════════════════════════════════════════

# Epoch-level accuracy transcribed from the Fold-1 console log printed by
# run_all_cv.sh.  The CV pipeline reports every 5 epochs; 'stop' is the
# actual early-stopping epoch, 'best_val' the best validation accuracy, and
# 'test_acc' the held-out test accuracy — all taken from the fold summary.
#
# If you add epoch-level JSON logging to the training loop, replace these
# dicts by loading the corresponding JSON files.

_GCN_CURVES = {
    "Baseline": dict(
        ep      = [5,    10,   15,   20,   25,   30,   35],
        train   = [94.0, 94.7, 95.3, 95.3, 95.4, 95.4, 96.0],
        val     = [92.4, 94.8, 95.9, 95.6, 96.1, 95.3, 95.3],
        stop=39, best_val=96.26, test_acc=91.55,
    ),
    "RED": dict(
        ep      = [5,    10,   15,   20,   25,   30,   35,   40,   45,   50],
        train   = [94.1, 94.7, 95.1, 95.2, 95.6, 95.3, 95.5, 95.6, 96.2, 95.7],
        val     = [89.5, 95.0, 95.0, 94.2, 95.9, 94.1, 95.1, 94.6, 95.9, 95.4],
        stop=50, best_val=96.40, test_acc=90.77,
    ),
    "NC": dict(
        ep      = [5,    10,   15,   20,   25,   30,   35,   40],
        train   = [94.1, 94.6, 95.1, 95.6, 95.5, 95.6, 95.6, 95.4],
        val     = [93.7, 94.6, 95.3, 94.9, 95.5, 93.7, 95.2, 94.7],
        stop=43, best_val=96.33, test_acc=91.52,
    ),
    "GS": dict(
        ep      = [5,    10,   15,   20,   25,   30,   35,   40,   45,   50],
        train   = [94.3, 94.8, 95.1, 95.5, 95.6, 95.3, 95.6, 95.8, 95.8, 96.2],
        val     = [92.0, 95.1, 95.4, 95.2, 95.8, 93.9, 95.2, 95.1, 95.9, 96.2],
        stop=50, best_val=96.26, test_acc=90.87,
    ),
    "AW": dict(
        ep      = [5,    10,   15,   20,   25],
        train   = [94.0, 94.4, 95.3, 95.3, 95.7],
        val     = [92.7, 95.6, 96.0, 95.4, 95.8],
        stop=28, best_val=96.26, test_acc=90.06,
    ),
}

_GAT_CURVES = {
    "Baseline": dict(
        ep      = [5,    10,   15,   20,   25,   30,   35,   40,   45],
        train   = [94.3, 94.9, 95.1, 95.4, 95.4, 95.7, 95.9, 96.0, 95.8],
        val     = [95.6, 91.2, 95.8, 95.5, 93.7, 94.3, 95.7, 96.3, 96.6],
        stop=46, best_val=96.87, test_acc=90.97,
    ),
    "RED": dict(
        ep      = [5,    10,   15,   20,   25,   30,   35,   40,   45],
        train   = [94.0, 94.9, 95.0, 95.1, 95.3, 95.8, 95.8, 96.1, 95.8],
        val     = [93.4, 92.5, 96.3, 95.0, 94.5, 94.8, 95.5, 96.1, 96.5],
        stop=48, best_val=96.94, test_acc=91.58,
    ),
    "NC": dict(
        ep      = [5,    10,   15,   20,   25,   30,   35,   40,   45],
        train   = [94.2, 94.5, 94.6, 94.9, 95.2, 95.4, 95.7, 95.8, 95.9],
        val     = [93.6, 92.0, 93.8, 96.4, 94.1, 95.0, 95.7, 96.1, 96.7],
        stop=46, best_val=96.94, test_acc=91.92,
    ),
    "GS": dict(
        ep      = [5,    10,   15,   20,   25,   30,   35,   40,   45,   50],
        train   = [93.8, 94.8, 95.2, 95.1, 95.3, 95.5, 95.9, 95.9, 95.9, 96.3],
        val     = [93.4, 91.3, 96.3, 95.8, 94.6, 94.2, 95.5, 96.2, 96.6, 95.9],
        stop=50, best_val=96.74, test_acc=91.55,
    ),
    "AW": dict(
        ep      = [5,    10,   15,   20,   25,   30],
        train   = [94.5, 94.9, 95.0, 95.3, 95.6, 95.5],
        val     = [93.1, 92.2, 95.3, 95.0, 94.2, 94.4],
        stop=31, best_val=96.53, test_acc=90.53,
    ),
}


def _plot_curve_row(axes_row, data_dict, arch_label):
    for col, key in enumerate(TECHNIQUE_ORDER):
        ax = axes_row[col]
        d  = data_dict[key]
        c  = TECH_COLORS[key]

        ax.plot(d["ep"], d["train"], "o--",
                color=c, alpha=0.50, linewidth=1.6, markersize=3.5)
        ax.plot(d["ep"], d["val"],   "s-",
                color=c, linewidth=2.0, markersize=4.0)
        ax.axhline(d["best_val"], color=c, linestyle=":", linewidth=1.3, alpha=0.75)

        ax.set_title(f"{arch_label}-{key}", fontsize=9.5,
                     fontweight="bold", color=c)
        ax.set_ylim(84, 99)
        ax.set_xlabel("Epoch", fontsize=8)
        ax.grid(True, alpha=0.28, linestyle="--")
        ax.tick_params(labelsize=7.5)

        ax.text(0.97, 0.04, f"ES@ep{d['stop']}",
                transform=ax.transAxes, fontsize=7,
                ha="right", va="bottom", color="gray")
        ax.text(0.97, 0.13, f"BestVal={d['best_val']:.1f}%",
                transform=ax.transAxes, fontsize=7,
                ha="right", va="bottom", color=c)
        ax.text(0.97, 0.22, f"TestAcc={d['test_acc']:.2f}%",
                transform=ax.transAxes, fontsize=7,
                ha="right", va="bottom", color=c, alpha=0.75)


def generate_training_curves():
    fig, axes = plt.subplots(2, 5, figsize=(17, 6.6))
    fig.suptitle(
        "Training Curves — Fold 1 of 5-Fold Stratified CV  "
        "(solid = Val Acc, dashed = Train Acc, dotted = best val achieved)",
        fontsize=11, fontweight="bold", y=1.02,
    )

    _plot_curve_row(axes[0], _GCN_CURVES, "GCN")
    _plot_curve_row(axes[1], _GAT_CURVES, "GAT")

    for row in axes:
        row[0].set_ylabel("Accuracy (%)", fontsize=8.5)

    fig.text(0.005, 0.74, "GCN", fontsize=13, fontweight="bold",
             color="#922b21", va="center", rotation=90)
    fig.text(0.005, 0.28, "GAT", fontsize=13, fontweight="bold",
             color="#1a5276", va="center", rotation=90)

    legend_handles = [
        mlines.Line2D([], [], color="gray", linestyle="--", marker="o",
                      markersize=5, label="Train Acc"),
        mlines.Line2D([], [], color="gray", linestyle="-",  marker="s",
                      markersize=5, label="Val Acc"),
        mlines.Line2D([], [], color="gray", linestyle=":",
                      label="Best Val Acc"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=3,
               fontsize=9, bbox_to_anchor=(0.5, 1.005), framealpha=0.88)

    plt.subplots_adjust(wspace=0.30, hspace=0.55)
    out = os.path.join(OUTPUT_DIR, "fig5_training_curves_2x5.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


# ══════════════════════════════════════════════════════════════════════════
# FIGURE 8 — Confusion Matrices (all 10 configs, 2 rows × 5 cols)
# ══════════════════════════════════════════════════════════════════════════

# Ordered so col 0=Baseline, col 1=RED, col 2=NC, col 3=GS, col 4=AW
_CM_CONFIGS = [
    ("gcn_baseline", "GCN-Baseline"),
    ("gcn_red",      "GCN-RED"),
    ("gcn_nc",       "GCN-NC"),
    ("gcn_gs",       "GCN-GS"),
    ("gcn_aw",       "GCN-AW"),
    ("gat_baseline", "GAT-Baseline"),
    ("gat_red",      "GAT-RED"),
    ("gat_nc",       "GAT-NC"),
    ("gat_gs",       "GAT-GS"),
    ("gat_aw",       "GAT-AW"),
]


def _draw_heatmap(ax, cm_norm, title, mean_acc, deploy_mb,
                  edge_pct, is_baseline=False):
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(6));      ax.set_yticks(range(6))
    ax.set_xticklabels(CLASS_LABELS, fontsize=7.5)
    ax.set_yticklabels(CLASS_LABELS, fontsize=7.5)
    ax.set_xlabel("Predicted", fontsize=7.5)
    ax.set_ylabel("True",      fontsize=7.5)

    for i in range(6):
        for j in range(6):
            val = cm_norm[i, j]
            ax.text(j, i, f"{val:.2f}",
                    ha="center", va="center", fontsize=6.5,
                    color="white" if val > 0.52 else "black",
                    fontweight="bold" if i == j else "normal")

    edge_str   = f"Edge↓{edge_pct:.0f}%  " if edge_pct > 0.5 else "No reduction  "
    border_col = "#1a5276" if "GAT" in title else "#922b21"
    ax.set_title(
        f"{title}\nAcc={mean_acc:.2f}%  |  {edge_str}Deploy={deploy_mb:.0f} MB",
        fontsize=8, fontweight="bold", pad=4, color=border_col,
    )

    if is_baseline:
        for spine in ax.spines.values():
            spine.set_edgecolor("#2ecc71")
            spine.set_linewidth(2.0)

    return im


def generate_confusion_matrices(cv_summary: dict):
    def exp_key(cfg_key):
        return cfg_key.replace("_", "-").upper()

    fig, axes = plt.subplots(2, 5, figsize=(18, 7.6))
    fig.suptitle(
        "Mean Confusion Matrices (Row-Normalised, Averaged over 5 CV Folds)\n"
        "Row 0: GCN   |   Row 1: GAT   ·   "
        "WK=Walking  WU=Walking Upstairs  WD=Walking Downstairs  "
        "SI=Sitting  ST=Standing  LA=Laying",
        fontsize=10, fontweight="bold", y=1.02,
    )

    gcn_cfgs = _CM_CONFIGS[:5]
    gat_cfgs = _CM_CONFIGS[5:]

    for row_idx, row_cfgs in enumerate([gcn_cfgs, gat_cfgs]):
        for col, (cfg_key, display) in enumerate(row_cfgs):
            ax      = axes[row_idx][col]
            summary = cv_summary[exp_key(cfg_key)]

            mean_acc  = summary["mean_accuracy"] * 100
            deploy_mb = summary["storage"]["total_deployment_mb"]
            edge_pct  = summary["storage"]["edge_reduction_pct"]
            is_bl     = "baseline" in cfg_key

            _draw_heatmap(ax, load_mean_cm(cfg_key),
                          display, mean_acc, deploy_mb,
                          edge_pct, is_baseline=is_bl)

    # Shared colorbar
    cbar_ax = fig.add_axes([0.92, 0.12, 0.012, 0.72])
    sm = plt.cm.ScalarMappable(cmap="Blues",
                               norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Recall (row-normalised)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    fig.text(0.005, 0.74, "GCN", fontsize=12, fontweight="bold",
             color="#922b21", va="center", rotation=90)
    fig.text(0.005, 0.28, "GAT", fontsize=12, fontweight="bold",
             color="#1a5276", va="center", rotation=90)

    fig.legend(
        handles=[mpatches.Patch(facecolor="white", edgecolor="#2ecc71",
                                linewidth=2, label="Green border = Baseline")],
        loc="lower center", fontsize=8.5, framealpha=0.85,
        bbox_to_anchor=(0.5, -0.01),
    )

    plt.subplots_adjust(wspace=0.35, hspace=0.55, right=0.91)
    out = os.path.join(OUTPUT_DIR, "fig8_confusion_matrices_all.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


# ══════════════════════════════════════════════════════════════════════════
# FIGURE 9 — Storage-Efficiency Paradox Scatter
# ══════════════════════════════════════════════════════════════════════════

# (label, deploy_mb, inference_mem_mb, arch, technique)
# deploy_mb and srr from all_cv_results.json; inference_mem from Table 7.
# GAT-RED inference memory was not recorded during the CV run → omitted.
_MEMORY_POINTS = [
    ("GCN-Baseline", 326.55,  1.5,  "GCN", "Baseline"),
    ("GAT-Baseline", 326.95,  1.9,  "GAT", "Baseline"),
    ("GCN-RED",      296.37,  24.0, "GCN", "RED"),
    # ("GAT-RED",    296.77,  None, "GAT", "RED"),   # not recorded
    ("GCN-NC",       150.22,  16.4, "GCN", "NC"),
    ("GAT-NC",       150.62,  24.6, "GAT", "NC"),
    ("GCN-GS",       296.37,  24.0, "GCN", "GS"),
    ("GAT-GS",       296.77,  39.6, "GAT", "GS"),
    ("GCN-AW",       326.16,  28.2, "GCN", "AW"),
    ("GAT-AW",       326.56,  47.8, "GAT", "AW"),
]

_LABEL_NUDGES = {
    "GCN-Baseline": (-22,  1.2),
    "GAT-Baseline": (  4,  1.2),
    "GCN-RED":      (-22,  1.5),
    "GCN-NC":       (  4,  1.0),
    "GAT-NC":       (  4, -3.5),
    "GCN-GS":       (  4,  2.5),
    "GAT-GS":       (  4,  1.0),
    "GCN-AW":       (-22,  1.5),
    "GAT-AW":       (  4, -3.5),
}


def generate_memory_paradox():
    fig, ax = plt.subplots(figsize=(8.8, 5.8))

    ax.axhspan( 0,  5, alpha=0.07, color="#27ae60")
    ax.axhspan( 5, 55, alpha=0.05, color="#e74c3c")

    for label, deploy, inf_mem, arch, tech in _MEMORY_POINTS:
        c  = TECH_COLORS[tech]
        mk = ARCH_MARKERS[arch]
        ax.scatter(deploy, inf_mem, color=c, marker=mk,
                   s=120, zorder=5, edgecolors="#222", linewidths=0.9)

        dx, dy = _LABEL_NUDGES.get(label, (4, 1))
        ha = "left" if dx >= 0 else "right"
        has_arrow = abs(dx) > 6
        ax.annotate(
            label, (deploy, inf_mem),
            xytext=(deploy + dx, inf_mem + dy),
            fontsize=8.5, ha=ha, color=c,
            arrowprops=dict(arrowstyle="-", color=c,
                            lw=0.8, alpha=0.5) if has_arrow else None,
        )

    ax.text(163, 30,
            "⚠  Sparse graph formats in PyTorch Geometric\n"
            "    require irregular index-remapping at runtime,\n"
            "    increasing dynamic RAM despite fewer stored edges.",
            fontsize=8.5, color="#7b241c",
            bbox=dict(boxstyle="round,pad=0.45", fc="#fef9e7",
                      ec="#d62728", alpha=0.92))

    ax.set_xlabel(
        "Static Deployment Size  (MB)\n[persistent graph data + model weights]",
        fontsize=10.5)
    ax.set_ylabel(
        "Peak Inference Memory  (MB)\n[dynamic runtime RAM]",
        fontsize=10.5)
    ax.set_title(
        "Storage-Efficiency Paradox:\n"
        "Smaller Deployment Size  ≠  Smaller Runtime RAM",
        fontsize=11.5, fontweight="bold",
    )
    ax.set_xlim(100, 365)
    ax.set_ylim(-2,  55)
    ax.grid(True, alpha=0.28, linestyle="--")
    ax.tick_params(labelsize=9)

    tech_handles = [
        mlines.Line2D([], [], marker="o", color=c, linestyle="None",
                      markersize=9, label=t)
        for t, c in TECH_COLORS.items()
    ]
    arch_handles = [
        mlines.Line2D([], [], marker="o", color="gray",
                      linestyle="None", markersize=9, label="GCN"),
        mlines.Line2D([], [], marker="s", color="gray",
                      linestyle="None", markersize=9, label="GAT"),
    ]
    band_handles = [
        mpatches.Patch(fc="#27ae60", alpha=0.20, label="Baseline RAM zone"),
        mpatches.Patch(fc="#e74c3c", alpha=0.15,
                       label="SO RAM zone (sparse overhead)"),
    ]

    leg1 = ax.legend(handles=tech_handles, title="Technique",
                     loc="upper left", fontsize=8.5,
                     title_fontsize=8.5, framealpha=0.9)
    ax.legend(handles=arch_handles + band_handles,
              title="Architecture / Zone",
              loc="upper center", fontsize=8.5,
              title_fontsize=8.5, framealpha=0.9,
              bbox_to_anchor=(0.48, 1.0))
    ax.add_artist(leg1)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "fig9_memory_paradox.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


# ══════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cv_summary = load_cv_summary()

    print("Generating additional visualizations...")
    print()

    print("[1/3] Training curves (2×5 grid, Fold 1)...")
    generate_training_curves()

    print("[2/3] Confusion matrices (all 10 configs, CV-averaged)...")
    generate_confusion_matrices(cv_summary)

    print("[3/3] Storage-efficiency paradox scatter...")
    generate_memory_paradox()

    print()
    print(f"All figures saved to: {OUTPUT_DIR}")
    print()
    print("Figures:")
    print("  fig5  — Training curves (2×5: GCN row / GAT row)")
    print("  fig8  — Confusion matrices (all configurations, CV-averaged)")
    print("  fig9  — Storage-efficiency paradox (deploy size vs. runtime RAM)")


if __name__ == "__main__":
    main()
