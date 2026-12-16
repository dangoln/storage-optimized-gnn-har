"""
Visualization Suite — Phase 5
==============================
Generates 6 publication-quality figures from the LODO results:

  F1 — Pipeline schematic (manually constructed, no run data needed)
  F2 — LODO accuracy heatmap (6 targets × 6 (model, SO))
  F3 — Storage-accuracy Pareto plot (the money figure)
  F4 — Per-target accuracy-drop profile (catches catastrophic targets)
  F5 — Model × SO grouped comparison with error bars
  F6 — Training curves for one representative LODO fold (appendix)

All figures saved as both PDF (vector, for paper) and PNG (raster, for slides)
under results/figures/.

Usage:
    python create_visualizations.py
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import seaborn as sns

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.config import get_config, ensure_results_dirs
from data.daghar_loader import DAGHAR_DATASETS
from stats.significance_tests import load_fold_results, acc_vector


# ─────────────────────────────────────────────────────────────────────────────
# Style
# ─────────────────────────────────────────────────────────────────────────────

# Consistent colors across figures
COLOR_GCN = "#2E86AB"   # blue
COLOR_GAT = "#E63946"   # red
SO_HATCH  = {"Baseline": "", "NC": "//", "GS": "..", "RED": "xx", "AW": "\\\\"}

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

TARGET_SHORT = {
    "KuHar": "KH", "MotionSense": "MS",
    "RealWorld-Thigh": "RW-T", "RealWorld-Waist": "RW-W",
    "UCI": "UCI", "WISDM": "WDM",
}


def setup_style():
    sns.set_style("whitegrid")
    plt.rcParams.update({
        "font.family":      "DejaVu Sans",
        "font.size":         11,
        "axes.titlesize":    12,
        "axes.labelsize":    11,
        "xtick.labelsize":   10,
        "ytick.labelsize":   10,
        "legend.fontsize":   10,
        "figure.dpi":        100,
        "savefig.dpi":       300,
        "savefig.bbox":      "tight",
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })


def save_fig(fig, results_root, name):
    figs_dir = os.path.join(results_root, "figures")
    os.makedirs(figs_dir, exist_ok=True)
    pdf_path = os.path.join(figs_dir, f"{name}.pdf")
    png_path = os.path.join(figs_dir, f"{name}.png")
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)
    print(f"  → {pdf_path}")
    print(f"  → {png_path}")


# ─────────────────────────────────────────────────────────────────────────────
# F1 — Pipeline schematic
# ─────────────────────────────────────────────────────────────────────────────

def figure_1_pipeline(results_root):
    """Hand-drawn flow diagram of the LODO pipeline."""
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    def box(x, y, w, h, text, color="#E8F4F8", border="#2E86AB", fontsize=10):
        rect = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08",
            facecolor=color, edgecolor=border, linewidth=1.5,
        )
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text,
                ha="center", va="center", fontsize=fontsize, wrap=True)

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", color="gray",
                            lw=1.5, shrinkA=5, shrinkB=5),
        )

    # Top row: 6 DAGHAR datasets
    ds_names = ["KuHar", "MotionSense", "RW-Thigh", "RW-Waist", "UCI", "WISDM"]
    for i, name in enumerate(ds_names):
        box(0.3 + i * 1.95, 6.1, 1.7, 0.6, name,
            color="#FFF3E0", border="#FB8C00", fontsize=9)

    # Aggregation arrow region
    ax.text(6, 5.65, "Leave-One-Dataset-Out: 5 sources → train, 1 → test",
            ha="center", fontsize=10, style="italic", color="#555")

    # Aggregation box
    box(2.2, 4.4, 7.6, 0.7,
        "Aggregate train.csv + validation.csv from 5 source datasets\n"
        "(target dataset held out for testing only)",
        color="#E3F2FD", border="#1976D2", fontsize=10)
    arrow(6, 6.0, 6, 5.15)

    # Graph construction
    box(2.5, 3.1, 7.0, 0.7,
        "Graph Construction: 60 nodes × 42 features per sample\n"
        "(sequential edges + k-NN with k=5 ≈ 418 edges/graph)",
        color="#F3E5F5", border="#7B1FA2", fontsize=10)
    arrow(6, 4.4, 6, 3.85)

    # SO row — three boxes side by side
    so_boxes = [
        ("Baseline\n(no compression)", "#FFEBEE", "#C62828"),
        ("Node Coarsening\n(50% nodes kept)", "#E8F5E9", "#2E7D32"),
        ("Graph Sparsification\n(70% edges kept)", "#FFF8E1", "#F57F17"),
    ]
    for i, (label, c, b) in enumerate(so_boxes):
        box(0.6 + i * 3.9, 1.9, 3.2, 0.7, label,
            color=c, border=b, fontsize=9)
    arrow(6, 3.1, 6, 2.65)

    # Training row
    box(2.5, 0.6, 3.0, 0.7, "Train GCN\n(2-layer, 23K params)",
        color="#E1F5FE", border=COLOR_GCN, fontsize=10)
    box(6.5, 0.6, 3.0, 0.7, "Train GAT\n(3-layer, 118K params)",
        color="#FFEBEE", border=COLOR_GAT, fontsize=10)
    arrow(4.0, 1.9, 4.0, 1.35)
    arrow(8.0, 1.9, 8.0, 1.35)

    # Eval text at bottom
    ax.text(6, 0.15,
            "Evaluate on held-out target test set  →  "
            "36 runs total (2 models × 3 SO × 6 LODO targets)",
            ha="center", fontsize=10, style="italic", color="#333")

    plt.suptitle("DAGHAR Cross-Dataset Pipeline for GNN-HAR with Storage Optimization",
                 fontsize=13, y=0.98)

    save_fig(fig, results_root, "F1_pipeline")


# ─────────────────────────────────────────────────────────────────────────────
# F2 — LODO accuracy heatmap
# ─────────────────────────────────────────────────────────────────────────────

def figure_2_heatmap(results, results_root):
    """Accuracy heatmap: experiments × targets."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for ax, metric, title in [
        (axes[0], "accuracy", "Accuracy (%)"),
        (axes[1], "f1_macro", "F1-Macro (%)"),
    ]:
        rows = []
        labels = []
        for exp_key, model, so in EXPERIMENT_ORDER:
            if exp_key not in results:
                continue
            labels.append(f"{model}-{so}")
            row = [results[exp_key][t][metric] * 100 for t in DAGHAR_DATASETS]
            rows.append(row)

        df = pd.DataFrame(rows,
                          index=labels,
                          columns=[TARGET_SHORT[d] for d in DAGHAR_DATASETS])

        sns.heatmap(df, annot=True, fmt=".1f", cmap="RdYlGn",
                    vmin=35, vmax=80, ax=ax,
                    cbar_kws={"label": title}, linewidths=0.5,
                    annot_kws={"size": 9})
        ax.set_title(title)
        ax.set_xlabel("LODO Target Dataset")
        if ax is axes[0]:
            ax.set_ylabel("Configuration")
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

    plt.suptitle("F2 — Per-Target LODO Performance Across All Configurations",
                 fontsize=13, y=1.02)
    plt.tight_layout()
    save_fig(fig, results_root, "F2_lodo_heatmap")


# ─────────────────────────────────────────────────────────────────────────────
# F3 — Storage-accuracy Pareto
# ─────────────────────────────────────────────────────────────────────────────

def figure_3_pareto(results, results_root):
    """Mean accuracy vs SRR — the money plot."""
    fig, ax = plt.subplots(figsize=(10, 7))

    points = []  # (srr, mean_acc, std_acc, model, so)
    for exp_key, model, so in EXPERIMENT_ORDER:
        if exp_key not in results:
            continue
        accs = [results[exp_key][t]["accuracy"] for t in DAGHAR_DATASETS]
        srrs = [results[exp_key][t].get("srr", 0.0) for t in DAGHAR_DATASETS]
        points.append((
            float(np.mean(srrs)),
            float(np.mean(accs)) * 100,
            float(np.std(accs, ddof=1)) * 100,
            model, so,
        ))

    markers = {"Baseline": "o", "NC": "s", "GS": "D", "RED": "^", "AW": "P"}

    for i, (srr, acc, std, model, so) in enumerate(points):
        color = COLOR_GCN if model == "GCN" else COLOR_GAT
        # Slight horizontal jitter to separate overlapping SRR values
        jitter = 0.005 if model == "GAT" else -0.005
        ax.errorbar(srr + jitter, acc, yerr=std,
                    fmt=markers.get(so, "o"),
                    markersize=13, color=color,
                    markeredgecolor="black", markeredgewidth=1.0,
                    capsize=4, elinewidth=1.3, ecolor=color, alpha=0.9,
                    label=f"{model}-{so}")
        # Annotation with alternating vertical offset to reduce overlap
        y_off = 5 if (i % 2 == 0) else -12
        ax.annotate(f"{model}-{so}", (srr + jitter, acc),
                    textcoords="offset points", xytext=(12, y_off),
                    fontsize=8.5, color=color, fontweight="bold")

    # Reference horizontal line at GCN-baseline accuracy
    gcn_base_acc = next((p[1] for p in points if p[3] == "GCN" and p[4] == "Baseline"), None)
    if gcn_base_acc is not None:
        ax.axhline(gcn_base_acc, color="gray", linestyle="--", alpha=0.4, lw=1)
        ax.text(0.62, gcn_base_acc + 0.2,
                f"GCN-baseline ({gcn_base_acc:.1f}%)",
                fontsize=9, color="gray", style="italic")

    ax.set_xlabel("Storage Reduction Ratio (SRR)", fontsize=12)
    ax.set_ylabel("Mean LODO Accuracy across 6 targets (%)", fontsize=12)
    ax.set_title("F3 — Storage-Accuracy Trade-off Under Cross-Dataset Shift",
                 fontsize=13)
    ax.set_xlim(-0.05, 0.7)

    # Legend for shapes
    shape_handles = [
        plt.Line2D([0], [0], marker="o", color="gray", linestyle="",
                   markersize=10, label="Baseline (no SO)"),
        plt.Line2D([0], [0], marker="^", color="gray", linestyle="",
                   markersize=10, label="Random Edge Drop"),
        plt.Line2D([0], [0], marker="P", color="gray", linestyle="",
                   markersize=10, label="Adaptive Windowing"),
        plt.Line2D([0], [0], marker="D", color="gray", linestyle="",
                   markersize=10, label="Graph Sparsification"),
        plt.Line2D([0], [0], marker="s", color="gray", linestyle="",
                   markersize=10, label="Node Coarsening"),
    ]
    color_handles = [
        mpatches.Patch(color=COLOR_GCN, label="GCN"),
        mpatches.Patch(color=COLOR_GAT, label="GAT"),
    ]
    leg1 = ax.legend(handles=shape_handles, loc="lower left",
                     title="SO Technique", framealpha=0.9, fontsize=9)
    ax.add_artist(leg1)
    ax.legend(handles=color_handles, loc="upper right",
              title="Model", framealpha=0.9)

    plt.tight_layout()
    save_fig(fig, results_root, "F3_pareto")


# ─────────────────────────────────────────────────────────────────────────────
# F4 — Per-target accuracy-drop profile
# ─────────────────────────────────────────────────────────────────────────────

def figure_4_per_target_drops(results, results_root):
    """Each SO compared to its baseline, per target — catches catastrophic drops."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), sharey=True)

    targets = list(DAGHAR_DATASETS)
    x = np.arange(len(targets))
    n_so = 5
    width = 0.15

    so_info = [
        ("baseline", "Base",  "",   0.40),
        ("red",      "RED",   "xx", 0.55),
        ("aw",       "AW",    "\\\\", 0.65),
        ("gs",       "GS",    "..", 0.80),
        ("nc",       "NC",    "//", 1.00),
    ]

    for ax, model in zip(axes, ["GCN", "GAT"]):
        color = COLOR_GCN if model == "GCN" else COLOR_GAT
        for i, (so_key, so_label, hatch, alpha) in enumerate(so_info):
            exp = f"{model.lower()}_{so_key}"
            if exp not in results:
                continue
            vals = [results[exp][t]["accuracy"] * 100 for t in targets]
            offset = (i - n_so / 2 + 0.5) * width
            ax.bar(x + offset, vals, width, label=so_label,
                   color=color, alpha=alpha, edgecolor="black",
                   linewidth=0.5, hatch=hatch)

        ax.set_xticks(x)
        ax.set_xticklabels([TARGET_SHORT[t] for t in targets])
        ax.set_xlabel("LODO Target Dataset")
        if ax is axes[0]:
            ax.set_ylabel("Test Accuracy (%)")
        ax.set_title(f"{model}", fontsize=12, fontweight="bold")
        ax.legend(loc="upper left", framealpha=0.9, fontsize=8, ncol=2)
        ax.set_ylim(40, 85)
        ax.axhline(50, color="gray", linestyle=":", alpha=0.5, lw=0.8)
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle(
        "F4 — Per-Target Accuracy by SO Technique (4 SO + Baseline × 2 Models)",
        fontsize=12, y=1.02,
    )
    plt.tight_layout()
    save_fig(fig, results_root, "F4_per_target_drops")


# ─────────────────────────────────────────────────────────────────────────────
# F5 — Mean ± std grouped bar chart
# ─────────────────────────────────────────────────────────────────────────────

def figure_5_mean_comparison(results, results_root):
    """Single-glance comparison of all 10 configurations with error bars."""
    fig, ax = plt.subplots(figsize=(14, 5.5))

    means, stds, labels, colors, sos = [], [], [], [], []
    for exp_key, model, so in EXPERIMENT_ORDER:
        if exp_key not in results:
            continue
        accs = [results[exp_key][t]["accuracy"] for t in DAGHAR_DATASETS]
        means.append(np.mean(accs) * 100)
        stds.append(np.std(accs, ddof=1) * 100)
        labels.append(f"{model}\n{so}")
        colors.append(COLOR_GCN if model == "GCN" else COLOR_GAT)
        sos.append(so)

    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, color=colors, alpha=0.85,
                  capsize=6, edgecolor="black", linewidth=0.8,
                  error_kw={"linewidth": 1.3})

    # Add hatches matching SO type
    so_hatch = {"Baseline": "", "RED": "xx", "AW": "\\\\", "GS": "..", "NC": "//"}
    for bar, so in zip(bars, sos):
        bar.set_hatch(so_hatch.get(so, ""))

    # Value labels on top of bars
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + 0.7, f"{m:.1f}%",
                ha="center", fontsize=8.5, fontweight="bold")

    # Highlight the winner with a star
    best_i = int(np.argmax(means))
    ax.annotate("★ best",
                xy=(best_i, means[best_i] + stds[best_i] + 2.5),
                ha="center", fontsize=12, color="goldenrod", fontweight="bold")

    # Visual separator between GCN and GAT groups
    n_gcn = sum(1 for c in colors if c == COLOR_GCN)
    ax.axvline(n_gcn - 0.5, color="gray", linestyle=":", alpha=0.5, lw=1)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Mean LODO Accuracy across 6 targets (%)")
    ax.set_title("F5 — All Configurations: Mean Accuracy ± std (2 models × 5 SO)",
                 fontsize=13)
    ax.set_ylim(40, max(means) + max(stds) + 6)

    legend_handles = [
        mpatches.Patch(facecolor=COLOR_GCN, alpha=0.85, label="GCN"),
        mpatches.Patch(facecolor=COLOR_GAT, alpha=0.85, label="GAT"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    save_fig(fig, results_root, "F5_mean_comparison")


# ─────────────────────────────────────────────────────────────────────────────
# F6 — Training curves (one representative target)
# ─────────────────────────────────────────────────────────────────────────────

def figure_6_training_curves(results_root, target="UCI"):
    """Loss + val accuracy across epochs, for one LODO target across all 6 configs."""
    curves_dir = os.path.join(results_root, "lodo", "training_curves")
    if not os.path.isdir(curves_dir):
        print(f"  ⚠ no training_curves dir found at {curves_dir} — skipping F6")
        return

    target_slug = target.lower().replace("-", "_")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for exp_key, model, so in EXPERIMENT_ORDER:
        path = os.path.join(curves_dir, f"{exp_key}_{target_slug}_curves.json")
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            curves = json.load(f)

        color = COLOR_GCN if model == "GCN" else COLOR_GAT
        linestyle = {"Baseline": "-", "RED": (0,(3,1,1,1)), "AW": (0,(5,2)),
                     "GS": ":", "NC": "--"}.get(so, "-")
        epochs = range(1, len(curves["train_loss"]) + 1)

        axes[0].plot(epochs, curves["train_loss"],
                     color=color, linestyle=linestyle, lw=1.5,
                     label=f"{model}-{so}")
        axes[1].plot(epochs, [a * 100 for a in curves["val_acc"]],
                     color=color, linestyle=linestyle, lw=1.5,
                     label=f"{model}-{so}")

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Training Loss")
    axes[0].set_title("Training Loss")
    axes[0].legend(fontsize=7.5, loc="upper right", ncol=2)
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Accuracy (%)")
    axes[1].set_title("Validation Accuracy")
    axes[1].legend(fontsize=7.5, loc="lower right", ncol=2)
    axes[1].grid(alpha=0.3)

    plt.suptitle(
        f"F6 — Training Curves for LODO Target = {target}",
        fontsize=13, y=1.02,
    )
    plt.tight_layout()
    save_fig(fig, results_root, "F6_training_curves")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--curves_target", default="UCI",
                        help="Target dataset for F6 training curves")
    args = parser.parse_args()

    setup_style()
    cfg = get_config()
    ensure_results_dirs(cfg["results_root"])

    print("=" * 70)
    print("  Generating Phase 5 figures")
    print("=" * 70)

    results = load_fold_results(cfg["results_root"])
    print(f"  Loaded results for {len(results)} experiments\n")

    print("[F1] Pipeline schematic...")
    figure_1_pipeline(cfg["results_root"])

    print("\n[F2] LODO accuracy heatmap...")
    figure_2_heatmap(results, cfg["results_root"])

    print("\n[F3] Storage-accuracy Pareto plot...")
    figure_3_pareto(results, cfg["results_root"])

    print("\n[F4] Per-target accuracy-drop profile...")
    figure_4_per_target_drops(results, cfg["results_root"])

    print("\n[F5] Mean ± std grouped comparison...")
    figure_5_mean_comparison(results, cfg["results_root"])

    print(f"\n[F6] Training curves (target={args.curves_target})...")
    figure_6_training_curves(cfg["results_root"], target=args.curves_target)

    print("\n" + "=" * 70)
    print("  All figures generated.")
    print("=" * 70)


if __name__ == "__main__":
    main()
