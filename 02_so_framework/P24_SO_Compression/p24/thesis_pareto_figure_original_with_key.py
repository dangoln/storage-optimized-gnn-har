"""Thesis Pareto figure -- the ORIGINAL figure with a marker key added (Ch.4 Fig. 4.6).

Reads results/p24_pareto_points.csv (read-only) and writes
results/thesis_pareto_tradeoff_original_with_key.png.

This is thesis_pareto_figure.py unchanged in every visual respect -- same
marker shapes, same colours, same marker sizes, same number-label offsets,
same ranked list wording -- with one addition: a key that names the three
marker states the original already used but never explained, plus the
frontier line. The canvas is taller to make room for the key.
"""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

NAVY, LIGHT = "#1f4e79", "#9bb7d4"
names = {"no_gz": "Without vertical gyroscope axis", "full": "Full backbone (final model)",
         "tiny": "Tiny backbone", "aw40": "Adaptive windowing, 40 steps",
         "accel_only": "Accelerometer only", "no_gz+AW40": "Without gyroscope z, 40 steps",
         "aw30": "Adaptive windowing, 30 steps",
         "no_gz+AW40+int8": "Without gyroscope z, 40 steps, int8", "gyro_only": "Gyroscope only"}
off = {"no_gz": (-22, 6), "full": (8, -12), "tiny": (6, 6), "aw40": (8, 4),
       "accel_only": (8, -10), "no_gz+AW40": (8, 4), "aw30": (8, -10),
       "no_gz+AW40+int8": (-14, -12), "gyro_only": (8, -3)}

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = list(csv.DictReader(open(os.path.join(HERE, "results", "p24_pareto_points.csv"))))
OUT = os.path.join(HERE, "results", "thesis_pareto_tradeoff_original_with_key.png")

plt.rcParams.update({"font.family": "serif", "font.size": 10})
fig = plt.figure(figsize=(8.0, 4.6))
ax = fig.add_axes([0.085, 0.125, 0.355, 0.850])

for i, r in enumerate(rows, 1):
    x, y = float(r["gnn_kb"]), float(r["fused_acc_pct"])
    comb = r["group"].startswith("combined")
    fr = r["on_frontier"] == "True"
    ax.scatter(x, y, s=70 if fr else 45, marker="s" if comb else "o",
               facecolor=NAVY if fr else ("white" if comb else LIGHT),
               edgecolor=NAVY, zorder=3)
    r["i"] = i

frl = sorted([r for r in rows if r["on_frontier"] == "True"], key=lambda r: float(r["gnn_kb"]))
ax.plot([float(r["gnn_kb"]) for r in frl], [float(r["fused_acc_pct"]) for r in frl],
        "--", color=NAVY, lw=1, zorder=2)

for r in rows:
    ax.annotate(str(r["i"]), (float(r["gnn_kb"]), float(r["fused_acc_pct"])),
                textcoords="offset points", xytext=off.get(r["label"], (6, 4)), fontsize=8)

ax.set_xscale("log")
ax.set_xlim(30, 300)
ax.set_ylim(72.5, 78.6)
ax.set_xticks([40, 60, 100, 200])
ax.set_xticklabels(["40", "60", "100", "200"])
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("Graph-branch size (KB, log scale)")
ax.set_ylabel("Fused LODO accuracy (%)")
ax.grid(True, ls=":", lw=0.6, alpha=0.7)

# ---------------- right-hand panel: marker key, then the ranked list ----------
MX, KX, NX, LX = 0.478, 0.498, 0.489, 0.500
FS = 8.6

def mark(x, y, m, face, size):
    fig.add_artist(Line2D([x], [y], marker=m, ms=size, ls="none", mfc=face, mec=NAVY,
                          mew=1.1, transform=fig.transFigure, clip_on=False))

y = 0.820
mark(MX, y, "o", NAVY, 8.4)
fig.text(KX, y, "Pareto-optimal variant (filled, larger)", fontsize=FS, va="center", ha="left")
y -= 0.050
mark(MX, y, "o", LIGHT, 6.7)
fig.text(KX, y, "Single-operator variant (dominated)", fontsize=FS, va="center", ha="left")
y -= 0.050
mark(MX, y, "s", "white", 6.7)
fig.text(KX, y, "Combined-operator variant (dominated)", fontsize=FS, va="center", ha="left")
y -= 0.050
fig.add_artist(Line2D([MX - 0.012, MX + 0.012], [y, y], ls="--", lw=1.0, color=NAVY,
                      transform=fig.transFigure, clip_on=False))
fig.text(KX, y, "Pareto frontier", fontsize=FS, va="center", ha="left")

y = 0.585
for r in rows:
    fig.text(NX, y, "%d." % r["i"], fontsize=FS, va="center", ha="right", color="black")
    fig.text(LX, y, "%s  (%.2f%%, %.1f KB)" % (names[r["label"]], float(r["fused_acc_pct"]),
                                               float(r["gnn_kb"])),
             fontsize=FS, va="center", ha="left")
    y -= 0.050

fig.savefig(OUT, dpi=300)
print("wrote", OUT)
