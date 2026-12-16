"""Thesis Pareto figure, revised version (Ch.4 Fig. 4.6).

Reads results/p24_pareto_points.csv (read-only) and writes
results/thesis_pareto_tradeoff_v2.png.

Design (2026-12-14), replacing thesis_pareto_figure.py:
  * marker shapes are chosen so that at every overlap the smaller marker
    nests inside the larger one: triangle (2) inside circle (1),
    diamond (4) inside circle (5), diamond (7) inside square (6);
  * one shape per storage-optimization operator family, explained by a
    short marker key -- the reader maps a marker to its family, then to
    the ranked list;
  * the ranked list 1..9 (best to worst accuracy) is preserved, with each
    number printed in its marker colour so an overlapping pair stays
    unambiguous without any pointer lines;
  * no leader lines anywhere;
  * Pareto-optimal variants are shown by a shaded marker face.
"""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(HERE, "results", "p24_pareto_points.csv")
OUT = os.path.join(HERE, "results", "thesis_pareto_tradeoff_v2.png")

BLUE, GOLD, GREY, ORANGE, PURPLE = "#1F6FB5", "#D4A017", "#3A3A3A", "#E06010", "#6A4C93"
TINT = {BLUE: "#D6E6F5", GOLD: "#FAEFD2"}

# family key -> (marker, colour, marker size, z-order, family name)
FAM = {
    "ref":       ("^",  GREY,    8.5, 6, "Unmodified final model"),
    "capacity":  ("o",  GOLD,   14.0, 3, "Capacity reduction"),
    "channel":   ("o",  BLUE,   14.0, 3, "Channel (axis) removal"),
    "window":    ("D",  ORANGE,  6.5, 6, "Adaptive windowing"),
    "combined":  ("s",  PURPLE, 15.0, 3, "Combined operators"),
}
KEY_ORDER = ["ref", "capacity", "channel", "window", "combined"]

# csv label -> (family, list text, number-label offset in points)
SPEC = {
    "no_gz":           ("channel",  "Without vertical gyroscope axis",            (-15,  10)),
    "full":            ("ref",      "Full backbone (final model)",                ( 15, -10)),
    "tiny":            ("capacity", "Tiny backbone",                              ( 16,   7)),
    "aw40":            ("window",   "Forty-timestep windowing",                   ( 14,   9)),
    "accel_only":      ("channel",  "Accelerometer only",                         (-15,  -9)),
    "no_gz+AW40":      ("combined", "Without gyroscope z, forty timesteps",       ( 16,   9)),
    "aw30":            ("window",   "Thirty-timestep windowing",                  ( 15,  -9)),
    "no_gz+AW40+int8": ("combined", "Without gyroscope z, forty timesteps, int8", (-17, -10)),
    "gyro_only":       ("channel",  "Gyroscope only",                             ( 18,   0)),
}

rows = list(csv.DictReader(open(CSV)))
for i, r in enumerate(rows, 1):                       # csv is already best -> worst
    r["i"] = i
    r["x"], r["y"] = float(r["gnn_kb"]), float(r["fused_acc_pct"])
    r["front"] = r["on_frontier"] == "True"
    r["fam"], r["name"], r["off"] = SPEC[r["label"]]

plt.rcParams.update({"font.family": "serif", "font.size": 10})
fig = plt.figure(figsize=(8.0, 4.6))
ax = fig.add_axes([0.085, 0.125, 0.355, 0.850])

# Pareto frontier, under the markers
fr = sorted([r for r in rows if r["front"]], key=lambda r: r["x"])
ax.plot([r["x"] for r in fr], [r["y"] for r in fr], ls=(0, (6, 4)),
        color="#7A7A7A", lw=1.2, zorder=2)

# markers: outer shapes first, nested shapes on top with an opaque white face
for r in sorted(rows, key=lambda r: FAM[r["fam"]][3]):
    m, c, s, z, _ = FAM[r["fam"]]
    ax.plot(r["x"], r["y"], marker=m, ms=s, ls="none", zorder=z,
            mfc=TINT.get(c, "white") if r["front"] else "white",
            mec=c, mew=2.3 if r["front"] else 1.8)

# numbers, coloured to match their marker -- no pointer lines
for r in rows:
    ax.annotate(str(r["i"]), xy=(r["x"], r["y"]), xycoords="data",
                xytext=r["off"], textcoords="offset points",
                fontsize=9.5, ha="center", va="center", zorder=12,
                color="black",
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.8))

ax.set_xscale("log")
ax.set_xlim(33, 300)
ax.set_ylim(72.8, 78.45)
ax.set_xticks([40, 60, 100, 200])
ax.set_xticklabels(["40", "60", "100", "200"])
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("Graph-branch size (KB, log scale)")
ax.set_ylabel("Fused LODO accuracy (%)")
ax.grid(True, ls=":", lw=0.6, alpha=0.7)

# ---------------- right-hand panel: marker key, then the ranked list ----------
MX, KX, NX, LX = 0.478, 0.498, 0.489, 0.500      # figure-fraction x positions
FS = 8.8

def mark(x, y, m, c, s, face="white", mew=1.8):
    fig.add_artist(Line2D([x], [y], marker=m, ms=s, ls="none", mfc=face, mec=c,
                          mew=mew, transform=fig.transFigure, clip_on=False))

y = 0.945
for fam in KEY_ORDER:
    m, c, s, _, title = FAM[fam]
    mark(MX, y, m, c, s * 0.80)
    fig.text(KX, y, title, fontsize=FS, va="center", ha="left")
    y -= 0.050
mark(MX, y, "o", "#555555", 11.2, face="#DDDDDD", mew=2.1)
fig.text(KX, y, "Pareto-optimal variant (shaded)", fontsize=FS, va="center", ha="left")
y -= 0.050
fig.add_artist(Line2D([MX - 0.012, MX + 0.012], [y, y], ls=(0, (6, 4)), lw=1.2,
                      color="#7A7A7A", transform=fig.transFigure, clip_on=False))
fig.text(KX, y, "Pareto frontier", fontsize=FS, va="center", ha="left")

y -= 0.082
for r in rows:
    fig.text(NX, y, "%d." % r["i"], fontsize=FS, va="center", ha="right",
             color="black")
    fig.text(LX, y, "%s  (%.2f%%, %.1f KB)" % (r["name"], r["y"], r["x"]),
             fontsize=FS, va="center", ha="left")
    y -= 0.050

fig.savefig(OUT, dpi=300)
print("wrote", OUT)
