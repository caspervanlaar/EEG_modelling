"""Per-edge forest plot (vector PDF, A4 textwidth) for the manuscript.

Only the four FDR-surviving edges whose band metric is numerically
sound are shown: the movie theta edge is excluded because the theta
band GC matrices are degenerate (see article, Limitations).
"""
import os, numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "font.size": 8.0, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "figure.dpi": 150,
})
TW = 6.3

D = "/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/plots_by_area/proposal_framework"

# (task, band, source, target, outcome, r, n, lo, hi)   true Granger direction
edges = [
    ("movie", r"$\gamma$", "Fp1", "F8", "EDI$_\\mathrm{TWO}$",        -0.513, 52, -0.655, -0.359),
    ("meditation", r"$\gamma$", "P8", "Pz",  "ASC11$_{\\mathrm{INS}}$", +0.504, 50, +0.243, +0.692),
    ("meditation", r"$\gamma$", "P8", "P3",  "ASC11$_{\\mathrm{INS}}$", +0.512, 50, +0.245, +0.700),
    ("meditation", r"$\gamma$", "P8", "POz", "ASC11$_{\\mathrm{INS}}$", +0.473, 50, +0.217, +0.641),
    # theta family: single source P3, ten targets (re-derived with the nested estimator)
    ("meditation", r"$\theta$", "P3", "Fp1", "ASC11-ASSOC", +0.428, 53, +0.209, +0.592),
    ("meditation", r"$\theta$", "P3", "F3",  "ASC11-ASSOC", +0.426, 53, +0.207, +0.592),
    ("meditation", r"$\theta$", "P3", "Pz",  "ASC11-ASSOC", +0.445, 53, +0.246, +0.604),
    ("meditation", r"$\theta$", "P3", "P8",  "ASC11-ASSOC", +0.433, 53, +0.263, +0.571),
    ("meditation", r"$\theta$", "P3", "F4",  "ASC11-ASSOC", +0.455, 53, +0.298, +0.596),
    ("meditation", r"$\theta$", "P3", "F8",  "ASC11-ASSOC", +0.419, 53, +0.197, +0.573),
    ("meditation", r"$\theta$", "P3", "F1",  "ASC11-ASSOC", +0.429, 53, +0.249, +0.585),
    ("meditation", r"$\theta$", "P3", "POz", "ASC11-ASSOC", +0.425, 53, +0.189, +0.586),
    ("meditation", r"$\theta$", "P3", "CPz", "ASC11-ASSOC", +0.470, 53, +0.304, +0.612),
    ("meditation", r"$\theta$", "P3", "F2",  "ASC11-ASSOC", +0.470, 53, +0.313, +0.611),
]

fig, ax = plt.subplots(figsize=(TW, 3.4))
y = np.arange(len(edges))[::-1]
rs = np.array([e[5] for e in edges], float)
los = np.array([e[7] for e in edges], float)
his = np.array([e[8] for e in edges], float)
labels = [f"{e[1]:8s} {e[2]}$\\to${e[3]:4s} {e[4]}" for e in edges]

bandcol = ["tab:blue" if e[1].startswith("$\\gamma$") else "tab:purple" for e in edges]
ax.errorbar(rs, y, xerr=[rs - los, his - rs], fmt="none", ecolor="0.4",
            elinewidth=1.0, capsize=2.5)
for yy, rr, cc in zip(y, rs, bandcol):
    ax.plot(rr, yy, "o", color=cc, markersize=5.5)
ax.axvline(0, color="k", linewidth=0.7, linestyle="--")
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=6.6)
ax.set_ylim(-0.6, len(edges) - 0.4)
ax.set_xlabel("Pearson $r$ (95\\% bootstrap CI)")
ax.set_title("FDR-surviving per-edge findings: 4 $\\gamma$ edges + a 10-edge $\\theta$ family (one source)",
             fontsize=8.2)
ax.grid(True, axis="x", alpha=0.25)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color="tab:blue", label=r"$\gamma$ edges"),
                   Line2D([], [], marker="o", ls="", color="tab:purple", label=r"$\theta$ family (one source)")],
          fontsize=6.6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=2)
fig.tight_layout()
out_pdf = os.path.join(D, "var16_edge_forest.pdf")
fig.savefig(out_pdf)
fig.savefig(os.path.join(D, "var16_edge_forest.png"))
print("wrote", out_pdf)
