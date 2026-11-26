"""Headline-findings forest plot (vector PDF, A4 textwidth) for the manuscript.

Blue  = band-level findings that pass the robustness battery.
Red   = broadband-ridge predictions that were downgraded.

Directions follow the metric convention GC[row=target, col=source],
verified against var_granger.py and a synthetic lag test: an edge
written "A->B" is driven BY A INTO B.
"""
import os, numpy as np, matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "font.size": 8.0, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "figure.dpi": 150,
})
TW = 6.3  # A4 textwidth (inches)

D = "/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/plots_by_area/proposal_framework"

# (label, r, ci_lo, ci_hi, kind)
items = [
    ("Meditation $\\gamma$ CEN$\\to$CEN $\\to$ ASC11_UNITY (cell)",  +0.401, +0.198, +0.591, "cell"),
    ("Rest $\\gamma$ CEN$\\to$DMN $\\to$ MEQ30 (cell)",               -0.319, -0.577, -0.015, "cell"),
    ("Music $\\beta$ DMN$\\to$DMN $\\to$ ASC11_COMP (partial)",       -0.337, -0.529, -0.114, "partial"),
    ("Movie $\\beta$ CEN$\\to$DMN $\\to$ ASC11_UNITY (partial)",       +0.319, +0.037, +0.567, "partial"),
    ("Meditation $\\gamma$ CEN$\\to$CEN $\\to$ ASC11_UNITY (partial)", +0.422, +0.232, +0.605, "partial"),
    ("Movie $\\gamma$ Fp1$\\to$F8 $\\to$ EDI_TWO (edge)",             -0.513, -0.655, -0.359, "edge"),
    ("Meditation $\\gamma$ P8$\\to$Pz $\\to$ ASC11_INS (edge)",        +0.504, +0.243, +0.692, "edge"),
    ("Meditation $\\gamma$ P8$\\to$P3 $\\to$ ASC11_INS (edge)",        +0.512, +0.245, +0.700, "edge"),
    ("Meditation $\\gamma$ P8$\\to$POz $\\to$ ASC11_INS (edge)",       +0.473, +0.217, +0.641, "edge"),
    ("Rest broadband $\\to$ MEQ30 ridge",                             -0.491, -0.638, -0.313, "ridge"),
    ("Rest broadband $\\to$ EDI ridge",                               -0.619, -0.736, -0.478, "ridge"),
    ("Movie broadband $\\to$ MEQ30 ridge",                            -0.516, -0.658, -0.339, "ridge"),
    ("Meditation broadband $\\to$ EDI ridge",                         -0.513, -0.668, -0.329, "ridge"),
]

fig, ax = plt.subplots(figsize=(TW, TW * 0.82))
y = np.arange(len(items))
rs = np.array([it[1] for it in items], float)
los = np.array([it[2] for it in items], float)
his = np.array([it[3] for it in items], float)
err_lo, err_hi = rs - los, his - rs
kinds = [it[4] for it in items]

ax.errorbar(rs, y, xerr=[err_lo, err_hi], fmt="none", ecolor="0.45",
            elinewidth=1.0, capsize=2.5)
for yy, r, k in zip(y, rs, kinds):
    ax.plot(r, yy, "o", color="tab:blue" if k != "ridge" else "tab:red",
            markeredgecolor="black", markersize=5.5, zorder=3)
ax.axvline(0, color="k", linewidth=0.7, linestyle="--")
ax.set_yticks(y)
ax.set_yticklabels([it[0] for it in items], fontsize=7.6)
ax.invert_yaxis()
ax.set_xlabel("Pearson $r$ (95\\% bootstrap CI)")
ax.set_title("Headline findings: blue = passes battery, red = downgraded ridge",
             fontsize=8.4)
ax.grid(True, axis="x", alpha=0.25)
fig.tight_layout()
out_pdf = os.path.join(D, "var16_robust_forest.pdf")
fig.savefig(out_pdf)
fig.savefig(os.path.join(D, "var16_robust_forest.png"))
print("wrote", out_pdf)
