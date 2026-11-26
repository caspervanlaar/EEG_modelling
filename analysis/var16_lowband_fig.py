"""Figure for the RE-DERIVED low-band results (theta/alpha, sound nested
estimator): group-level block-density changes and the score-correlated
cells with their spatial-null verdicts.

Run: python var16_lowband_fig.py
"""
import os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 7.0, "ytick.labelsize": 7.0, "legend.fontsize": 7.0,
    "axes.linewidth": 0.8, "figure.dpi": 150,
})
TW = 6.3
FW = ("/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/"
      "plots_by_area/proposal_framework")
SCAN = os.environ.get("VAR16_SCAN_DIR", os.path.join(FW, "lowband_scan_nested"))
C23 = os.environ.get("VAR16_C23", os.path.join(FW, "robust_lowband_c23", "var16_robust_summary.csv"))
BLK = ["DMN->DMN", "DMN->CEN", "CEN->DMN", "CEN->CEN"]
BLK_LBL = {"DMN->DMN": "within\nDMN", "DMN->CEN": "DMN$\\to$\nCEN",
           "CEN->DMN": "CEN$\\to$\nDMN", "CEN->CEN": "within\nCEN"}
BCOL = {"theta": "tab:purple", "alpha": "tab:green", "delta": "tab:brown"}
SHORT = {"MEQ30_MEAN": "MEQ30", "EDI_TWO": "EDI",
         "ASC11_COMPOSITE_BLISSFUL_UNITY": "UNITY",
         "ASC11_BLISSFUL": "BLISS", "ASC11_UNITY": "UNITY",
         "ASC11_INSIGHTFUL": "INSIGHT",
         "ASC11_COMPOSITE_ASSOCIATIVE_BLISFFUL_UNITY_SPIRITUAL": "ASSOC"}
TASK = {"meditation": "medit", "movie": "movie", "music": "music", "rest": "rest"}
BAND = {"theta": r"$\theta$", "alpha": r"$\alpha$", "delta": r"$\delta$"}

B = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(SCAN, "blocks_*.csv")))],
              ignore_index=True)
B = B[B.q_bh < 0.05]
combos = sorted({(r["task"], r["band"]) for _, r in B.iterrows()})

C = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(SCAN, "cells_*.csv")))],
              ignore_index=True)
C = C[C.q < 0.05].copy()
c23 = pd.read_csv(C23)
c23 = c23[c23.step == "C2"][["task", "band", "block", "outcome", "p"]]
c23.columns = ["task", "band", "block", "outcome", "p_c2"]
C = C.merge(c23, on=["task", "band", "block", "outcome"], how="left")
C["lab"] = (C["task"].map(TASK) + " " + C["band"].map(BAND) + " " +
            C["block"].str.replace("->", "$\\to$") + " " + C["outcome"].map(SHORT))
C = C.sort_values(["band", "task", "r"])

fig = plt.figure(figsize=(TW, 4.3))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.0], wspace=0.78,
                      left=0.065, right=0.985, top=0.90, bottom=0.14)

# ---------------- panel A ----------------
ax = fig.add_subplot(gs[0, 0])
w = 0.78 / max(len(combos), 1)
for i, (task, band) in enumerate(combos):
    xs, ys = [], []
    for j, b in enumerate(BLK):
        r = B[(B.task == task) & (B.band == band) & (B.block == b)]
        if len(r) == 0: continue
        xs.append(j + (i - (len(combos) - 1) / 2) * w)
        ys.append(float(r.mean_delta.iloc[0]))
    ax.bar(xs, ys, width=w * 0.88, color=BCOL.get(band, "tab:blue"),
           label=f"{TASK[task]} {BAND.get(band, band)}")
    for x, y in zip(xs, ys):
        ax.text(x, y + (0.003 if y >= 0 else -0.003), "*", ha="center",
                va="bottom" if y >= 0 else "top", fontsize=8)
ax.set_xticks(range(len(BLK)))
ax.set_xticklabels([BLK_LBL[b] for b in BLK], fontsize=6.4)
ax.axhline(0, color="k", lw=0.7)
ax.set_ylabel("density $\\Delta$ (ses-02$-$ses-01)", fontsize=8)
ax.set_title("A  Group-level block-density change", fontsize=8.5)
ax.grid(True, axis="y", alpha=0.25)
ax.legend(fontsize=6.4, loc="lower left", frameon=False, ncol=1)

# ---------------- panel B ----------------
ax = fig.add_subplot(gs[0, 1])
y = np.arange(len(C))[::-1]
ax.barh(y, C["r"].values, color=[BCOL.get(b, "tab:blue") for b in C["band"]], height=0.66)
ax.set_yticks(y)
ax.set_yticklabels(C["lab"], fontsize=6.2)
for yy, v, p in zip(y, C["r"].values, C["p_c2"].values):
    if np.isfinite(p):
        ax.text(v + (0.035 if v >= 0 else -0.035), yy, f"{p:.3f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=5.8)
ax.axvline(0, color="k", lw=0.7)
ax.set_xlim(min(C["r"]) * 2.3, max(C["r"]) * 2.5)
ax.set_xlabel("Pearson r   (number = C2 null $p$)", fontsize=8)
ax.set_title("B  Low-band cells vs\\ scores", fontsize=8.5)
ax.grid(True, axis="x", alpha=0.25)

fig.savefig(os.path.join(FW, "var16_lowband_results.pdf"))
fig.savefig(os.path.join(FW, "var16_lowband_results.png"))
plt.close(fig)
print("wrote var16_lowband_results.pdf")
