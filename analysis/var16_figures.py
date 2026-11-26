"""Figures for var16_robustness_article.tex.

Generates three vector PDF figures sized for A4 \\textwidth (6.3 in wide),
serif fonts matched to the article:

  1. var16_channel_map.pdf   -- the 16 analyzed channels drawn twice:
     by ANATOMICAL ROI (left) and by FUNCTIONAL macro-block (right),
     making explicit that the two groupings are not the same.
  2. var16_surviving_edges.pdf -- the five FDR-surviving per-edge findings
     drawn as directed arcs on the same head map.
  3. var16_example_traces.pdf -- gamma-filtered source/target EEG for two
     battery-surviving edges, ses-01 (placebo) vs ses-02 (psilocybin),
     example subjects picked as the largest edge-density changes.

Channel coordinates from MNE 'standard_1020'.
Run: python var16_figures.py
"""
import os, re, glob, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
from matplotlib.lines import Line2D
from matplotlib.collections import PatchCollection
import mne
from scipy import signal as sg

# ---- article-matched style -------------------------------------------------
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.3,
    "axes.linewidth": 0.8, "figure.dpi": 150,
})
TW = 6.3  # A4 textwidth in inches

DATA_ROOT = "/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data"
OUT = os.path.join(DATA_ROOT, "plots_by_area/proposal_framework")

# ---- montage ---------------------------------------------------------------
mont = mne.channels.make_standard_montage("standard_1020")
pos = mont.get_positions()["ch_pos"]
CH = ["FP1", "F3", "F7", "Pz", "P3", "P7", "P4", "P8", "F4", "F8",
      "FP2", "AFz", "F1", "POz", "CPz", "F2"]          # montage-sorted order
UP = {k.upper(): v for k, v in pos.items()}
XY = {c: (UP[c.upper()][0], UP[c.upper()][1]) for c in CH}
R = max((x * x + y * y) ** 0.5 for x, y in XY.values()) * 1.12

ROI = {"mPFC": ["FP1", "FP2", "AFz"],
       "DLPFC": ["F3", "F7", "F1", "F4", "F8", "F2"],
       "PPC": ["P3", "P4", "P7", "P8"],
       "PCC": ["Pz", "CPz", "POz"]}
ROI_C = {"mPFC": "#d62728", "DLPFC": "#1f77b4", "PPC": "#2ca02c", "PCC": "#9467bd"}
DMN = ["FP1", "F3", "F7", "POz", "CPz", "F2"]
CEN = [c for c in CH if c not in DMN]
BLK_C = {"DMN": "#14646c", "CEN": "#e07b39"}


def head_axes(ax):
    ax.add_patch(Circle((0, 0), R, fill=False, lw=1.0))
    h = R * 0.17
    ax.add_patch(Polygon([(-0.11 * R, R * 0.995), (0.11 * R, R * 0.995), (0, R + h)],
                         closed=True, fill=False, lw=1.0))
    ax.set_xlim(-R * 1.18, R * 1.18); ax.set_ylim(-R * 1.06, R * 1.28)
    ax.set_aspect("equal"); ax.axis("off")


# ---- figure 1: channel map -------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(TW, TW * 0.52), constrained_layout=True)

for ax in axes:
    head_axes(ax)

ax = axes[0]
ax.set_title("A  Anatomical ROI (channel selection)", pad=6)
for roi, cs in ROI.items():
    for c in cs:
        x, y = XY[c]
        ax.plot(x, y, "o", ms=7, color=ROI_C[roi], mec="k", mew=0.5)
        ax.annotate(c, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=7)
h = [Line2D([], [], marker="o", ls="", ms=7, color=ROI_C[r], mec="k", mew=0.5, label=r) for r in ROI]
ax.legend(handles=h, loc="center", ncol=2, frameon=False,
          bbox_to_anchor=(0.5, 0.38), columnspacing=0.9, handletextpad=0.3)

ax = axes[1]
ax.set_title("B  Functional macro-block (all analyses)", pad=6)
for blk, cs, mk in [(DMN[0], DMN, "o"), (CEN[0], CEN, "s")]:
    for c in cs:
        x, y = XY[c]
        ax.plot(x, y, mk, ms=7, color=BLK_C["DMN" if mk == "o" else "CEN"],
                mec="k", mew=0.5)
        ax.annotate(c, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=7)
h = [Line2D([], [], marker="o", ls="", ms=7, color=BLK_C["DMN"], mec="k", label="DMN (n=6)"),
     Line2D([], [], marker="s", ls="", ms=7, color=BLK_C["CEN"], mec="k", label="CEN (n=10)")]
ax.legend(handles=h, loc="center", ncol=1, frameon=False,
          bbox_to_anchor=(0.5, 0.38))
fig.savefig(os.path.join(OUT, "var16_channel_map.pdf"))
fig.savefig(os.path.join(OUT, "var16_channel_map.png"))
plt.close(fig)
print("wrote var16_channel_map.pdf")

# ---- figure 2: surviving edges on the map ----------------------------------
edges = [
    ("movie", "gamma",  "F8",  "FP1", "EDI$_\\mathrm{TWO}$",             "#d62728"),
    ("movie", "theta",  "F3",  "FP2", "ASC11$_{\\mathrm{INS}}$",         "#2ca02c"),
    ("meditation", "gamma", "Pz",  "P8", "ASC11$_{\\mathrm{INS}}$",  "#1f77b4"),
    ("meditation", "gamma", "P3",  "P8", "ASC11$_{\\mathrm{INS}}$",  "#1f77b4"),
    ("meditation", "gamma", "POz", "P8", "ASC11$_{\\mathrm{INS}}$",  "#1f77b4"),
]
fig, ax = plt.subplots(figsize=(TW, TW * 0.52), constrained_layout=True)
head_axes(ax)
for c in CH:  # faint channel scaffold
    x, y = XY[c]
    ax.plot(x, y, "o", ms=3.5, color="0.6", zorder=2)
    ax.annotate(c, (x, y), textcoords="offset points", xytext=(4, 3), fontsize=6.5, color="0.35")
for i, (task, band, src, tgt, out, col) in enumerate(edges):
    x0, y0 = XY[src]; x1, y1 = XY[tgt]
    rad = 0.28 if i % 2 == 0 else -0.32
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), connectionstyle=f"arc3,rad={rad}",
                                 arrowstyle="-|>,head_width=2.2,head_length=4.5",
                                 color=col, lw=1.4, zorder=3))
h = [Line2D([], [], color="#d62728", lw=1.6, label=r"movie $\gamma$: F8$\to$FP1$\to$EDI"),
     Line2D([], [], color="#2ca02c", lw=1.6, label=r"movie $\theta$: F3$\to$FP2$\to$ASC11-INS"),
     Line2D([], [], color="#1f77b4", lw=1.6, label=r"meditation $\gamma$: Pz/P3/POz$\to$P8$\to$ASC11-INS")]
ax.legend(handles=h, loc="lower center", ncol=1, frameon=False, fontsize=7.2,
          bbox_to_anchor=(0.5, -0.10))
ax.set_title("Five FDR-surviving drug-delta edges (Step 4)", pad=8)
fig.savefig(os.path.join(OUT, "var16_surviving_edges.pdf"))
fig.savefig(os.path.join(OUT, "var16_surviving_edges.png"))
plt.close(fig)
print("wrote var16_surviving_edges.pdf")

# ---- figure 3: example traces ---------------------------------------------
import json, sys
sys.path.insert(0, "/home/caspa/Projects/EEG_modelling/analysis")
import var16_robust as R16

IDX = {c: i for i, c in enumerate(CH)}  # 0 FP1,1 F3,2 F7,3 Pz,4 P3,5 P7,6 P4,7 P8,
# 8 F4,9 F8,10 FP2,11 AFz,12 F1,13 POz,14 CPz,15 F2
specs = [  # (task, band, src_idx, tgt_idx, src, tgt, (target_idx, source_idx))
    ("movie", "gamma", 0, 9, "Fp1 (DMN src)", "F8 (CEN tgt)", (9, 0)),
    ("meditation", "gamma", 7, 4, "P8 (CEN src)", "P3 (CEN tgt)", (4, 7)),
]
# pick the subject with the largest |edge change| for each task
def pick_subject(task, band, eidx):
    ti, si = eidx
    subs = R16.subs_for(task); best = None
    for s in subs:
        g1 = R16.band_gc(s, "ses-01", task, band); g2 = R16.band_gc(s, "ses-02", task, band)
        if g1 is None or g2 is None: continue
        d = abs(g2[ti, si] - g1[ti, si])
        if best is None or d > best[1]: best = (s, d)
    return best

fig, axes = plt.subplots(2, 2, figsize=(TW, 4.6), constrained_layout=True)
for row, (task, band, si, ti, slbl, tlbl, eidx) in enumerate(specs):
    sub, dval = pick_subject(task, band, (eidx[0], eidx[1]))
    r1 = R16.rowdata(sub, "ses-01", task); r2 = R16.rowdata(sub, "ses-02", task)
    X1 = R16.roi_matrix(r1[0], r1[1]); X2 = R16.roi_matrix(r2[0], r2[1])
    sos = sg.butter(4, [30, 45], btype="bandpass", fs=500, output="sos")
    t0 = int(min(X1.shape[1], X2.shape[1]) * 0.30); w = int(2.5 * 500)
    tr1 = sg.sosfiltfilt(sos, X1, axis=1)[:, t0:t0 + w]
    tr2 = sg.sosfiltfilt(sos, X2, axis=1)[:, t0:t0 + w]
    ts = np.arange(w) / 500.0
    for col, (tr, sesl) in enumerate([(tr1, "ses-01 placebo"), (tr2, "ses-02 psilocybin")]):
        ax = axes[row, col]
        a_s = np.percentile(np.abs(tr[si]), 99); a_t = np.percentile(np.abs(tr[ti]), 99)
        A = max(a_s, a_t, 1e-6)
        ax.plot(ts, tr[si] + 1.6 * A, color="#1f77b4", lw=0.8,
                label=f"source {slbl.split()[0]}")
        ax.plot(ts, tr[ti] - 1.6 * A, color="#d62728", lw=0.8,
                label=f"target {tlbl.split()[0]}")
        ax.set_xlim(0, 2.5); ax.set_ylim(-2.9 * A, 2.9 * A)
        ax.set_xticks(np.arange(0, 2.51, 0.5))
        if row == 1: ax.set_xlabel("time (s)")
        if col == 0: ax.set_ylabel(r"$\mu$V (offset)")
        # vertical scale bar: "nice" unit length closest to the signal amplitude
        base = 10.0 ** np.floor(np.log10(max(A, 1e-9)))
        cands = np.array([0.5, 1, 2, 5, 10]) * base
        L = float(cands[np.argmin(np.abs(cands - A))])
        bx = 0.18
        ax.plot([bx, bx], [0.7 * A, 0.7 * A + L], color="k", lw=1.2)
        ax.text(bx + 0.05, 0.7 * A + L / 2, f"{L:g} $\\mu$V", fontsize=6.8, va="center")
        ax.text(0.02, 0.96, sesl, transform=ax.transAxes, fontsize=7.5, va="top")
        ax.spines[["top", "right"]].set_visible(False)
    axes[row, 0].set_title(f"{task} $\\gamma$ ({sub}): {specs[row][4].split()[0]}$\\to${specs[row][5].split()[0]}",
                           fontsize=8.5, pad=3)
fig.savefig(os.path.join(OUT, "var16_example_traces.pdf"))
fig.savefig(os.path.join(OUT, "var16_example_traces.png"))
plt.close(fig)
print("wrote var16_example_traces.pdf")
