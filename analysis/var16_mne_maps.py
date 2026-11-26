"""MNE-style EEG maps for var16_robustness_article.tex.

Conventions (verified against var_granger.py and a synthetic lag test):
  GC[row, col] = log(RSS_reduced/RSS_full) for TARGET row given SOURCE col.
  So a block density over rows=targets, cols=sources is written "source->target".
  The per-edge scan (var16_freq_score.py step 4) stores (i=row=target, j=col=source).

Figures
  1. var16_channel_map.pdf   -- 16 channels: anatomical ROI vs functional macro-block.
  2. var16_surviving_edges.pdf -- FDR-surviving edges: dotted arcs, line width scaled
     by |mean signed delta GC|, signed delta printed above each arc midpoint,
     NO colour bar, NO sensor dots, bold channel text.
  3. var16_strength_maps.pdf -- gamma drive toward CEN: ses-01 | ses-02 | delta.

Run: python var16_mne_maps.py
"""
import os, sys, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
import matplotlib as mpl
from scipy import stats as st
import mne
from mne.viz import plot_topomap

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.0,
    "axes.linewidth": 0.8, "figure.dpi": 150,
})
TW = 6.3   # A4 textwidth in inches -> uniform text size across all figures
DATA_ROOT = "/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data"
OUT = os.path.join(DATA_ROOT, "plots_by_area/proposal_framework")

CH_PRETTY = ["Fp1", "F3", "F7", "Pz", "P3", "P7", "P4", "P8", "F4", "F8",
             "Fp2", "AFz", "F1", "POz", "CPz", "F2"]          # montage-sorted
IDX = {c: i for i, c in enumerate(CH_PRETTY)}
CEN = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
DMN = [0, 1, 2, 13, 14, 15]
EDGE_CHS = ["Fp1", "F8", "P8", "Pz", "P3", "POz"]

mont = mne.channels.make_standard_montage("standard_1020")
P = mont.get_positions()["ch_pos"]
XY = np.array([[P[c][0], P[c][1]] for c in CH_PRETTY])
R = float(np.max(np.hypot(XY[:, 0], XY[:, 1])) * 1.03)
SPHERE = (0.0, 0.0, 0.0, R)

sys.path.insert(0, "/home/caspa/Projects/EEG_modelling/analysis")
import var16_robust as R16


def head(ax):
    """MNE head outline only (no sensor dots, no MNE labels)."""
    return plot_topomap(np.full(16, 0.05), pos=XY, axes=ax, cmap="Greys", vlim=(0, 1),
                        extrapolate="head", sphere=SPHERE, contours=0, sensors=False,
                        ch_type="eeg", outlines="head", border="mean", show=False)


def enlarge_head(ax, f=0.90):
    """Zoom the axes onto the drawn head so the map fills more of its panel."""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax.set_xlim(cx - (x1 - x0) * f / 2, cx + (x1 - x0) * f / 2)
    ax.set_ylim(cy - (y1 - y0) * f / 2, cy + (y1 - y0) * f / 2)


def draw_labels(ax, labels, colors=None, size=8.0, bold=True, halo=True):
    """Bold channel-name text at the electrode positions (no dots)."""
    import matplotlib.patheffects as pe
    for i, lab in enumerate(labels):
        x, y = XY[i]
        col = colors[i] if colors is not None else "0.12"
        t = ax.annotate(lab, (x, y), textcoords="offset points", xytext=(6, 5),
                        fontsize=size, color=col,
                        fontweight="bold" if bold else "normal", zorder=7)
        if halo:
            t.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])


# ---------------------------------------------------------------- fig 1 ----
ROI = {"mPFC": ["Fp1", "Fp2", "AFz"], "DLPFC": ["F3", "F7", "F1", "F4", "F8", "F2"],
       "PPC": ["P3", "P4", "P7", "P8"], "PCC": ["Pz", "CPz", "POz"]}
ROI_C = {"mPFC": "#c0392b", "DLPFC": "#1f61a8", "PPC": "#1e8449", "PCC": "#7d3c98"}

fig, axes = plt.subplots(1, 2, figsize=(TW, TW * 0.50), constrained_layout=True)
ax = axes[0]
head(ax); enlarge_head(ax)
roi_cols = [ROI_C[[k for k, v in ROI.items() if c in v][0]] for c in CH_PRETTY]
draw_labels(ax, CH_PRETTY, roi_cols, size=7.0)
ax.set_title("A  Anatomical ROI (channel selection)", pad=8, fontweight="bold")
ax.legend(handles=[Line2D([], [], ls="", marker="s", ms=7, color=v, label=k)
                   for k, v in ROI_C.items()], loc="center", ncol=2, frameon=False,
          bbox_to_anchor=(0.5, 0.40), columnspacing=0.8, handletextpad=0.3)

ax = axes[1]
head(ax); enlarge_head(ax)
blk_cols = ["#14646c" if IDX[c] in DMN else "#e07b39" for c in CH_PRETTY]
draw_labels(ax, CH_PRETTY, blk_cols, size=7.0)
ax.set_title("B  Functional macro-block (all analyses)", pad=8, fontweight="bold")
ax.legend(handles=[Line2D([], [], ls="", marker="s", ms=7, color="#14646c", label="DMN (n=6)"),
                   Line2D([], [], ls="", marker="s", ms=7, color="#e07b39", label="CEN (n=10)")],
          loc="center", ncol=1, frameon=False, bbox_to_anchor=(0.5, 0.40))
fig.savefig(os.path.join(OUT, "var16_channel_map.pdf"))
fig.savefig(os.path.join(OUT, "var16_channel_map.png"))
plt.close(fig)
print("wrote var16_channel_map.pdf")

# ---------------------------------------------------------------- fig 2 ----
# (source, target, task, band, outcome, r)  -- TRUE Granger direction
EDGES = [("Fp1", "F8", "movie", "gamma", "EDI_TWO", -0.513),
         ("P8", "Pz", "meditation", "gamma", "ASC11_INSIGHTFUL", +0.504),
         ("P8", "P3", "meditation", "gamma", "ASC11_INSIGHTFUL", +0.512),
         ("P8", "POz", "meditation", "gamma", "ASC11_INSIGHTFUL", +0.473)]
# the re-derived theta family: one source (P3) -> ten targets, drawn as a light fan
THETA_FAMILY = [("P3", t) for t in ["Fp1", "F3", "Pz", "P8", "F4", "F8", "F1", "POz", "CPz", "F2"]]


def edge_delta(task, band, src, tgt):
    """Mean ses-02 - ses-01 change of GC[target, source] for this edge."""
    si, ti = IDX[src], IDX[tgt]
    d = []
    for s in R16.subs_for(task):
        g1 = R16.band_gc(s, "ses-01", task, band)
        g2 = R16.band_gc(s, "ses-02", task, band)
        if g1 is None or g2 is None: continue
        d.append(g2[ti, si] - g1[ti, si])          # GC[row=target, col=source]
    return float(np.mean(d)), len(d)


fig, ax = plt.subplots(figsize=(TW, 3.9), constrained_layout=True)
head(ax); enlarge_head(ax, 0.92)
draw_labels(ax, CH_PRETTY, size=7.0)

DMAX = max(abs(edge_delta(t, b, s_, g)[0]) for s_, g, t, b, o, r in EDGES)
EDGES_INFO = []
for k, (src, tgt, task, band, out, r) in enumerate(EDGES):
    d, n = edge_delta(task, band, src, tgt)
    EDGES_INFO.append((src, tgt, task, band, out, r, d, n))


def anchor_candidates(src, tgt):
    """Candidate label anchors along the chord, on either side."""
    x0, y0 = XY[IDX[src]]; x1, y1 = XY[IDX[tgt]]
    dvec = np.array([x1 - x0, y1 - y0]); L = np.hypot(*dvec) or 1.0
    perp = np.array([-dvec[1], dvec[0]]) / L
    out = []
    for frac in np.arange(0.10, 0.96, 0.05):
        base = np.array([x0, y0]) + frac * dvec
        for sgn in (1.0, -1.0):
            for od in (0.12, 0.17, 0.22):
                p = base + perp * sgn * (R * od)
                if np.hypot(p[0], p[1]) < R * 0.88:      # keep inside the head
                    out.append(p)
    return out


placed = []
for k, (src, tgt, task, band, out, r, d, n) in enumerate(EDGES_INFO):
    cands = anchor_candidates(src, tgt)
    best, bestscore = None, -9e9
    for p in cands:
        sep = min([float(np.hypot(p[0] - q[0], p[1] - q[1])) for q in placed], default=9.9)
        if sep < R * 0.30:            # delta labels must not touch each other
            continue
        # electrode marker positions AND the text anchor (label sits up-right of marker)
        obs = list(XY) + [XY + np.array([0.016, 0.010]) for XY in XY]
        dch = min([float(np.hypot(p[0] - e[0], p[1] - e[1])) for e in obs])
        score = sep - 8.0 * max(0.0, R * 0.16 - dch)        # penalise covering a label
        if score > bestscore:
            best, bestscore = p, score
    placed.append(best)

for k, (src, tgt, task, band, out, r, d, n) in enumerate(EDGES_INFO):
    x0, y0 = XY[IDX[src]]; x1, y1 = XY[IDX[tgt]]
    rad = 0.30 if k % 2 == 0 else -0.30
    lw = 0.9 + 4.2 * abs(d) / DMAX
    arw = FancyArrowPatch((x0, y0), (x1, y1),
                          connectionstyle=f"arc3,rad={rad}",
                          arrowstyle="-|>,head_width=2.6,head_length=5",
                          color="#1a3d6d", lw=lw, ls=(0, (1.6, 1.4)),
                          zorder=2, alpha=0.95)
    ax.add_patch(arw)
    p = placed[k]
    txt = ax.text(p[0], p[1], f"$\\Delta$={d*1e3:+.2f}$\\times10^{{-3}}$",
                  fontsize=7.6, ha="center", va="center", color="#1a3d6d",
                  fontweight="bold", zorder=7)
    txt.set_bbox(dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

import itertools
for p1, p2 in itertools.combinations(placed, 2):
    sep = float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))
    if sep / R < 0.30:
        print(f"  WARNING: delta labels close (sep={sep/R:.3f} R)")

# theta family (re-derived): one source (P3) -> ten targets, drawn as a light fan
for src, tgt in THETA_FAMILY:
    x0, y0 = XY[IDX[src]]; x1, y1 = XY[IDX[tgt]]
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1),
                                 connectionstyle="arc3,rad=0.20",
                                 arrowstyle="-|>,head_width=1.8,head_length=3.6",
                                 color="#7b3fa0", lw=1.0, ls=(0, (1.4, 1.6)),
                                 zorder=3, alpha=0.7))
xf = [XY[IDX[t]][0] for _, t in THETA_FAMILY]
yf = [XY[IDX[t]][1] for _, t in THETA_FAMILY]
lab = ax.text(np.mean(xf), np.mean(yf) + 0.02,
              r"$\theta$ family: 10 edges, P3 source", fontsize=6.6,
              color="#5b2d7a", ha="center", va="bottom", zorder=8,
              bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
ax.set_title("FDR-surviving edges: dotted = direction, width $\\propto|\\Delta GC|$",
             fontweight="bold")
fig.savefig(os.path.join(OUT, "var16_surviving_edges.pdf"))
fig.savefig(os.path.join(OUT, "var16_surviving_edges.png"))
plt.close(fig)
print("wrote var16_surviving_edges.pdf")

# ---------------------------------------------------------------- fig 3 ----
def drive_to_cen(task, band):
    G1, G2 = [], []
    for s in R16.subs_for(task):
        g1 = R16.band_gc(s, "ses-01", task, band)
        g2 = R16.band_gc(s, "ses-02", task, band)
        if g1 is None or g2 is None: continue
        G1.append(g1); G2.append(g2)
    G1, G2 = np.stack(G1), np.stack(G2)
    O1 = G1[:, CEN, :].mean(1); O2 = G2[:, CEN, :].mean(1)
    D = O2 - O1
    pv = np.array([st.wilcoxon(D[:, k]).pvalue for k in range(16)])
    return O1.mean(0), O2.mean(0), pv


fig = plt.figure(figsize=(TW, 4.7))
# maps rows + horizontal colour-bar rows; no columns wasted on vertical bars,
# so each topomap gets the full column width (bigger maps).
gs = GridSpec(4, 3, figure=fig, height_ratios=[1, 0.055, 1, 0.055],
              wspace=0.03, hspace=0.26, left=0.075, right=0.985,
              top=0.945, bottom=0.06)
for ri, (task, band, title) in enumerate([("rest", "gamma", "Rest $\\gamma$"),
                                          ("meditation", "gamma", "Meditation $\\gamma$")]):
    A1, A2, pv = drive_to_cen(task, band)
    AD = A2 - A1
    vabs = float(np.percentile(np.r_[A1, A2], 99))
    vsym = float(np.percentile(np.abs(AD), 90)) or 1e-4
    sig = pv < 0.05
    rings = np.array([c in EDGE_CHS for c in CH_PRETTY])
    specs = [(A1, "ses-01 placebo", "viridis", (0, vabs), 0),
             (A2, "ses-02 psilocybin", "viridis", (0, vabs), 0),
             (AD, r"$\Delta$ ses-02$-$ses-01", "RdBu_r", (-vsym, vsym), 5)]
    ims = []
    for ci, (A, lab, cmap, vl, ncont) in enumerate(specs):
        ax = fig.add_subplot(gs[2 * ri, ci])
        names = [n + ("*" if (sig[i] and ncont) else "") for i, n in enumerate(CH_PRETTY)]
        ret = plot_topomap(A, pos=XY, axes=ax, cmap=cmap, vlim=vl,
                           extrapolate="head", sphere=SPHERE, contours=ncont,
                           sensors=False, ch_type="eeg",
                           image_interp="cubic", border="mean", outlines="head",
                           show=False)
        im = ret[0] if isinstance(ret, (tuple, list)) else ret
        ims.append(im)
        draw_labels(ax, names, size=6.3)
        if ncont:
            ret2 = plot_topomap(np.zeros(16), pos=XY, axes=ax, cmap=cmap, vlim=vl,
                                extrapolate="head", sphere=SPHERE, contours=0,
                                sensors=False, mask=rings,
                                mask_params=dict(marker="o", markerfacecolor="none",
                                                 markeredgecolor="k", linewidth=1.2,
                                                 markersize=8),
                                ch_type="eeg", outlines="head", show=False)
            im2 = ret2[0] if isinstance(ret2, (tuple, list)) else ret2
            im2.set_alpha(0.0)
        if ri == 0:
            ax.set_title(lab, fontsize=7.4, pad=3)
        if ci == 0:
            ax.text(-0.21, 0.5, title, transform=ax.transAxes, fontsize=8.4,
                    fontweight="bold", ha="center", va="center", rotation=90)
    import matplotlib.ticker as mtick
    # horizontal colour bars: shared session scale under cols 0-1, delta under col 2
    for im_, slot in [(ims[0], gs[2 * ri + 1, 0:2]),
                      (ims[2], gs[2 * ri + 1, 2])]:
        cax = fig.add_subplot(slot)
        cb = fig.colorbar(im_, cax=cax, orientation="horizontal",
                          fraction=1.0, aspect=22, pad=0.02)
        cb.outline.set_linewidth(0.4)
        cb.ax.tick_params(labelsize=5.8, length=2, pad=1.5)
        cb.ax.xaxis.set_major_locator(mtick.MaxNLocator(3))
        cb.ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:.3g}"))
fig.text(0.075, 0.012, r"* Wilcoxon $p<0.05$ (subject-level $\Delta$);  "
         r"ring: electrode of an FDR-surviving score edge", fontsize=6.0)
fig.savefig(os.path.join(OUT, "var16_strength_maps.pdf"))
fig.savefig(os.path.join(OUT, "var16_strength_maps.png"))
plt.close(fig)
print("wrote var16_strength_maps.pdf")
