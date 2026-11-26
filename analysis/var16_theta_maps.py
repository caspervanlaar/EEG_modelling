"""THETA version of the strength-map figure (the gamma analogue).

For each task, the channel-level theta-band Granger drive TOWARD the CEN
block (mean GC a channel exerts on the ten CEN targets) for ses-01
(placebo) and ses-02 (psilocybin) plus the diverging difference, drawn
as MNE topographies -- the theta counterpart of var16_strength_maps.pdf.

Run: python var16_theta_maps.py
"""
import os, sys, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.gridspec import GridSpec
import mne
from mne.viz import plot_topomap
from scipy import stats as st

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.0,
    "axes.linewidth": 0.8, "figure.dpi": 150,
})
TW = 6.3
FW = ("/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/"
      "plots_by_area/proposal_framework")
OUT = FW
sys.path.insert(0, "/home/caspa/Projects/EEG_modelling/analysis")
import var16_robust as R16

CH_PRETTY = ["Fp1", "F3", "F7", "Pz", "P3", "P7", "P4", "P8", "F4", "F8",
             "Fp2", "AFz", "F1", "POz", "CPz", "F2"]
CEN = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
EDGE_CHS = ["Fp1", "F8", "P8", "Pz", "P3", "POz"]        # electrodes of surviving edges

mont = mne.channels.make_standard_montage("standard_1020")
P = mont.get_positions()["ch_pos"]
XY = np.array([[P[c][0], P[c][1]] for c in CH_PRETTY])
R = float(np.max(np.hypot(XY[:, 0], XY[:, 1])) * 1.03)
SPHERE = (0.0, 0.0, 0.0, R)


def drive_to_cen(task, band):
    G1, G2 = [], []
    for s in R16.subs_for(task):
        g1 = R16.band_gc(s, "ses-01", task, band)
        g2 = R16.band_gc(s, "ses-02", task, band)
        if g1 is None or g2 is None: continue
        G1.append(g1); G2.append(g2)
    G1, G2 = np.stack(G1), np.stack(G2)
    # TOTAL out-strength: mean GC the channel exerts on all other channels
    # (the theta family is P3 -> whole scalp, so a CEN-directed metric would
    # hide it)
    offm = ~np.eye(16, dtype=bool)
    O1 = (G1 * offm).sum(2) / 15.0; O2 = (G2 * offm).sum(2) / 15.0
    D = O2 - O1
    pv = np.array([st.wilcoxon(D[:, k]).pvalue for k in range(16)])
    return O1.mean(0), O2.mean(0), pv


fig = plt.figure(figsize=(TW, 3.9))
gs = GridSpec(2, 5, figure=fig, width_ratios=[0.14, 1, 1, 1, 0.14],
              wspace=0.10, hspace=0.40, left=0.05, right=0.93,
              top=0.90, bottom=0.155)
for ri, (task, band, title) in enumerate([("meditation", "theta", "Meditation $\\theta$"),
                                         ("rest", "theta", "Rest $\\theta$")]):
    A1, A2, pv = drive_to_cen(task, band)
    AD = A2 - A1
    vabs = float(np.percentile(np.r_[A1, A2], 99))
    vsym = float(np.percentile(np.abs(AD), 90)) or 1e-4
    sig = pv < 0.05
    rings = np.array([c in EDGE_CHS for c in CH_PRETTY])
    ims = []
    for ci, (A, lab, cmap, vl, ncont) in enumerate([
            (A1, "ses-01 placebo", "viridis", (0, vabs), 0),
            (A2, "ses-02 psilocybin", "viridis", (0, vabs), 0),
            (AD, r"$\Delta$ ses-02$-$ses-01", "RdBu_r", (-vsym, vsym), 5)]):
        ax = fig.add_subplot(gs[ri, ci + 1])
        names = [n + ("*" if (sig[i] and ncont) else "") for i, n in enumerate(CH_PRETTY)]
        ret = plot_topomap(A, pos=XY, axes=ax, cmap=cmap, vlim=vl,
                            extrapolate="head", sphere=SPHERE, contours=ncont,
                            sensors=True, names=names, ch_type="eeg",
                            image_interp="cubic", border="mean", outlines="head",
                            show=False)
        im = ret[0] if isinstance(ret, (tuple, list)) else ret
        ims.append(im)
        for t in ax.texts:
            t.set_fontweight("bold"); t.set_zorder(6)
        if ncont:
            ret2 = plot_topomap(np.zeros(16), pos=XY, axes=ax, cmap=cmap, vlim=vl,
                                extrapolate="head", sphere=SPHERE, contours=0,
                                sensors=False, mask=rings,
                                mask_params=dict(marker="o", markerfacecolor="none",
                                                 markeredgecolor="k", linewidth=1.2,
                                                 markersize=9),
                                ch_type="eeg", outlines="head", show=False)
            im2 = ret2[0] if isinstance(ret2, (tuple, list)) else ret2
            im2.set_alpha(0.0)
        ax.set_title((title + r" $\cdot$ " if ci == 0 else "") + lab, fontsize=7.6, pad=3)
    for col, im_ in [(0, ims[0]), (4, ims[2])]:
        cb = fig.colorbar(im_, cax=fig.add_subplot(gs[ri, col]), pad=0.02)
        cb.outline.set_linewidth(0.4)
        cb.ax.tick_params(labelsize=6.2, length=2, pad=2)
        cb.ax.yaxis.set_major_locator(mtick.MaxNLocator(3))
        cb.ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:.3g}"))
        side = "right" if col == 4 else "left"
        cb.ax.yaxis.set_ticks_position(side)
        cb.ax.yaxis.set_label_position(side)
        if ri == 0:
            cb.set_label("nats", fontsize=6.8, labelpad=2)
fig.text(0.035, 0.055, r"$\theta$ band (4--8 Hz): mean GC exerted on all other channels "
         r"(total out-strength).", fontsize=6.8)
fig.text(0.035, 0.012, r"$*$ Wilcoxon $p<0.05$ (subject-level $\Delta$); "
         r"ring: electrode of an FDR-surviving score edge", fontsize=6.2)
fig.savefig(os.path.join(OUT, "var16_theta_maps.pdf"))
fig.savefig(os.path.join(OUT, "var16_theta_maps.png"))
plt.close(fig)
print("wrote var16_theta_maps.pdf")
