"""Direction-gate check for the re-derived low-band cells.

For each low-band cell: split the NO-DRUG session (ses-01) into halves,
compute the band GC for each half with the nested estimator, take the
half-to-half density delta as a "placebo drug delta", and correlate it
with the score. If |r|>0.2 and p<0.05 the cell fails the gate.
"""
import os, sys, json, numpy as np
sys.path.insert(0, "/home/caspa/Projects/EEG_modelling/analysis")
import var16_robust as R16
from var_granger import fit_var_granger
from scipy import signal as sg
from scipy import stats as st

FW = ("/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/"
      "plots_by_area/proposal_framework")
BANDS = {"delta": (0.5, 4, 75), "theta": (4, 8, 25), "alpha": (8, 13, 15),
         "beta": (13, 30, 8), "gamma": (30, 45, 5)}
CELLS = json.load(open(os.path.join(FW, "lowband_extra", "extra_cells.json")))

print(f"{'task':11s} {'band':6s} {'block':9s} {'outcome':20s} {'n':>3s} {'placebo r':>10s} {'p':>8s}  gate")
fails = []
for task, band, blk_code, out in CELLS:
    lo, hi, p = BANDS[band]
    src, dst = R16.BLOCKS[blk_code]            # code convention
    xs, ys = [], []
    for sub in R16.subs_for(task):
        res = R16.rowdata(sub, "ses-01", task)
        if res is None: continue
        X = R16.roi_matrix(res[0], res[1])
        h = X.shape[1] // 2
        sos = sg.butter(4, [lo, hi], btype="bandpass", fs=500, output="sos")
        g1 = fit_var_granger(sg.decimate(sg.sosfiltfilt(sos, X[:, :h], axis=1), 5, axis=1, ftype="fir"),
                             p, prewhiten=False, rss_mode="nested")[0]
        g2 = fit_var_granger(sg.decimate(sg.sosfiltfilt(sos, X[:, h:], axis=1), 5, axis=1, ftype="fir"),
                             p, prewhiten=False, rss_mode="nested")[0]
        d = R16.block_density(g2, src, dst) - R16.block_density(g1, src, dst)
        cr = R16.scores[["subject", out]].dropna()
        if sub not in set(cr.subject): continue
        xs.append(d); ys.append(float(cr.set_index("subject").loc[sub, out]))
    x, y = np.array(xs), np.array(ys)
    if len(x) < 12: continue
    r = float(np.corrcoef(x, y)[0, 1])
    pv = float(st.spearmanr(x, y).pvalue)
    bad = abs(r) > 0.2 and pv < 0.05
    if bad: fails.append((task, band, blk_code, out, r, pv))
    print(f"{task:11s} {band:6s} {blk_code:9s} {out:20s} {len(x):3d} {r:+10.3f} {pv:8.4f}  "
          f"{'FAIL' if bad else 'pass'}")
print(f"\ngate failures among the low-band cells: {len(fails)}")
for f in fails: print("   ", f)
