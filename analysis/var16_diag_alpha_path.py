import sys, os, numpy as np
sys.path.insert(0, '/home/caspa/Projects/EEG_modelling/analysis')
import var16_robust as R16

FW = ("/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/"
      "plots_by_area/proposal_framework")
NEST = os.path.join(FW, "var16_freq_nested")
CEN = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
DMN = [0, 1, 2, 13, 14, 15]
OFF = np.where(~np.eye(16, dtype=bool))


def dens(g, s, d):
    th = np.percentile(np.abs(g[OFF]), 80)
    return float((np.abs(g[np.ix_(s, d)]) >= th).mean())


sc = R16.scores
for out, blk in [("ASC11_COMPOSITE_BLISSFUL_UNITY", "CEN->CEN"),
                 ("MEQ30_MEAN", "DMN->DMN"),
                 ("ASC11_COMPOSITE_ASSOCIATIVE_BLISFFUL_UNITY_SPIRITUAL", "DMN->DMN")]:
    S, D = (CEN, CEN) if blk == "CEN->CEN" else (DMN, DMN)
    # (a) stored nested matrices
    xs, ys = [], []
    for s in R16.subs_for("meditation"):
        f1 = os.path.join(NEST, "meditation", f"{s}_ses-01_meditation_alpha.npz")
        f2 = os.path.join(NEST, "meditation", f"{s}_ses-02_meditation_alpha.npz")
        if not (os.path.exists(f1) and os.path.exists(f2)): continue
        cr = sc[["subject", out]].dropna()
        if s not in set(cr.subject): continue
        g1 = np.load(f1)["alpha"]; g2 = np.load(f2)["alpha"]
        xs.append(dens(g2, S, D) - dens(g1, S, D))
        ys.append(float(cr.set_index("subject").loc[s, out]))
    x = np.array(xs); y = np.array(ys)
    print(f"(a) STORED   {blk:9s} {out:46s} n={len(x)} r={np.corrcoef(x,y)[0,1]:+.4f}", flush=True)
    # (b) recomputed from raw with the nested estimator (the C1 path)
    xs, ys = [], []
    for s in R16.subs_for("meditation"):
        r1 = R16.rowdata(s, "ses-01", "meditation"); r2 = R16.rowdata(s, "ses-02", "meditation")
        if not (r1 and r2): continue
        cr = sc[["subject", out]].dropna()
        if s not in set(cr.subject): continue
        X1 = R16.roi_matrix(r1[0], r1[1]); X2 = R16.roi_matrix(r2[0], r2[1])
        g1 = R16.band_GC_from_raw(X1, (8, 13, 15)); g2 = R16.band_GC_from_raw(X2, (8, 13, 15))
        xs.append(dens(g2, S, D) - dens(g1, S, D))
        ys.append(float(cr.set_index("subject").loc[s, out]))
    x = np.array(xs); y = np.array(ys)
    print(f"(b) FROM RAW  {blk:9s} {out:46s} n={len(x)} r={np.corrcoef(x,y)[0,1]:+.4f}", flush=True)
