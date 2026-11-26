"""Re-derive the low-band findings from the RECOMPUTED (nested-estimator)
matrices in var16_freq_nested/, and compare with the legacy (degenerate)
matrices.

Run after var16_recompute_lowbands.sh finishes:
    python var16_lowband_recheck.py
"""
import os, sys, glob, re, numpy as np
sys.path.insert(0, "/home/caspa/Projects/EEG_modelling/analysis")
from scipy import stats as st

FW = ("/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/"
      "plots_by_area/proposal_framework")
TRUST = os.path.join(FW, "var16_freq")
NEST = os.path.join(FW, "var16_freq_nested")
CH = ["Fp1", "F3", "F7", "Pz", "P3", "P7", "P4", "P8", "F4", "F8",
      "Fp2", "AFz", "F1", "POz", "CPz", "F2"]
DMN, CEN = [0, 1, 2, 13, 14, 15], [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
TASKS = ["rest", "music", "movie", "meditation"]
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]

import json
nb = json.load(open("/home/caspa/Projects/EEG_modelling/Proposal_GRANGER.ipynb"))
ns = {}
for i in [2, 4, 6, 8]:
    exec(compile("".join(nb["cells"][i].get("source", [])), f"<c{i}>", "exec"), ns)
scores = ns["load_scores"]()


def load(task, sub, ses, band, root):
    fn = os.path.join(root, task, f"{sub}_{ses}_{task}_{band}.npz")
    return np.load(fn)[band] if os.path.exists(fn) else None


def subs_of(task, root):
    out = set()
    for f in glob.glob(os.path.join(root, task, "*.npz")):
        m = re.match(r"(PC\d+)_ses-0\d_", os.path.basename(f))
        if m: out.add(m.group(1))
    return sorted(out)


def dens(g, tgt, src):
    off = ~np.eye(16, dtype=bool)
    th = np.percentile(np.abs(g[off]), 80)
    return float((np.abs(g[np.ix_(tgt, src)]) >= th).mean())


def main():
    print(f"{'band':6s} {'task':11s} {'source':8s} {'n':>4s} {'legacy med':>11s} "
          f"{'legacy p':>9s} {'nested med':>11s} {'nested p':>9s}  verdict")
    for band in BANDS:
        for task in TASKS:
            for label, tgt, src in [("CEN->DMN", DMN, CEN), ("DMN->CEN", CEN, DMN)]:
                rows = []
                for sub in subs_of(task, TRUST):
                    g1t = load(task, sub, "ses-01", band, TRUST)
                    g2t = load(task, sub, "ses-02", band, TRUST)
                    g1n = load(task, sub, "ses-01", band, NEST)
                    g2n = load(task, sub, "ses-02", band, NEST)
                    if g1t is None or g2t is None: continue
                    y = scores[["subject", "MEQ30_MEAN"]].dropna()
                    if sub not in set(y.subject): continue
                    yy = float(y.set_index("subject").loc[sub, "MEQ30_MEAN"])
                    dl = dens(g2t, tgt, src) - dens(g1t, tgt, src)
                    if g1n is not None and g2n is not None:
                        dn = dens(g2n, tgt, src) - dens(g1n, tgt, src)
                    else:
                        dn = np.nan
                    rows.append((yy, dl, dn))
                if len(rows) < 10: continue
                rows = np.array(rows)
                def r(v):
                    m = np.isfinite(v)
                    if m.sum() < 10: return (np.nan, np.nan)
                    r_ = np.corrcoef(rows[m, 0], v[m])[0, 1]
                    p_ = st.spearmanr(rows[m, 0], v[m]).pvalue
                    return r_, p_
                rl, pl = r(rows[:, 1]); rn, pn = r(rows[:, 2])
                if not np.isfinite(rn):
                    print(f"{band:6s} {task:11s} {label:8s} {len(rows):4d} {np.median(rows[:,1]):11.4f} "
                          f"{pl:9.4f} {'--':>11s} {'--':>9s}  (no nested matrices yet)")
                    continue
                verdict = "same sign" if np.sign(rl) == np.sign(rn) else "SIGN CHANGED"
                print(f"{band:6s} {task:11s} {label:8s} {len(rows):4d} {np.median(rows[:,1]):11.4f} "
                      f"{pl:9.4f} {np.median(rows[:,2]):11.4f} {pn:9.4f}  {verdict} "
                      f"(r {rl:+.3f} -> {rn:+.3f})")


if __name__ == "__main__":
    main()
