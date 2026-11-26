"""Re-derive the LOW-BAND results (delta/theta/alpha) from the RECOMPUTED
(nested-estimator) matrices and compare them with the legacy (degenerate)
results.

For each task and each low band this computes, on a given matrix root:
  (1) group-level block-density tests (ses-01 vs ses-02, Wilcoxon) + BH over the
      4 block pairs,
  (2) cell-level score correlations (4 blocks x outcomes, 1000-perm p) + BH per outcome,
  (3) per-edge score correlations (240 edges x outcomes, Pearson p) + BH per
      (band, task, outcome).

Usage:
    python var16_lowband_scan.py [--root nested|legacy] [--bands theta,alpha,delta]
"""
import os, re, sys, glob, json, argparse
import numpy as np
import warnings
from scipy import stats as st
warnings.filterwarnings('ignore')

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="nested", choices=["nested", "legacy"])
ap.add_argument("--bands", default="theta,alpha,delta")
ap.add_argument("--perms", type=int, default=1000)
A = ap.parse_args()

FW = ("/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/"
      "plots_by_area/proposal_framework")
ROOT = os.path.join(FW, "var16_freq_nested" if A.root == "nested" else "var16_freq")
OUTDIR = os.path.join(FW, f"lowband_scan_{A.root}")
os.makedirs(OUTDIR, exist_ok=True)
BANDS = [b.strip() for b in A.bands.split(",") if b.strip()]
TASKS = ["rest", "music", "movie", "meditation"]

DMN, CEN = [0, 1, 2, 13, 14, 15], [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
# dens(g, rows, cols) selects rows=targets, cols=sources, so a block written
# "A->B" (source A, target B) is dens(g, B, A).
BLOCKS = {"DMN->DMN": (DMN, DMN), "DMN->CEN": (CEN, DMN),
          "CEN->DMN": (DMN, CEN), "CEN->CEN": (CEN, CEN)}
PRIMARY = ["MEQ30_MEAN", "EDI_TWO", "ASC11_COMPOSITE_BLISSFUL_UNITY"]
EXTRA = ["ASC11_UNITY", "ASC11_BLISSFUL", "ASC11_INSIGHTFUL",
         "ASC11_COMPOSITE_ASSOCIATIVE_BLISFFUL_UNITY_SPIRITUAL"]
OFF = np.where(~np.eye(16, dtype=bool))      # (rows, cols) -> the 240 off-diagonal ELEMENTS
# NB: the flat index np.where(...)[0] is NOT the same set of positions, so the
# threshold must be taken over g[OFF] exactly as the original scripts do.
OFF_R, OFF_C = OFF                                            # edge index pairs
OFF_FLAT = np.array([r * 16 + c for r, c in zip(OFF_R, OFF_C)])  # same pairs, flat

nb = json.load(open("/home/caspa/Projects/EEG_modelling/Proposal_GRANGER.ipynb"))
ns = {}
for i in [2, 4, 6, 8, 10, 12, 14, 16]:
    exec(compile("".join(nb["cells"][i].get("source", [])), f"<c{i}>", "exec"), ns)
scores = ns["load_scores"]()


def dens(g, src, dst):
    th = np.percentile(np.abs(g[OFF]), 80)
    return float((np.abs(g[np.ix_(src, dst)]) >= th).mean())


def load(task, sub, ses, band):
    fn = os.path.join(ROOT, task, f"{sub}_{ses}_{task}_{band}.npz")
    return np.load(fn)[band] if os.path.exists(fn) else None


def main():
    rng = np.random.default_rng(123)
    for task in TASKS:
        subs = sorted(set(re.match(r"(PC\d+)_ses-0\d_", os.path.basename(f)).group(1)
                           for f in glob.glob(os.path.join(ROOT, task, "*.npz"))))
        for band in BANDS:
            G1, G2, keep = [], [], []
            for s in subs:
                g1 = load(task, s, "ses-01", band); g2 = load(task, s, "ses-02", band)
                if g1 is None or g2 is None: continue
                G1.append(g1); G2.append(g2); keep.append(s)
            if len(keep) < 20:
                print(f"  {task:11s} {band:6s}  only {len(keep)} subjects -> skipped")
                continue
            G1, G2 = np.stack(G1), np.stack(G2)
            # (1) group-level block density tests
            rows = []
            for bname, (src, dst) in BLOCKS.items():
                d = np.array([dens(G2[k], src, dst) - dens(G1[k], src, dst) for k in range(len(keep))])
                p = st.wilcoxon(d).pvalue if not np.allclose(d, 0) else 1.0
                rows.append(dict(task=task, band=band, block=bname, n=len(keep),
                                 mean_delta=float(d.mean()), wilcoxon_p=float(p)))
            pv = np.array([r["wilcoxon_p"] for r in rows])
            q = st.false_discovery_control(np.clip(pv, 0, 1))
            for r, qq in zip(rows, q): r["q_bh"] = float(qq)
            # (2) cell-level score correlations
            crow = []
            for bname, (src, dst) in BLOCKS.items():
                x = np.array([dens(G2[k], src, dst) - dens(G1[k], src, dst) for k in range(len(keep))])
                for out in PRIMARY + EXTRA:
                    cref = scores[["subject", out]].dropna()
                    m = [i for i, s in enumerate(keep) if s in set(cref.subject)]
                    if len(m) < 12: continue
                    y = cref.set_index("subject").loc[[keep[i] for i in m], out].astype(float).values
                    xv = x[m]
                    with np.errstate(all="ignore"):
                        r = float(np.corrcoef(xv, y)[0, 1])
                        null = np.array([np.corrcoef(xv, rng.permutation(y))[0, 1] for _ in range(A.perms)])
                        p = float((np.abs(null) >= abs(r)).mean())
                    if not np.isfinite(r): r = 0.0
                    if not np.isfinite(p): p = 1.0
                    crow.append(dict(task=task, band=band, block=bname, outcome=out,
                                      n=len(m), r=r, perm_p=p))
            # (3) per-edge score correlations
            erow = []
            for out in PRIMARY + EXTRA:
                cref = scores[["subject", out]].dropna()
                m = [i for i, s in enumerate(keep) if s in set(cref.subject)]
                if len(m) < 12: continue
                y = cref.set_index("subject").loc[[keep[i] for i in m], out].astype(float).values
                d = (G2[m] - G1[m]).reshape(len(m), -1)[:, OFF_FLAT]
                for k in range(len(OFF_FLAT)):
                    with np.errstate(all="ignore"):
                        r = float(np.corrcoef(d[:, k], y)[0, 1])
                        p = float(st.pearsonr(d[:, k], y).pvalue)
                    if not np.isfinite(r): r = 0.0
                    if not np.isfinite(p): p = 1.0   # constant input
                    erow.append(dict(task=task, band=band, outcome=out,
                                      i=int(OFF_R[k]), j=int(OFF_C[k]),
                                      r=r, p=p))
            import pandas as pd
            E = pd.DataFrame(erow)
            E["q"] = np.nan
            for (out), g in E.groupby("outcome"):
                E.loc[g.index, "q"] = st.false_discovery_control(np.clip(g.p.values, 0, 1))
            E["sig"] = E.q < 0.05
            E.to_csv(os.path.join(OUTDIR, f"edges_{task}_{band}.csv"), index=False)
            C = pd.DataFrame(crow)
            C["q"] = np.nan
            for out, g in C.groupby("outcome"):
                C.loc[g.index, "q"] = st.false_discovery_control(np.clip(g.perm_p.values, 0, 1))
            C.to_csv(os.path.join(OUTDIR, f"cells_{task}_{band}.csv"), index=False)
            pd.DataFrame(rows).to_csv(os.path.join(OUTDIR, f"blocks_{task}_{band}.csv"), index=False)
            nsig_e = int(E.sig.sum()); nsig_c = int((C.q < 0.05).sum())
            print(f"  {task:11s} {band:6s} n={len(keep):3d}  blocks q<0.05: "
                  f"{sum(r['q_bh']<0.05 for r in rows)}/4  cells q<0.05: {nsig_c}  edges q<0.05: {nsig_e}")
            for r in rows:
                if r["q_bh"] < 0.05:
                    print(f"      block {r['block']:9s} dDelta={r['mean_delta']:+.4f} p={r['wilcoxon_p']:.4f} q={r['q_bh']:.3f}")
            for _, r in C[C.q < 0.05].iterrows():
                print(f"      cell  {r['block']:9s} {r['outcome']:34s} r={r['r']:+.3f} q={r['q']:.3f}")
            CHL = ["Fp1","F3","F7","Pz","P3","P7","P4","P8","F4","F8","Fp2","AFz","F1","POz","CPz","F2"]
            for _, rr in E[E.sig].iterrows():
                # i = row = TARGET, j = col = SOURCE  ->  print source -> target
                print(f"      edge  {CHL[int(rr['j'])]:>4s}->{CHL[int(rr['i'])]:<4s} {rr['outcome']:34s} r={rr['r']:+.3f} q={rr['q']:.3f}")


if __name__ == "__main__":
    main()
