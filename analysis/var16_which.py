import json, os, sys, glob, re
import numpy as np
import pandas as pd
from scipy import stats as st

# ------------------------------------------------------------------
# var16_which.py  -  univariate delta-feature correlations with scores,
# plus the first group-level DMN->CEN rest density test.
# Session result: max univariate r ~ 0.185 (n.s. after MC); DMN->CEN_dens
# mean delta = -0.0208, Wilcoxon p = 0.0161; DMN->CEN signsum p = 0.1231.
# ------------------------------------------------------------------

ns = {}
nb = json.load(open("/home/caspa/Projects/EEG_modelling/Proposal_GRANGER.ipynb"))
def cellsrc(i): return "".join(nb["cells"][i].get("source", []))
for i in [2, 4, 6, 8, 10, 12, 14, 16]:
    exec(compile(cellsrc(i), f"<c{i}>", "exec"), ns)
H = ns["HYPERPARAMS"]; scores = ns["load_scores"]()
OUT = "/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/plots_by_area/proposal_framework"
VAR16 = os.path.join(OUT, "var16")
D = [0, 1, 2, 13, 14, 15]; C = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
off = np.where(~np.eye(16, dtype=bool))
ROI_NAMES = ["FP1", "FP2", "AFZ", "F3", "F7", "F1", "F4", "F8", "F2",
             "P3", "P4", "P7", "P8", "PZ", "CPZ", "POZ"]

def block_dens(GC, src, dst):
    th = np.percentile(np.abs(GC[off]), 80)
    return float((np.abs(GC[np.ix_(src, dst)]) >= th).mean())

def load_var(sub, ses, task="rest"):
    fn = os.path.join(VAR16, f"{sub}_{ses}_{task}_var16.npz")
    if not os.path.exists(fn): return None
    return np.load(fn)

def main(task="rest"):
    subs = sorted(set(re.match(r"(PC\d+)_ses-0[12]_" + task + r"_var16\.npz", os.path.basename(f)).group(1)
                      for f in glob.glob(os.path.join(VAR16, f"PC*_ses-0[12]_{task}_var16.npz"))))
    rows = []
    for sub in subs:
        g1 = load_var(sub, "ses-01", task); g2 = load_var(sub, "ses-02", task)
        if g1 is None or g2 is None: continue
        G1, s1 = g1["GC"], g1["sign"]; G2, s2 = g2["GC"], g2["sign"]
        row = {"subject": sub,
               "d_dmndmn": block_dens(G2, D, D) - block_dens(G1, D, D),
               "d_dmncen": block_dens(G2, D, C) - block_dens(G1, D, C),
               "d_cen_dmn": block_dens(G2, C, D) - block_dens(G1, C, D),
               "d_cencen": block_dens(G2, C, C) - block_dens(G1, C, C)}
        row["signsum_dmncen"] = float(np.sum(np.abs(s2[np.ix_(D, C)])) - np.sum(np.abs(s1[np.ix_(D, C)])))
        gc1 = np.abs(G1); gc2 = np.abs(G2)
        for i in range(16):
            for j in range(16):
                if i != j:
                    row[f"d_{ROI_NAMES[i]}->{ROI_NAMES[j]}"] = gc2[i, j] - gc1[i, j]
        rows.append(row)
    DF = pd.DataFrame(rows)
    print(f"n={len(DF)}")
    x = DF["d_dmncen"].to_numpy(float)
    w = st.wilcoxon(x)
    print(f"DMN->CEN dens delta: mean={x.mean():+.4f} median={np.median(x):+.4f} frac<0={(x<0).mean():.2f} wilcox_p={w.pvalue:.4f}")
    x = DF["signsum_dmncen"].to_numpy(float)
    print(f"DMN->CEN signsum delta: mean={x.mean():+.4f} wilcox_p={st.wilcoxon(x).pvalue:.4f}")
    outs = ["MEQ30_MEAN", "EDI_TWO", "ASC11_COMPOSITE_BLISSFUL_UNITY"]
    feats = [c for c in DF.columns if c.startswith("d_")]
    for out in outs:
        common = scores[["subject", out]].dropna()
        subj = [s for s in DF.subject if s in set(common.subject)]
        y = common.set_index("subject").loc[subj, out].astype(float).values
        rs = []
        for f in feats:
            xv = DF.set_index("subject").loc[subj, f].to_numpy(float)
            ok = np.isfinite(xv) & np.isfinite(y)
            r = np.corrcoef(xv[ok], y[ok])[0, 1]
            rs.append(abs(r))
        i = int(np.argmax(rs))
        print(f"  {out:32s} max|r|={rs[i]:.3f} (feature {feats[i]})")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "rest")