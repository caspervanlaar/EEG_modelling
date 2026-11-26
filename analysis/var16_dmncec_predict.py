import json, os, sys, glob, re
import numpy as np
import numpy.linalg as nla
import pandas as pd
from scipy import stats as st

# ------------------------------------------------------------------
# var16_dmncec_predict.py  -  single-feature DMN->CEN prediction: does
# the psilocybin DMN->CEN coupling decrease predict subjective scores,
# per task and averaged over tasks?
# Session result: per-task DMN->CEN density deltas were n.s. for three of
# four tasks: rest -0.0208 (p=0.0007), music -0.0128 (p=0.0568),
# movie -0.0074 (p=0.278), meditation +0.0021 (p=0.695). The 4-task
# average dilutes to -0.0099 (p=0.3712). Single-feature prediction r~0.
# ------------------------------------------------------------------

ns = {}
nb = json.load(open("/home/caspa/Projects/EEG_modelling/Proposal_GRANGER.ipynb"))
def cellsrc(i): return "".join(nb["cells"][i].get("source", []))
for i in [2, 4, 6, 8, 10, 12]:
    exec(compile(cellsrc(i), f"<c{i}>", "exec"), ns)
H = ns["HYPERPARAMS"]; scores = ns["load_scores"]()
OUT = "/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/plots_by_area/proposal_framework"
VAR16 = os.path.join(OUT, "var16")
D = [0, 1, 2, 13, 14, 15]; C = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
off = np.where(~np.eye(16, dtype=bool))
TASKS = ["rest", "music", "movie", "meditation"]

def block_dens(GC, src=D, dst=C):
    th = np.percentile(np.abs(GC[off]), 80)
    return float((np.abs(GC[np.ix_(src, dst)]) >= th).mean())

def load_var(sub, ses, task):
    fn = os.path.join(VAR16, f"{sub}_{ses}_{task}_var16.npz")
    if not os.path.exists(fn): return None
    return np.load(fn)["GC"]

def main():
    delta = {t: {} for t in TASKS}
    for t in TASKS:
        for f in glob.glob(os.path.join(VAR16, f"PC*_ses-01_{t}_var16.npz")):
            sub = re.match(r"(PC\d+)_", os.path.basename(f)).group(1)
            g1 = load_var(sub, "ses-01", t); g2 = load_var(sub, "ses-02", t)
            if g1 is None or g2 is None: continue
            delta[t][sub] = block_dens(g2) - block_dens(g1)
    for t in TASKS:
        keys = sorted(delta[t]); x = np.array([delta[t][s] for s in keys])
        w = st.wilcoxon(x)
        print(f"[{t:10s}] n={len(x)} dmn->cen dens delta mean={x.mean():+.4f} med={np.median(x):+.4f} wilcox_p={w.pvalue:.4f}")
    common = set.intersection(*[set(delta[t]) for t in TASKS])
    keys = sorted(common)
    avg = np.mean(np.stack([np.array([delta[t][s] for s in keys]) for t in TASKS]), 0)
    print(f"[4task-avg] n={len(keys)} mean={avg.mean():+.4f} wilcox_p={st.wilcoxon(avg).pvalue:.4f}")
    for out in ["MEQ30_MEAN", "EDI_TWO", "ASC11_COMPOSITE_BLISSFUL_UNITY"]:
        yref = scores[["subject", out]].dropna()
        sub = [s for s in keys if s in set(yref.subject)]
        y = yref.set_index("subject").loc[sub, out].astype(float).values
        xv = np.array([delta["rest"][s] for s in sub])
        ok = np.isfinite(xv) & np.isfinite(y)
        r = np.corrcoef(xv[ok], y[ok])[0, 1]
        print(f"  rest dmn->cen dens delta vs {out:28s} r={r:+.3f} n={ok.sum()}")

if __name__ == "__main__":
    main()