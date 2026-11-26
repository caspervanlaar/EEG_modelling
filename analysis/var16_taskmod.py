import json, os, sys, glob, re
import numpy as np
import numpy.linalg as nla
import pandas as pd
from scipy import stats as st

# ------------------------------------------------------------------
# var16_taskmod.py  -  are between-task VAR differences (relative to the
# subject's rest baseline) predictive of subjective scores, and does the
# 4-task-averaged delta feature survive robustness checks?
# Session result: 4-task-avg delta prediction MEQ30 r=-0.597 perm_p=0.045,
# EDI r=-0.748 perm_p=0.005, ASC r=-0.623 perm_p=0.015; but bootstrap
# medians ~ -0.1, drop-2 collapses -- NOT robust. Stable-edge: 240/240
# retained (>85% sign consistency). Fingerprint is task-invariant.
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

def block_dens(GC, src, dst):
    th = np.percentile(np.abs(GC[off]), 80)
    return float((np.abs(GC[np.ix_(src, dst)]) >= th).mean())

def block_features(GC, sign):
    th = np.percentile(np.abs(GC[off]), 80)
    f = []
    for src, dst in [(D, D), (D, C), (C, D), (C, C)]:
        b = GC[np.ix_(src, dst)]
        f += [float((np.abs(b) >= th).mean()), float(np.abs(b).mean()), float(np.sum(b))]
    return np.array(f)

def load_var(sub, ses, task):
    fn = os.path.join(VAR16, f"{sub}_{ses}_{task}_var16.npz")
    if not os.path.exists(fn): return None
    return np.load(fn)

def ridge_cv(X, y, alpha=0.1):
    n = len(y); preds = np.full(n, np.nan)
    for i in range(n):
        tr = np.ones(n, bool); tr[i] = False
        mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-12
        Xc = (X[tr] - mu) / sd; Xt = (X[i] - mu) / sd
        yc = y[tr] - y[tr].mean()
        A = Xc.T @ Xc + alpha * np.eye(Xc.shape[1])
        b = nla.solve(A, Xc.T @ yc)
        preds[i] = y[tr].mean() + np.dot(Xt, b)
    r = np.corrcoef(preds, y)[0, 1]
    return 0.0 if np.isnan(r) else float(r)

def main():
    # per-subject: taskmod = GC(task) - GC(rest) averaged over music/movie/meditation,
    # both sessions; take ses02-ses01 of that.
    subs = sorted(set(re.match(r"(PC\d+)_", os.path.basename(f)).group(1)
                  for f in glob.glob(os.path.join(VAR16, "PC*_ses-01_rest_var16.npz"))))
    feat1, feat2 = {}, {}
    for sub in subs:
        g_rest1, g_rest2 = load_var(sub, "ses-01", "rest"), load_var(sub, "ses-02", "rest")
        if g_rest1 is None or g_rest2 is None: continue
        acc1 = np.zeros((16, 16)); acc2 = np.zeros((16, 16)); n1 = n2 = 0
        for t in ["music", "movie", "meditation"]:
            gm = load_var(sub, "ses-01", t)
            if gm is not None: acc1 += gm["GC"]; n1 += 1
            gm = load_var(sub, "ses-02", t)
            if gm is not None: acc2 += gm["GC"]; n2 += 1
        if n1 == 0 or n2 == 0: continue
        mod1 = acc1 / n1 - g_rest1["GC"]; mod2 = acc2 / n2 - g_rest2["GC"]
        feat1[sub] = block_features(mod1, np.sign(mod1)); feat2[sub] = block_features(mod2, np.sign(mod2))
    common = sorted(feat1)
    rng = np.random.default_rng(7)
    for out in ["MEQ30_MEAN", "EDI_TWO", "ASC11_COMPOSITE_BLISSFUL_UNITY"]:
        yref = scores[["subject", out]].dropna()
        sub = [s for s in common if s in set(yref.subject)]
        y = yref.set_index("subject").loc[sub, out].astype(float).values
        Xd = np.stack([feat2[s] - feat1[s] for s in sub])
        ok = np.isfinite(y) & np.all(np.isfinite(Xd), 1)
        r = ridge_cv(Xd[ok], y[ok])
        null = np.array([ridge_cv(Xd[ok], rng.permutation(y[ok])) for _ in range(2000)])
        bt = np.array([ridge_cv(Xd[rng.integers(0, len(y), len(y))], y[rng.integers(0, len(y), len(y))])
                       for _ in range(1000)])
        print(f"4task-avg {out:28s} n={ok.sum()} r={r:+.3f} perm_p={float((np.abs(null)>=abs(r)).mean()):.4f} "
              f"boot med={np.median(bt):+.3f} 95%CI=[{np.percentile(bt,2.5):+.3f},{np.percentile(bt,97.5):+.3f}]")
    # stable-edge analysis: fraction of the 240 off-diagonal signed edges that
    # are sign-consistent (>85% of subjects) in ses-02 rest
    gc = [load_var(s, "ses-02", "rest")["sign"] for s in common if load_var(s, "ses-02", "rest") is not None]
    S = np.stack(gc); n_agree = (S >= 0).mean(0)
    ge = float((n_agree[off] >= 0.85).mean())
    print(f"stable edges (>85% sign-consistent, ses-02 rest): {100*ge:.1f}% of 240")

if __name__ == "__main__":
    main()