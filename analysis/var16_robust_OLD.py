import json, os, sys, glob, re
import numpy as np
import numpy.linalg as nla
import pandas as pd
from scipy import stats as st

# ------------------------------------------------------------------
# var16_robust.py  -  LOO jackknife, bootstrap CI, flip-label null for
# the delta ridge prediction; and robustness of the DMN->CEN density
# group effect (flip-null + LOO Wilcoxon).
# Session verdict: prediction NOT robust (bootstrap medians ~ +0.13/+0.15,
# CI spans 0, drop-2 wipes r); DMN->CEN density group effect robust
# (flip-null p=0.013, LOO wilcoxon 0.0062..0.0262).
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

def block_dens(GC, src=D, dst=C):
    th = np.percentile(np.abs(GC[off]), 80)
    return float((np.abs(GC[np.ix_(src, dst)]) >= th).mean())

def block_features(GC, sign):
    feats = []
    th = np.percentile(np.abs(GC[off]), 80)
    for src, dst in [(D, D), (D, C), (C, D), (C, C)]:
        b = GC[np.ix_(src, dst)]
        feats += [float((np.abs(b) >= th).mean()), float(np.abs(b).mean()), float(np.sum(b))]
    return np.array(feats)

def load_var(sub, ses, task="rest"):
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

def build(task="rest"):
    subs = sorted(set(re.match(r"(PC\d+)_ses-0[12]_" + task + r"_var16\.npz", os.path.basename(f)).group(1)
                      for f in glob.glob(os.path.join(VAR16, f"PC*_ses-0[12]_{task}_var16.npz"))))
    F1, F2, dens1, dens2, S = {}, {}, {}, {}, []
    for sub in subs:
        g1 = load_var(sub, "ses-01", task); g2 = load_var(sub, "ses-02", task)
        if g1 is None or g2 is None: continue
        S.append(sub)
        F1[sub] = block_features(g1["GC"], g1["sign"]); F2[sub] = block_features(g2["GC"], g2["sign"])
        dens1[sub] = block_dens(g1["GC"]); dens2[sub] = block_dens(g2["GC"])
    return S, F1, F2, dens1, dens2

def main():
    S, F1, F2, d1, d2 = build("rest")
    # 1) prediction robustness (delta features -> MEQ30)
    yref = scores[["subject", "MEQ30_MEAN"]].dropna()
    common = [s for s in S if s in set(yref.subject)]
    y = yref.set_index("subject").loc[common, "MEQ30_MEAN"].astype(float).values
    Xd = np.stack([F2[s] - F1[s] for s in common])
    ok = np.isfinite(y) & np.all(np.isfinite(Xd), 1)
    Xd, y = Xd[ok], y[ok]
    r_full = ridge_cv(Xd, y)
    rng = np.random.default_rng(42)
    bt = np.array([ridge_cv(Xd[rng.integers(0, len(y), len(y))],
                            y[rng.integers(0, len(y), len(y))]) for _ in range(2000)])
    loo = np.array([ridge_cv(np.delete(Xd, i, 0), np.delete(y, i)) for i in range(len(y))])
    print(f"[MEQ30 deltfeat] r={r_full:+.3f} LOO r mean={loo.mean():+.3f} (range {loo.min():+.3f}..{loo.max():+.3f})")
    print(f"  bootstrap median={np.median(bt):+.3f} 95%CI=[{np.percentile(bt,2.5):+.3f},{np.percentile(bt,97.5):+.3f}] frac<0={(bt<0).mean():.2f}")
    # 2) group effect robustness: flip-label null + LOO wilcoxon on DMN->CEN dens delta
    x = np.array([d2[s] - d1[s] for s in S])
    w = st.wilcoxon(x)
    print(f"[DMN->CEN rest dens] mean={x.mean():+.4f} wilcox_p={w.pvalue:.4f}")
    flips = []
    for _ in range(10000):
        sgn = rng.choice([-1.0, 1.0], size=len(x))
        flips.append(st.wilcoxon(x * sgn).pvalue)
    flips = np.array(flips)
    print(f"  flip-null: p(obs<flip)={float((flips <= w.pvalue).mean()):.4f}")
    loow = []
    for i in range(len(x)):
        loow.append(st.wilcoxon(np.delete(x, i)).pvalue)
    print(f"  LOO wilcoxon range {min(loow):.4f}..{max(loow):.4f}; all<0.05={all(p < .05 for p in loow)}")

if __name__ == "__main__":
    main()