import json, os, sys, glob, re
import numpy as np
import numpy.linalg as nla
import pandas as pd
from scipy import stats as st

# ------------------------------------------------------------------
# var16_perm.py  -  permutation nulls for delta (ses02-ses01) and ses02
# ridge prediction of subjective scores.
# Session result (pre-wipe): delta MEQ30 ridge r=-0.434 p_perm=0.020;
# delta EDI r=-0.438 p_perm=0.020; delta ASC11 p=0.90; ses02 all n.s.
# Rewritten from session notes against the trusted *_var16.npz backbone.
# ------------------------------------------------------------------

ns = {}
nb = json.load(open("/home/caspa/Projects/EEG_modelling/Proposal_GRANGER.ipynb"))
def cellsrc(i): return "".join(nb["cells"][i].get("source", []))
for i in [2, 4, 6, 8, 10, 12, 14, 16]:
    exec(compile(cellsrc(i), f"<c{i}>", "exec"), ns)
H = ns["HYPERPARAMS"]
manifest = ns["subject_manifest"]()
scores = ns["load_scores"]()
OUT = "/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/plots_by_area/proposal_framework"
VAR16 = os.path.join(OUT, "var16")
D = [0, 1, 2, 13, 14, 15]; C = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
off = np.where(~np.eye(16, dtype=bool))

def block_features(GC, sign, pv):
    """16 off-diag features used for ridge prediction: block density + sums."""
    feats = []
    th = np.percentile(np.abs(GC[off]), 80)
    for src, dst in [(D, D), (D, C), (C, D), (C, C)]:
        b = GC[np.ix_(src, dst)]
        feats.append(float((np.abs(b) >= th).mean()))
        feats.append(float(np.abs(b).mean()))
        feats.append(float(np.sum(b)))
    return np.array(feats)

def load_var(sub, ses, task="rest"):
    fn = os.path.join(VAR16, f"{sub}_{ses}_{task}_var16.npz")
    if not os.path.exists(fn): return None
    z = np.load(fn)
    return z["GC"], z["sign"], z["pv"]

def ridge_cv(X, y, alpha=0.1):
    n = len(y)
    preds = np.full(n, np.nan)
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

def build_subject_features(task="rest"):
    subs = sorted(set(re.match(r"(PC\d+)_ses-0[12]_" + task + r"_var16\.npz", os.path.basename(f)).group(1)
                      for f in glob.glob(os.path.join(VAR16, f"PC*_ses-0[12]_{task}_var16.npz"))))
    feat1, feat2 = {}, {}
    for sub in subs:
        g1 = load_var(sub, "ses-01", task)
        g2 = load_var(sub, "ses-02", task)
        if g1 is None or g2 is None: continue
        f1 = block_features(*g1); f2 = block_features(*g2)
        feat1[sub] = f1; feat2[sub] = f2
    return subs, feat1, feat2

def run(task="rest", n_perm=10000, seed=0):
    subs, f1, f2 = build_subject_features(task)
    for out in ["MEQ30_MEAN", "EDI_TWO", "ASC11_COMPOSITE_BLISSFUL_UNITY"]:
        yref = scores[["subject", out]].dropna()
        common = list(set(f1) & set(f2) & set(yref.subject)); common.sort()
        y = yref.set_index("subject").loc[common, out].astype(float).values
        Xd = np.stack([f2[s] - f1[s] for s in common])
        Xs = np.stack([f2[s] for s in common])
        ok = np.isfinite(y) & np.all(np.isfinite(Xd), 1) & np.all(np.isfinite(Xs), 1)
        r_delta = ridge_cv(Xd[ok], y[ok]); r_ses = ridge_cv(Xs[ok], y[ok])
        rng = np.random.default_rng(seed)
        pv_d = pv_s = np.nan
        if np.isfinite(r_delta):
            r0 = np.array([ridge_cv(Xd[ok], rng.permutation(y[ok])) for _ in range(n_perm)])
            pv_d = float((np.abs(r0) >= abs(r_delta)).mean())
        if np.isfinite(r_ses):
            r0 = np.array([ridge_cv(Xs[ok], rng.permutation(y[ok])) for _ in range(n_perm)])
            pv_s = float((np.abs(r0) >= abs(r_ses)).mean())
        print(f"[{task}] {out:32s} n={ok.sum()} delta r={r_delta:+.3f} perm_p={pv_d:.4f} | ses02 r={r_ses:+.3f} perm_p={pv_s:.4f}")

if __name__ == "__main__":
    tasks = sys.argv[1:] or ["rest"]
    for t in tasks:
        run(t)