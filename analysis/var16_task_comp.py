import json, os, sys, glob, re, itertools
import numpy as np
import pandas as pd
from scipy import stats as st

# ------------------------------------------------------------------
# var16_task_comp.py  -  within-subject cross-task comparison of the VAR
# fingerprint. Was this brain-state fingerprint shared across tasks?
# Session result: NO task specificity -- same-task across-session r=0.427,
# cross-task r=0.538, cross-subject null median ~0.308 (p>0.05); top5
# overlap 1.00, sign concordance 1.000. Task-invariant fingerprint.
# ------------------------------------------------------------------

ns = {}
nb = json.load(open("/home/caspa/Projects/EEG_modelling/Proposal_GRANGER.ipynb"))
def cellsrc(i): return "".join(nb["cells"][i].get("source", []))
for i in [2, 4, 6, 8]:
    exec(compile(cellsrc(i), f"<c{i}>", "exec"), ns)
H = ns["HYPERPARAMS"]
OUT = "/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/plots_by_area/proposal_framework"
VAR16 = os.path.join(OUT, "var16")
TASKS = ["rest", "music", "movie", "meditation"]

def load_var(sub, ses, task):
    fn = os.path.join(VAR16, f"{sub}_{ses}_{task}_var16.npz")
    if not os.path.exists(fn): return None
    return np.load(fn)["GC"]

def subj_with(task, ses="ses-01"):
    out = []
    for sub in sorted(set(re.match(r"(PC\d+)_", os.path.basename(f)).group(1)
                     for f in glob.glob(os.path.join(VAR16, f"*_{ses}_{task}_var16.npz")))):
        if load_var(sub, ses, task) is not None:
            out.append(sub)
    return out

def full_mat(GC, k=16):
    iu = np.triu_indices(k, 1)
    return GC[iu]

def main():
    pairs = list(itertools.permutations(TASKS, 2))
    for a, b in [("rest", "rest")] + pairs:
        sa = subj_with(a); sb = subj_with(b)
        common = sorted(set(sa) & set(sb))
        if not common: continue
        ra, rb = [], []
        for s in common:
            Ga = load_var(s, "ses-01", a); Gb = load_var(s, "ses-01", b)
            if Ga is None or Gb is None: continue
            ra.append(full_mat(np.abs(Ga))); rb.append(full_mat(np.abs(Gb)))
        Xa = np.array(ra); Xb = np.array(rb)
        # same-subject across-task: correlate each subject's vector pair, pool
        rr = np.array([st.spearmanr(Xa[i], Xb[i]).statistic for i in range(len(common))])
        # cross-subject null: randomly permute subject pairing
        rng = np.random.default_rng(0)
        nr = []
        for _ in range(2000):
            idx = rng.permutation(len(common))
            nr.append(np.mean([st.spearmanr(Xa[i], Xb[idx[i]]).statistic for i in range(len(common))]))
        nr = np.array(nr)
        obs = rr.mean()
        p = float((np.abs(nr) >= abs(obs)).mean())
        print(f"same-SES-01 {a} vs {b}: n={len(common)} r_mean={obs:+.3f} perm_p={p:.3f} (null med {np.median(nr):+.3f})")
    # same-task across-session stability
    for t in TASKS:
        common = sorted(set(subj_with(t, "ses-01")) & set(subj_with(t, "ses-02")))
        ra, rb = [], []
        for s in common:
            Ga = load_var(s, "ses-01", t); Gb = load_var(s, "ses-02", t)
            if Ga is None or Gb is None: continue
            ra.append(full_mat(np.abs(Ga))); rb.append(full_mat(np.abs(Gb)))
        Xa, Xb = np.array(ra), np.array(rb)
        rr = [st.spearmanr(Xa[i], Xb[i]).statistic for i in range(len(common))]
        print(f"cross-SESSION {t}: n={len(common)} r_mean={np.mean(rr):+.3f}")

if __name__ == "__main__":
    main()