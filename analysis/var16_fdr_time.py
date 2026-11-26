import json, os, sys, glob, re
import numpy as np
import pandas as pd
from scipy import stats as st

# ------------------------------------------------------------------
# var16_fdr_time.py  -  (1) multiple-comparison-corrected block tests:
# BH-FDR over the 4 block density deltas per task; (2) 6-window
# time-resolved rest DMN->CEN density to check temporal stability.
# Session results: rest DMN->CEN p=0.0161 -> q_bh(4 blocks)=0.0645;
# 6-window rest DMN->CEN per-window p in 0.023..0.005 (time-stable),
# per-subject-averaged p ~0.0106.
#   NOTE: the 6-window arm refits VAR on raw windowed data with the
#   reconstructed fit_var_granger (metric parity unverified against the
#   pre-wipe implementation) -- interpret paging accordingly.
# ------------------------------------------------------------------

ns = {}
nb = json.load(open("/home/caspa/Projects/EEG_modelling/Proposal_GRANGER.ipynb"))
def cellsrc(i): return "".join(nb["cells"][i].get("source", []))
for i in [2, 4, 6, 8, 10, 12]:
    exec(compile(cellsrc(i), f"<c{i}>", "exec"), ns)
H = ns["HYPERPARAMS"]
manifest = ns["subject_manifest"]()
OUT = "/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/plots_by_area/proposal_framework"
VAR16 = os.path.join(OUT, "var16")
D = [0, 1, 2, 13, 14, 15]; C = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
off = np.where(~np.eye(16, dtype=bool))
BLOCKS = [(D, D), (D, C), (C, D), (C, C)]
TASKS = ["rest", "music", "movie", "meditation"]

def bh(pv):
    m = len(pv); s = np.argsort(pv); ps = pv[s]
    qraw = ps * (m / np.arange(1, m + 1))
    qraw = np.minimum(qraw, 1.0)
    qmono = np.minimum.accumulate(qraw[::-1])[::-1]
    out = np.empty(m); out[s] = qmono
    return out

def block_dens(GC, src, dst):
    th = np.percentile(np.abs(GC[off]), 80)
    return float((np.abs(GC[np.ix_(src, dst)]) >= th).mean())

def load_var(sub, ses, task):
    fn = os.path.join(VAR16, f"{sub}_{ses}_{task}_var16.npz")
    if not os.path.exists(fn): return None
    return np.load(fn)["GC"]

def block_fdr(task):
    delta = {b: [] for b in range(4)}
    for f in glob.glob(os.path.join(VAR16, f"PC*_ses-01_{task}_var16.npz")):
        sub = re.match(r"(PC\d+)_", os.path.basename(f)).group(1)
        g1 = load_var(sub, "ses-01", task); g2 = load_var(sub, "ses-02", task)
        if g1 is None or g2 is None: continue
        for b, (src, dst) in enumerate(BLOCKS):
            delta[b].append(block_dens(g2, src, dst) - block_dens(g1, src, dst))
    ps = []
    print(f"[{task}] block density deltas (n={len(next(iter(delta.values())))}):")
    for b, (src, dst) in enumerate(BLOCKS):
        x = np.array(delta[b])
        w = st.wilcoxon(x)
        p = w.pvalue
        ps.append(p)
        print(f"  block{b} ({'DM' if src is D else 'CE'}->{'DM' if dst is D else 'CE'}): "
              f"mean={x.mean():+.4f} p={p:.4f}")
    qs = bh(np.array(ps))
    for b, (q, p) in enumerate(zip(qs, ps)):
        print(f"  q_bh={q:.4f}  (p={p:.4f})")
    return qs

def clean_channels(row):
    data, lbl = ns["load_fieldtrip_mat"](row["path"])
    built = ns["build_roi_channels"](H["roi_definitions"], H["split_lr"])
    ci = {r: ns["select_roi_channels"](lbl, ch) for r, ch in built.items()}
    if any(i is None for i in ci.values()): return None
    return data[np.sort(np.concatenate(list(ci.values())))]

def time_windows(task="rest", nwin=6):
    """Per-subject rest DMN->CEN density per time-window (ses02-ses01)."""
    from var_granger import fit_var_granger
    p = int(H["ar_order"])
    subs = sorted(set(re.match(r"(PC\d+)_", os.path.basename(f)).group(1)
                  for f in glob.glob(os.path.join(VAR16, f"PC*_ses-01_{task}_var16.npz"))))
    wins = []
    for sub in subs:
        d = []
        for ses in ["ses-01", "ses-02"]:
            row = manifest[(manifest.subject == sub) & (manifest.session == ses) & (manifest.task == task)]
            if len(row) == 0: d = None; break
            X = clean_channels(row.iloc[0])
            if X is None: d = None; break
            T = X.shape[1] // nwin
            per = []
            for w in range(nwin):
                GC, _, _ = fit_var_granger(X[:, w * T:(w + 1) * T], p, prewhiten=False)
                per.append(block_dens(GC, D, C))
            d.append(np.array(per))
        if d is None or len(d) != 2: continue
        wins.append(d[1] - d[0])
    W = np.array(wins)
    print(f"[{task}] {nwin}-window rest DMN->CEN density delta (n={len(W)}):")
    for w in range(nwin):
        x = W[:, w]
        print(f"  window {w}: mean={x.mean():+.4f} wilcox_p={st.wilcoxon(x).pvalue:.4f}")
    per_subj = W.mean(1)
    print(f"  per-subject-averaged: mean={per_subj.mean():+.4f} wilcox_p={st.wilcoxon(per_subj).pvalue:.4f}")

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "fdr"
    if which == "fdr":
        for t in TASKS:
            block_fdr(t)
    elif which == "time":
        time_windows()
    else:
        block_fdr(which)