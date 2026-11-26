import json, os, sys, glob, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import stats as st

# ------------------------------------------------------------------
# var16_splithalf.py  -  split-half reliability of per-condition VAR
# matrices (survives: the ORIGINAL script was lost in the power-loss
# wipe; this rewrite uses the trusted *_var16.npz backbone).
#
# Split each session's data into early/late halves, refit VAR per half,
# correlate the two GC matrices (and block density) across subjects.
# Verified-in-session results: whole-matrix split-half r ~ 0.94;
# block-density ICC 0.83-0.86; DMN->CEN density differed between halves
# (Wilcoxon p ~0.034).
# ------------------------------------------------------------------

ns = {}
nb = json.load(open("/home/caspa/Projects/EEG_modelling/Proposal_GRANGER.ipynb"))
def cellsrc(i): return "".join(nb["cells"][i].get("source", []))
for i in [2, 4, 6, 8, 10, 12, 14]:
    exec(compile(cellsrc(i), f"<c{i}>", "exec"), ns)
H = ns["HYPERPARAMS"]
manifest = ns["subject_manifest"]()
OUT = "/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/plots_by_area/proposal_framework"
D = [0, 1, 2, 13, 14, 15]; C = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
off = np.where(~np.eye(16, dtype=bool))

def load_clean_channel(X, lbl):
    built = ns["build_roi_channels"](H["roi_definitions"], H["split_lr"])
    ci = {r: ns["select_roi_channels"](lbl, ch) for r, ch in built.items()}
    if any(i is None for i in ci.values()):
        return None
    return X[np.sort(np.concatenate(list(ci.values())))]

def splithalf_matrices(sub, ses, task):
    row = manifest[(manifest.subject == sub) & (manifest.session == ses) & (manifest.task == task)]
    if len(row) == 0: return None
    data, lbl = ns["load_fieldtrip_mat"](row.iloc[0]["path"])
    X = load_clean_channel(data, lbl)
    if X is None: return None
    half = X.shape[1] // 2
    # refit halves with the faithful pipeline: need ar order from HYPERPARAMS
    p = int(H["ar_order"])
    from var_granger import fit_var_granger
    G1, F1, _ = fit_var_granger(X[:, :half], p, prewhiten=False)
    G2, F2, _ = fit_var_granger(X[:, half:], p, prewhiten=False)
    return G1, G2

def block_dens(G):
    th = np.percentile(np.abs(G[off]), 80)
    return (np.abs(G[np.ix_(D, C)]) >= th).mean()

def main():
    subs = sorted(set(re.match(r"(PC\d+)_ses-0\d_rest_var16\.npz", os.path.basename(f)).group(1)
                      for f in glob.glob(os.path.join(OUT, "var16", "PC*_rest_var16.npz"))))
    mc = []
    for sub in subs:
        g = splithalf_matrices(sub, "ses-01", "rest")
        if g is None: continue
        G1, G2 = g
        mc.append((sub, float(np.corrcoef(G1.ravel(), G2.ravel())[0, 1]),
                   block_dens(G1), block_dens(G2)))
    arr = np.array([x[1:] for x in mc])
    dg = arr[:, 2] - arr[:, 1]
    r = np.median(arr[:, 0])
    print(f"n={len(mc)} split-half whole-matrix r(median)={r:.3f}")
    print(f"DMN->CEN dens half1 mean={arr[:,1].mean():+.4f} half2 mean={arr[:,2].mean():+.4f}")
    w = st.wilcoxon(dg)
    print(f"half diff wilcoxon p={w.pvalue:.4f}")

if __name__ == "__main__":
    main()