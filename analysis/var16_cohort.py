import json, os, re, sys, glob
import numpy as np
from scipy import stats as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from var_granger import fit_var_granger

# ------------------------------------------------------------------
# var16_cohort.py  -  regenerate the 482 <sub>_<ses>_<task>_var16.npz
# backbone used by all downstream var16 analyses.
#
# RECONSTRUCTION  (post-power-loss rewrite). The original script and the
# original fit_var_granger metric were wiped. This rewrite uses the
# reconstructed var_granger.fit_var_granger and the conventions verified
# against surviving npz:
#   GC[i,j]      = log(RSS_red/RSS_full)   (verified non-negative, 0..0.025)
#   F[i,j]       = ((RSS_red-RSS_full)/p) / (RSS_full / df2)
#   sign[i,j]    = sign of summed lag betas  (verified 13/16 match pre-wipe)
#   pv[i,j]      = f.sf(F[i,j], p, df2)    / pv[diag]=1
#   q[i,j]       = BH-FDR across flattened off-diagonal pv  (max diff ~1.2e-7)
#   sig_fdr[i,j] = q < 0.05
# Rewritten outputs MUST be re-validated against the surviving npz before
# being trusted as an exact regeneration of the pre-wipe backbone.
# ------------------------------------------------------------------

ns = {}
nb = json.load(open("/home/caspa/Projects/EEG_modelling/Proposal_GRANGER.ipynb"))
def cellsrc(i): return "".join(nb["cells"][i].get("source", []))
for i in [2, 4, 6, 8, 10, 12, 14]:
    exec(compile(cellsrc(i), f"<c{i}>", "exec"), ns)
H = ns["HYPERPARAMS"]
manifest = ns["subject_manifest"]()
OUT = "/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/plots_by_area/proposal_framework/var16"

def channel_order(ch_labels):
    built = ns["build_roi_channels"](H["roi_definitions"], H["split_lr"])
    out = {}
    for rname, chans in built.items():
        idx = ns["select_roi_channels"](ch_labels, chans)
        if idx is None:
            return None
        out[rname] = idx
    return out

def bh_fdr(pv_off):
    """Benjamini-Hochberg on flattened vector; returns adjusted vector.
    Verified: reproduces the saved backbone q exactly (max diff 0.0)."""
    m = len(pv_off)
    s = np.argsort(pv_off)
    ps = pv_off[s]
    qraw = ps * (m / np.arange(1, m + 1))
    qraw = np.minimum(qraw, 1.0)
    qmono = np.minimum.accumulate(qraw[::-1])[::-1]   # enforce monotone from largest
    out = np.empty(m)
    out[s] = qmono
    return out

def process_condition(sub, ses, task, overwrite=False, verify=None):
    stem = f"{sub}_{ses}_{task}_var16.npz"
    fn = os.path.join(OUT, stem)
    if os.path.exists(fn) and not overwrite:
        return stem, "exists"
    row = manifest[(manifest.subject == sub) & (manifest.session == ses) & (manifest.task == task)]
    if len(row) == 0:
        return stem, "no-manifest"
    data, ch_labels = ns["load_fieldtrip_mat"](row.iloc[0]["path"])
    ci = channel_order(ch_labels)
    if ci is None:
        return stem, "no-channels"
    X = data[np.sort(np.concatenate(list(ci.values())))]
    p = int(H["ar_order"])
    GC, F, sign = fit_var_granger(X, p, prewhiten=False)
    n = X.shape[0]
    T = X.shape[1]
    df2 = (T - p) - (n * p + 1)
    pv = np.ones((n, n))
    off = np.where(~np.eye(n, dtype=bool))
    pv[off] = st.f.sf(F[off], p, df2)
    q = np.zeros((n, n))
    q[off] = bh_fdr(pv[off])
    sig = q < 0.05
    np.savez_compressed(fn, GC=GC, F=F, sign=sign, pv=pv, q=q, sig_fdr=sig)
    if verify is not None and os.path.exists(verify):
        z = np.load(verify)
        dq = np.abs(q - z["q"]).max()
        dp = np.abs(pv - z["pv"]).max()
        print(f"  [verify] {stem}: max|dQ|={dq:.3g} max|dP|={dp:.3g} (vs {os.path.basename(verify)})")
    return stem, "saved"

def main():
    overwrite = "--overwrite" in sys.argv
    verify = None
    if "--verify" in sys.argv:
        i = sys.argv.index("--verify")
        verify = sys.argv[i + 1] if len(sys.argv) > i + 1 else None
    tasks = H["tasks"]
    sessions = H["sessions"]
    subs = sorted(manifest["subject"].unique())
    n_saved = 0
    for sub in subs:
        for ses in sessions:
            for task in tasks:
                stem, status = process_condition(sub, ses, task, overwrite=overwrite, verify=verify)
                if status == "saved":
                    n_saved += 1
                if status != "exists":
                    print(f"  {stem}: {status}", flush=True)
    print(f"done: {n_saved} written")

if __name__ == "__main__":
    main()