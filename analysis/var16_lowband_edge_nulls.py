"""C2 (channel-relabel) and C3 (edge-shuffle) nulls for the re-derived
low-band EDGES, mirroring the cell version in var16_robust.stage3b.

For each edge (task, band, target, source):
  C2  permute the 16 channel labels consistently in both sessions and
      recompute the same edge index -> destroys the spatial alignment
  C3  shuffle the 240 off-diagonal values within each subject's delta
      matrix and take the same edge position -> destroys the
      edge-to-edge structure while preserving its marginal distribution
"""
import os, sys, json, numpy as np
sys.path.insert(0, "/home/caspa/Projects/EEG_modelling/analysis")
import var16_robust as R16
from scipy import stats as st

FW = ("/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/"
      "plots_by_area/proposal_framework")
EXTRA = os.path.join(FW, "lowband_extra", "extra_edges.json")
CHL = ["Fp1", "F3", "F7", "Pz", "P3", "P7", "P4", "P8", "F4", "F8",
       "Fp2", "AFz", "F1", "POz", "CPz", "F2"]
N_PERM = 2000
rng = np.random.default_rng(99)

with open(EXTRA) as fh:
    edges = [tuple(x) for x in json.load(fh)]

print(f"C2/C3 nulls for {len(edges)} re-derived low-band edges")
for task, band, tgt, src, out in edges:
    # collect per-subject (g1, g2) and the score
    G1, G2, Y, KEEP = [], [], [], []
    for s in R16.subs_for(task):
        g1 = R16.band_gc(s, "ses-01", task, band)
        g2 = R16.band_gc(s, "ses-02", task, band)
        if g1 is None or g2 is None: continue
        cr = R16.scores[["subject", out]].dropna()
        if s not in set(cr.subject): continue
        G1.append(g1); G2.append(g2); KEEP.append(s)
        Y.append(float(cr.set_index("subject").loc[s, out]))
    if len(KEEP) < 20: continue
    G1, G2, Y = np.stack(G1), np.stack(G2), np.array(Y)
    D = G2 - G1

    def r_of(d):
        v = d[:, tgt, src]
        if np.std(v) == 0: return np.nan
        return float(np.corrcoef(v, Y)[0, 1])

    r_obs = r_of(D)
    # C2: channel relabel
    c2 = []
    for _ in range(N_PERM):
        perm = rng.permutation(16)
        c2.append(r_of(D[:, perm, :][:, :, perm]))
    c2 = np.array(c2)
    p2 = float((np.abs(c2) >= abs(r_obs)).mean())
    # C3: edge shuffle within subject
    off = np.where(~np.eye(16, dtype=bool))
    c3 = []
    for _ in range(N_PERM):
        Dsh = np.zeros_like(D)
        for k in range(len(D)):
            flat = D[k].flatten().copy()
            vals = flat[~np.eye(16, dtype=bool).flatten()].copy()
            rng.shuffle(vals)
            m2 = np.zeros((16, 16), dtype=D.dtype)
            m2[~np.eye(16, dtype=bool)] = vals
            Dsh[k] = m2
        c3.append(r_of(Dsh))
    c3 = np.array(c3)
    p3 = float((np.abs(c3) >= abs(r_obs)).mean())
    print(f"  {task:11s} {band:5s} {CHL[src]:>4s}->{CHL[tgt]:<4s} {out:44s} n={len(KEEP)} "
          f"r={r_obs:+.3f}  C2 relabel p={p2:.4f}  C3 edge-shuffle p={p3:.4f}")
