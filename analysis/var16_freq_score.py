import os, glob, re, json, sys, numpy as np
import numpy.linalg as nla
import pandas as pd
from scipy import stats as st
from scipy.stats import mstats

# ------------------------------------------------------------------
# var16_freq_score.py - subjective-score prediction on the FIXED-metric
# band dirs (validated: broadband p=5 exact, beta/gamma bands match
# pre-wipe to ~1e-7). Steps:
#  1. univariate block-density-delta sweep, BH-FDR per outcome across
#     (4 blocks x 5 bands) per (task x outcome)
#  2. multi-feature LOO ridge (40 band-delta features), 10k perm null,
#     power-only null (1k)
#  3. broadband(12) + band(40) combined ridge, compare to step 2
#  4. per-edge (240) Pearson r of edge-delta vs score, BH-FDR per
#     (band x task x outcome), CSV + composite heatmap PNG
#  5. partial-correlation control (broadband DMN->CEN delta + per-band
#     DMN->CEN power delta) for every (band x task x outcome) cell
#  6. ASC11 sub-scales (UNITY/BLISSFUL/INSIGHTFUL/ASSOCIATIVE) on steps 1/2
#
# Outcomes: PRIMARY = declared MEQ30_MEAN (primary), EDI_TWO, ASC11...UNITY
#           EXTRA   = ASC11 sub-scales (step 6)
# Perm budget: 10k headline models (step 2/3 primary), 1k sweep/null.
# ------------------------------------------------------------------

task = sys.argv[1] if len(sys.argv) > 1 else "rest"
FREQ = os.path.join(os.environ.get("VAR16_FREQ_BASE","/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/plots_by_area/proposal_framework/var16_freq"), task)
VAR16 = "/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/plots_by_area/proposal_framework/var16"

DMN = [0, 1, 2, 13, 14, 15]; CEN = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
off = np.where(~np.eye(16, dtype=bool))
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
BLOCKS = {"DMN->DMN": (DMN, DMN), "DMN->CEN": (DMN, CEN),
          "CEN->DMN": (CEN, DMN), "CEN->CEN": (CEN, CEN)}
PRIMARY = ["MEQ30_MEAN", "EDI_TWO", "ASC11_COMPOSITE_BLISSFUL_UNITY"]
EXTRA = ["ASC11_UNITY", "ASC11_BLISSFUL", "ASC11_INSIGHTFUL",
         "ASC11_COMPOSITE_ASSOCIATIVE_BLISFFUL_UNITY_SPIRITUAL"]
line = lambda s: print(s, flush=True)

ns = {}
nb = json.load(open("/home/caspa/Projects/EEG_modelling/Proposal_GRANGER.ipynb"))
def cellsrc(i): return "".join(nb["cells"][i].get("source", []))
for i in [2, 4, 6, 8, 10, 12, 14, 16]:
    exec(compile(cellsrc(i), f"<c{i}>", "exec"), ns)
H = ns["HYPERPARAMS"]; scores = ns["load_scores"]()

# ---------------- data loading ----------------
subs = sorted(set(re.match(r"(PC\d+)_ses-0\d_\w+_\w+\.npz", os.path.basename(f)).group(1)
                  for f in glob.glob(FREQ + "/*.npz")))
def get(sub, se, b):
    fn = os.path.join(FREQ, f"{sub}_{se}_{task}_{b}.npz")
    return np.load(fn)[b] if os.path.exists(fn) else None

def load_var(sub, ses):
    fn = os.path.join(VAR16, f"{sub}_{ses}_{task}_var16.npz")
    if not os.path.exists(fn): return None
    return np.load(fn)["GC"]

# per-subject band feature dicts: band -> (density-blocks, meanabs-blocks, edges-delta)
def band_matrices(sub):
    """Return dict band -> (M1, M2) for the two sessions (None if missing)."""
    out = {}
    for b in BANDS:
        g1 = get(sub, "ses-01", b); g2 = get(sub, "ses-02", b)
        out[b] = (g1, g2)
    return out

def block_density(g, src, dst):
    if g is None: return np.nan
    th = np.percentile(np.abs(g[off]), 80)
    return float((np.abs(g[np.ix_(src, dst)]) >= th).mean())

def block_meanabs(g, src, dst):
    if g is None: return np.nan
    return float(np.abs(g[np.ix_(src, dst)]).mean())

def band_feature_rows():
    """Per subject: band x block density- and meanabs-delta (40 feats), plus raw bands."""
    rows = []
    for sub in subs:
        bs = band_matrices(sub)
        r = dict(subject=sub)
        ok = True
        for b in BANDS:
            g1, g2 = bs[b]
            if g1 is None or g2 is None: ok = False
            for bl in BLOCKS:
                src, dst = BLOCKS[bl]
                r[f"dens|{b}|{bl}"] = block_density(g2, src, dst) - block_density(g1, src, dst)
                r[f"abs|{b}|{bl}"] = block_meanabs(g2, src, dst) - block_meanabs(g1, src, dst)
        r["_ok"] = ok
        rows.append(r)
    return pd.DataFrame(rows)

def broadband_feature_rows():
    """Per subject: the 12 broadband delta features from var16_perm.py."""
    def block_features(GC):
        feats = []
        if GC is None: return np.full(12, np.nan)
        th = np.percentile(np.abs(GC[off]), 80)
        for src_, dst_ in [(DMN, DMN), (DMN, CEN), (CEN, DMN), (CEN, CEN)]:
            b = GC[np.ix_(src_, dst_)]
            feats += [float((np.abs(b) >= th).mean()), float(np.abs(b).mean()), float(np.sum(b))]
        return np.array(feats)
    rows = {}
    for sub in subs:
        g1 = load_var(sub, "ses-01"); g2 = load_var(sub, "ses-02")
        if g1 is None or g2 is None: continue
        rows[sub] = block_features(g2) - block_features(g1)
    return rows

# ---------------- helpers ----------------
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

def perm_p(X, y, r, n_perm, seed=123):
    rng = np.random.default_rng(seed)
    r0 = np.array([ridge_cv(X, rng.permutation(y)) for _ in range(n_perm)])
    return float((np.abs(r0) >= abs(r)).mean())

def align_score(out):
    common = scores[["subject", out]].dropna()
    return common

# ---------------- STEP 1: univariate FDR sweep ----------------
def step1():
    line(f"\n=== STEP 1: univariate block-density-delta vs scores, BH-FDR across (4 blocks x 5 bands) per outcome ({task}) ===")
    D = band_feature_rows()
    for out in PRIMARY + EXTRA:
        cref = align_score(out)
        subj = [s for s in subs if s in set(cref.subject)]
        y = cref.set_index("subject").loc[subj, out].astype(float).values
        cells = []
        for b in BANDS:
            for bl in BLOCKS:
                x = D.set_index("subject").loc[subj, f"dens|{b}|{bl}"].to_numpy(float)
                ok = np.isfinite(y) & np.isfinite(x)
                if ok.sum() < 10:
                    cells.append((b, bl, np.nan, np.nan, ok.sum())); continue
                r = float(np.corrcoef(x[ok], y[ok])[0, 1])
                cells.append((b, bl, r, np.nan, ok.sum()))
        pvs = []
        for b, bl, r, _, n in cells:
            if not np.isfinite(r): pvs.append(np.nan); continue
            x = D.set_index("subject").loc[subj, f"dens|{b}|{bl}"].to_numpy(float)
            cref2 = cref.set_index("subject") if "set_index" in dir(cref) else cref
            ok = np.isfinite(y) & np.isfinite(x)
            rng = np.random.default_rng(123)
            r0 = np.array([np.corrcoef(x[ok], rng.permutation(y[ok]))[0, 1] for _ in range(1000)])
            pvs.append(float((np.abs(r0) >= abs(r)).mean()))
        pvs = np.array(pvs)
        qs = np.full(len(pvs), np.nan)
        fv = np.isfinite(pvs)
        qs[fv] = st.false_discovery_control(pvs[fv])
        print(f"  -- {out} --")
        for (b, bl, r, _, n), p, q in zip(cells, pvs, qs):
            flag = " *" if q < 0.05 else ""
            print(f"    {b:6s} {bl:8s} r={r:+.3f} perm_p={p:.4f} q_bh={q:.4f} n={n}{flag}")
    return D

# ---------------- STEP 2/3/6: ridge ----------------
def block_feat_frame(D, include):
    """Feature matrix per subject for `include` subset of band+block columns."""
    feat_cols = []
    for b in BANDS:
        for bl in BLOCKS:
            if include in ("density", "all"):
                if include == "density":
                    feat_cols.append(f"dens|{b}|{bl}")
                else:
                    feat_cols.append(f"dens|{b}|{bl}"); feat_cols.append(f"abs|{b}|{bl}")
    if include == "abs":
        feat_cols = [f"abs|{b}|{bl}" for b in BANDS for bl in BLOCKS]
    return D[["subject"] + feat_cols].dropna(subset=feat_cols)

def run_ridge(D, out, include, n_perm=10000, label=""):
    cref = align_score(out)
    F = block_feat_frame(D, include)
    subj = [s for s in F.subject if s in set(cref.subject)]
    X = F.set_index("subject").loc[subj, [c for c in F.columns if c.startswith("dens") or c.startswith("abs")]].to_numpy(float)
    y = cref.set_index("subject").loc[subj, out].astype(float).values
    ok = np.isfinite(y) & np.all(np.isfinite(X), 1)
    r = ridge_cv(X[ok], y[ok])
    pp = perm_p(X[ok], y[ok], r, n_perm)
    # power-only null: density model controlled against abs-only (raw power) features (1k)
    rp = pp_p = np.nan
    if include == "density":
        abs_cols = [f"abs|{b}|{bl}" for b in BANDS for bl in BLOCKS]
        Fa = block_feat_frame(D, "abs")
        suba = [s for s in Fa.subject if s in set(cref.subject)]
        Xp = Fa.set_index("subject").loc[suba, abs_cols].to_numpy(float)
        ya = cref.set_index("subject").loc[suba, out].astype(float).values
        oka = np.isfinite(ya) & np.all(np.isfinite(Xp), 1)
        if oka.sum() >= 10:
            rp = ridge_cv(Xp[oka], ya[oka])
            pp_p = perm_p(Xp[oka], ya[oka], rp, 1000)
    print(f"    [{label or include}] {out:32s} n={ok.sum()} ridge_delta r={r:+.3f} perm_p={pp:.4f} | power-only r={rp:+.3f} perm_p={pp_p:.4f}")
    return dict(out=out, include=include, n=int(ok.sum()), r=float(r), perm_p=pp,
                power_r=float(rp) if np.isfinite(rp) else np.nan,
                power_perm_p=pp_p if np.isfinite(pp_p) else np.nan)

def steps236(D, broadband_feats):
    # Step 1 gave D. D has d|b|bl dist + abs already.
    line("\n=== STEPS 2/6: multi-feature LOO ridge, delta (10k perm primary / 1k extra) ===")
    for include in ("density", "all"):
        line(f"  -- include={include} --")
        for out in PRIMARY:
            run_ridge(D, out, include, n_perm=10000)
        for out in EXTRA:
            run_ridge(D, out, include, n_perm=1000)
    line("\n=== STEP 3: broadband(12) + band(40) combined ridge ===")
    # build combined feature matrix
    broad = {s: v for s, v in broadband_feats.items()}
    F = block_feat_frame(D, "all")
    feat_names = [c for c in F.columns if c.startswith("dens") or c.startswith("abs")]
    rows3 = []
    for out in PRIMARY + EXTRA:
        cref = align_score(out)
        subj = [s for s in F.subject if s in set(cref.subject) and s in broad]
        Xb = np.stack([broad[s] for s in subj])
        Xf = F.set_index("subject").loc[subj, feat_names].to_numpy(float)
        X = np.concatenate([Xb, Xf], 1)
        y = cref.set_index("subject").loc[subj, out].astype(float).values
        ok = np.isfinite(y) & np.all(np.isfinite(X), 1)
        r = ridge_cv(X[ok], y[ok])
        nperm = 10000 if out in PRIMARY else 1000
        pp = perm_p(X[ok], y[ok], r, nperm)
        # broadband-only (12) same subjects for fair comparison
        rb = ridge_cv(Xb[ok], y[ok])
        print(f"    {out:32s} n={ok.sum()} r(broad+band)={r:+.3f} perm_p={pp:.4f} | r(broad-only)={rb:+.3f}")
    return rows3

# ---------------- STEP 4: per-edge ----------------
_off_idx_r, _off_idx_c = np.where(~np.eye(16, dtype=bool))
def _vcov_pair(xs):
    return np.corrcoef(xs)[0, 1]

def _edge_r_p(vals, y):
    rv = np.array([_vcov_pair(np.column_stack([vals[:, k], y]).T) for k in range(240)])
    pv = np.array([st.pearsonr(vals[:, k], y).pvalue for k in range(240)])
    return rv, pv

def step4(D):
    line("\n=== STEP 4: per-edge (240) edge-delta vs score, BH-FDR per (band x task x outcome) ===")
    ed = []
    for b in BANDS:
        for sub in subs:
            g1, g2 = band_matrices(sub)[b]
            if g1 is None or g2 is None: continue
            ed.append(dict(subject=sub, band=b, dmat=(g2 - g1)))
    outrows = []
    for out in PRIMARY + EXTRA:
        cref = align_score(out)
        for b in BANDS:
            rows = [r for r in ed if r["band"] == b and r["subject"] in set(cref.subject)]
            subj = [r["subject"] for r in rows]
            y = cref.set_index("subject").loc[subj, out].astype(float).values
            flat = np.where(~np.eye(16, dtype=bool).flatten())[0]
            vals = np.array([r["dmat"].flatten()[flat] for r in rows])
            rval, pv = _edge_r_p(vals, y)
            q = st.false_discovery_control(pv)
            nsig = 0
            for k in range(240):
                i, j = _off_idx_r[k], _off_idx_c[k]
                if q[k] < 0.05:
                    print(f"    FDR-sig {b:6s} {out:32s} edge ch{i}->ch{j} r={rval[k]:+.3f} p={pv[k]:.4f} q={q[k]:.4f}")
                    nsig += 1
                outrows.append(dict(band=b, outcome=out, i=int(i), j=int(j), r=float(rval[k]),
                                    p=float(pv[k]), q=float(q[k]), sig=bool(q[k] < 0.05)))
            print(f"    {b:6s} {out:32s} FDR-sig edges at q<0.05: {nsig}")
    E = pd.DataFrame(outrows)
    cdir = os.environ.get("VAR16_OUT_CSV",
        "/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/plots_by_area/proposal_framework")
    os.makedirs(cdir, exist_ok=True)
    cp = os.path.join(cdir, f"var16_freq_edge_delta_correlations_{task}.csv")
    E.to_csv(cp, index=False)
    line(f"  wrote {cp} ({len(E)} rows)")
    # heatmap of signed -log10(q)*sign(r) per (band x outcome) for edges that have any signal
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sig = E[E.sig]
        if len(sig):
            fig, axes = plt.subplots(len(BANDS), len(PRIMARY), figsize=(14, 16))
            for ii, b in enumerate(BANDS):
                for jj, out in enumerate(PRIMARY):
                    ax = axes[ii][jj] if len(BANDS) > 1 else axes[jj]
                    M = np.full((16, 16), np.nan)
                    for _, row in E[(E.band == b) & (E.outcome == out)].iterrows():
                        M[row.i, row.j] = np.sign(row.r) * -np.log10(max(row.p, 1e-12))
                    im = ax.imshow(M, cmap="RdBu_r", vmin=-3, vmax=3, origin="upper")
                    ax.set_title(f"{b} / {out.split('_')[0]}", fontsize=8)
                    ax.set_xticks([]); ax.set_yticks([])
            fig.colorbar(im, ax=axes, shrink=0.6, label="sign(r)*-log10(p)")
            fig.suptitle(f"{task}: per-edge delta vs scores (signed -log10 p)", fontsize=12)
            hp = os.path.join(cdir, f"var16_freq_edge_delta_correlations_{task}.png")
            fig.tight_layout()
            fig.savefig(hp, dpi=150, bbox_inches="tight")
            plt.close(fig)
            line(f"  wrote {hp}")
    except Exception as e:
        line(f"  [heatmap skipped: {e}]")
    return E

# ---------------- STEP 5: partial correlation ----------------
def step5(D):
    line("\n=== STEP 5: partial r of block-dens-delta | {broadband DMN->CEN dens delta, band power delta} ===")
    broad = broadband_feature_rows()
    # broad features order per subject: [DMN->DMN dens,abs,sum, DMN->CEN dens,abs,sum, ...]
    # index 3 = broadband DMN->CEN density delta; index 4 = its abs-mean delta
    rows = []
    for out in PRIMARY + EXTRA:
        cref = align_score(out)
        for b in BANDS:
            for bl in BLOCKS:
                subj = [s for s in subs if s in set(cref.subject) and s in broad]
                x = D.set_index("subject").loc[subj, f"dens|{b}|{bl}"].to_numpy(float)
                y = cref.set_index("subject").loc[subj, out].astype(float).values
                xbb = np.array([broad[s][3] for s in subj])
                pw = np.array([np.nan] * len(subj))
                for k, s in enumerate(subj):
                    gg1, gg2 = band_matrices(s)[b]
                    pw[k] = (np.abs(gg2[np.ix_(DMN, CEN)]).mean() - np.abs(gg1[np.ix_(DMN, CEN)]).mean()) \
                            if (gg1 is not None and gg2 is not None) else np.nan
                ok = np.isfinite(y) & np.isfinite(x) & np.isfinite(xbb) & np.isfinite(pw)
                if ok.sum() < 10: continue
                C = np.stack([xbb[ok], pw[ok], np.ones(ok.sum())], 1)
                rx = x[ok] - C @ nla.lstsq(C, x[ok], rcond=None)[0]
                ry = y[ok] - C @ nla.lstsq(C, y[ok], rcond=None)[0]
                pr = float(np.corrcoef(rx, ry)[0, 1])
                dfr = ok.sum() - 3
                with np.errstate(divide="ignore"):
                    t = pr * np.sqrt(dfr / max(1 - pr ** 2, 1e-12))
                pp = float(2 * st.t.sf(abs(t), dfr))
                rows.append(dict(band=b, block=bl, outcome=out, n=ok.sum(),
                                 r0=float(np.corrcoef(x[ok], y[ok])[0, 1]),
                                 pr=pr, p=pp))
    PF = pd.DataFrame(rows)
    sig = PF[(PF.p < 0.05) & np.isfinite(PF.p)]
    if len(sig):
        print(f"  -- partial r significant at p<0.05 ({task}) --")
        for _, r in sig.sort_values("p").iterrows():
            print(f"    {r.band:6s} {r.block:8s} {r.outcome:32s} r0={r.r0:+.3f} pr={r.pr:+.3f} p={r.p:.4f} n={r.n:.0f}")
    else:
        print(f"  -- no partial-correlation cell survives p<0.05 ({task}) --")
    return PF

# ---------------- main ----------------
if __name__ == "__main__":
    D = step1()
    broad = broadband_feature_rows()
    steps236(D, broad)
    step4(D)
    step5(D)
    line("\ndone")