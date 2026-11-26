import json, os, sys, glob, re, argparse, time
import numpy as np
import numpy.linalg as nla
import pandas as pd
from scipy import stats as st
from scipy import signal as sg

# ------------------------------------------------------------------
# var16_robust.py  -  robustness battery for the var16 subjective-score
# findings (var16_freq_score.py), on the FIXED keep[j::n] metric.
#
# Layers (user-approved; D1 cMLP cross-pipeline SKIPPED by decision):
#  Stage 0  (A3)  DIRECTION GATE: within-ses-01 half-split "placebo delta"
#                 (no drug) must NOT predict ses-02 scores. If it does with
#                 |r|>0.2, perm_p<0.05 on a primary outcome -> HARD STOP
#                 (unless --force).
#  Stage 1  (A1+A2) paired bootstrap CIs (2000) + subject-parity split-half
#                 for the headline findings (ridge / single-cell / edge /
#                 partial-r), with sign-agreement.
#  Stage 2  (B1+B2) trait-confound control: broadband ridge (+5 trait
#                 covariates) and extended partial-r grid with traits.
#  Stage 3  (C1+C2+C3) nulls: phase-randomized surrogate (100/subject),
#                 channel-relabel block null, within-matrix edge-shuffle null.
#  Stage 4  (D2+D3) cross-task stacking ridge (48 feat) + leave-one-task-out,
#                 and cross-outcome LOO-prediction correlations.
#  Stage 5  (E2)  Fisher-z CIs + retrospective power (detectable r @80%).
#
# Trait panel (ses-01): AIMS_AIMS, NEO-FFI-3 OPENNESS_RAW, FFMQ_OBSERVE,
# ASQ composite (mean of 5 facets), DASS_DEPRESSION.
#
# Usage:  python var16_robust.py [stage0 stage1 ...] [--force] [--outdir DIR]
# Default: all stages. Per-task stages run over all 4 tasks.
# ------------------------------------------------------------------

DATA_ROOT = "/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data"
OUT = os.path.join(DATA_ROOT, "plots_by_area/proposal_framework")
VAR16 = os.path.join(OUT, "var16")
FREQ = os.path.join(OUT, "var16_freq")
# Optional: recomputed low-band matrices (nested estimator) live in a separate
# directory; beta/gamma are always taken from the trusted dir.
FREQ_LOW = os.environ.get("VAR16_FREQ_LOW", os.path.join(OUT, "var16_freq_nested"))
LOW_BANDS = {"delta", "theta", "alpha"}
SCORES_DIR = os.path.join(DATA_ROOT, "derivatives/phenotype/scored/ses-02")
TRAIT_DIR = os.path.join(DATA_ROOT, "derivatives/phenotype/scored/ses-01")
TASKS = ["rest", "music", "movie", "meditation"]
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
DMN = [0, 1, 2, 13, 14, 15]
CEN = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
off = np.where(~np.eye(16, dtype=bool))
CH_LABEL = {0: "FP1", 1: "F3", 2: "F7", 3: "PZ", 4: "P3", 5: "P7", 6: "P4", 7: "P8",
            8: "F4", 9: "F8", 10: "FP2", 11: "AFZ", 12: "F1", 13: "POZ", 14: "CPZ", 15: "F2"}
BLOCKS = {"DMN->DMN": (DMN, DMN), "DMN->CEN": (DMN, CEN),
          "CEN->DMN": (CEN, DMN), "CEN->CEN": (CEN, CEN)}
PRIMARY = ["MEQ30_MEAN", "EDI_TWO", "ASC11_COMPOSITE_BLISSFUL_UNITY"]
EXTRA = ["ASC11_UNITY", "ASC11_BLISSFUL", "ASC11_INSIGHTFUL",
         "ASC11_COMPOSITE_ASSOCIATIVE_BLISFFUL_UNITY_SPIRITUAL"]
ALPHA = 0.1
RNG = np.random.default_rng(12345)
line = lambda s: print(s, flush=True)

# ---- notebook helpers (data IO, ROI channel mapping, manifest) ----
ns = {}
nb = json.load(open("/home/caspa/Projects/EEG_modelling/Proposal_GRANGER.ipynb"))
def cellsrc(i): return "".join(nb["cells"][i].get("source", []))
for i in [2, 4, 6, 8]:
    exec(compile(cellsrc(i), f"<c{i}>", "exec"), ns)
H = ns["HYPERPARAMS"]
manifest = ns["subject_manifest"]()
scores = ns["load_scores"]()

sys.path.insert(0, "/home/caspa/Projects/EEG_modelling/analysis")
from var_granger import fit_var_granger


# ---------------- data loading ----------------
def subs_for(task):
    return sorted(set(re.match(r"(PC\d+)_ses-0\d_" + task + r"_\w+\.npz", os.path.basename(f)).group(1)
                     for f in glob.glob(os.path.join(FREQ, task, "*.npz"))))

def load_var(sub, ses, task):
    fn = os.path.join(VAR16, f"{sub}_{ses}_{task}_var16.npz")
    if not os.path.exists(fn): return None
    return np.load(fn)["GC"]

def band_gc(sub, ses, task, b):
    """Band GC matrix. Low bands may come from the recomputed (nested) dir."""
    if b in LOW_BANDS:
        fn = os.path.join(FREQ_LOW, task, f"{sub}_{ses}_{task}_{b}.npz")
        if os.path.exists(fn):
            return np.load(fn)[b]
    fn = os.path.join(FREQ, task, f"{sub}_{ses}_{task}_{b}.npz")
    if not os.path.exists(fn): return None
    return np.load(fn)[b]

def rowdata(sub, ses, task):
    row = manifest[(manifest.subject == sub) & (manifest.session == ses) & (manifest.task == task)]
    if len(row) == 0: return None
    res = ns["load_fieldtrip_mat"](row.iloc[0]["path"])
    return res  # (data[C,T], labels)

def roi_matrix(data, lbl):
    built = ns["build_roi_channels"](H["roi_definitions"], H["split_lr"])
    ci = {r: ns["select_roi_channels"](lbl, ch) for r, ch in built.items()}
    if any(i is None for i in ci.values()): return None
    return data[np.sort(np.concatenate(list(ci.values())))]

def band_GC_from_raw(X, band):
    """GC matrix for a band, from raw data.

    The low bands MUST use the nested estimator (the legacy normal-equations
    shortcut is numerically degenerate for them); beta/gamma use the legacy
    path, which reproduces the stored files bit-exactly. This keeps the C1
    surrogate null on the same estimator as the observed statistic.
    """
    lo, hi, p = band
    sos = sg.butter(4, [lo, hi], btype="bandpass", fs=500, output="sos")
    Xf = sg.sosfiltfilt(sos, X, axis=1)
    Xd = sg.decimate(Xf, int(500 / 100), axis=1, ftype="fir")
    mode = "nested" if (lo, hi) in ((0.5, 4), (4, 8), (8, 13)) else "shortcut"
    return fit_var_granger(Xd, p, prewhiten=False, rss_mode=mode)[0]

# ---------------- feature helpers ----------------
def block_density(g, src, dst):
    th = np.percentile(np.abs(g[off]), 80)
    return float((np.abs(g[np.ix_(src, dst)]) >= th).mean())

def block_meanabs(g, src, dst):
    return float(np.abs(g[np.ix_(src, dst)]).mean())

def bb_features(GC):
    """12 broadband delta features (as var16_perm.py)."""
    feats = []
    th = np.percentile(np.abs(GC[off]), 80)
    for src, dst in [(DMN, DMN), (DMN, CEN), (CEN, DMN), (CEN, CEN)]:
        b = GC[np.ix_(src, dst)]
        feats += [float((np.abs(b) >= th).mean()), float(np.abs(b).mean()), float(np.sum(b))]
    return np.array(feats)

def allow_feature_frame(task, with_metrics=False):
    """Rows: subject, + 12 bb delta feats. Returns (subjects, X) with complete pairs."""
    subs = subs_for(task)
    rows = []
    for sub in subs:
        g1 = load_var(sub, "ses-01", task); g2 = load_var(sub, "ses-02", task)
        if g1 is None or g2 is None: continue
        f = bb_features(g2) - bb_features(g1)
        if with_metrics:
            rows.append((sub, f, block_density(g1, DMN, CEN), block_density(g2, DMN, CEN)))
        else:
            rows.append((sub, f))
    return rows

def align(subj, out):
    cref = scores[["subject", out]].dropna()
    common = [s for s in subj if s in set(cref.subject)]
    y = cref.set_index("subject").loc[common, out].astype(float).values
    return common, y

# ---------------- ridge helpers ----------------
def ridge_cv(X, y, alpha=ALPHA):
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

def ridge_cv_pred(X, y, alpha=ALPHA):
    n = len(y); preds = np.full(n, np.nan)
    for i in range(n):
        tr = np.ones(n, bool); tr[i] = False
        mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-12
        Xc = (X[tr] - mu) / sd; Xt = (X[i] - mu) / sd
        yc = y[tr] - y[tr].mean()
        A = Xc.T @ Xc + alpha * np.eye(Xc.shape[1])
        b = nla.solve(A, Xc.T @ yc)
        preds[i] = y[tr].mean() + np.dot(Xt, b)
    return preds

def perm_p(X, y, r, n_perm):
    rr = np.array([ridge_cv(X, RNG.permutation(y)) for _ in range(n_perm)])
    return float((np.abs(rr) >= abs(r)).mean())


# ---------------------------------------------------------------------------
# Optional extension: extra cells/edges to be put through the null stages,
# read from the low-band re-derivation (sound nested-estimator matrices).
# The battery's own block labels are the CODE convention (rows=src, cols=dst),
# which is the reverse of the true source->target direction used in the article;
# VAR16_EXTRA_CELLS is therefore expected in the code convention already.
def load_extra_cells():
    fn = os.environ.get("VAR16_EXTRA_CELLS")
    if not fn or not os.path.exists(fn):
        return []
    import json
    with open(fn) as fh:
        return [tuple(x) for x in json.load(fh)]

def load_extra_cells_c1():
    """Cells to put through the (expensive) C1 phase-surrogate null.
    Defaults to the C2/C3 list; VAR16_EXTRA_CELLS_C1 can restrict it
    (the nested estimator makes the surrogate null ~4x slower)."""
    fn = os.environ.get("VAR16_EXTRA_CELLS_C1") or os.environ.get("VAR16_EXTRA_CELLS")
    if not fn or not os.path.exists(fn):
        return []
    import json
    with open(fn) as fh:
        return [tuple(x) for x in json.load(fh)]

def load_extra_edges():
    fn = os.environ.get("VAR16_EXTRA_EDGES")
    if not fn or not os.path.exists(fn):
        return []
    import json
    with open(fn) as fh:
        return [tuple(x) for x in json.load(fh)]

# ---------------- Stage 0: direction gate ----------------
def stage0():
    line("\n===== STAGE 0 (A3): within-ses-01 half-split DIRECTION GATE =====")
    line("Placebo delta = GC(half2) - GC(half1) of the NO-DRUG ses-01 recording.")
    line("Must NOT predict ses-02 scores; if it does the 'drug delta' is partly an\nindividual-differences marker, not a drug effect.\n")
    # top-3 band feature cells whose direction we also gate:
    band_cells = [  # (task, band, block, outcome)  [CODE block convention]
        ("rest", "gamma", "DMN->CEN", "MEQ30_MEAN"),
        ("meditation", "gamma", "CEN->CEN", "ASC11_UNITY"),
        ("music", "beta", "DMN->DMN", "ASC11_COMPOSITE_BLISSFUL_UNITY"),
    ] + load_extra_cells()
    results = []
    gate_fail = []
    for task in TASKS:
        subs = subs_for(task)
        Frames = {}   # sub -> 12-dim broadband placebo delta
        Rdic = {}     # sub -> raw data matrix (reused)
        for sub in subs:
            res = rowdata(sub, "ses-01", task)
            if res is None: continue
            X = roi_matrix(res[0], res[1])
            if X is None: continue
            Rdic[sub] = X
            h = X.shape[1] // 2
            G1 = fit_var_granger(X[:, :h], 5, prewhiten=False)[0]
            G2 = fit_var_granger(X[:, h:], 5, prewhiten=False)[0]
            Frames[sub] = bb_features(G2) - bb_features(G1)
        for out in PRIMARY + ["ASC11_UNITY"]:
            subj, y = align(list(Rdic), out)
            Xm = np.stack([Frames[s] for s in subj])
            ok = np.isfinite(y) & np.all(np.isfinite(Xm), 1)
            if ok.sum() < 10: continue
            r = ridge_cv(Xm[ok], y[ok])
            pp = perm_p(Xm[ok], y[ok], r, 2000)
            flag = ""
            if abs(r) > 0.2 and pp < 0.05:
                flag = "  <-- GATE FAIL"
                gate_fail.append((task, out, r, pp))
            line(f"  placebo broadband ridge | {task:10s} {out:32s} n={ok.sum()} r={r:+.3f} perm_p={pp:.4f}{flag}")
            results.append(dict(step=0, task=task, kind="bb_ridge", outcome=out,
                                n=int(ok.sum()), r=float(r), perm_p=pp))
        # band feature placebo deltas (single features)
        BSRCH = {"delta": (0.5, 4, 75), "theta": (4, 8, 25), "alpha": (8, 13, 15),
                 "beta": (13, 30, 8), "gamma": (30, 45, 5)}
        for (task_b, band, block, outc) in band_cells:
            if task_b != task: continue
            lo, hi, p = BSRCH[band]
            Fb = {}
            for sub, X in Rdic.items():
                h = X.shape[1] // 2
                sos = sg.butter(4, [lo, hi], btype="bandpass", fs=500, output="sos")
                def bf(mat):
                    Xf = sg.sosfiltfilt(sos, mat, axis=1)
                    Xd = sg.decimate(Xf, int(500 / 100), axis=1, ftype="fir")
                    return fit_var_granger(Xd, p, prewhiten=False)[0]
                g1, g2 = bf(X[:, :h]), bf(X[:, h:])
                src, dst = BLOCKS[block]
                Fb[sub] = block_density(g2, src, dst) - block_density(g1, src, dst)
            subj, y = align(list(Fb), outc)
            x = np.array([Fb[s] for s in subj])
            ok = np.isfinite(y) & np.isfinite(x)
            if ok.sum() < 10: continue
            r = float(np.corrcoef(x[ok], y[ok])[0, 1])
            rp = np.array([np.corrcoef(x[ok], RNG.permutation(y[ok]))[0, 1] for _ in range(2000)])
            pp = float((np.abs(rp) >= abs(r)).mean())
            flag = ""
            if abs(r) > 0.2 and pp < 0.05:
                flag = "  <-- GATE FAIL"
                gate_fail.append((task, f"{band}/{block}/{outc}", r, pp))
            line(f"  placebo band-cell       | {task:10s} {band}/{block} {outc:32s} n={ok.sum()} r={r:+.3f} perm_p={pp:.4f}{flag}")
            results.append(dict(step=0, task=task, kind=f"band_{band}_{block}",
                                outcome=outc, n=int(ok.sum()), r=float(r), perm_p=pp))
    if not FORCE and gate_fail:
        line("\n!!! DIRECTION GATE FAILED !!!")
        for t in gate_fail: line(f"    {t}")
        line("Halting before expensive stages. Re-interpretation required.\n")
        sys.exit(1)
    line("  gate: placebo-delta does not predict ses-02 scores (proceeding)\n")
    return pd.DataFrame(results)

# ---------------- Stage 1: bootstrap + split-half ----------------
def split_half_scores(subj, y):
    """Subject-parity split by PC number; returns (idx_odd, idx_even) with bool arrays."""
    ids = np.array([int(re.match(r"PC(\d+)", s).group(1)) for s in subj])
    odd = ids % 2 == 1
    return odd, ~odd

def _pcor(xx, yy): return float(np.corrcoef(xx, yy)[0, 1])

def ridge_boot_bs(task, out, n_boot=2000):
    rows = allow_feature_frame(task)
    orig = [r[0] for r in rows]
    Xm = np.stack([r[1] for r in rows])
    iok = {s: k for k, s in enumerate(orig)}
    subj, y = align(orig, out)
    Xc = np.array([Xm[iok[s]] for s in subj])
    ok = np.isfinite(y) & np.all(np.isfinite(Xc), 1)
    subj = np.asarray(subj)[ok]; Xc, y = Xc[ok], y[ok]
    r_obs = ridge_cv(Xc, y)
    preds = ridge_cv_pred(Xc, y)
    # (1) refit bootstrap: resample rows with replacement and refit ridge_cv.
    #     Heavy-tailed/bimodal when a few high-leverage subjects drive the fit.
    boots = []
    for _ in range(n_boot):
        ix = RNG.integers(0, len(y), len(y))
        boots.append(ridge_cv(Xc[ix], y[ix]))
    boots = np.array(boots)
    # (2) prediction-pair bootstrap: standard CI for a fixed CV prediction
    #     (resample the (pred_i, y_i) pairs, no refit -> no duplicate-leak).
    pb = np.array([_pcor(preds[ix], y[ix]) for ix in [RNG.integers(0, len(y), len(y)) for _ in range(n_boot)]])
    # (3) drop-k subsampling: remove ~10% of subjects (no replacement) and refit.
    k = max(1, int(round(0.10 * len(y))))
    sub = np.array([ridge_cv(Xc[ix], y[ix]) for ix in
                    [RNG.choice(len(y), len(y) - k, replace=False) for _ in range(min(n_boot, 2000))]])
    odd, evn = split_half_scores(subj, y)
    r1 = ridge_cv(Xc[odd], y[odd]) if odd.sum() >= 5 else np.nan
    r2 = ridge_cv(Xc[evn], y[evn]) if evn.sum() >= 5 else np.nan
    loo = np.array([ridge_cv(np.delete(Xc, i, 0), np.delete(y, i)) for i in range(len(y))])
    return dict(n=len(y), r0=r_obs, boot_med=float(np.median(boots)),
                ci_lo=float(np.percentile(boots, 2.5)), ci_hi=float(np.percentile(boots, 97.5)),
                frac_same=float((np.sign(boots) == np.sign(r_obs)).mean()),
                pred_ci_lo=float(np.percentile(pb, 2.5)), pred_ci_hi=float(np.percentile(pb, 97.5)),
                pred_med=float(np.median(pb)),
                dropk_lo=float(np.percentile(sub, 2.5)), dropk_hi=float(np.percentile(sub, 97.5)),
                dropk_med=float(np.median(sub)), dropk_frac_same=float((np.sign(sub) == np.sign(r_obs)).mean()),
                sh_r1=float(r1), sh_r2=float(r2),
                loo_min=float(loo.min()), loo_max=float(loo.max()), loo_sd=float(loo.std()))

def cell_boot_bs(task, band, block, out, n_boot=2000):
    subj = subs_for(task)
    src, dst = BLOCKS[block]
    xs, ys = [], []
    for sub in subj:
        g1, g2 = band_gc(sub, "ses-01", task, band), band_gc(sub, "ses-02", task, band)
        if g1 is None or g2 is None: continue
        xs.append(block_density(g2, src, dst) - block_density(g1, src, dst))
        ys.append(sub)
    subj = np.asarray(ys); x = np.array(xs)
    subj2, y = align(ys, out)
    iok = {s: k for k, s in enumerate(ys)}
    x2 = np.array([x[iok[s]] for s in subj2])
    ok = np.isfinite(y) & np.isfinite(x2)
    subj2 = np.asarray(subj2)[ok]; x2, y = x2[ok], y[ok]
    r_obs = _pcor(x2, y)
    boots = np.array([_pcor(x2[ix], y[ix]) for ix in [RNG.integers(0, len(y), len(y)) for _ in range(n_boot)]])
    odd, evn = split_half_scores(subj2, y)
    r1 = _pcor(x2[odd], y[odd]) if odd.sum() >= 5 else np.nan
    r2 = _pcor(x2[evn], y[evn]) if evn.sum() >= 5 else np.nan
    return dict(n=len(y), r0=r_obs, boot_med=float(np.median(boots)),
                ci_lo=float(np.percentile(boots, 2.5)), ci_hi=float(np.percentile(boots, 97.5)),
                frac_same=float((np.sign(boots) == np.sign(r_obs)).mean()),
                sh_r1=float(r1), sh_r2=float(r2))

def edge_boot_bs(task, band, target, source, out, n_boot=2000):
    subj = subs_for(task)
    vals = []; keep = []
    for sub in subj:
        g1, g2 = band_gc(sub, "ses-01", task, band), band_gc(sub, "ses-02", task, band)
        if g1 is None or g2 is None: continue
        vals.append((g2 - g1)[target, source]); keep.append(sub)
    subj2, y = align(keep, out)
    iok = {s: k for k, s in enumerate(keep)}
    x2 = np.array([vals[iok[s]] for s in subj2])
    ok = np.isfinite(y) & np.isfinite(x2)
    subj2 = np.asarray(subj2)[ok]; x2, y = x2[ok], y[ok]
    r_obs = _pcor(x2, y)
    boots = np.array([_pcor(x2[ix], y[ix]) for ix in [RNG.integers(0, len(y), len(y)) for _ in range(n_boot)]])
    odd, evn = split_half_scores(subj2, y)
    r1 = _pcor(x2[odd], y[odd]) if odd.sum() >= 5 else np.nan
    r2 = _pcor(x2[evn], y[evn]) if evn.sum() >= 5 else np.nan
    return dict(n=len(y), r0=r_obs, boot_med=float(np.median(boots)),
                ci_lo=float(np.percentile(boots, 2.5)), ci_hi=float(np.percentile(boots, 97.5)),
                frac_same=float((np.sign(boots) == np.sign(r_obs)).mean()),
                sh_r1=float(r1), sh_r2=float(r2))

def partial_boot_bs(task, band, block, out, conf_chains=("bb_dmn_cen_dens", "band_power_dmn_cen"), n_boot=2000):
    """Partial r of band block-density delta | broadband DMN->CEN dens delta + band
    DMN->CEN power delta. Boostrapped paired."""
    subj = subs_for(task)
    src, dst = BLOCKS[block]
    feats = []
    for sub in subj:
        g1b, g2b = load_var(sub, "ses-01", task), load_var(sub, "ses-02", task)
        g1, g2 = band_gc(sub, "ses-01", task, band), band_gc(sub, "ses-02", task, band)
        if g1b is None or g2b is None or g1 is None or g2 is None: continue
        x = block_density(g2, src, dst) - block_density(g1, src, dst)
        bb = block_density(g2b, DMN, CEN) - block_density(g1b, DMN, CEN)
        pw = block_meanabs(g2, DMN, CEN) - block_meanabs(g1, DMN, CEN)
        feats.append(dict(subject=sub, x=x, bb=bb, pw=pw))
    ff = pd.DataFrame(feats)
    subj2, y = align(ff.subject.tolist(), out)
    y = y.astype(float)
    X = ff.set_index("subject").loc[subj2]
    x = X.x.to_numpy(float); bb = X.bb.to_numpy(float); pw = X.pw.to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(x) & np.isfinite(bb) & np.isfinite(pw)
    subj2 = np.asarray(subj2)[ok]; x, y, bb, pw = x[ok], y[ok], bb[ok], pw[ok]
    def partial(xx, yy, bb_, pw_):
        C = np.stack([bb_, pw_, np.ones(len(xx))], 1)
        rx = xx - C @ nla.lstsq(C, xx, rcond=None)[0]
        ry = yy - C @ nla.lstsq(C, yy, rcond=None)[0]
        return float(np.corrcoef(rx, ry)[0, 1])
    pr = partial(x, y, bb, pw)
    boots = np.array([partial(x[ix], y[ix], bb[ix], pw[ix])
                      for ix in [RNG.integers(0, len(y), len(y)) for _ in range(n_boot)]])
    odd, evn = split_half_scores(subj2, y)
    r1 = partial(x[odd], y[odd], bb[odd], pw[odd]) if odd.sum() >= 8 else np.nan
    r2 = partial(x[evn], y[evn], bb[evn], pw[evn]) if evn.sum() >= 8 else np.nan
    return dict(n=int(len(y)), r0=pr, boot_med=float(np.median(boots)),
                ci_lo=float(np.percentile(boots, 2.5)), ci_hi=float(np.percentile(boots, 97.5)),
                frac_same=float((np.sign(boots) == np.sign(pr)).mean()),
                sh_r1=float(r1), sh_r2=float(r2))

def stage1():
    line("\n===== STAGE 1 (A1+A2): paired bootstrap + subject-parity split-half =====")
    # 4 broadband ridge findings
    ridge_findings = [("rest", "MEQ30_MEAN"), ("rest", "EDI_TWO"),
                      ("movie", "MEQ30_MEAN"), ("meditation", "EDI_TWO")]
    rows = []
    for task, out in ridge_findings:
        res = ridge_boot_bs(task, out)
        line(f"  ridge  {task:10s} {out:32s} n={res['n']} r0={res['r0']:+.3f} "
              f"refit_med={res['boot_med']:+.3f} refit_CI=[{res['ci_lo']:+.3f},{res['ci_hi']:+.3f}] same_sgn={res['frac_same']:.2f}")
        line(f"         pred_CI=[{res['pred_ci_lo']:+.3f},{res['pred_ci_hi']:+.3f}] "
              f"dropk_CI=[{res['dropk_lo']:+.3f},{res['dropk_hi']:+.3f}] dropk_frac_same={res['dropk_frac_same']:.2f} "
              f"split={res['sh_r1']:+.2f}/{res['sh_r2']:+.2f} LOO=[{res['loo_min']:+.3f},{res['loo_max']:+.3f}]")
        rows.append(dict(step="A1_ridge", kind="ridge", task=task, band="", outcome=out, **res))
    # single-cell findings (F5 meditation gamma CEN->CEN ASC11_UNITY; F6 rest gamma DMN->CEN MEQ)
    cell_findings = [("meditation", "gamma", "CEN->CEN", "ASC11_UNITY"),
                     ("rest", "gamma", "DMN->CEN", "MEQ30_MEAN")] + load_extra_cells()
    for task, band, blk, out in cell_findings:
        res = cell_boot_bs(task, band, blk, out)
        line(f"  cell   {task:10s} {band}/{blk} {out:24s} n={res['n']} r0={res['r0']:+.3f} "
              f"boot_med={res['boot_med']:+.3f} CI=[{res['ci_lo']:+.3f},{res['ci_hi']:+.3f}] "
              f"same_sgn={res['frac_same']:.2f} split={res['sh_r1']:+.2f}/{res['sh_r2']:+.2f}")
        rows.append(dict(step="A1_cell", kind="cell", task=task, band=band, outcome=out, **res))
    # 5 FDR-surviving per-edge findings (from freq score CSVs)
    for task in ["movie", "meditation"]:
        csvp = os.path.join(OUT, f"var16_freq_edge_delta_correlations_{task}.csv")
        if not os.path.exists(csvp): continue
        E = pd.read_csv(csvp)
        sig = E[E.sig]
        for _, rw in sig.iterrows():
            res = edge_boot_bs(task, rw.band, int(rw.i), int(rw.j), rw.outcome)
            line(f"  edge   {task:10s} {rw.band}/{CH_LABEL[int(rw.i)]}->{CH_LABEL[int(rw.j)]} "
                  f"{rw.outcome:24s} n={res['n']} r0={res['r0']:+.3f} boot_med={res['boot_med']:+.3f} "
                  f"CI=[{res['ci_lo']:+.3f},{res['ci_hi']:+.3f}] same_sgn={res['frac_same']:.2f}")
            rows.append(dict(step="A1_edge", kind="edge", task=task, band=rw.band,
                             outcome=rw.outcome, edge=f"{CH_LABEL[int(rw.i)]}->{CH_LABEL[int(rw.j)]}",
                             **res))
    # optional extra edges (e.g. low-band findings re-derived with the sound estimator)
    for task, band, tgt, src, out in load_extra_edges():
        res = edge_boot_bs(task, band, tgt, src, out)
        print(f"  edge*  {task:10s} {band}/{CH_LABEL[src]}->{CH_LABEL[tgt]} "
              f"{out:24s} n={res['n']} r0={res['r0']:+.3f} "
              f"boot_med={res['boot_med']:+.3f} CI=[{res['ci_lo']:+.3f},{res['ci_hi']:+.3f}] "
              f"same_sgn={res['frac_same']:.2f}")
        rows.append(dict(step="A1_edge_lowband", kind="edge", task=task, band=band,
                          outcome=out, edge=f"{CH_LABEL[src]}->{CH_LABEL[tgt]}", **res))
    # partial-r step-5 cells
    partial_findings = [("music", "beta", "DMN->DMN", "ASC11_COMPOSITE_BLISSFUL_UNITY"),
                        ("movie", "beta", "DMN->CEN", "ASC11_UNITY"),
                        ("meditation", "gamma", "CEN->CEN", "ASC11_UNITY")]
    for task, band, blk, out in partial_findings:
        res = partial_boot_bs(task, band, blk, out)
        line(f"  partial {task:8s} {band}/{blk} {out:24s} n={res['n']} pr0={res['r0']:+.3f} "
              f"boot_med={res['boot_med']:+.3f} CI=[{res['ci_lo']:+.3f},{res['ci_hi']:+.3f}] "
              f"same_sgn={res['frac_same']:.2f} split={res['sh_r1']:+.2f}/{res['sh_r2']:+.2f}")
        rows.append(dict(step="A1_partial", kind="partial", task=task, band=band, outcome=out, **res))
    return pd.DataFrame(rows)

# ---------------- Stage 2: trait confounds ----------------
def load_traits():
    cols = ["participant_id"]
    def read(fn, keep):
        df = pd.read_csv(os.path.join(TRAIT_DIR, fn), sep="\t")
        df = df[["participant_id", keep]].copy()
        df["subject"] = df["participant_id"].str.replace("sub-", "", regex=False)
        return df[["subject", keep]]
    a = read("AIMS.tsv", "AIMS_AIMS")
    nn = read("NEO-FFI-3.tsv", "OPENNESS_RAW")
    ff = read("FFMQ.tsv", "FFMQ_OBSERVE")
    dd = read("DASS.tsv", "DASS_DEPRESSION")
    asq = pd.read_csv(os.path.join(TRAIT_DIR, "ASQ.tsv"), sep="\t")
    asq = asq[["participant_id", "ASQ_CONFIDENCE", "ASQ_DISCOMFORT", "ASQ_RELATSECONDARY",
               "ASQ_APPROVAL", "ASQ_PREOCCUPATION"]].copy()
    asq["subject"] = asq.participant_id.str.replace("sub-", "", regex=False)
    asq["ASQ_COMPOSITE"] = asq[["ASQ_CONFIDENCE", "ASQ_DISCOMFORT", "ASQ_RELATSECONDARY",
                                "ASQ_APPROVAL", "ASQ_PREOCCUPATION"]].mean(1)
    T = a.merge(nn, on="subject").merge(ff, on="subject").merge(dd, on="subject").merge(
        asq[["subject", "ASQ_COMPOSITE"]], on="subject")
    return T

def stage2():
    line("\n===== STAGE 2 (B1+B2): trait-confound control =====")
    T = load_traits()
    trait_cols = ["AIMS_AIMS", "OPENNESS_RAW", "FFMQ_OBSERVE", "DASS_DEPRESSION", "ASQ_COMPOSITE"]
    line(f"  trait subjects: {len(T)}; overlap cols: {trait_cols}")
    rows = []
    # B1: broadband ridge: 12 feats vs 12+5 traits
    line("  -- B1: broadband ridge with/without 5 trait covariates (ses-01) --")
    for task in TASKS:
        fr = allow_feature_frame(task)
        subj = [r[0] for r in fr]; Xm = np.stack([r[1] for r in fr])
        for out in PRIMARY:
            subj2, y = align(subj, out)
            iok = {s: k for k, s in enumerate(subj)}
            Xc = np.array([Xm[iok[s]] for s in subj2])
            ok = np.isfinite(y) & np.all(np.isfinite(Xc), 1)
            # traits aligned to same subjects
            Tsub = T.set_index("subject")
            tr = np.array([Tsub.loc[s, trait_cols].to_numpy(float) if s in Tsub.index
                           else np.full(len(trait_cols), np.nan) for s in subj2])
            ok = ok & np.all(np.isfinite(tr), 1)
            if ok.sum() < 10: continue
            r0 = ridge_cv(Xc[ok], y[ok])
            Xt = np.concatenate([Xc, tr], 1)
            rt = ridge_cv(Xt[ok], y[ok])
            p0 = perm_p(Xc[ok], y[ok], r0, 2000)
            pt = perm_p(Xt[ok], y[ok], rt, 2000)
            line(f"  ridge+trait {task:8s} {out:32s} n={ok.sum()} r0={r0:+.3f}(p={p0:.3f}) "
                  f"r_trait={rt:+.3f}(p={pt:.3f}) d={rt-r0:+.3f}")
            rows.append(dict(step="B1", task=task, outcome=out, n=int(ok.sum()),
                             r0=float(r0), r_trait=float(rt), p0=p0, pt=pt))
    # B2: extended partial-r grid incl traits (only cells that were p<0.05 in step5)
    line("  -- B2: extended partial-r with trait covariates (only step-5 sig cells) --")
    Tsub = T.set_index("subject")

    def b2_cache(task, band):
        cache = {}
        for sub in subs_for(task):
            g1b, g2b = load_var(sub, "ses-01", task), load_var(sub, "ses-02", task)
            g1, g2 = band_gc(sub, "ses-01", task, band), band_gc(sub, "ses-02", task, band)
            if g1b is None or g2b is None or g1 is None or g2 is None: continue
            trec = Tsub.loc[sub, trait_cols].to_numpy(float) if sub in Tsub.index else np.full(len(trait_cols), np.nan)
            cache[sub] = dict(
                blocks={blk: block_density(g2, *BLOCKS[blk]) - block_density(g1, *BLOCKS[blk]) for blk in BLOCKS},
                bb=block_density(g2b, DMN, CEN) - block_density(g1b, DMN, CEN),
                pw=block_meanabs(g2, DMN, CEN) - block_meanabs(g1, DMN, CEN),
                tr=trec)
        return cache

    def part(xx, yy, bb_, pw_, tr_):
        C = np.concatenate([bb_[:, None], pw_[:, None], tr_], 1)
        C = np.column_stack([C, np.ones(len(xx))])
        rx = xx - C @ nla.lstsq(C, xx, rcond=None)[0]
        ry = yy - C @ nla.lstsq(C, yy, rcond=None)[0]
        return float(np.corrcoef(rx, ry)[0, 1])

    def partial_with_traits(cache, block, out):
        subj = list(cache.keys())
        src, dst = BLOCKS[block]
        x = np.array([cache[s]["blocks"][block] for s in subj], float)
        bb = np.array([cache[s]["bb"] for s in subj], float)
        pw = np.array([cache[s]["pw"] for s in subj], float)
        tr = np.stack([cache[s]["tr"] for s in subj]) if subj else np.zeros((0, len(trait_cols)))
        subj2, y = align(subj, out)
        iok = {s: k for k, s in enumerate(subj)}
        idx = [iok[s] for s in subj2]
        x = x[idx]; bb = bb[idx]; pw = pw[idx]; tr = tr[idx]; y = y.astype(float)
        ok = np.isfinite(y) & np.isfinite(x) & np.isfinite(bb) & np.isfinite(pw) & np.all(np.isfinite(tr), 1)
        if ok.sum() < 10: return None
        pr_base = part(x[ok], y[ok], bb[ok], pw[ok], np.zeros((ok.sum(), len(trait_cols))))
        pr_trait = part(x[ok], y[ok], bb[ok], pw[ok], tr[ok])
        dfr = ok.sum() - 2 - len(trait_cols) - 1
        with np.errstate(divide="ignore"):
            t = pr_trait * np.sqrt(dfr / max(1 - pr_trait ** 2, 1e-12))
        pp = float(2 * st.t.sf(abs(t), dfr))
        return dict(n=int(ok.sum()), pr_base=pr_base, pr_trait=pr_trait, p_trait=pp)

    for task in TASKS:
        for band in BANDS:
            cache = b2_cache(task, band)
            for blk in BLOCKS:
                for out in PRIMARY + EXTRA:
                    r = partial_with_traits(cache, blk, out)
                    if r is None or abs(r["pr_base"]) < 0.18: continue
                    line(f"  pr+trait {task:8s} {band}/{blk} {out:26s} n={r['n']} "
                          f"pr_base={r['pr_base']:+.3f} pr_trait={r['pr_trait']:+.3f} p={r['p_trait']:.4f}")
                    rows.append(dict(step="B2", task=task, band=band, block=blk, outcome=out, **{k: float(v) for k, v in r.items()}))
    return pd.DataFrame(rows)

# ---------------- Stage 3: nulls ----------------
def phase_surrogate(X, rng):
    """Phase-randomize each channel row (preserve amplitude spectrum)."""
    Xs = np.empty_like(X)
    for c in range(X.shape[0]):
        y = X[c]
        Y = np.fft.rfft(y)
        ph = rng.uniform(-np.pi, np.pi, Y.shape)
        ph[0] = 0.0                       # keep DC real
        if y.shape[0] % 2 == 0:
            ph[-1] = 0.0                  # keep Nyquist real (even-length)
        Y2 = Y * np.exp(1j * ph)
        Xs[c] = np.fft.irfft(Y2, n=y.shape[0])
    return Xs

def stage3():
    line("\n===== STAGE 3 (C1+C2+C3): surrogate & shuffle nulls =====")
    BSRCH = {"delta": (0.5, 4, 75), "theta": (4, 8, 25), "alpha": (8, 13, 15),
             "beta": (13, 30, 8), "gamma": (30, 45, 5)}
    # headline band cells for C1 (surrogate) 
    cells = [("rest", "gamma", "DMN->CEN", "MEQ30_MEAN"),
             ("meditation", "gamma", "CEN->CEN", "ASC11_UNITY"),
             ("music", "beta", "DMN->DMN", "ASC11_COMPOSITE_BLISSFUL_UNITY")] + load_extra_cells_c1()
    results = []
    line("  -- C1: phase-randomized surrogate null (100/subject/session) --")
    line("     surrogate = phase-randomize the DECIMATED band signal then refit GC")
    line("     (equivalent resolution to the analysed signal; ~6x faster than raw).")
    for (task, band, blk, outc) in cells:
        lo, hi, p = BSRCH[band]
        src, dst = BLOCKS[blk]
        t0 = time.time()
        subs = subs_for(task)
        # preload both sessions' raw matrices and decimate ONCE per subject-session
        Xd = {}
        for sub in subs:
            r2 = rowdata(sub, "ses-02", task); r1 = rowdata(sub, "ses-01", task)
            X2 = roi_matrix(r2[0], r2[1]) if r2 else None
            X1 = roi_matrix(r1[0], r1[1]) if r1 else None
            if X1 is None or X2 is None: continue
            sos = sg.butter(4, [lo, hi], btype="bandpass", fs=500, output="sos")
            Xd[sub] = (sg.decimate(sg.sosfiltfilt(sos, X1, axis=1), 5, axis=1, ftype="fir"),
                       sg.decimate(sg.sosfiltfilt(sos, X2, axis=1), 5, axis=1, ftype="fir"))
        Fobs = {}
        # the SAME estimator as the stored matrices for this band: the legacy
        # normal-equations shortcut is numerically degenerate for delta/theta/alpha,
        # so the low bands must use the nested estimator here (observed AND
        # surrogate), otherwise the C1 null is built on garbage.
        rss_mode = "nested" if band in ("delta", "theta", "alpha") else "shortcut"
        for sub, (X1, X2) in Xd.items():
            g2 = fit_var_granger(X2, p, prewhiten=False, rss_mode=rss_mode)[0]
            g1 = fit_var_granger(X1, p, prewhiten=False, rss_mode=rss_mode)[0]
            Fobs[sub] = block_density(g2, src, dst) - block_density(g1, src, dst)
        subj2, y = align(list(Fobs), outc)
        xo = np.array([Fobs[s] for s in subj2])
        ok = np.isfinite(y) & np.isfinite(xo)
        r_obs = float(np.corrcoef(xo[ok], y[ok])[0, 1])
        # surrogate nulls: phase-randomize decimated data, recompute band GC + block dens
        rng = np.random.default_rng(7 + len(results))
        subs2 = [s for s in subj2 if s in Xd]
        nulls = []
        n_surr = 100
        for it in range(n_surr):
            Fs = {}
            for sub in subs2:
                X1, X2 = Xd[sub]
                g2 = fit_var_granger(phase_surrogate(X2, rng), p, prewhiten=False, rss_mode=rss_mode)[0]
                g1 = fit_var_granger(phase_surrogate(X1, rng), p, prewhiten=False, rss_mode=rss_mode)[0]
                Fs[sub] = block_density(g2, src, dst) - block_density(g1, src, dst)
            xs = np.array([Fs.get(s, np.nan) for s in subj2])
            okk = np.isfinite(y) & np.isfinite(xs)
            nulls.append(float(np.corrcoef(xs[okk], y[okk])[0, 1]))
            if (it + 1) % 20 == 0:
                line(f"      [{task}/{band}/{blk}] surrogate {it+1}/{n_surr} "
                     f"({time.time()-t0:.0f}s)")
        nulls = np.array(nulls)
        pnull = float((np.abs(nulls) >= abs(r_obs)).mean())
        line(f"  C1 {task:8s} {band}/{blk} {outc:28s} n={int(ok.sum())} r_obs={r_obs:+.3f} "
             f"surrogate r_mean={nulls.mean():+.3f} (sd={nulls.std():.3f}) p_null={pnull:.3f} [{time.time()-t0:.0f}s]")
        results.append(dict(step="C1", kind="C1", task=task, band=band, block=blk, outcome=outc,
                            n=int(ok.sum()), r0=r_obs, null_mean=float(nulls.mean()),
                            null_sd=float(nulls.std()), p= pnull))
    return pd.DataFrame(results)

def stage3b():
    """C2 channel-relabel + C3 edge-shuffle nulls on the headline block cells.
    Feature is block_density(ses-02) - block_density(ses-01) (as in stage 1);
    the nulls recompute that same nonlinear feature on scrambled matrices."""
    line("\n===== STAGE 3b (C2+C3): channel-relabel & edge-shuffle nulls =====")
    cells = [("rest", "gamma", "DMN->CEN", "MEQ30_MEAN"),
             ("meditation", "gamma", "CEN->CEN", "ASC11_UNITY")] + load_extra_cells()
    fl = np.where(~np.eye(16, dtype=bool))
    results = []
    for (task, band, blk, outc) in cells:
        subs = subs_for(task)
        src, dst = BLOCKS[blk]
        G1, G2, keep = [], [], []
        for sub in subs:
            g1, g2 = band_gc(sub, "ses-01", task, band), band_gc(sub, "ses-02", task, band)
            if g1 is None or g2 is None: continue
            G1.append(g1); G2.append(g2); keep.append(sub)
        subj2, y = align(keep, outc)
        iok = {s: k for k, s in enumerate(keep)}
        idx = [iok[s] for s in subj2]
        D1 = np.stack([G1[i] for i in idx]); D2 = np.stack([G2[i] for i in idx])
        base = np.array([block_density(D2[k], src, dst) - block_density(D1[k], src, dst)
                         for k in range(len(subj2))])
        okr = np.isfinite(y) & np.isfinite(base)
        r_obs = float(np.corrcoef(base[okr], y[okr])[0, 1])
        rng = np.random.default_rng(99)
        # C2: identical channel relabel of both sessions
        nulls2 = []
        for _ in range(2000):
            perm = rng.permutation(16)
            vals = np.array([block_density(D2[k][np.ix_(perm, perm)], src, dst)
                             - block_density(D1[k][np.ix_(perm, perm)], src, dst)
                             for k in range(len(subj2))])
            nulls2.append(float(np.corrcoef(vals[okr], y[okr])[0, 1]))
        p2 = float((np.abs(nulls2) >= abs(r_obs)).mean())
        # C3: independently shuffle off-diagonal edges of each session's matrix
        def shuf(m):
            offv = m[fl].copy(); rng.shuffle(offv)
            m2 = np.zeros_like(m); m2[fl] = offv
            return m2
        nulls3 = []
        for _ in range(2000):
            vals = np.array([block_density(shuf(D2[k]), src, dst) - block_density(shuf(D1[k]), src, dst)
                             for k in range(len(subj2))])
            nulls3.append(float(np.corrcoef(vals[okr], y[okr])[0, 1]))
        p3 = float((np.abs(nulls3) >= abs(r_obs)).mean())
        line(f"  C2/C3 {task:8s} {band}/{blk} {outc:16s} n={int(okr.sum())} r_obs={r_obs:+.3f} "
             f"C2 relabel p={p2:.3f}  C3 edge-shuffle p={p3:.3f}")
        results.append(dict(step="C2", kind="C2", task=task, band=band, block=blk, outcome=outc,
                            n=int(okr.sum()), r0=r_obs, p=p2))
        results.append(dict(step="C3", kind="C3", task=task, band=band, block=blk, outcome=outc,
                            n=int(okr.sum()), r0=r_obs, p=p3))
    return pd.DataFrame(results)

# ---------------- Stage 4: cross-task + cross-outcome ----------------
def stage4():
    line("\n===== STAGE 4 (D2+D3): cross-task stacking + cross-outcome prediction corr =====")
    rows = []
    for out in PRIMARY:
        Fmaps = {t: allow_feature_frame(t) for t in TASKS}
        subj_all = sorted(set(s for t in TASKS for s, _ in Fmaps[t]))
        subj2, y = align(subj_all, out)
        common = [s for s in subj2 if all(any(r[0] == s for r in Fmaps[t]) for t in TASKS)]
        yc = y[[s in common for s in subj2]]
        Xc = np.column_stack([np.array([dict((r[0], r[1]) for r in Fmaps[t])[s] for s in common])
                              for t in TASKS])
        ok = np.isfinite(yc) & np.all(np.isfinite(Xc), 1)
        if ok.sum() < 10: continue
        r48 = ridge_cv(Xc[ok], yc[ok])
        pp = perm_p(Xc[ok], yc[ok], r48, 2000)
        line(f"  cross-task 48feat | {out:32s} n={ok.sum()} r={r48:+.3f} perm_p={pp:.4f}")
        rows.append(dict(step="D2", outcome=out, n=int(ok.sum()), r=r48, p=pp))
        # leave-one-task-out
        line(f"    LOTO {out}:")
        for tv in TASKS:
            other = [t for t in TASKS if t != tv]
            # train on pooled OTHER tasks (same 12 features, stacked as extra samples),
            # test on held task's 12-feature frames -> cross-task weight generalization
            Xo_list, yo_list = [], []
            for t in other:
                dfm = dict((r[0], r[1]) for r in Fmaps[t])
                sub_t = [s for s in common if s in dfm]
                Xo_list.append(np.array([dfm[s] for s in sub_t]))
                yo_list.append(np.array([yc[common.index(s)] for s in sub_t]))
            Xo = np.concatenate(Xo_list, 0); yo = np.concatenate(yo_list, 0)
            dfm_t = dict((r[0], r[1]) for r in Fmaps[tv])
            tvsub = [s for s in common if s in dfm_t]
            Xt = np.array([dfm_t[s] for s in tvsub]); yt = np.array([yc[common.index(s)] for s in tvsub])
            oo = np.isfinite(yo) & np.all(np.isfinite(Xo), 1)
            tt = np.isfinite(yt) & np.all(np.isfinite(Xt), 1)
            if oo.sum() < 10 or tt.sum() < 5: continue
            mu = Xo[oo].mean(0); sd = Xo[oo].std(0) + 1e-12
            Xch = (Xo[oo] - mu) / sd; yh = yo[oo] - yo[oo].mean()
            A = Xch.T @ Xch + ALPHA * np.eye(Xch.shape[1])
            b = nla.solve(A, Xch.T @ yh)
            pred = yo[oo].mean() + ((Xt[tt] - mu) / sd) @ b
            rtest = float(np.corrcoef(pred, yt[tt])[0, 1]) if len(yt[tt]) >= 5 else np.nan
            line(f"      LOTO train=[{' '.join(other):22s}] test={tv:10s} n_train={int(oo.sum())} n_test={int(tt.sum())} r_test={rtest:+.3f}")
            rows.append(dict(step="LOTO", outcome=out, test_task=tv, n=int(oo.sum()),
                             r=float(rtest) if np.isfinite(rtest) else np.nan))
    rows2 = []
    line("  -- D3: cross-outcome correlation of LOO predictions (broadband ridge) --")
    for task in TASKS:
        fr = allow_feature_frame(task)
        subj = [r[0] for r in fr]; Xm = np.stack([r[1] for r in fr])
        preds = {}
        for out in PRIMARY:
            subj2, y = align(subj, out)
            iok = {s: k for k, s in enumerate(subj)}
            Xc = np.array([Xm[iok[s]] for s in subj2])
            ok = np.isfinite(y) & np.all(np.isfinite(Xc), 1)
            if ok.sum() < 10: continue
            pr = ridge_cv_pred(Xc[ok], y[ok]); preds[out] = (subj2, pr)
        if len(preds) < 2: continue
        for o1 in PRIMARY:
            for o2 in PRIMARY:
                if o1 >= o2: continue
                if o1 not in preds or o2 not in preds: continue
                s1, p1 = preds[o1]; s2, p2 = preds[o2]
                common = sorted(set(s1) & set(s2))
                if len(common) < 5: continue
                d1 = {s: p for s, p in zip(s1, p1)}; d2 = {s: p for s, p in zip(s2, p2)}
                v1 = np.array([d1[s] for s in common]); v2 = np.array([d2[s] for s in common])
                rc = float(np.corrcoef(v1, v2)[0, 1])
                line(f"  D3 {task:8s} pred({o1.split('_')[0]})~pred({o2.split('_')[0]}) r={rc:+.3f} n={len(common)}")
                rows2.append(dict(step="D3", task=task, o1=o1.split("_")[0], o2=o2.split("_")[0], r=rc, n=len(common)))
    return pd.DataFrame(rows + rows2)

# ---------------- Stage 5: effect size & power ----------------
def stage5():
    line("\n===== STAGE 5 (E2): Fisher-z CI + retrospective power =====")
    # headline findings with (r, n)
    # (name, r, n) -- names use the ARTICLE convention (source->target)
    heads = [("rest broadband MEQ30 ridge", -0.491, 56),
             ("rest broadband EDI ridge", -0.619, 54),
             ("movie broadband MEQ30 ridge", -0.516, 54),
             ("meditation broadband EDI ridge", -0.513, 54),
             ("meditation gamma within-CEN ASC11_UNITY", 0.401, 52),
             ("rest gamma CEN->DMN MEQ30", -0.319, 56),
             ("movie gamma Fp1->F8 EDI_TWO", -0.513, 52),
             ("meditation gamma P8->Pz ASC11_INSIGHT", 0.504, 50),
             ("meditation alpha within-DMN ASC11-ASSOC", -0.432, 53),
             ("meditation alpha within-CEN ASC11-ASSOC", 0.364, 53),
             ("meditation alpha within-DMN MEQ30", -0.351, 56),
             ("meditation alpha within-CEN ASC11-UNITY", 0.320, 54),
             ("rest delta CEN->DMN EDI_TWO", -0.342, 54),
             ("music delta DMN->CEN ASC11_UNITY", -0.358, 52),
             ("movie theta within-DMN EDI_TWO", 0.338, 52),
             ("meditation theta P3->F8 ASC11-ASSOC", 0.419, 53),
             ("meditation theta P3->CPz ASC11-ASSOC", 0.470, 53)]
    line(f"  {'finding':42s} {'n':>4s} {'r':>7s} {'CI95':>20s} {'r_detect@80%':>12s}")
    rows = []
    import math
    for name, r, n in heads:
        z = 0.5 * math.log((1 + r) / (1 - r))
        se = 1.0 / math.sqrt(n - 3)
        lo = math.tanh(z - 1.96 * se); hi = math.tanh(z + 1.96 * se)
        rdet = math.tanh((1.96 + 0.842) / math.sqrt(n - 3))
        line(f"  {name:42s} {n:4d} {r:+7.3f} [{lo:+8.3f},{hi:+8.3f}] {rdet:8.3f}")
        rows.append(dict(step="5", finding=name, n=n, r=r, ci_lo=lo, ci_hi=hi, r_detect=rdet))
    return pd.DataFrame(rows)

# ---------------- main ----------------
def main():
    global FORCE
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    FORCE = a.force
    steps = {"stage0": stage0, "stage1": stage1, "stage2": stage2,
             "stage3": stage3, "stage3b": stage3b, "stage4": stage4, "stage5": stage5}
    sel = a.stages if a.stages else list(steps)
    results = {}
    for k in sel:
        results[k] = steps[k]()
    # write summary
    outdir = a.outdir or OUT
    os.makedirs(outdir, exist_ok=True)
    frames = [v for k, v in results.items() if isinstance(v, pd.DataFrame) and len(v)]
    S = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    # merge with any prior summary so incremental stage runs accumulate.
    # stage tags: 0->gate, 1->kind(ridge/cell/edge/partial), 2->B1/B2,
    #             3->C1/C2/C3, 4->D2/D3/LOTO, 5->finding
    scp = os.path.join(outdir, "var16_robust_summary.csv")
    tagcol = "step" if "step" in S.columns else ("kind" if "kind" in S.columns else None)
    if len(S) and os.path.exists(scp) and tagcol:
        try:
            prev = pd.read_csv(scp)
            pcol = "step" if "step" in prev.columns else ("kind" if "kind" in prev.columns else None)
            if pcol:
                rerun = set(S[tagcol].astype(str))
                keep = ~prev[pcol].astype(str).isin(rerun)
                S = pd.concat([prev[keep], S], ignore_index=True)
        except Exception as e:
            line(f"  (note: could not merge prior summary: {e})")
    if len(S):
        S.to_csv(scp, index=False)
        with open(os.path.join(outdir, "var16_robust_summary.md"), "w") as fh:
            fh.write(" | ".join(map(str, S.columns)) + "\n")
            fh.write(" | ".join("---" for _ in S.columns) + "\n")
            for _, rw in S.iterrows():
                fh.write(" | ".join(str(v) for v in rw.tolist()) + "\n")
        line(f"\n  wrote {scp} ({len(S)} rows)")
    line("\ndone")

if __name__ == "__main__":
    main()