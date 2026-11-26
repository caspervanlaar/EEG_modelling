# VAR16 Channel-Level Granger Pipeline — Analysis Scripts

Permanent (non-temp) home for the scripts behind the deterministic 16-channel
VAR-Granger analysis (PsiConnect / OpenNeuro ds006110).

**Recovery context:** the working copy of these scripts lived in `/tmp/opencode/fw`
and was wiped when the laptop battery died. The 6 files below survived the wipe;
10 other scripts were lost (see LOST below). Data files (`../../data/plots_by_area/proposal_framework/`)
are on disk and unaffected.

## Surviving scripts (this folder)

- `var_granger.py` — core `fit_var_granger(Z, p, prewhiten)` conditional-GC metric.
  Reconstructed after the wipe; VERIFY parity against archived outputs before reuse.
- `var16_freq_task.py` — per-task, per-band (delta/theta/alpha/beta/gamma) VAR fit
  with band-pass + decimate-to-100 Hz (`port=100`) and per-band lag p.
- `var16_freq_analyze.py` — per-band DMN->CEN density change tests (Wilcoxon + BH-FDR
  across 5 bands) and single-feature score prediction (perm null).
- `var16_freq_asym.py` — directional asymmetry DMN->CEN vs CEN->DMN per band and the
  band-combined (theta+beta) paired test.
- `var16_freq_verify.py` — full 4-block x 5-band FDR table + LOO/bootstrap robustness
  of the gamma DMN->CEN delta -> MEQ30 prediction.
- `var16_gamma_robust.py` — gamma-feature robustness suite: winsorized r, split-half,
  extreme-subject exclusion, gamma-power confound check + partial r.

## Manuscript figures (`analysis/`, all vector PDF at A4 textwidth = 6.3 in)

All figure scripts write to `.../proposal_framework/` and are sized so that
the text in every figure renders at the same size as the article body.

- `var16_mne_maps.py` — MNE-based EEG maps (`standard_1020` montage,
  `mne.viz.plot_topomap`): (1) `var16_channel_map.pdf` — the 16 channels by
  anatomical ROI and by functional DMN/CEN macro-block; (2)
  `var16_surviving_edges.pdf` — the four usable FDR-surviving edges as dotted
  arcs, width ∝ |mean ΔGC| with the signed Δ printed on each arc;
  (3) `var16_strength_maps.pdf` — ses-01 | ses-02 | Δ topographies of
  channel-level γ drive toward the CEN (rest, meditation), starred =
  Wilcoxon p<0.05, rings = electrodes of surviving score edges.
- `var16_robust_forest_fig.py` — `var16_robust_forest.pdf`: bootstrap-CI forest
  of the headline findings (blue = passes the battery, red = downgraded ridge).
- `var16_edge_forest_fig.py` — `var16_edge_forest.pdf`: bootstrap-CI forest of
  the four usable FDR-surviving per-edge findings.
- `var16_figures.py` — `var16_example_traces.pdf`: γ-filtered source/target
  traces for two surviving edges, placebo vs psilocybin (real example
  subjects), from the RELAX-cleaned FieldTrip data.

### Direction convention (corrected 2026-10-15)

`GC[row, col]` = target row ← source col (verified on synthetic data where a
known source drives a known target: the large value is in `GC[target, source]`).
The analysis code labels its block/edge statistics row-by-column, so its
"DMN→CEN" is the true **CEN→DMN** and vice versa. Every directional statement
in the article was re-derived from the arrays. True directions of the headline
results: β-band DMN→CEN density **increases** (music p=0.0002, rest p=0.0133),
CEN→DMN **decreases** (music p=0.0011, rest p=0.0093); surviving edges are
movie γ Fp1→F8, meditation γ P8→Pz, P8→P3, P8→POz.

### Low-band matrices: cause and fix (found 2026-10-15)

The δ/θ/α band GC matrices are numerically degenerate: |GC| reaches
log(1e300) = 690.7755 in 482/482 subject-sessions. **Cause: an estimator
shortcut, not the data.** `var_granger.fit_var_granger` computed the
residual variance from the normal equations,
`RSS = YY - (B*C).sum(0)` — a difference of two nearly equal large
numbers. After band-pass + decimation to 100 Hz the low-band designs are
severely ill-conditioned (cond(X) = 6.6e10 for θ, 1.8e12 for δ, vs
1.1e3 for β), because a 4–8 Hz band carries only a few degrees of
freedom per channel while the VAR still carries n_c·p lagged columns.
The cancellation makes RSS_full **negative** for 6–15 of the 16 targets →
clipped to 0 → floored at `RSS_full.max()*1e-300`; RSS_red is an ordinary
number, so `log(RSS_red/RSS_full)` lands near 690.8. The 80th-percentile
density threshold is then artefact-driven (θ ≈ 408 vs β ≈ 0.008) and θ
densities range 0.05–1.00. β and γ are unaffected (0–1 % of sessions).

**Fix (implemented, validated):** `fit_var_granger(..., rss_mode="nested")`
— one design matrix, the source's lag columns zeroed and the model
refitted. This is the *same* metric but nested by construction, so
RSS_red ≥ RSS_full holds for any conditioning and no flooring is needed.
It reproduces the stored β/γ files to 2.8e-10 / 1.8e-10 and gives
ordinary values (max|GC| = 0.08–0.31) for θ/δ/α on the same data.
Defaults are unchanged, so the trusted backbone still reproduces
**bit-exactly** (maxdiff 0.0).

**Recomputed (2026-10-15):** the low bands were refitted with the nested
estimator and written to `var16_freq_nested/` (the trusted `var16_freq/`
dirs are untouched):
- `var16_recompute_lowbands.sh` — driver (θ → α → δ, resumable; `VAR16_RSS_MODE=nested`,
  `VAR16_BANDS=…`, `VAR16_OUT=…`).
- `var16_merge_bands.py` — hard-links trusted β/γ + nested δ/θ/α into
  `var16_freq_merged/` (verified bit-identical: 964/964 β-γ, 0 differences).
- `var16_lowband_scan.py` — re-derives the low-band block tests, cell tests and
  240-edge tests (validated against the published legacy numbers: music β
  p=0.0002/0.0011 ✓, meditation γ CEN→CEN→ASC11_UNITY r=+0.401 q=0.020 ✓,
  the three P8 γ edges ✓, movie γ F8→Fp1 r=−0.513 q=0.024 ✓).
- `var16_lowband_edge_nulls.py` — C2/C3 nulls for the re-derived low-band edges.
- `var16_lowband_fig.py` — the article's low-band figure.

**Re-derived low-band results (pre-specified 20-cell FDR family):** music α
rebalances all four block densities (within-DMN and DMN→CEN up, CEN→DMN and
within-CEN down); rest θ changes three of four; in meditation the within-DMN
α cell **survives** the family FDR (r=−0.432, q=0.020) as the mirror image
of the within-CEN γ cell (r=+0.401, q=0.020) — the other eight α cells
reach only q=0.070–0.096 but all pass the spatial nulls; a ten-edge θ
family with P3 as its single source survives the per-(band, task, outcome)
edge FDR; the previously reported movie θ edge is confirmed an artefact
(r=+0.534 → −0.073).

**Full low-band battery** (`var16_robust.py` with `VAR16_EXTRA_CELLS` /
`VAR16_EXTRA_EDGES`, output `robust_lowband_full/`, 288 rows):
- **Stage 0 (direction gate)**: all 14 low-band cells PASS — the within-placebo
  half-split deltas of the same blocks do not predict the scores
  (|r| ≤ 0.23, p ≥ 0.09). Only the two known broadband-ridge cells fail
  (movie/MEQ30, meditation/ASC11-UNITY).
- **Stage 1**: bootstrap CIs exclude 0 for all 14 cells and all 10 θ edges
  (sign-agreement 1.00; e.g. P3→CPz r=+0.470, CI [+0.312,+0.610]).
- **Stage 2 (traits)**: the two FDR-surviving α cells STRENGTHEN
  (within-DMN → ASC11-ASSOC: −0.381 → −0.492, p=0.0005;
  CEN→DMN → ASC11-ASSOC: +0.282 → +0.395, p=0.007); the two within-CEN γ
  cells are essentially unchanged.
- **Stage 3b (C2/C3)**: all 14 cells pass both spatial nulls (C2 0.001–0.055,
  C3 0.000–0.027); the 10 θ edges pass both (C2 0.004–0.052, C3 ≤ 0.0015).
- **Stage 5**: Fisher-z CIs exclude 0 for all low-band findings.

**Authoritative five-band scan** (`var16_freq_merged_outputs_full/`): the
headline result is that *band-resolved* features predict the subjective state
well while the broadband summary does not —
- Step 2 (band features only, 40): rest ASC11-UNITY r=+0.487 p=0.010;
  meditation ASC11-COMPOSITE-UNITY +0.421 p=0.021, ASC11-UNITY +0.406 p=0.023;
  rest MEQ30 +0.376 p=0.036.
- Step 3 (broadband + band, 52): music ASC11-UNITY +0.442 p=0.026,
  ASC11-COMPOSITE-UNITY +0.416 p=0.028, MEQ30 +0.397 p=0.032;
  rest ASC11-COMPOSITE-UNITY +0.396 p=0.034, ASC11-UNITY +0.377 p=0.044.
  All positive. The broadband-only models on the same subjects point the other
  way (rest MEQ30 −0.491, rest EDI −0.619, movie MEQ30 −0.516,
  meditation EDI −0.513).
- Step 1: **four** FDR-surviving cells, all in meditation and all with the
  same two-block structure — γ within-CEN → ASC11-UNITY (+0.401, q=0.020) and
  → ASC11-ASSOC (+0.384, q=0.033); α within-DMN → ASC11-ASSOC (−0.432,
  q=0.020) and within-CEN → ASC11-ASSOC (+0.364, q=0.033).
- Step 4: 13 surviving edges (movie γ Fp1→F8; meditation γ P8→Pz/P3/POz;
  meditation θ P3→10 targets).

**Gotchas fixed along the way** (all were real bugs, not typos):
- the C1 phase-surrogate path called `fit_var_granger` directly and so still
  used the legacy estimator for the low bands → its null was built on garbage;
  with the nested estimator a low-band surrogate refit costs ~33 s (vs 1.2 s
  legacy), i.e. ~100 CPU-hours per cell for 100 replicates, so C1 is
  **infeasible for the low bands** — they are supported by C2/C3 + bootstrap
  + split-half only, and the article says so explicitly;
- the C2/C3 stage uses the CODE block convention (rows=src), so the extra-cell
  list must carry the block label **reversed** relative to the article's
  source→target labels (`var16_lowband_extras.py` now does the flip);
- the `var16_lowband_scan.py` threshold must use `g[np.where(~np.eye(16))]`
  (the 240 off-diagonal *elements*); the flat index `np.where(...)[0]` is a
  different set of positions and shifts the 80th percentile;
- the `proposal_framework` mount intermittently serves stale directory
  listings under heavy I/O — copy inputs to a local path before a long run.

## Rewritten after the wipe (2026-09-27; compile-checked, NOT yet run)

These reconstruct the lost scripts from session notes, against the trusted
`*_var16.npz` backbone and the notebook helper cells:

- `var16_cohort.py` — regenerates the 482 `<sub>_<ses>_<task>_var16.npz`
  (GC/F/sign/pv/q/sig_fdr). Conventions verified against surviving npz:
  `q` = BH-FDR over flattened off-diagonal `pv` (max diff ~1.2e-7). Requires
  parity re-validation of `fit_var_granger` output before a full regen is trusted.
- `var16_perm.py` — permutation nulls for delta/ses02 ridge predictions (MEQ30/EDI/ASC).
- `var16_which.py` — univariate delta-feature correlations; group-level DMN->CEN
  rest density test (session p=0.0161).
- `var16_robust_OLD.py` — LOO jackknife, bootstrap CI, flip-label null for predictions
  (SUPERSEDED 2026-10-13 by `var16_robust.py`; the OLD bootstrap resampled X and y
  with independent index vectors, breaking the pairing).
- `var16_task_comp.py` — within-subject cross-task matrix comparisons; cross-subject null.
- `var16_taskmod.py` — task-modulation magnitudes; stable-edge (240/240) analysis;
  4-task-averaged delta prediction.
- `var16_dmncec_predict.py` — pre-specified single-feature (DMN->CEN 4-task-avg) test.
- `var16_fdr_time.py` — FDR across 4 blocks per task + 6-window time-resolved rest
  (NB: the 6-window arm refits VAR on raw windows with the reconstructed metric).
- `var16_splithalf.py` — split-half reliability of VAR matrices.

Also lost (NOT rewritten, superseded): `var16_freq.py` — the original pre-reconstruction
rest-band freq fitter, replaced by `var16_freq_task.py`.

### Rewrite validation (2026-09-27, against trusted *_var16.npz)

- `var16_which.py` reproduces the headline result exactly: rest DMN->CEN density delta
  mean=-0.0208, frac<0=0.59, Wilcoxon p=0.0161 (n=56).
- `var16_dmncec_predict.py` reproduces all per-task density-delta MEANS exactly
  (rest -0.0208, music -0.0128, movie -0.0074, meditation +0.0021) and the null
  single-feature prediction (r~0). Per-task p-values differ from session notes for
  3/4 tasks (e.g. music 0.178 vs noted 0.057) — the pre-wipe test variant is
  unrecoverable, and the notes themselves are internally inconsistent (rest p=0.0007
  here vs 0.0161 in the which.py note), so p-values are marked approximate.
- Rewritten scripts have not yet been run in full (heavy permutation/bootstrap arms).

## Metric record (important)

The original broadband `fit_var_granger` metric WAS recovered on 2026-09-28 after finding
a column-selection bug in the reconstruction. The bug: the reduced (source-excluded) model
dropped columns via `keep[0:np_:n]` (channel 0 at every lag) instead of `keep[j::n]`
(channel j at every lag), so every GC[:,j] column was computed against the SAME wrong
reduced model. After the fix, `fit_var_granger(Z, p=5, prewhiten=False)` on
montage-sorted channels reproduces the trusted broadband `*_var16.npz` GC/F/sign EXACTLY
(Spearman 1.000-0.999999 over 8 subjects; p=10/15 also corr >0.9, p=5 is the exact
original order). The surviving `var16_freq` band files confirm the pipeline: `beta`
(p=8) and `gamma` (p=5) band files match the fixed metric to maxdiff ~1e-7 (exact), so
the band recompute pipeline is trusted.

The original `var16_freq` LOW-band (delta/theta/alpha) metric is NOT standard log-RSS:
those pre-wipe files hold large signed values (range ~ -7.6..11.1) that no standard
component reproduces (checked every p=5..100, fs=100/500, prewhiten on/off, sign*sqrt(F),
sign*GC, sign*(-log10 pv), coefficient norms, pairwise GC — sign agreement stays ~0.5,
chance). They are kept only as reference and remain UNTRUSTED for the low bands.
Consequences:

- `var16_freq/rest_OLD_UNTRUSTED/` is the pre-wipe freq output, kept for reference.
  Its beta/gamma bands ARE valid fixed-metric output (exact match) but its delta/theta/alpha
  signed values are a non-standard, unreproducible metric — do not mix with recomputed dirs.
- The 482 `*_var16.npz` (broadband) remain the trusted backbone and were NOT regenerated;
  the fixed metric now reproduces them exactly (validation target).
- Frequency-band analyses should be recomputed with the fixed script for all 4
  tasks (rest/music/movie/meditation) so block-density/threshold analyses are consistent.

### Reconstructed `fit_var_granger` (this folder, 2026-09-27)

Optimized rewrite after the wipe. Solves conditional-Granger least squares via shared
normal equations: build the `n·p+1`-square Gram `X'X` (+ `X'Y`) once with BLAS dgemm,
then per-source reduced models via SVD-pinv of the corresponding Gram submatrix
(robust to rank-deficient / zero-band channels, where a bare Cholesky/`lstsq` blows up).
- Mathematically identical to the earlier per-source `lstsq` reconstruction:
  GC/F/sign agree to ~1e-12 on full-rank data.
- Diagonal explicitly set to 0, matching the surviving broadband npz convention.
- Non-negative clamped (RSS_red >= RSS_full always), zero-band target channels -> GC=0.
- ~20-50x faster: 16ch x 30k samples delta-band (p=75) fits in ~7s vs ~minutes for lstsq.
- `diag(GC)=0, diag(F)=0; GC[i,j] = log(RSS_red/RSS_full); F[i,j] = ((RSS_red-RSS_full)/p)/(RSS_full/dfr)`.
- FIXED 2026-09-28: reduced-model column selection `keep[j::n]` (was buggy `keep[0:np_:n]`).
  Now reproduces trusted broadband `*_var16.npz` GC/F/sign exactly at p=5, prewhiten=False.
- REMINDER: does NOT reproduce the pre-wipe LOW-band freq metric (signed range ±11);
  beta/gamma pre-wipe bands DO match exactly, confirming per-band p (beta=8, gamma=5).

## Recompute status (freq, fixed metric)

COMPLETE 2026-09-28 10:53 (rerun with the column-fix). Previous complete runs used the
BUGGY `keep[0:np_:n]` metric and were invalid (backed up in `var16_freq_BUGGY_BACKUP/`),
their downstream numbers were retracted. Final runs (fixed metric) finished 10:53:
rest 605, music 605, movie 595, meditation 605 files; `OPENBLAS_NUM_THREADS=3` per job,
logs `/tmp/opencode/fw/freq3_<task>.log`. Downstream reran 10:54.

Downstream scripts `var16_freq_analyze.py`, `var16_freq_asym.py`, `var16_freq_verify.py`,
`var16_gamma_robust.py` are now parametrized by task (`sys.argv[1]`, default rest;
FREQ dir + npz glob + emit patterns built from it). Rerun for all 4 tasks once the
freq3 dirs complete; outputs recaptured in `/tmp/opencode/freq_down/`.

## Downstream freq results (fixed metric, all 4 tasks)

Rerun 2026-09-28 10:5x with the column-fixed `fit_var_granger` (validated: broadband
p=5 exact, beta/gamma bands match pre-wipe files to ~1e-7). Headline findings:

- **beta DMN->CEN density DECREASE** (ses02-ses01) is robust in music (p=0.0002,
  FDR-q over 20 cells = 0.0047) and rest (p=0.0133); CEN->DMN beta *increases*
  simultaneously (music p=0.0011 q=0.0115, rest p=0.0093) => **negative directional
  asymmetry** music p=0.0001, rest p=0.0029 (combined theta+beta asym rest p=0.0147,
  music p=0.0114, meditation p=0.0439). Consistent with the old signed-metric rest
  beta effect (p=0.0190); now replicated and stronger, and extends to music.
- **rest gamma DMN->CEN density delta -> MEQ30_MEAN r=-0.319, perm_p=0.016**
  (LOO stable, drop2 95%CI=[-0.393,-0.251], bootstrap frac<0=98%): subjects whose
  gamma DMN->CEN density dropped most after dosing had higher MEQ30 mystical scores.
  Not reproduced in music/movie/meditation.
- rest theta DMN->CEN shift p=0.0764, direction negative, frac<0=0.52 — directionally
  consistent with the pre-wipe signed-metric theta effect (p=0.0052, frac<0=0.67) but
  NOT significant under the fixed metric. Low-band signed metric remains untrusted.
- meditation: delta DMN->CEN +0.0396 p=0.0987, CEN->DMN delta asymmetry p=0.0340;
  theta->MEQ30 r=-0.288 perm_p=0.025, beta->MEQ30 r=+0.303 perm_p=0.021 (unadjusted).
- movie: beta->ASC11 r=+0.282 perm_p=0.043 (unadjusted).
- Single-feature prediction scanning is exploratory (5 bands x 3 outcomes x 4 tasks);
  only rest gamma->MEQ30 also holds up under LOO/drop2/bootstrap robustness.

Full outputs: `/tmp/opencode/freq_down/fixed_var16_freq_{analyze,asym,verify,gamma_robust}_{task}.txt`.

## Subjective score prediction (var16_freq_score.py, fixed metric)

New 2026-09-28 `analysis/var16_freq_score.py` (task-parametrized). Rerun after the
fixed metric. CSV `.../proposal_framework/var16_score_summary.csv`; per-task text in
`/tmp/opencode/freq_down/{smoke_score_rest,final_score_*}.txt`; step-0 broadband
baseline in `/tmp/opencode/freq_down/fixed_var16_perm_alltasks.txt`.

**Step 0 — broadband ridge (var16_perm.py, fixed metric, 4 tasks, 10k perm):**
- rest MEQ30 delta r=-0.491 perm_p=0.028 (pre-wipe note was -0.434/0.020 — reproducibly strong);
  rest EDI r=-0.619 p=0.006; rest EDI ses-02 r=-0.535 p=0.017.
- movie MEQ30 delta r=-0.516 p=0.016 and meditation EDI delta r=-0.513 p=0.026 also
  significant here — new findings not in pre-wipe notes (pre-wipe only ran rest).
- ASC11 ns at broadband level in all tasks.

**Step 1 — univariate block-density cells, BH-FDR across (4 blocks x 5 bands) per
outcome, 4 tasks (7 outcomes incl. ASC11 subscales):** only ONE cell survives:
**meditation gamma CEN->CEN density delta -> ASC11_UNITY r=+0.401, perm_p=0.001,
q_bh=0.020 (n=52)**. The rest gamma DMN->CEN -> MEQ30 single-feature r=-0.319
(perm_p=0.014) does NOT survive the 20-cell MEQ30 FDR (q=0.28) and is best treated as
hypothesis-generating.

**Step 2/3 — multi-feature ridge:**
- rest EDI_TWO: 40-feature (all: density+abs, 5 bands) model r=-0.404 perm_p=0.032;
  broadband+band (52-feat) r=-0.491 perm_p=0.010. broadband-only on same subjects
  r=-0.619, so bands add nothing over broadband for rest EDI.
- movie ASC11_BLISSFUL_UNITY: 40-feat r=-0.376 perm_p=0.046 (not replicated by bb+band).
- meditation MEQ30 bb+band r=-0.344 perm_p=0.057 (trend; broadband-only r=-0.169).
- No other (task,outcome) ridge cell reaches perm_p<0.05 at the 40/52-feature level.

**Step 4 — per-edge (240) edge-delta vs scores with BH-FDR per (band x task x outcome),
4 tasks x 7 outcomes = 8400 edge tests:** 5 FDR-surviving edges:
- movie gamma -> EDI_TWO: edge F8(CEN)->FP1(DMN) r=-0.513, q=0.024
- movie theta -> ASC11_INSIGHTFUL: edge F3(DMN)->FP2(CEN) r=+0.534, q=0.022
- meditation gamma -> ASC11_INSIGHTFUL: edges PZ->P8, P3->P8, POZ->P8 (CEN/PPC->P8;
  r=+0.47..+0.51, q=0.023..0.042) — three nominally-relevant edges converge on P8.
CSV `.../var16_freq_edge_delta_correlations_{task}.csv`.

**Step 5 — partial-r control (dens-delta | broadband DMN->CEN delta + band power delta):**
- the rest gamma DMN->CEN -> MEQ30 relation SURVIVES confound control:
  r0=-0.319 -> pr=-0.312, p=0.0205 (n=56). (Note: supersedes the earlier
  var16_gamma_robust.py partial r=-0.167, whose partial-correlation math was incorrect.)
- rest gamma CEN->CEN -> MEQ30 pr=+0.268 p=0.048.
- music beta DMN->DMN -> ASC11 composites pr=-0.30..-0.34, p=0.014..0.030.
- movie beta DMN->CEN -> ASC11 spiritual/unity/insightful pr=+0.32, p=0.019..0.028.
- meditation gamma CEN->CEN -> ASC11_UNITY pr=+0.422 p=0.002 (same cell that survived
  step-1 FDR) and -> EDI/MEQ/ASC11_Spiritual pr=+0.31..0.38 p=0.005..0.021.
These are nominal (uncorrected) p-values across many cells; treat as replication
targets, not confirmations.

## Robustness battery (`var16_robust.py`, 2026-10-13)

Self-contained robustness suite for the subjective-score findings above, on the fixed
metric. Layers A–E; **D1 (cMLP cross-pipeline) skipped by decision**. Stages:
`stage0` direction gate, `stage1` bootstrap/split-half (A1+A2), `stage2` trait
confound (B1+B2), `stage3` phase-surrogate null (C1), `stage3b` channel-relabel +
edge-shuffle nulls (C2+C3), `stage4` cross-task + cross-outcome (D2+D3),
`stage5` Fisher-z CI + power (E2). Run: `python var16_robust.py [stage0 ...] --force
[--outdir DIR]` (default all). Outputs in `/tmp/opencode/freq_down/`; summary copied to
`.../proposal_framework/var16_robust_summary.{csv,md}`.

Headline finding at each stage:

**Stage 0 — DIRECTION GATE FAILED.** Within-**ses-01 (no drug)** half-split "placebo
delta" broadband ridge predicts later scores: `movie/MEQ30 r=-0.418 perm_p=0.049`,
`meditation/ASC11_UNITY r=-0.359 perm_p=0.038`. MEQ30 placebo ridge is **negative in all
4 tasks** (rest -0.402 p=0.055, music -0.233, movie -0.418, meditation -0.198). By
contrast the band-cell placebo deltas are null / opposite sign: `rest gamma/DMN->CEN ->
MEQ30 r=+0.250 p=0.060` (opposite to the drug -0.319), `music beta/DMN->DMN -> ASC11
-0.071`, `meditation gamma/CEN->CEN -> ASC11_UNITY -0.108`. => the **broadband ridge**
score-prediction is not drug-specific (partly a static/within-session marker); the
**band-cell** findings pass the gate.

**Stage 1 — bootstrap/split-half.**
- Broadband ridge: refit bootstrap median ~0 and CI spans 0 (same_sgn~0.5) — but this is
  a heavy-tailed/leverage artifact: the prediction-pair bootstrap CI and drop-10%
  subsampling CI both exclude 0 (e.g. rest EDI pred_CI [-0.74,-0.48], dropk_frac_same
  1.00), LOO keeps the sign. The genuine fragility flag is **split-half sign
  inconsistency**: rest MEQ30 +0.26/-0.39, meditation EDI -0.50/+0.03 (vs consistent
  rest EDI -0.26/-0.35, movie MEQ30 -0.25/-0.15).
- Cell/edge/partial findings are **robust**: bootstrap median≈observed, CIs exclude 0,
  frac_same≈1.00. (rest gamma/DMN->CEN split-half second half near 0: -0.53/-0.04.)

**Stage 2 — trait confounds (ses-01 AIMS, NEO-O, FFMQ-O, ASQ-comp, DASS-D):** the
band-cell findings **survive**: meditation gamma/CEN->CEN -> ASC11_UNITY pr 0.434->0.436
(p=0.003); rest gamma/DMN->CEN -> MEQ30 -0.336->-0.361 (p=0.011). Broadband ridge is
unstable to the reduced trait-complete n (leverage).

**Stage 3 — nulls.** C1 phase-randomized surrogate (100 subj, refit on the decimated
band signal): rest gamma/DMN->CEN->MEQ30 p_null=0.040; **meditation gamma/CEN->CEN->
ASC11_UNITY p_null<0.001**; music beta/DMN->DMN->ASC11_COMPOSITE p_null=0.010. C2
channel-relabel / C3 edge-shuffle: rest gamma/DMN->CEN C2 p=0.008, C3 p=0.017;
meditation gamma/CEN->CEN C2 p=0.007, C3 p=0.002. All beat the spatial nulls.

**Stage 4 — cross-task/cross-outcome.** Cross-task 48-feature stacking adds nothing
(MEQ30 r=-0.080 p=0.69); leave-one-task-out |r_test|<=0.21 => weak task generalization.
Cross-outcome LOO-prediction correlations are high (r=0.34..0.72) => the broadband
predictions largely reflect a **single general "experience-intensity" factor**.

**Stage 5 — effect size.** Fisher-z CIs exclude 0 for all headline findings; detectable
r@80% with n~52-56 is ~0.37 (so the resting gamma/DMN->CEN->MEQ30 r=-0.319 is at the
power boundary).

**Bottom line.** Defensible, drug-specific candidates are the **band-level** effects:
meditation gamma CEN->CEN -> ASC11_UNITY (FDR survivor; robust to bootstrap, traits,
phase-surrogate and spatial nulls), rest gamma DMN->CEN -> MEQ30, movie gamma
F8->FP1 -> EDI_TWO, movie theta F3->FP2 -> ASC11_INSIGHTFUL, meditation gamma
PZ/P3/POZ->P8 -> ASC11_INSIGHTFUL, and the corresponding partial-r cells. The
**broadband ridge** MEQ30/EDI findings should carry strong caveats (fail the non-drug
direction gate, leverage-fragile, no cross-task generalization, non-specific across
outcomes).

## Timeline / session log

- 2026-10-13: var16_robust.py robustness battery run (all stages). Direction gate FAILED
  (movie/MEQ30, meditation/ASC11_UNITY placebo-delta ridge). Band-cell findings robust;
  broadband ridge findings downgraded. `var16_robust_OLD.py` retired (broken bootstrap).
- 2026-10-15: manuscript review fixes. Stage-5 `heads` n's corrected (movie MEQ30
  54, meditation EDI 54, F8->FP1 52, F3->FP2 48, PZ->P8 50) and stage-5 rerun; r@80%
  is 0.37--0.40 over n=48--56. Article at `article/var16_robustness_article.tex`
  (+ verified 15-entry `.bib`: Madsen21= Eur. Neuropsychopharmacol., Stoliker RSN
  =Biol. Psychiatry 2024, Tank=TPAMI 2022, +RELAX Bailey 2023).