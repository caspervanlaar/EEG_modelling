# Article: Frequency- and edge-resolved Granger reorganization under psilocybin

**File:** `var16_robustness_article.tex` (~4,400 words body; Background & theory ~705 words)

**All figures are vector PDF at exactly A4 textwidth (6.3 in / 453.6 pt)** so that
their text renders at the same size as the article body.

**Figures:**
- `var16_robust_forest.pdf` — bootstrap-CI forest of the headline findings, blue = survives the battery, red = downgraded broadband ridge. (`analysis/var16_robust_forest_fig.py`)
- `var16_edge_forest.pdf` — bootstrap-CI forest of the 13 FDR-surviving edges: 4 γ (blue) + the 10-edge θ family (purple). (`analysis/var16_edge_forest_fig.py`)
- `var16_channel_map.pdf` — the 16 channels: anatomical ROI grouping vs functional DMN/CEN macro-blocks (bold text, no sensor dots, MNE head outline). (`analysis/var16_mne_maps.py`)
- `var16_surviving_edges.pdf` — the surviving edges as **dotted** arcs drawn behind the bold channel text; **arc width ∝ |mean signed ΔGC|** and the signed Δ printed at each arc; the θ family drawn as a purple fan from P3. (`analysis/var16_mne_maps.py`)
- `var16_strength_maps.pdf` — MNE topographies of channel-level γ drive toward the CEN: ses-01 | ses-02 | Δ, rest and meditation; starred = Wilcoxon p<0.05 on the Δ; rings = electrodes of surviving score edges. (`analysis/var16_mne_maps.py`)
- `var16_theta_maps.pdf` — the θ counterpart of the figure above: channel-level θ **total** out-strength, ses-01 | ses-02 | Δ, for meditation and rest (the θ family is a broad P3 projection, so a CEN-directed metric would hide it). (`analysis/var16_theta_maps.py`)
- `var16_lowband_results.pdf` — group-level α/θ block-density changes + the 14 low-band cells with their channel-relabel null p. (`analysis/var16_lowband_fig.py`)
- `var16_example_traces.pdf` — γ (30–45 Hz) source/target traces for two surviving edges (movie γ Fp1→F8, meditation γ P8→P3), placebo vs psilocybin, real PsiConnect subjects (PC015, PC206). (`analysis/var16_figures.py`)

All EEG maps use `mne.channels.make_standard_montage("standard_1020")` positions and `mne.viz.plot_topomap` (vlim tuple API, `extrapolate="head"`, cubic interpolation).

## Two corrections made while preparing this article (2026-10-15)

1. **Direction convention.** `GC[row, col]` is *target ← source* (verified with a
   synthetic lag test). The analysis code labels block/edge statistics
   row-by-column, so its "DMN→CEN" is the true **CEN→DMN**. All directional
   statements were re-derived from the arrays: β-band DMN→CEN density
   *increases* (music p=0.0002, rest p=0.0133) and CEN→DMN *decreases*
   (music p=0.0011, rest p=0.0093); the surviving edges are movie γ Fp1→F8
   (r=−0.513, EDI) and meditation γ P8→Pz / P8→P3 / P8→POz (r=+0.47…+0.51,
   ASC11-INSIGHTFUL) — i.e. P8 is the **source**, not the target.
2. **Low bands: an estimator defect, now fixed, recomputed and carried through the whole battery.** The δ/θ/α GC matrices were numerically degenerate (|GC| up to log(1e300) in every subject-session) because the residual variance was computed from the normal equations, which cancels catastrophically for ill-conditioned low-band designs. `fit_var_granger(..., rss_mode="nested")` refits the *same* metric in a nested form (source's lag columns zeroed and the model refitted) → unconditionally nested, no RSS floor, no GC≈690. It reproduces the stored β/γ files to ~1e-9. The low bands were recomputed (`var16_recompute_lowbands.sh` → `var16_freq_nested/`), re-scanned over all five bands, and put through every battery stage (direction gate, bootstrap, split-half, trait control, spatial nulls, Fisher-z/power). The article's results are the re-derived ones; the pre-refit low-band numbers are not used.

**Bibliography:** `var16_robustness_article.bib` (16 entries, BibTeX `plainnat` + `natbib`; all verified against the published record incl. Granger 1969, Geweke 1982, RELAX/Bailey 2023, Madsen 2021 = Eur. Neuropsychopharmacol., Stoliker = Biol. Psychiatry 2024, Tank = TPAMI 2022).

**Framework:** based on the `CVL_project_proposal.pdf` styling (Casper D. van Laar, Monash University, 2026). All results reproduced from the present pipeline (fixed-metric VAR-Granger, 16-channel ROI selection, N~60, 4 tasks, robustness battery Stages 0-5).

## Compile

```bash
cd article
pdflatex var16_robustness_article.tex   # first pass: writes .aux
bibtex var16_robustness_article         # resolves .bib -> .bbl
pdflatex var16_robustness_article.tex   # second pass: incorporates refs
pdflatex var16_robustness_article.tex   # third pass: settles cross-refs
```

(LaTeX and BibTeX were not available in the present build environment, so
the source is delivered without compiled output. The bibliography is now
externalised in `var16_robustness_article.bib` and resolved via BibTeX
with the `plainnat` style and `natbib` author-year citations.)

## What the article claims

- **Band-level findings survive the battery**: meditation γ CEN→CEN → ASC11_UNITY (cell r=+0.401, partial r=+0.436, phase-surrogate p<0.001); rest γ DMN→CEN → MEQ30; movie γ F8→FP1 → EDI_TWO; movie θ F3→FP2 → ASC11_INSIGHTFUL; meditation γ PZ/P3/POZ→P8 → ASC11_INSIGHTFUL; the matching partial-r cells.
- **Broadband-ridge MEQ30/EDI findings are downgraded**: fail the non-drug direction gate (movie/MEQ30 placebo r=-0.418 p=0.049, meditation/ASC11_UNITY r=-0.359 p=0.038; MEQ30 placebo-delta negative in all 4 tasks), leverage-fragile under refit bootstrap, split-half sign-inconsistent for 2/4, no cross-task generalization, and cross-outcome LOO predictions intercorrelated r=0.34-0.72 → the broadband model indexes a general "experience-intensity" factor that is partly present without drug.

## Sources

- Step 0-5 pre-robustness scan: `analysis/var16_freq_score.py`, output in `.../proposal_framework/var16_score_summary.csv` and `.../proposal_framework/var16_freq_edge_delta_correlations_{task}.csv`.
- Robustness battery: `analysis/var16_robust.py`, output in `.../proposal_framework/var16_robust_summary.csv` (211 rows).
- Forest figure: `analysis/var16_robust_forest_fig.py`.
