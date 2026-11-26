#!/bin/bash
# Re-derive the low-band results from the RECOMPUTED (nested-estimator)
# matrices and re-run the band analysis, asymmetry tests, score scan and the
# robustness battery on the merged five-band set.
#
# Usage:  TAG=theta_alpha ./var16_reanalyze_lowbands.sh
# Outputs are isolated per TAG so nothing overwrites the trusted results.
set -u
cd /home/caspa/Projects/EEG_modelling/analysis
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3
FW="/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/plots_by_area/proposal_framework"
PY=/home/caspa/miniconda3/envs/EEG/bin/python
LOG=_logs
TAG=${TAG:-final}
mkdir -p $LOG

echo "=== $(date +%H:%M:%S) [$TAG] merge bands ==="
$PY var16_merge_bands.py 2>&1 | tee -a $LOG/merge_bands_$TAG.log

export VAR16_FREQ_BASE="$FW/var16_freq_merged"
# re-derived CSVs/PNGs go to a SEPARATE dir so the trusted results are untouched
export VAR16_OUT_CSV="$FW/var16_freq_merged_outputs_$TAG"
mkdir -p "$VAR16_OUT_CSV"

echo "=== $(date +%H:%M:%S) [$TAG] band analysis (per-band density tests) ==="
for t in rest music movie meditation; do
  $PY var16_freq_analyze.py $t > $LOG/merged_${TAG}_analyze_$t.txt 2>&1
done

echo "=== $(date +%H:%M:%S) [$TAG] directional asymmetry ==="
for t in rest music movie meditation; do
  $PY var16_freq_asym.py $t > $LOG/merged_${TAG}_asym_$t.txt 2>&1
done

echo "=== $(date +%H:%M:%S) [$TAG] score scan (steps 0-6) ==="
for t in rest music movie meditation; do
  $PY var16_freq_score.py $t > $LOG/merged_${TAG}_score_$t.txt 2>&1
done

echo "=== $(date +%H:%M:%S) [$TAG] robustness battery ==="
$PY var16_robust.py --outdir "$FW/robust_merged_$TAG" > $LOG/merged_${TAG}_robust.txt 2>&1

echo "=== $(date +%H:%M:%S) [$TAG] low-band comparison table ==="
$PY var16_lowband_recheck.py > $LOG/merged_${TAG}_recheck.txt 2>&1

echo "=== $(date +%H:%M:%S) [$TAG] RE-ANALYSIS DONE ==="
