#!/bin/bash
# Recompute the low-band (delta/theta/alpha) GC matrices with the numerically
# NESTED estimator, into a separate directory (the trusted var16_freq/ dirs are
# NOT touched). Resumable: existing files are skipped.
set -u
cd /home/caspa/Projects/EEG_modelling/analysis
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3
FW="/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/plots_by_area/proposal_framework"
export VAR16_RSS_MODE=nested
export VAR16_OUT="$FW/var16_freq_nested"
PY=/home/caspa/miniconda3/envs/EEG/bin/python

for band in theta alpha delta; do
  for task in meditation movie music rest; do
    export VAR16_BANDS=$band
    echo "=== $(date +%H:%M:%S) band=$band task=$task ==="
    $PY var16_freq_task.py "$task" 2>&1 | tail -2
  done
done
echo "=== $(date +%H:%M:%S) ALL LOW BANDS DONE ==="
