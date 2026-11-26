#!/bin/bash
# Two-phase watcher:
#   phase 1 -> when the recompute reaches the delta band (theta + alpha done),
#              run the re-analysis on the merged theta/alpha + beta/gamma set
#   phase 2 -> when the recompute finishes completely (delta included),
#              re-run the re-analysis on the full five-band set
set -u
cd /home/caspa/Projects/EEG_modelling/analysis
LOG=_logs

echo "[$(date +%H:%M:%S)] phase 1: waiting for the delta band to start (theta+alpha complete)..."
while ! grep -q "band=delta" $LOG/lowband_recompute.log 2>/dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] theta+alpha complete -> running re-analysis (phase 1)"
TAG=theta_alpha ./var16_reanalyze_lowbands.sh
echo "[$(date +%H:%M:%S)] phase 1 done; waiting for the full recompute..."
while pgrep -f "var16_recompute_lowbands.sh" > /dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] full recompute done -> running re-analysis (phase 2, all five bands)"
TAG=full ./var16_reanalyze_lowbands.sh
echo "[$(date +%H:%M:%S] chain complete"
