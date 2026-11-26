"""Merge the trusted beta/gamma band matrices with the RECOMPUTED (nested)
delta/theta/alpha matrices into a single directory per task, so the
downstream score/analyze/asym scripts and the robustness battery can be
re-run on a complete, numerically sound set of five bands.

Usage:
    python var16_merge_bands.py            # build var16_freq_merged/
    VAR16_FREQ_BASE=.../var16_freq_merged python var16_freq_score.py <task>
"""
import os, glob, shutil, sys

FW = ("/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/"
      "plots_by_area/proposal_framework")
TRUST = os.path.join(FW, "var16_freq")
NEST = os.path.join(FW, "var16_freq_nested")
MERGED = os.path.join(FW, "var16_freq_merged")
LOW = {"delta", "theta", "alpha"}

def main():
    total = 0
    for task in sorted(os.listdir(TRUST)):
        d_trust = os.path.join(TRUST, task)
        if not os.path.isdir(d_trust) or task.endswith("OLD_UNTRUSTED"):
            continue
        d_nest = os.path.join(NEST, task)
        d_out = os.path.join(MERGED, task)
        os.makedirs(d_out, exist_ok=True)
        n_low = n_high = 0
        for f in sorted(glob.glob(os.path.join(d_trust, "*.npz"))):
            base = os.path.basename(f)
            band = base.rsplit("_", 1)[-1].replace(".npz", "")
            src = f
            if band in LOW:
                cand = os.path.join(d_nest, base)
                if os.path.exists(cand):
                    src = cand; n_low += 1
                else:
                    continue                       # not yet recomputed -> skip
            else:
                n_high += 1
            dst = os.path.join(d_out, base)
            if os.path.exists(dst):
                os.remove(dst)
            try:
                os.link(src, dst)                  # hard link (same filesystem)
            except OSError:
                shutil.copy2(src, dst)
            total += 1
        print(f"  {task:11s} trusted high bands: {n_high:3d}   nested low bands: {n_low:3d}")
    print(f"merged {total} files into {MERGED}")

if __name__ == "__main__":
    main()
