"""Cross-check the article's Table 2 numbers against the authoritative
five-band scan output (var16_freq_merged_outputs_full + the log)."""
import os, re, glob
import pandas as pd

FW = ("/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/"
      "plots_by_area/proposal_framework")
LOG = "/home/caspa/Projects/EEG_modelling/analysis/_logs"

def cells(task):
    """step-1 cells with q_bh<0.05 from the log"""
    txt = open(f"{LOG}/merged_full_score_{task}.txt").read()
    blk = txt.split("STEP 1")[1].split("STEPS 2/6")[0]
    out = []
    cur = None
    for ln in blk.splitlines():
        m = re.match(r"\s+-- (\S+) --", ln)
        if m: cur = m.group(1); continue
        m = re.match(r"\s+(\w+)\s+(\S+)\s+r=([-+.\d]+)\s+perm_p=([\d.]+)\s+q_bh=([\d.]+)\s+n=(\d+)", ln)
        if m and float(m.group(5)) < 0.05:
            out.append((m.group(1), m.group(2), cur, float(m.group(3)), float(m.group(4)), float(m.group(5)), int(m.group(6))))
    return out

def edges(task):
    E = pd.read_csv(f"{FW}/var16_freq_merged_outputs_full/var16_freq_edge_delta_correlations_{task}.csv")
    return E[E.sig]

print("=== STEP 1 FDR-surviving cells (five-band, 20-cell family) ===")
for t in ["rest", "music", "movie", "meditation"]:
    for c in cells(t):
        print("  %-11s %-6s %-9s %-34s r=%+.3f p=%.4f q=%.3f n=%d" % (t, c[0], c[1], c[2], c[3], c[4], c[5], c[6]))
print()
print("=== STEP 4 FDR-surviving edges (five-band) ===")
for t in ["rest", "music", "movie", "meditation"]:
    E = edges(t)
    for _, r in E.iterrows():
        print("  %-11s %-6s i=%2d j=%2d %-34s r=%+.3f q=%.3f n=%d"
              % (t, r["band"], r["i"], r["j"], r["outcome"], r["r"], r["q"], int(E.shape[0]) and 0 or 0))
