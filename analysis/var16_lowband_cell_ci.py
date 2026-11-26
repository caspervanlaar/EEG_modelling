"""Bootstrap 95% CIs and subject-parity split-half for the re-derived
low-band CELLS (the theta EDGE family already has them from the battery).

Reads the extra-cell list (CODE block convention) and reports, for each
cell: n, r, bootstrap median and 95% CI, sign-agreement fraction and
the two split-half correlations.
"""
import os, sys, json
sys.path.insert(0, "/home/caspa/Projects/EEG_modelling/analysis")
import var16_robust as R16

WD = "/home/caspa/Projects/EEG_modelling/analysis/_work"
with open(os.path.join(WD, "extra_cells.json")) as fh:
    cells = [tuple(x) for x in json.load(fh)]

print("%-11s %-6s %-9s %-46s %3s %7s %-18s %5s %-12s" %
      ("task", "band", "block", "outcome", "n", "r", "boot 95% CI", "sgn", "split-half"))
out_rows = []
for task, band, blk, outcome in cells:
    res = R16.cell_boot_bs(task, band, blk, outcome)
    if res is None or res.get("n", 0) < 10:
        print("  (skipped)", task, band, blk, outcome)
        continue
    print("%-11s %-6s %-9s %-46s %3d %+7.3f [%+7.3f,%+7.3f] %5.2f %+6.2f/%+6.2f" %
          (task, band, blk, outcome, res["n"], res["r0"], res["ci_lo"], res["ci_hi"],
           res["frac_same"], res["sh_r1"], res["sh_r2"]))
    out_rows.append(dict(task=task, band=band, block=blk, outcome=outcome, n=res["n"],
                          r=res["r0"], boot_med=res["boot_med"], ci_lo=res["ci_lo"],
                          ci_hi=res["ci_hi"], frac_same=res["frac_same"],
                          sh_r1=res["sh_r1"], sh_r2=res["sh_r2"]))

import pandas as pd
df = pd.DataFrame(out_rows)
dst = os.path.join(WD, "lowband_cell_bootstrap.csv")
df.to_csv(dst, index=False)
print("\nwrote", dst)
