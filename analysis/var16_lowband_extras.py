"""Build the VAR16_EXTRA_CELLS / VAR16_EXTRA_EDGES JSON files for the
robustness battery, from the validated low-band re-derivation.

The battery uses the CODE block convention (block_density(g, rows, cols) with
rows=src, cols=dst), which is the reverse of the true source->target direction
used in the article. The low-band scan uses the true convention, so the block
label is reversed here.
"""
import os, json, glob
import pandas as pd

FW = ("/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/"
      "plots_by_area/proposal_framework")
SCAN = os.environ.get("VAR16_SCAN_DIR", os.path.join(FW, "lowband_scan_nested"))
OUT = os.path.join(FW, "lowband_extra")
os.makedirs(OUT, exist_ok=True)
CHL = ["Fp1", "F3", "F7", "Pz", "P3", "P7", "P4", "P8", "F4", "F8",
       "Fp2", "AFz", "F1", "POz", "CPz", "F2"]
IDX = {c: i for i, c in enumerate(CHL)}

cells, edges = [], []
FLIP = {"DMN->DMN": "DMN->DMN", "CEN->CEN": "CEN->CEN",
        "DMN->CEN": "CEN->DMN", "CEN->DMN": "DMN->CEN"}
for f in sorted(glob.glob(os.path.join(SCAN, "cells_*.csv"))):
    C = pd.read_csv(f)
    for _, r in C[C.q < 0.05].iterrows():
        # the battery uses the CODE block convention (rows=src, cols=dst), which is
        # the reverse of the true source->target label used by this scan
        cells.append([r["task"], r["band"], FLIP[r["block"]], r["outcome"]])
for f in sorted(glob.glob(os.path.join(SCAN, "edges_*.csv"))):
    E = pd.read_csv(f)
    for _, r in E[E.sig].iterrows():
        # scan: i = row = TARGET, j = col = SOURCE
        edges.append([r["task"], r["band"], int(r["i"]), int(r["j"]), r["outcome"]])

with open(os.path.join(OUT, "extra_cells.json"), "w") as fh:
    json.dump(cells, fh, indent=1)
with open(os.path.join(OUT, "extra_edges.json"), "w") as fh:
    json.dump(edges, fh, indent=1)
print(f"extra cells: {len(cells)}   extra edges: {len(edges)}")
for c in cells[:12]:
    print("   cell", c)
for e in edges[:8]:
    print("   edge", e[0], e[1], f"{CHL[e[3]]}->{CHL[e[2]]}", e[4])
print("written to", OUT)
