import pandas as pd
FW = ("/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/"
      "plots_by_area/proposal_framework")
CH = ['Fp1', 'F3', 'F7', 'Pz', 'P3', 'P7', 'P4', 'P8', 'F4', 'F8',
      'Fp2', 'AFz', 'F1', 'POz', 'CPz', 'F2']
for t in ['meditation', 'movie', 'rest', 'music']:
    E = pd.read_csv(FW + '/var16_freq_merged_outputs_full/var16_freq_edge_delta_correlations_%s.csv' % t)
    s = E[E.sig]
    print("=== %s : %d FDR-surviving edges ===" % (t, len(s)))
    for _, r in s.iterrows():
        src = CH[int(r['j'])]     # col = source
        tgt = CH[int(r['i'])]     # row = target
        print("   %-6s %4s -> %-4s %-46s r=%+.3f q=%.3f"
              % (r['band'], src, tgt, r['outcome'], r['r'], r['q']))
