import os, glob, re, sys, numpy as np
import pandas as pd
from scipy import stats as st
task=sys.argv[1] if len(sys.argv)>1 else "rest"
FREQ= os.path.join(os.environ.get("VAR16_FREQ_BASE","/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/plots_by_area/proposal_framework/var16_freq"), task)
DMN=[0,1,2,13,14,15]; CEN=[3,4,5,6,7,8,9,10,11,12]
off=np.where(~np.eye(16,dtype=bool))
BANDS=["delta","theta","alpha","beta","gamma"]
line=lambda s: print(s,flush=True)
subs=sorted(set(re.match(r"(PC\d+)_ses-0\d_\w+_\w+\.npz",os.path.basename(fn)).group(1) for fn in glob.glob(FREQ+"/*.npz")))
def get(sub,se,b):
    fn=os.path.join(FREQ,f"{sub}_{se}_{task}_{b}.npz")
    return np.load(fn)[b] if os.path.exists(fn) else None
def dens(g,src,dst):
    th=np.percentile(np.abs(g[off]),80)
    return float((np.abs(g[np.ix_(src,dst)])>=th).mean())
rows=[]
for sub in subs:
    d={}; c={}
    for b in BANDS:
        g1=get(sub,"ses-01",b); g2=get(sub,"ses-02",b)
        if g1 is None or g2 is None:
            d[b]=np.nan; c[b]=np.nan
        else:
            d[b]=dens(g2,DMN,CEN)-dens(g1,DMN,CEN)
            c[b]=dens(g2,CEN,DMN)-dens(g1,CEN,DMN)
    rows.append(dict(subject=sub,**{f"d_{b}":d[b] for b in BANDS},**{f"c_{b}":c[b] for b in BANDS}))
D=pd.DataFrame(rows)

line("=== DIRECTIONAL ASYMMETRY: (DMN->CEN delta) - (CEN->DMN delta), per band, paired within subject ===")
for b in BANDS:
    x=(D[f"d_{b}"]-D[f"c_{b}"]).to_numpy(float); x=x[np.isfinite(x)]
    w=st.wilcoxon(x)
    # sign test vs 0 on combined
    ci=st.bootstrap((x,),np.mean,n_resamples=20000,random_state=1)
    print(f"  {b:6s} mean_diff={x.mean():+.4f} p={w.pvalue:.4f} n={len(x)}")

line("\n=== COMBINED theta+beta DMN->CEN vs CEN->DMN (band-combined z) ===")
for b in ["theta","beta"]:
    x=D[f"d_{b}"].to_numpy(float); c=D[f"c_{b}"].to_numpy(float)
    # paired test that DMN->CEN decrease exceeds CEN->DMN decrease
    z=(x-c)[np.isfinite(x-c)]
    w=st.wilcoxon(z)
    print(f"  {b}: d_shift={np.nanmean(x):+.4f}, c_shift={np.nanmean(c):+.4f}, asym_z_wilcox_p={w.pvalue:.4f}")

line("\n=== combined across bands via mean z per subject (theta,beta) ===")
xa=(D[["d_theta","d_beta"]].mean(axis=1)-D[["c_theta","c_beta"]].mean(axis=1)).to_numpy(float)
xa=xa[np.isfinite(xa)]
print(f"  combined asym p={st.wilcoxon(xa).pvalue:.4f}, mean={xa.mean():+.4f}, frac<0={(xa<0).mean():.2f}")

line("\n=== gamma DMN->CEN delta distribution + MEQ relationship ===")
x=D["d_gamma"].to_numpy(float); x=x[np.isfinite(x)]
print(f"  n={len(x)} min={x.min():+.4f} max={x.max():+.4f} mean={x.mean():+.4f} median={np.median(x):+.4f} frac<0={(x<0).mean():.2f}")
line("done")