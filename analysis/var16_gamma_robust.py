import glob, os, re, json, sys, numpy as np
import pandas as pd
from scipy import stats as st
task=sys.argv[1] if len(sys.argv)>1 else "rest"
FREQ=f"/home/caspa/Documents/Documents/A_Casper/Brein/A_Monash/EEG_modelling/data/plots_by_area/proposal_framework/var16_freq/{task}"
DMN=[0,1,2,13,14,15]; CEN=[3,4,5,6,7,8,9,10,11,12]
off=np.where(~np.eye(16,dtype=bool))
BANDS=["delta","theta","alpha","beta","gamma"]
line=lambda s: print(s,flush=True)
subs=sorted(set(re.match(r"(PC\d+)_ses-0\d_\w+_\w+\.npz",os.path.basename(fn)).group(1) for fn in glob.glob(FREQ+"/*.npz")))
def get(sub,se,b):
    fn=os.path.join(FREQ,f"{sub}_{se}_{task}_{b}.npz")
    return np.load(fn)[b] if os.path.exists(fn) else None
tmp=[]
for sub in subs:
    dr=c=np.nan; pg1=pg2=np.nan
    g1=get(sub,"ses-01","gamma"); g2=get(sub,"ses-02","gamma")
    if g1 is not None and g2 is not None:
        th1=np.percentile(np.abs(g1[off]),80); th2=np.percentile(np.abs(g2[off]),80)
        dr=float((np.abs(g2[np.ix_(DMN,CEN)])>=th2).mean()-(np.abs(g1[np.ix_(DMN,CEN)])>=th1).mean())
        pg1=float(np.abs(g1[np.ix_(DMN,CEN)]).mean()); pg2=float(np.abs(g2[np.ix_(DMN,CEN)]).mean())
    tmp.append(dict(subject=sub,g_dmncen=dr,gpow1=pg1,gpow2=pg2))
E=pd.DataFrame(tmp)
ns={}; nb=json.load(open("/home/caspa/Projects/EEG_modelling/Proposal_GRANGER.ipynb"))
def cellsrc(i): return "".join(nb["cells"][i].get("source",[]))
for i in [2,4,6,8,10,12,14,16]:
    exec(compile(cellsrc(i),f"<c{i}>","exec"),ns)
scores=ns["load_scores"]()
out="MEQ30_MEAN"
common=scores[["subject",out]].dropna()
subj=list(set(E.subject)&set(common.subject)); subj.sort()
y=common.set_index("subject").loc[subj,out].astype(float).values
x=E.set_index("subject").loc[subj,"g_dmncen"].to_numpy(float)
ok=np.isfinite(y)&np.isfinite(x)
x=x[ok]; y=y[ok]
line(f"=== gamma DMN->CEN dens delta vs {out}, n={len(x)} ===")
r=float(np.corrcoef(x,y)[0,1]); rs=float(st.spearmanr(x,y).statistic)
print(f"  pearson r={r:+.3f} | spearman rho={rs:+.3f}")
# winsorize x and y at 5%
from scipy.stats import mstats
xw=mstats.winsorize(x,limits=0.05); yw=mstats.winsorize(y,limits=0.05)
print(f"  winsor5%: r={np.corrcoef(xw,yw)[0,1]:+.3f}  rho={st.spearmanr(xw,yw).statistic:+.3f}")
# split-half by subject id (alternating)
idx=np.arange(len(x)); odd=idx[0::2]; evn=idx[1::2]
r1=float(np.corrcoef(x[odd],y[odd])[0,1]); r2=float(np.corrcoef(x[evn],y[evn])[0,1])
print(f"  split-half: r(odd)={r1:+.3f} r(even)={r2:+.3f}")
# outlier approach: exclude |x| top-2 and bottom-2
xr=x.copy(); yr=y.copy()
keep=np.ones(len(x),bool)
for _ in range(2):
    i=np.argmax(np.abs(xr[keep]-np.median(xr[keep]))); idx=np.where(keep)[0][i]; keep[idx]=False
for _ in range(2):
    i=np.argmax(np.abs(yr[keep]-np.median(yr[keep]))); idx=np.where(keep)[0][i]; keep[idx]=False
print(f"  excl 4 extremes: r={np.corrcoef(x[keep],y[keep])[0,1]:+.3f} n={keep.sum()}")
# confound: gamma power change vs MEQ (is relationship just power)
gp=E.set_index("subject").loc[subj,"gpow2"]-E.set_index("subject").loc[subj,"gpow1"]
gp=gp.to_numpy(float)[ok]
print(f"  gamma power delta ~ MEQ: r={np.corrcoef(gp,y)[0,1]:+.3f} (confound check)")
print(f"  gamma density delta ~ power delta: r={np.corrcoef(x,gp)[0,1]:+.3f}")
# partial: x | gp
from numpy.linalg import lstsq
A=np.stack([gp,np.ones(len(x))],1); rl=y-lstsq(A,y)[0].dot(A.T)
B=np.stack([x,np.ones(len(x))],1); rl2=gp-lstsq(B,gp)[0].dot(B.T)
eps=np.zeros(len(x))
res=y-lstsq(np.stack([x,np.ones(len(x))],1),y)[0].dot(np.stack([x,np.ones(len(x))],1).T)
gres=gp-lstsq(np.stack([x,np.ones(len(x))],1),gp)[0].dot(np.stack([x,np.ones(len(x))],1).T)
print(f"  partial r (dens|power): {np.corrcoef(res,gres)[0,1]:+.3f}")
line("done")