import os, glob, re, json, sys, numpy as np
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

# --- per-band DMN->CEN density, delta ---
rows=[]
for sub in subs:
    for b in BANDS:
        g1=get(sub,"ses-01",b); g2=get(sub,"ses-02",b)
        if g1 is None or g2 is None: continue
        t1=np.percentile(np.abs(g1[off]),80); t2=np.percentile(np.abs(g2[off]),80)
        d1=(np.abs(g1[np.ix_(DMN,CEN)])>=t1).mean(); d2=(np.abs(g2[np.ix_(DMN,CEN)])>=t2).mean()
        rows.append(dict(subject=sub,band=b,d1=float(d1),d2=float(d2)))
D=pd.DataFrame(rows)
line(f"=== DMN->CEN density change ses02-ses01, per band ({task}) ===")
res=[]
for b in BANDS:
    s=D[D.band==b]; x=(s.d2-s.d1).to_numpy(float)
    w=st.wilcoxon(x)
    res.append((b,float(x.mean()),float(np.median(x)),float(w.pvalue),float((x<0).mean())))
pv=np.array([r[3] for r in res]); q=st.false_discovery_control(pv)
for b,m,md,p,fneg,qv in zip([r[0] for r in res],[r[1] for r in res],[r[2] for r in res],pv,[r[4] for r in res],q):
    print(f"  {b:6s} mean_dDG={m:+.4f} med={md:+.4f} frac<0={fneg:.2f} wilcox_p={p:.4f} q_bh={qv:.4f}")

# --- per-band prediction of scores from DMN->CEN delta ---
ns={}
nb=json.load(open("/home/caspa/Projects/EEG_modelling/Proposal_GRANGER.ipynb"))
def cellsrc(i): return "".join(nb["cells"][i].get("source",[]))
for i in [2,4,6,8,10,12,14,16]:
    exec(compile(cellsrc(i),f"<c{i}>","exec"),ns)
scores=ns["load_scores"]()
rng=np.random.default_rng(123)
line("\n=== single-feature prediction (DMN->CEN delta) per band per outcome ===")
for b in BANDS:
    s=D[D.band==b]
    for out in ["MEQ30_MEAN","EDI_TWO","ASC11_COMPOSITE_BLISSFUL_UNITY"]:
        common=scores[["subject",out]].dropna()
        subj=list(set(s.subject)&set(common.subject)); subj.sort()
        y=common.set_index("subject").loc[subj,out].astype(float).values
        x=(s.set_index("subject").loc[subj,"d2"]-s.set_index("subject").loc[subj,"d1"]).to_numpy(float)
        ok=np.isfinite(y)&np.isfinite(x)
        if ok.sum()<10: continue
        r=float(np.corrcoef(x[ok],y[ok])[0,1])
        pt=np.array([np.corrcoef(x[ok],rng.permutation(y[ok]))[0,1] for _ in range(1000)])
        pp=float((np.abs(pt)>=abs(r)).mean())
        print(f"  {b:6s} {out:32s} n={ok.sum()} r={r:+.3f} perm_p={pp:.4f}")
line("done")